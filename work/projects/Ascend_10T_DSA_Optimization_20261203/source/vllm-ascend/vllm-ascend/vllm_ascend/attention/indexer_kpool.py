# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cache metadata and execution backends for the GLM-Next pooled indexer."""

from dataclasses import dataclass
from functools import partial
from importlib import import_module
from typing import Any
import os
import time as _time

_INDEXER_TRACE_PATH = os.environ.get("DSA_QMLAP_TRACE_DIR")
_INDEXER_TRACE_SEEN = set()

import torch
import torch.nn.functional as F
import torch_npu
from torch import nn
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import (
    get_pcp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_ascend.attention.context_parallel.sfa_dcp_utils import get_sfa_pcp_global_metadata
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolTailSpec,
    get_kv_cache_compression_ratio,
    get_storage_block_size,
)
from vllm_ascend.device.hardware_profile import AttentionBackendFamily, HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.case_dump import CASE_DUMP_ENABLED, maybe_dump_case

logger = init_logger(__name__)

# The fused indexer prologue is a Python launcher around an AOT DSL kernel.
# Left as plain Python it is a torch.compile graph break, and the decode graph
# then runs it in an eager segment on every replay (+2.7 ms/step measured
# 2026-12-02).  Registering it as one opaque custom op keeps it a single node
# in the compiled/captured graph; its kernels are captured once and replay
# with the rest of the step.
_IDXPRO_MODULE = None

# One-shot in-model A/B: at capture time, compute the native qproj/head/dynamic
# quant for the same QMLAP inputs, run the CANN pool op twice (fused vs native
# inputs) and log the top-k index and weight differences.  DSA_IDXPRO_PARITY=1.
_IDXPRO_PARITY = {"step": 0, "pending": None, "done": 0}



@torch.library.custom_op("vllm_ascend::indexer_prologue_qw_e4", mutates_args=())
def _idxpro_qw_op(
    x: torch.Tensor,
    qr: torch.Tensor,
    wqb: torch.Tensor,
    head: torch.Tensor,
    dqr: torch.Tensor,
    dwqb: torch.Tensor,
    rsin: torch.Tensor,
    rcos: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _IDXPRO_MODULE.indexer_prologue_qw(
        x, qr, wqb, head, dqr, dwqb, rsin, rcos, softmax_scale=scale
    )


@_idxpro_qw_op.register_fake
def _idxpro_qw_fake(x, qr, wqb, head, dqr, dwqb, rsin, rcos, scale):
    t = qr.shape[0]
    n = head.shape[0]
    d = wqb.shape[0] // n
    return (
        torch.empty((t, n, d), dtype=torch.uint8, device=x.device),
        torch.empty((t, n), dtype=torch.float32, device=x.device),
        torch.empty((t, n), dtype=torch.float32, device=x.device),
    )

GLM5_NEXT_SFA_KERNEL_BLOCK_SIZE = 128

# Below this many query rows per rank, keep every rank scoring the whole
# batch: short batches spend more on the extra TP gather than the removed
# duplicate scoring saves (mirrors the upstream vLLM total-rows gate).
MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK = 1024

# Sharding also needs enough cumulative scoring work to amortize the padded
# TP gather and its synchronization. A boundary-sized batch of shallow rows
# (one fresh 8k-token prompt at the TP8 floor = 8192 rows x ~1024 pooled keys
# = 8Mi pairs) measurably regressed tail TTFT under saturation on 910C, while
# deep-context steps of the same row count (>= ~25Mi pairs, e.g. the second
# 8k chunk of a 32k prompt) gain. Gate on the work actually saved: twice the
# boundary fresh-prompt work. The floor is TP-independent and conservative
# for TP < 8 (smaller boundary prompts carry less work).
MIN_GLM53_INDEXER_TP_SHARD_COST = 16 * 1024 * 1024


def balanced_indexer_row_shard(
    seq_lens_cpu: torch.Tensor,
    query_lens_cpu: torch.Tensor,
    pool_size: int,
    tp_size: int,
    min_rows_per_rank: int,
) -> tuple[int, ...] | None:
    """Return contiguous per-rank query row counts balanced by scoring work.

    Row cost is the number of pooled keys the row must score, which grows
    with its visible history; contiguous slices keep the request order intact.
    Declines below the per-rank row floor or the cumulative-cost floor, in
    which case every rank scores the whole batch on the original path.
    """
    query_lens = query_lens_cpu.to(dtype=torch.int64, device="cpu")
    seq_lens = seq_lens_cpu[: query_lens.shape[0]].to(dtype=torch.int64, device="cpu")
    num_rows = int(query_lens.sum().item())
    if tp_size < 2 or num_rows < min_rows_per_rank * tp_size:
        return None

    first_key = torch.repeat_interleave(seq_lens - query_lens + 1, query_lens)
    row_in_request = torch.arange(num_rows, dtype=torch.int64, device="cpu") - torch.repeat_interleave(
        torch.cumsum(query_lens, dim=0) - query_lens,
        query_lens,
    )
    cumulative_cost = torch.cumsum((first_key + row_in_request) // pool_size, dim=0)
    total_cost = int(cumulative_cost[-1].item()) if cumulative_cost.numel() else 0
    if total_cost < MIN_GLM53_INDEXER_TP_SHARD_COST:
        return None

    targets = torch.arange(1, tp_size, dtype=torch.int64, device="cpu") * total_cost // tp_size
    boundaries = [0, *torch.searchsorted(cumulative_cost, targets).tolist(), num_rows]
    # Keep >= 1 row per rank; this also handles repeated costs from pooling.
    for index in range(1, tp_size):
        boundaries[index] = max(boundaries[index], boundaries[index - 1] + 1)
    for index in range(tp_size - 1, 0, -1):
        boundaries[index] = min(boundaries[index], boundaries[index + 1] - 1)
    return tuple(boundaries[index + 1] - boundaries[index] for index in range(tp_size))


@dataclass(frozen=True)
class AscendIndexerKPoolRowShard:
    """One TP rank's contiguous slice of the replicated indexer query rows.

    The scoring metadata below covers only the slice's active (non-empty)
    requests, rebased to the rank-local frame; ``positions`` keeps global
    values so per-row index packing is unchanged. Cache writes stay
    replicated and never consult this shard.
    """

    start: int
    stop: int
    sizes: tuple[int, ...]
    positions: torch.Tensor
    cum_query_lens: torch.Tensor
    seq_lens: torch.Tensor
    pool_tail: torch.Tensor
    block_table: torch.Tensor


_ROW_SHARD_EXCHANGE_WORKSPACE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _row_shard_exchange_reservation_supported(parallel_config: Any, cudagraph_mode: Any) -> bool:
    """Config-level precheck: can the sharded exchange ever run here?

    The per-batch floors (row count, cumulative cost) are judged at planning
    time; this deployment-shape predicate only gates the workspace
    reservation made at model-build time.
    """
    return (
        parallel_config.tensor_parallel_size > 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and cudagraph_mode != CUDAGraphMode.FULL
    )


def _ensure_row_shard_exchange_workspace(
    topk_buffer: torch.Tensor, width: int, world_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single scratch/gather pair per device, shared by every indexer layer.

    Indexer layers execute sequentially within a step, each writing into the
    shared ``topk_indices_buffer``; the exchange transients share that
    lifetime, so one workspace serves all layers (and the MTP draft layers).
    Slots are sized to the buffer's row capacity because a degenerate cost
    split can concentrate all but ``world_size - 1`` rows on one rank: worst
    case ``(1 + tp) * capacity * width * element_size`` bytes (577 MiB at
    TP8 / 8192 rows / 2051 int32 columns), allocated once per process at
    backend init -- before the memory profile -- so the KV-cache budget
    accounts for it on every model runner (MRv2 profiles with skip_attn and
    never executes the exchange).
    """
    workspace = _ROW_SHARD_EXCHANGE_WORKSPACE.get(topk_buffer.device)
    if workspace is None:
        capacity = topk_buffer.shape[0]
        workspace = (
            torch.empty((capacity, width), dtype=topk_buffer.dtype, device=topk_buffer.device),
            torch.empty((world_size * capacity, width), dtype=topk_buffer.dtype, device=topk_buffer.device),
        )
        _ROW_SHARD_EXCHANGE_WORKSPACE[topk_buffer.device] = workspace
    assert workspace[0].shape[1] == width, "shared exchange workspace width mismatch"
    return workspace


def _exchange_row_shard_topk(
    topk_buffer: torch.Tensor,
    shard: AscendIndexerKPoolRowShard,
    width: int,
) -> None:
    """Gather per-rank index slices back into the global row order.

    Ascend's TP communicator has no variadic all-gatherv, so pad each rank's
    slice to the largest per-rank row count and slice the gathered tensor by
    rank offsets. The padding rows never leave this exchange, and the staging
    and gather tensors come from the process-wide workspace shared by all
    indexer layers, so every exchange after model build allocates nothing.
    """
    scratch, gather_out = _ensure_row_shard_exchange_workspace(topk_buffer, width, get_tp_group().world_size)
    local_rows = topk_buffer[shard.start : shard.stop, :width]
    num_rows = local_rows.shape[0]
    max_rows = max(shard.sizes)
    assert scratch.shape[0] >= max_rows and gather_out.shape[0] >= len(shard.sizes) * max_rows
    local = scratch[:max_rows]
    local[:num_rows].copy_(local_rows)
    if num_rows < max_rows:
        local[num_rows:].fill_(-1)
    gathered = gather_out[: len(shard.sizes) * max_rows]
    torch.distributed.all_gather_into_tensor(gathered, local, group=get_tp_group().device_group)
    offset = 0
    for rank, size in enumerate(shard.sizes):
        if size:
            topk_buffer[offset : offset + size, :width].copy_(gathered[rank * max_rows : rank * max_rows + size])
            offset += size


def _get_kpool_pcp_global_metadata(
    common: CommonAttentionMetadata, pcp_context: Any, cache_group_idx: int
) -> CommonAttentionMetadata:
    global_batch = pcp_context.global_batch
    num_reqs = global_batch.num_reqs
    query_lens = global_batch.query_start_loc_np[1 : num_reqs + 1] - global_batch.query_start_loc_np[:num_reqs]
    return get_sfa_pcp_global_metadata(common, pcp_context, cache_group_idx).replace(
        slot_mapping=pcp_context.global_slot_mappings[cache_group_idx, : global_batch.num_tokens],
        max_query_len=int(max(query_lens, default=0)),
    )


@dataclass
class AscendIndexerKPoolMetadata:
    """Metadata for compressed indexer cache writes and top-k reads."""

    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    positions: torch.Tensor
    block_size: int
    compress_ratio: int
    cache_role: str = "indexer"
    cum_query_lens: torch.Tensor | None = None
    raw_seq_lens: torch.Tensor | None = None
    seq_lens_cpu: torch.Tensor | None = None
    num_actual_tokens: int = 0
    query_start_loc: torch.Tensor | None = None
    start_pos: torch.Tensor | None = None
    pool_tail: torch.Tensor | None = None
    keypool_state_table: torch.Tensor | None = None
    keypool_start_offsets: torch.Tensor | None = None
    pooled_slot_mapping: torch.Tensor | None = None
    write_metadata: "AscendIndexerKPoolMetadata | None" = None
    pcp_hidden_restore_indices: torch.Tensor | None = None
    pcp_local_token_count: int = 0
    # Per-rank contiguous scoring slice, or None for the replicated path.
    indexer_row_shard: AscendIndexerKPoolRowShard | None = None


@dataclass
class _KPoolMetadataBuffers:
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    cum_query_lens: torch.Tensor
    raw_seq_lens: torch.Tensor
    positions: torch.Tensor
    query_start_loc: torch.Tensor
    start_pos: torch.Tensor
    pool_tail: torch.Tensor
    start_offsets: torch.Tensor
    token_indices: torch.Tensor
    pooled_slot_mapping: torch.Tensor


class AscendIndexerKPoolMetadataBuilder(AttentionMetadataBuilder):
    """Build pool-level addressing for the compressed indexer cache."""

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec,
    ) -> AttentionCGSupport:
        # This cache-only builder still participates in graph capability
        # reduction. Its decode metadata uses persistent buffers refreshed in
        # place, so it must not disable the main model's uniform decode graph.
        return AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: MLAAttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        if not isinstance(kv_cache_spec, MLAAttentionSpec):
            raise TypeError(
                f"Ascend Indexer KPool backend requires MLAAttentionSpec, got {type(kv_cache_spec).__name__}."
            )
        compress_ratio = get_kv_cache_compression_ratio(kv_cache_spec)
        if compress_ratio <= 1:
            raise ValueError(f"Ascend Indexer KPool cache requires compress_ratio > 1, got {compress_ratio}.")
        if not layer_names or any(not name.endswith(".indexer.k_cache") for name in layer_names):
            raise ValueError(f"Invalid Indexer KPool cache layer names: {layer_names}.")
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.logical_block_size = vllm_config.cache_config.block_size
        self.storage_block_size = get_storage_block_size(kv_cache_spec)
        if self.storage_block_size <= 0:
            raise ValueError(f"Indexer KPool storage block size must be positive, got {self.storage_block_size}.")
        self.compress_ratio = compress_ratio
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        if self.logical_block_size % GLM5_NEXT_SFA_KERNEL_BLOCK_SIZE:
            raise ValueError(
                "GLM-Next logical block size must be divisible by the SFA "
                f"kernel block size: logical={self.logical_block_size}, "
                f"kernel={GLM5_NEXT_SFA_KERNEL_BLOCK_SIZE}."
            )
        self.kernel_row_block_size = GLM5_NEXT_SFA_KERNEL_BLOCK_SIZE // self.compress_ratio
        # MTP tables count expanded kernel pages.
        self.kernel_blocks_per_logical_block = self.logical_block_size // GLM5_NEXT_SFA_KERNEL_BLOCK_SIZE
        scheduler_config = vllm_config.scheduler_config
        # Builders also run in CPU unit tests without the distributed runtime;
        # treat that as TP1 so the sharding gate stays closed there.
        self.tp_size = get_tensor_model_parallel_world_size() if torch.distributed.is_initialized() else 1
        self._max_num_batched_tokens = scheduler_config.max_num_batched_tokens
        # FULL draft graphs can pad requests beyond max_num_seqs.
        self._max_num_metadata_reqs = max(scheduler_config.max_num_seqs, self._max_num_batched_tokens)
        self._max_num_write_tokens = self._max_num_batched_tokens * self.pcp_size
        # Keep captured storage isolated between MTP draft steps.
        self._metadata_buffers: dict[int, _KPoolMetadataBuffers] = {}
        self._write_metadata_buffers: dict[int, _KPoolMetadataBuffers] = {}
        self._captured_state_tables: dict[tuple[int, int, int], torch.Tensor] = {}
        self._state_table_scratch: dict[int, torch.Tensor] = {}
        self._state_table_shapes: dict[int, tuple[int, int]] = {}

    def _indexer_row_sharding_supported(self, num_rows: int, graph_capture: bool) -> bool:
        """Row sharding applies to pure-TP, non-graph-captured prefills only.

        The exchange adds one collective per layer, so batches below the row
        threshold keep the fully replicated path with zero new communication.
        """
        return (
            self.tp_size > 1
            and self.pcp_size == 1
            and self.vllm_config.parallel_config.decode_context_parallel_size == 1
            and not graph_capture
            and self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL
            and num_rows >= MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK * self.tp_size
        )

    def _build_indexer_row_shard(
        self, common_attn_metadata: CommonAttentionMetadata, graph_capture: bool
    ) -> AscendIndexerKPoolRowShard | None:
        """Plan this rank's cost-balanced contiguous slice of the query rows.

        Every rank runs this deterministically on the same scheduler batch,
        so the slices agree without any extra synchronization. Each sliced
        request keeps scoring its full visible key history: a request cut by
        a slice boundary reports the last covered row's visible length, and
        CANN's causal masking derives the remaining rows from it.
        """
        num_rows = int(common_attn_metadata.num_actual_tokens)
        if not self._indexer_row_sharding_supported(num_rows, graph_capture):
            return None
        num_reqs = common_attn_metadata.num_reqs
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1].to(
            dtype=torch.int64, device="cpu"
        )
        query_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
        # seq_lens_cpu can be None in async spec-decode mode; try the CPU
        # mirrors first and only pay the device copy as a last resort. In
        # non-async mode the mirror matches the device seq_lens exactly
        # (same source values), and the copy is a few hundred int64s on
        # sharded prefill batches only.
        if common_attn_metadata._seq_lens_cpu is not None:
            seq_lens_source = common_attn_metadata._seq_lens_cpu
        elif common_attn_metadata.seq_lens_cpu is not None:
            seq_lens_source = common_attn_metadata.seq_lens_cpu
        else:
            seq_lens_source = common_attn_metadata.seq_lens.cpu()
        seq_lens_cpu = seq_lens_source[:num_reqs].to(dtype=torch.int64, device="cpu")
        sizes = balanced_indexer_row_shard(
            seq_lens_cpu,
            query_lens_cpu,
            self.compress_ratio,
            self.tp_size,
            MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK,
        )
        if sizes is None:
            return None

        rank = get_tensor_model_parallel_rank()
        start = int(sum(sizes[:rank]))
        stop = start + sizes[rank]
        request_starts = query_start_loc_cpu[:-1]
        local_starts = (start - request_starts).clamp(min=0).minimum(query_lens_cpu)
        local_stops = (stop - request_starts).clamp(min=0).minimum(query_lens_cpu)
        local_lens = local_stops - local_starts
        active = local_lens > 0
        if not bool(active.any()):
            return None
        local_query_lens = local_lens[active]
        # The slice's last covered row of each request keeps its global
        # visible token count; earlier rows follow from CANN's causal mask.
        local_visible = seq_lens_cpu[active] - (query_lens_cpu[active] - local_stops[active]).clamp(min=0)
        active_indices = torch.nonzero(active, as_tuple=False).flatten()
        block_table = common_attn_metadata.block_table_tensor[:num_reqs].index_select(
            0, active_indices.to(common_attn_metadata.block_table_tensor.device)
        )
        return AscendIndexerKPoolRowShard(
            start=start,
            stop=stop,
            sizes=sizes,
            positions=common_attn_metadata.positions[start:stop],
            cum_query_lens=torch.cumsum(local_query_lens, dim=0).to(self.device),
            seq_lens=(local_visible // self.compress_ratio).to(self.device),
            pool_tail=(local_visible % self.compress_ratio).to(self.device),
            block_table=block_table,
        )

    def _get_metadata_buffers(
        self, common_attn_metadata: CommonAttentionMetadata, *, write: bool = False, step_key: int | None = None
    ) -> _KPoolMetadataBuffers:
        key = common_attn_metadata.slot_mapping.data_ptr() if step_key is None else step_key
        metadata_buffers = self._write_metadata_buffers if write else self._metadata_buffers
        buffers = metadata_buffers.get(key)
        if buffers is None:
            reqs = self._max_num_metadata_reqs
            tokens = self._max_num_write_tokens if write else self._max_num_batched_tokens
            buffers = _KPoolMetadataBuffers(
                slot_mapping=torch.empty(tokens, dtype=torch.int64, device=self.device),
                seq_lens=torch.empty(reqs, dtype=torch.int64, device=self.device),
                cum_query_lens=torch.empty(reqs, dtype=torch.int64, device=self.device),
                raw_seq_lens=torch.empty(reqs, dtype=torch.int32, device=self.device),
                positions=torch.empty(tokens, dtype=torch.int64, device=self.device),
                query_start_loc=torch.empty(reqs + 1, dtype=torch.int32, device=self.device),
                start_pos=torch.empty(reqs, dtype=torch.int32, device=self.device),
                pool_tail=torch.empty(reqs, dtype=torch.int64, device=self.device),
                start_offsets=torch.empty(reqs, dtype=torch.int32, device=self.device),
                token_indices=torch.arange(tokens, dtype=torch.int32, device=self.device),
                pooled_slot_mapping=torch.empty(tokens + 1, dtype=torch.int64, device=self.device),
            )
            metadata_buffers[key] = buffers
        return buffers

    def _get_state_table(self, common: CommonAttentionMetadata, graph_capture: bool, step: int) -> torch.Tensor:
        # Capture owns each table; eager shapes reuse one growing allocation.
        width = getattr(common, "max_query_len", common.num_input_tokens)
        cols = 1 + (width + self.compress_ratio - 1) // self.compress_ratio
        shape = (common.num_reqs, cols)
        key = (step, *shape)
        table = self._captured_state_tables.get(key)
        initialize = table is None
        if table is None:
            if graph_capture:
                table = torch.empty(shape, dtype=torch.int32, device=self.device)
                self._captured_state_tables[key] = table
            else:
                size = common.num_reqs * cols
                scratch = self._state_table_scratch.get(step)
                if scratch is None or scratch.numel() < size:
                    scratch = torch.empty(size, dtype=torch.int32, device=self.device)
                    self._state_table_scratch[step] = scratch
                table = scratch[:size].view(shape)
                initialize = self._state_table_shapes.get(step) != shape
                self._state_table_shapes[step] = shape
        if initialize:
            # This table depends only on shape, so initialize it once.
            host = torch.empty(shape, dtype=torch.int32, pin_memory=self.device.type != "cpu")
            rows = torch.arange(1, common.num_reqs + 1, dtype=torch.int32)
            host.copy_((rows + common.num_reqs)[:, None].expand(shape))
            host[:, 0].copy_(rows)
            table.copy_(host, non_blocking=True)
        return table

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
        **kwargs,
    ) -> AscendIndexerKPoolMetadata:
        graph_capture = kwargs.pop("_graph_capture", False)
        del common_prefix_len, fast_build
        metadata = self._build_metadata(common_attn_metadata, graph_capture)
        metadata.indexer_row_shard = self._build_indexer_row_shard(common_attn_metadata, graph_capture)
        pcp_context = common_attn_metadata.pcp_context
        if pcp_context is not None and bool(pcp_context.global_batch.is_prefilling_np.any()):
            cache_group_idx = common_attn_metadata.pcp_cache_group_idx
            if cache_group_idx is None:
                raise RuntimeError("KPool PCP metadata requires the PCP cache-group index.")
            global_common = _get_kpool_pcp_global_metadata(common_attn_metadata, pcp_context, cache_group_idx)
            # PCP-local requests already describe separate contiguous chunks.
            # CANN compresses the original requests in causal order, while
            # selection retains the local chunk boundaries and block tables.
            metadata.write_metadata = self._build_metadata(
                global_common, graph_capture, write=True, step_key=common_attn_metadata.slot_mapping.data_ptr()
            )
            metadata.pcp_hidden_restore_indices = pcp_context.hidden_restore_idx[: global_common.num_input_tokens]
            if pcp_context.padded_gather_idx is None:
                raise RuntimeError("KPool PCP prefill requires the gathered-token layout.")
            metadata.pcp_local_token_count = pcp_context.padded_gather_idx.numel() // self.pcp_size
        return metadata

    def _build_metadata(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        graph_capture: bool,
        *,
        write: bool = False,
        step_key: int | None = None,
    ) -> AscendIndexerKPoolMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_input_tokens = common_attn_metadata.num_input_tokens
        buffers = self._get_metadata_buffers(common_attn_metadata, write=write, step_key=step_key)
        num_cache_tokens = num_input_tokens
        if num_cache_tokens > buffers.positions.numel():
            raise RuntimeError("KPool metadata token count exceeds its persistent buffer capacity.")
        num_source_tokens = min(
            num_input_tokens, common_attn_metadata.positions.shape[0], common_attn_metadata.slot_mapping.shape[0]
        )
        if num_source_tokens < common_attn_metadata.num_actual_tokens:
            raise ValueError("KPool positions and slot mapping must cover every actual token.")
        from vllm_ascend.ops.triton.glm5_next_cann_keypool import build_keypool_metadata  # type: ignore[import-untyped]

        state_table = self._get_state_table(common_attn_metadata, graph_capture, buffers.slot_mapping.data_ptr())
        (
            positions,
            slot_mapping,
            seq_lens,
            raw_seq_lens,
            query_start_loc,
            cum_query_lens,
            start_pos,
            pool_tail,
        ) = build_keypool_metadata(
            common_attn_metadata,
            buffers,
            num_cache_tokens,
            num_source_tokens,
            self.logical_block_size,
            self.compress_ratio,
        )
        block_table = common_attn_metadata.block_table_tensor[:num_reqs]
        return AscendIndexerKPoolMetadata(
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
            positions=positions,
            block_size=self.kernel_row_block_size,
            compress_ratio=self.compress_ratio,
            cum_query_lens=cum_query_lens,
            raw_seq_lens=raw_seq_lens,
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            query_start_loc=query_start_loc,
            start_pos=start_pos,
            pool_tail=pool_tail,
            pooled_slot_mapping=buffers.pooled_slot_mapping[
                1 : 1 + min(num_cache_tokens, num_cache_tokens // self.compress_ratio + num_reqs)
            ],
            keypool_state_table=state_table,
            keypool_start_offsets=buffers.start_offsets[:num_reqs],
        )

    def build_for_cudagraph_capture(self, common_attn_metadata: CommonAttentionMetadata) -> AscendIndexerKPoolMetadata:
        return self.build_for_graph_capture(common_attn_metadata)

    def build_for_graph_capture(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        attn_state: Any = None,
        **kwargs,
    ) -> AscendIndexerKPoolMetadata:
        del attn_state
        return self.build(0, common_attn_metadata, _graph_capture=True, **kwargs)

    def build_for_drafting(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        draft_index: int,
        **kwargs,
    ) -> AscendIndexerKPoolMetadata:
        del draft_index
        return self.build(0, common_attn_metadata, fast_build=True, **kwargs)


class AscendIndexerKPoolBackend(AttentionBackend):
    """Cache-only backend for the compressed indexer keys."""

    @staticmethod
    def get_impl_cls():
        return None

    @staticmethod
    def get_name() -> str:
        return "ASCEND_INDEXER_KPOOL"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # vLLM #60271 added the batch-invariance support check in
        # `init_attn_backend` in both supported vLLM revisions.
        return True

    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(1)]

    @staticmethod
    def get_builder_cls() -> type[AscendIndexerKPoolMetadataBuilder]:
        return AscendIndexerKPoolMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_type: str = "",
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        del cache_type, cache_dtype_str
        if num_kv_heads != 1:
            raise ValueError(f"Indexer KPool cache requires one KV head, got {num_kv_heads}.")
        return (num_blocks, block_size, num_kv_heads, head_size)


@dataclass
class AscendIndexerKPoolTailMetadata:
    """Addressing required to update the compressor tail cache."""

    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    block_size: int
    cann_inputs: Any = None
    write_block_table: torch.Tensor | None = None
    write_slot_mapping: torch.Tensor | None = None


class AscendIndexerKPoolTailMetadataBuilder(AttentionMetadataBuilder):
    """Build independent metadata for the GLM-Next compressor tail."""

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec,
    ) -> AttentionCGSupport:
        # Full-graph tail writes use the fixed-shape sentinel path. Do not let
        # the base class default NEVER downgrade FULL_DECODE_ONLY for the main
        # model merely because this cache-only builder is in the cache group.
        return AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: AscendIndexerKPoolTailSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        if not isinstance(kv_cache_spec, AscendIndexerKPoolTailSpec):
            raise TypeError(
                "Ascend Indexer KPool tail backend requires "
                f"AscendIndexerKPoolTailSpec, got {type(kv_cache_spec).__name__}."
            )
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.block_size = kv_cache_spec.ring_capacity
        # Persistent rings are separate from temporary CANN state pages.
        self._max_num_metadata_reqs = max(
            vllm_config.scheduler_config.max_num_seqs, vllm_config.scheduler_config.max_num_batched_tokens
        )
        self._tail_inputs: dict[int, dict[str, torch.Tensor]] = {}
        self._pool_size = kv_cache_spec.compress_ratio
        self._page_rows = kv_cache_spec.page_size_bytes // (2 * kv_cache_spec.head_size * 4)
        self._lookahead = self.block_size > self._pool_size

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
        **kwargs,
    ) -> AscendIndexerKPoolTailMetadata:
        del common_prefix_len, fast_build
        num_reqs = common_attn_metadata.num_reqs
        num_input_tokens = common_attn_metadata.num_input_tokens
        key = common_attn_metadata.slot_mapping.data_ptr()
        block_table = common_attn_metadata.block_table_tensor[:num_reqs, :1]
        slot_mapping = common_attn_metadata.slot_mapping[:num_input_tokens]
        pcp_context = common_attn_metadata.pcp_context
        write_common = common_attn_metadata
        if pcp_context is not None and bool(pcp_context.global_batch.is_prefilling_np.any()):
            cache_group_idx = common_attn_metadata.pcp_cache_group_idx
            if cache_group_idx is None:
                raise RuntimeError("KPool tail PCP metadata requires the PCP cache-group index.")
            write_common = _get_kpool_pcp_global_metadata(common_attn_metadata, pcp_context, cache_group_idx)
        from vllm_ascend.ops.triton.glm5_next_cann_keypool import build_tail_inputs  # type: ignore[import-untyped]

        if key not in self._tail_inputs:
            n, width = self._max_num_metadata_reqs, self.block_size
            self._tail_inputs[key] = {
                "history": torch.empty(n, self._pool_size, dtype=torch.int64, device=self.device),
                **{
                    name: torch.empty(n, width, dtype=torch.int64, device=self.device)
                    for name in ("writes", "state", "retained")
                },
            }
        retained_width = (
            min(self.block_size, getattr(write_common, "max_query_len", self.block_size)) if self._lookahead else 0
        )
        cann_inputs = build_tail_inputs(
            write_common,
            self._pool_size,
            self.block_size,
            self._page_rows,
            max(1, retained_width) if self._lookahead else 0,
            self._tail_inputs[key],
        )
        return AscendIndexerKPoolTailMetadata(
            block_table=block_table,
            slot_mapping=slot_mapping,
            block_size=self.block_size,
            cann_inputs=cann_inputs,
            write_block_table=write_common.block_table_tensor[: write_common.num_reqs, :1],
            write_slot_mapping=write_common.slot_mapping[: write_common.num_input_tokens],
        )

    def build_for_graph_capture(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        attn_state: Any = None,
        **kwargs,
    ) -> AscendIndexerKPoolTailMetadata:
        del attn_state
        return self.build(0, common_attn_metadata, **kwargs)

    def build_for_drafting(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        draft_index: int,
        **kwargs,
    ) -> AscendIndexerKPoolTailMetadata:
        del draft_index
        return self.build(0, common_attn_metadata, fast_build=True, **kwargs)


class AscendIndexerKPoolTailBackend(AttentionBackend):
    """Cache-only backend for the GLM-Next compressor tail."""

    @staticmethod
    def get_impl_cls():
        return None

    @staticmethod
    def get_name() -> str:
        return "ASCEND_INDEXER_KPOOL_TAIL"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # vLLM #60271 added the batch-invariance support check in
        # `init_attn_backend` in both supported vLLM revisions.
        return True

    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # Kernel selection uses the logical pool size. The builder addresses
        # the entire physical ring through spec.ring_capacity.
        return [MultipleOf(1)]

    @staticmethod
    def get_builder_cls() -> type[AscendIndexerKPoolTailMetadataBuilder]:
        return AscendIndexerKPoolTailMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_type: str = "",
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        del cache_type, cache_dtype_str
        if num_kv_heads != 1:
            raise ValueError(f"Indexer KPool tail cache requires one KV head, got {num_kv_heads}.")
        return (num_blocks, block_size, 2 * head_size)


class Glm5NextKPoolIndexerBackend(nn.Module):
    """Model-side implementation of the unified seven-argument indexer API.

    The cache-only backends above own the engine-facing attention contracts.
    Keep execution independent of the standard SFA indexer and its operators.
    """

    def __init__(self, vllm_indexer: nn.Module, qk_rope_head_dim: int) -> None:
        super().__init__()
        if qk_rope_head_dim != 0:
            raise ValueError(
                f"GLM-Next KPool indexing supports NoPE queries only, got qk_rope_head_dim={qk_rope_head_dim}."
            )
        parallel_config = vllm_indexer.vllm_config.parallel_config
        if parallel_config.decode_context_parallel_size > 1:
            raise NotImplementedError("GLM-Next KPool indexing does not support DCP.")

        if get_current_hardware_profile().attention_backend_family is AttentionBackendFamily.COMPATIBILITY:
            raise NotImplementedError("KPool sparse attention requires Ascend A2, A3 or A5.")

        self.n_head: int = vllm_indexer.n_head
        self.head_dim: int = vllm_indexer.head_dim
        self.topk_tokens: int = vllm_indexer.topk_tokens
        self.q_lora_rank: int = vllm_indexer.q_lora_rank
        self.index_kpool: int = vllm_indexer.index_kpool
        self.wq_b = vllm_indexer.wq_b
        self.wk_weights_proj = vllm_indexer.wk_weights_proj
        # Linear post-processing runs before the attention backend's hook.
        # Keep the fused source in ND for slicing and FP32 head-weight casts:
        # ACLNN-only devices cannot cast NZ weights to FP32. The key slice is
        # consumed directly by CANN key_pool, rather than the linear method.
        self.wk_weights_proj.skip_weight_nz_conversion = True
        self.k_norm = vllm_indexer.k_norm
        self.softmax_scale = vllm_indexer.softmax_scale
        self.index_kpool_compress_ape = vllm_indexer.index_kpool_compress_ape
        self.index_kpool_compress_gate = vllm_indexer.index_kpool_compress_gate
        self.k_cache: Any = vllm_indexer.k_cache
        self.tail_cache: Any = vllm_indexer.tail_cache
        self.topk_indices_buffer: torch.Tensor | None = vllm_indexer.topk_indices_buffer
        # Reserve the shared exchange workspace at model-build time: backend
        # init runs before the memory profile on every runner, so the KV-cache
        # budget accounts for the worst sharded step even when profiling skips
        # attention (MRv2). All layers and the draft layers share one pair.
        if self.topk_indices_buffer is not None and _row_shard_exchange_reservation_supported(
            parallel_config,
            vllm_indexer.vllm_config.compilation_config.cudagraph_mode,
        ):
            _ensure_row_shard_exchange_workspace(
                self.topk_indices_buffer,
                self.topk_output_width,
                parallel_config.tensor_parallel_size,
            )
        if self.enable_sparse_li_c8 and not get_current_hardware_profile().supports(
            HardwareCapability.POOL_KEY_INDEXER_FP8
        ):
            raise NotImplementedError("GLM KPool FP8 LI requires CANN PoolKeyIndexer FP8 support on Ascend 950.")
        self._init_cann_ops()
        for name in (
            "_key_weight",
            "_gate_weight",
            "_head_weight_f32",
            "_norm_weight_f32",
            "_norm_bias_f32",
        ):
            self.register_buffer(name, None, persistent=False)

    @property
    def topk_output_width(self) -> int:
        return self.topk_tokens + self.index_kpool - 1

    def get_topk_lengths(self, positions: torch.Tensor) -> torch.Tensor:
        visible = (positions + 1).clamp_min(0)
        history = (visible // self.index_kpool * self.index_kpool).clamp(max=self.topk_tokens)
        return history + visible % self.index_kpool

    @property
    def enable_sparse_li_c8(self) -> bool:
        return self.k_cache.dtype == torch.float8_e4m3fn

    @property
    def num_cache_tensors(self) -> int:
        return 2 if self.enable_sparse_li_c8 else 1

    def _qmlap_indexer_graph_log(self, text: str) -> None:
        if not _INDEXER_TRACE_PATH:
            return
        try:
            with open(
                os.path.join(_INDEXER_TRACE_PATH, f"indexer_graph_{os.getpid()}.log"),
                "a",
            ) as f:
                f.write(f"{_time.time():.6f} {text}\n")
        except Exception:
            pass

    def _qmlap_indexer_capture(self, q_ml, s_ml, hidden_slice, T: int):
        """Capture QMLAP indexer q-projection + head into one ACLGraph.

        QMLAP removes the prolog host launch; this removes the remaining
        indexer qproj/head host calls (two ops per DSA layer) at decode T.
        Device kernels are unchanged; inputs are copied into static buffers.
        """
        try:
            static_q = torch.empty_like(q_ml)
            static_s = torch.empty_like(s_ml)
            static_h = torch.empty_like(hidden_slice)
            static_q.copy_(q_ml)
            static_s.copy_(s_ml)
            static_h.copy_(hidden_slice)
            w_fp8 = self._qmlap_wq_b_fp8
            w_scale = self._qmlap_wq_b_scale
            group = getattr(self, "_qmlap_wq_b_group_size", 32)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            t0 = _time.perf_counter()
            with torch.npu.graph(graph):
                q_li = torch_npu.npu_quant_matmul(
                    static_q,
                    w_fp8,
                    w_scale,
                    scale_dtype=torch_npu.float8_e8m0fnu,
                    pertoken_scale=static_s,
                    pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                    group_sizes=[1, 1, group],
                    output_dtype=torch.bfloat16,
                )
                q_values = q_li.view(T, self.n_head, self.head_dim)
                weights = F.linear(static_h.float(), self._head_weight_f32).to(
                    q_values.dtype
                )
                weights = weights * (self.softmax_scale * self.n_head**-0.5)
            torch.npu.synchronize()
            rec = {
                "graph": graph,
                "q": static_q,
                "s": static_s,
                "h": static_h,
                "outputs": (q_values, weights),
                "T": T,
            }
            self._qmlap_indexer_graph_rec = rec
            graph.replay()
            self._qmlap_indexer_graph_log(
                f"capture T={T} dt={_time.perf_counter() - t0:.4f}"
            )
            return rec
        except Exception as exc:  # pragma: no cover - device guard
            self._qmlap_indexer_graph_disabled = True
            self._qmlap_indexer_graph_rec = None
            logger.warning(
                "QMLAP indexer ACLGraph capture failed; falling back to eager: %r",
                exc,
            )
            self._qmlap_indexer_graph_log(f"capture_failed {exc!r}")
            return None

    def _qmlap_indexer_graph_call(self, q_ml, s_ml, hidden_slice):
        """Return (q_values, weights) or None when the graph path is unavailable."""
        if os.environ.get("DSA_QMLAP_GRAPH_INDEXER") != "1":
            return None
        if getattr(self, "_qmlap_indexer_graph_disabled", False):
            return None
        if torch.npu.is_current_stream_capturing():
            return None
        try:
            target_T = int(os.environ.get("DSA_QMLAP_GRAPH_INDEXER_T", "32") or 32)
        except ValueError:
            target_T = 32
        T = int(q_ml.shape[0])
        if T != target_T:
            return None
        rec = getattr(self, "_qmlap_indexer_graph_rec", None)
        if rec is None:
            rec = self._qmlap_indexer_capture(q_ml, s_ml, hidden_slice, T)
            if rec is not None:
                return rec["outputs"]
            return None
        rec["q"].copy_(q_ml)
        rec["s"].copy_(s_ml)
        rec["h"].copy_(hidden_slice)
        rec["graph"].replay()
        return rec["outputs"]

    def process_weights_after_loading(self) -> None:
        self._key_weight = self.wk_weights_proj.weight[: self.head_dim].detach().contiguous()
        self._gate_weight = self.index_kpool_compress_gate.detach().to(self._key_weight.dtype).contiguous()
        self._head_weight_f32 = self.wk_weights_proj.weight[self.head_dim :].detach().float().contiguous()
        self._norm_weight_f32 = self.k_norm.weight.detach().float() if self.k_norm.weight is not None else None
        self._norm_bias_f32 = self.k_norm.bias.detach().float() if self.k_norm.bias is not None else None
        self._init_idxpro_fused()

    def _init_idxpro_fused(self) -> None:
        """Prepare the C1 fused indexer-query prologue (decode graph only)."""
        self._idxpro = None
        if os.environ.get("DSA_IDXPRO_FUSED") != "1":
            return
        try:
            import indexer_prologue_qw_e4 as idxpro

            if os.environ.get("DSA_IDXPRO_PREP") == "0":
                # A/B probe: import the DSL module only (no weight prep, no
                # prewarm, fused branch disabled).
                self._idxpro = None
                logger.info("DSA_IDXPRO_PREP=0: module imported, no weight prep")
                return

            dev = self._head_weight_f32.device
            w = self.wq_b.weight.detach().contiguous()
            w_fp8, w_scale = torch_npu.npu_dynamic_mx_quant(w, dst_type=torch.float8_e4m3fn)
            ws = w_scale.reshape(w.shape[0], -1)
            if ws.shape[1] % 2:
                ws = torch.nn.functional.pad(ws, (0, 1), value=0)
            self._idxpro_wqb_nz = torch_npu.npu_format_cast(w_fp8, 29)
            self._idxpro_wqb_dsc = ws.reshape(w.shape[0], -1, 2).contiguous()
            head_bf16 = self._head_weight_f32.to(torch.bfloat16).contiguous()
            self._idxpro_head_nz = torch_npu.npu_format_cast(head_bf16, 29)
            self._idxpro_sin = torch.zeros(64, 64, dtype=torch.float32, device=dev)
            self._idxpro_cos = torch.ones(64, 64, dtype=torch.float32, device=dev)
            q_lora = w.shape[1]
            hidden = self._head_weight_f32.shape[1]
            for t in ((16, 32, 48, 64) if os.environ.get("DSA_IDXPRO_PREWARM", "1") != "0" else ()):
                qr0 = torch.zeros(t, q_lora, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
                s0 = torch.full((t, q_lora // 64, 2), 127, dtype=torch.uint8, device=dev)
                x0 = torch.zeros(t, hidden, dtype=torch.bfloat16, device=dev)
                idxpro.indexer_prologue_qw(
                    x0,
                    qr0,
                    self._idxpro_wqb_nz,
                    self._idxpro_head_nz,
                    s0,
                    self._idxpro_wqb_dsc,
                    self._idxpro_sin[:t],
                    self._idxpro_cos[:t],
                    softmax_scale=1.0,
                )
            torch.npu.synchronize()
            global _IDXPRO_MODULE
            _IDXPRO_MODULE = idxpro
            if os.environ.get("DSA_IDXPRO_NOOP") == "1":
                # A/B probe: weights are prepared exactly as in the fused arm,
                # but the fused branch is never taken (native path runs).
                self._idxpro = None
                logger.info("DSA_IDXPRO_NOOP: weights prepared, fused path disabled")
                return
            self._idxpro = idxpro
            logger.info(
                "DSA_IDXPRO_FUSED prepared: wq_b=%s head=%s parity=%r step=%r t64=%r free=%r",
                tuple(w.shape),
                tuple(self._idxpro_head_nz.shape),
                os.environ.get("DSA_IDXPRO_PARITY"),
                os.environ.get("DSA_IDXPRO_PARITY_STEP"),
                os.environ.get("DSA_IDXPRO_T64_ONLY"),
                os.environ.get("DSA_IDXPRO_FREE_QMM_WEIGHT"),
            )
            if os.environ.get("DSA_IDXPRO_FREE_QMM_WEIGHT") == "1":
                targets = [self]
                owner = getattr(self, "_qmlap_owner", None)
                if owner is not None:
                    targets.append(owner)
                for tgt in targets:
                    tgt._qmlap_wq_b_fp8 = None
                    tgt._qmlap_wq_b_scale = None
                logger.info(
                    "DSA_IDXPRO: released the QMLAP wq_b MXFP8 copy (%d targets)",
                    len(targets),
                )
        except Exception as exc:  # pragma: no cover - device guard
            self._idxpro = None
            logger.warning("DSA_IDXPRO_FUSED init failed; native path stays: %r", exc)

    @staticmethod
    def _bound_caches(layer: Any) -> tuple[torch.Tensor, ...]:
        context = get_forward_context()
        cache = layer.kv_cache
        if isinstance(cache, list):
            virtual_engine = getattr(context, "virtual_engine", 0) or 0
            if virtual_engine >= len(cache):
                raise IndexError(f"Cache virtual engine {virtual_engine} is out of range.")
            cache = cache[virtual_engine]
        if isinstance(cache, torch.Tensor):
            cache = (cache,)
        if not isinstance(cache, (list, tuple)) or not cache or any(not isinstance(t, torch.Tensor) for t in cache):
            raise TypeError(f"GLM KPool cache {layer.prefix!r} is not bound to a tensor.")
        if len(cache) != (2 if cache[0].dtype == torch.float8_e4m3fn else 1):
            raise TypeError("GLM KPool cache requires a key tensor and, for FP8, one scale tensor.")
        return tuple(cache)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_c: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k_hidden_states: torch.Tensor,
        indexer_metadata: Any,
        compute_topk: bool = True,
    ) -> torch.Tensor | None:
        if not isinstance(indexer_metadata, AscendIndexerKPoolMetadata):
            raise TypeError("GLM KPool backend requires AscendIndexerKPoolMetadata.")
        context = get_forward_context()
        if not isinstance(context.attn_metadata, dict):
            raise TypeError("GLM KPool backend requires per-layer metadata.")
        tail_metadata = context.attn_metadata[self.tail_cache.prefix]
        if not isinstance(tail_metadata, AscendIndexerKPoolTailMetadata):
            raise TypeError("GLM KPool backend requires tail-cache metadata.")

        # SFA owns token trimming, including padded PCP and graph query rows.
        num_tokens = hidden_states.shape[0]
        hidden = hidden_states[:num_tokens]
        k_hidden = k_hidden_states[:num_tokens]
        if self._key_weight is None:
            self.process_weights_after_loading()
        assert self._key_weight is not None
        q_values = None
        weights = None
        q_descale = None
        if compute_topk:
            # Under TP row sharding only the rank's slice of the query
            # projections is scored; the cache writes below still consume the
            # full batch hidden states.
            row_shard = indexer_metadata.indexer_row_shard
            row_start, row_stop = 0, num_tokens
            if row_shard is not None:
                row_start, row_stop = row_shard.start, row_shard.stop
            graph_done = False
            if isinstance(q_c, tuple):
                # QMLAP returns (fp8 qr, E8M0 per-32 scales).  Consume the pair
                # with the MXFP8 copy of wq_b prepared at QMLAP init instead of
                # dequantizing the QR output with elementwise glue.
                q_t, q_scale = q_c
                w_fp8 = getattr(self, "_qmlap_wq_b_fp8", None)
                w_scale = getattr(self, "_qmlap_wq_b_scale", None)
                if w_fp8 is None or w_scale is None:
                    raise TypeError("QMLAP tuple q_c requires the MXFP8 wq_b.")
                q_ml = q_t[row_start:row_stop]
                s_ml = q_scale.reshape(q_t.shape[0], -1, 2)[row_start:row_stop]
                if row_start == 0 and row_stop == num_tokens:
                    _graph_out = self._qmlap_indexer_graph_call(
                        q_ml, s_ml, hidden[:num_tokens]
                    )
                    if _graph_out is not None:
                        q_values, weights = _graph_out
                        graph_done = True
                # A tuple q_c only exists on QMLAP decode batches, so the
                # fused path is decode-only without calling
                # torch.npu.is_current_stream_capturing() here: that Python
                # call broke the torch.compile graph and made the op run in an
                # eager segment on every replay (+2.7 ms/step measured on
                # 2026-12-02).
                if not graph_done and self._idxpro is not None and (
                    row_start == 0
                    and row_stop == num_tokens
                    and 1 <= num_tokens <= 64
                ):
                    # Isolation probe: DSA_IDXPRO_DUMMY_T=1 keeps the same host
                    # launch but runs the kernel on a single row, so its device
                    # work and GM writes shrink to nothing.
                    _idxpro_t = 1 if os.environ.get("DSA_IDXPRO_DUMMY_T") == "1" else num_tokens
                    q_fused, q_descale, weights = torch.ops.vllm_ascend.indexer_prologue_qw_e4(
                        hidden[:_idxpro_t],
                        q_t[:_idxpro_t],
                        self._idxpro_wqb_nz,
                        self._idxpro_head_nz,
                        q_scale.reshape(q_t.shape[0], -1, 2)[:_idxpro_t],
                        self._idxpro_wqb_dsc,
                        self._idxpro_sin[:_idxpro_t],
                        self._idxpro_cos[:_idxpro_t],
                        float(self.softmax_scale * self.n_head**-0.5),
                    )
                    q_values = q_fused.view(torch.float8_e4m3fn)
                    graph_done = True
                    if os.environ.get("DSA_IDXPRO_NATIVE_OUT") == "1":
                        # Isolation probe: run the fused kernel but feed the
                        # pool op the native q/weights, exactly like the
                        # non-fused path.  Acceptance recovery => the fused
                        # values are what break spec decode.
                        q_li = torch_npu.npu_quant_matmul(
                            q_ml,
                            self._qmlap_wq_b_fp8,
                            self._qmlap_wq_b_scale,
                            scale_dtype=torch_npu.float8_e8m0fnu,
                            pertoken_scale=s_ml,
                            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                            group_sizes=[1, 1, getattr(self, "_qmlap_wq_b_group_size", 32)],
                            output_dtype=torch.bfloat16,
                        )
                        q_values = q_li.view(num_tokens, self.n_head, self.head_dim)
                        q_descale = None
                        weights = (
                            F.linear(hidden.float(), self._head_weight_f32)
                            .to(torch.bfloat16)
                            * (self.softmax_scale * self.n_head**-0.5)
                        ).to(torch.bfloat16)
                    if (
                        os.environ.get("DSA_IDXPRO_QDIFF") == "1"
                        and self._qmlap_wq_b_fp8 is not None
                    ):
                        # Pairing-free check: recompute the native q from the
                        # same QMLAP inputs at the same call site and compare it
                        # byte for byte with the fused q.
                        try:
                            _qnat = torch_npu.npu_quant_matmul(
                                q_ml,
                                self._qmlap_wq_b_fp8,
                                self._qmlap_wq_b_scale,
                                scale_dtype=torch_npu.float8_e8m0fnu,
                                pertoken_scale=s_ml,
                                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                                group_sizes=[1, 1, getattr(self, "_qmlap_wq_b_group_size", 32)],
                                output_dtype=torch.bfloat16,
                            ).view(num_tokens, self.n_head, self.head_dim)
                            _q8, _q8d = torch_npu.npu_dynamic_quant(
                                _qnat, dst_type=torch.float8_e4m3fn
                            )
                            _q8d = torch.where(_q8d == 0, torch.ones_like(_q8d), _q8d)
                            _qn = (_q8.view(torch.uint8) != q_fused.view(torch.uint8)).sum().item()
                            _dd = (q_descale - _q8d).abs().max().item()
                            _wnat = (
                                F.linear(hidden.float(), self._head_weight_f32)
                                .to(torch.bfloat16)
                                * (self.softmax_scale * self.n_head**-0.5)
                            ).to(torch.bfloat16)
                            _wd = (
                                weights.to(torch.bfloat16) != _wnat
                            ).sum().item()
                            logger.info(
                                "DSA_IDXPRO_QDIFF T=%d q_code_diff=%d/%d dsc_max=%.3g w_diff=%d/%d",
                                int(num_tokens), _qn, int(q_fused.numel()), _dd,
                                _wd, int(_wnat.numel()),
                            )
                        except Exception as exc:  # pragma: no cover - diagnostic
                            logger.warning("DSA_IDXPRO_QDIFF failed: %r", exc)
                    if (
                        os.environ.get("DSA_IDXPRO_PARITY") == "1"
                        and self._qmlap_wq_b_fp8 is not None
                    ):
                        _IDXPRO_PARITY["step"] += 1
                        # 19 DSA layers per captured decode graph: fire once per
                        # graph (the 4th layer) so every T bucket gets an A/B.
                        if _IDXPRO_PARITY["step"] % 19 == 4:
                            try:
                                _pq = torch_npu.npu_quant_matmul(
                                    q_ml,
                                    self._qmlap_wq_b_fp8,
                                    self._qmlap_wq_b_scale,
                                    scale_dtype=torch_npu.float8_e8m0fnu,
                                    pertoken_scale=s_ml,
                                    pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                                    group_sizes=[1, 1, getattr(self, "_qmlap_wq_b_group_size", 32)],
                                    output_dtype=torch.bfloat16,
                                ).view(num_tokens, self.n_head, self.head_dim)
                                _pw = F.linear(hidden.float(), self._head_weight_f32).to(torch.bfloat16)
                                _pw = (_pw * (self.softmax_scale * self.n_head**-0.5)).to(torch.bfloat16)
                                _IDXPRO_PARITY["pending"] = {
                                    "q": _pq.detach(),
                                    "w": _pw.detach(),
                                    "t": int(num_tokens),
                                }
                            except Exception as exc:  # pragma: no cover - diagnostic
                                logger.warning("DSA_IDXPRO_PARITY prepare failed: %r", exc)
                if not graph_done:
                    _qp_t0 = _time.perf_counter()
                    q_li = torch_npu.npu_quant_matmul(
                        q_ml,
                        w_fp8,
                        w_scale,
                        scale_dtype=torch_npu.float8_e8m0fnu,
                        pertoken_scale=s_ml,
                        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                        group_sizes=[1, 1, getattr(self, "_qmlap_wq_b_group_size", 32)],
                        output_dtype=torch.bfloat16,
                    )
                    _qp_dt = _time.perf_counter() - _qp_t0
                    if _INDEXER_TRACE_PATH:
                        _qp_m = int(q_ml.shape[0])
                        _qp_key = (os.getpid(), _qp_m)
                        if _qp_key not in _INDEXER_TRACE_SEEN or _qp_dt > 0.2:
                            _INDEXER_TRACE_SEEN.add(_qp_key)
                            try:
                                with open(os.path.join(_INDEXER_TRACE_PATH, f"indexer_trace_{os.getpid()}.log"), "a") as _f:
                                    _f.write(f"{_time.time():.6f} qproj M={_qp_m} dt={_qp_dt:.4f} slow={int(_qp_dt > 0.2)}\n")
                            except Exception:
                                pass
                    q_values = q_li.view(row_stop - row_start, self.n_head, self.head_dim)
            else:
                q_values = self.wq_b(q_c[row_start:row_stop])[0].view(
                    row_stop - row_start, self.n_head, self.head_dim
                )
            if not graph_done:
                _hw_t0 = _time.perf_counter()
                weights = F.linear(hidden[row_start:row_stop].float(), self._head_weight_f32).to(q_values.dtype)
                _hw_dt = _time.perf_counter() - _hw_t0
                if _INDEXER_TRACE_PATH:
                    _hw_m = int(row_stop - row_start)
                    _hw_key = (os.getpid(), "head", _hw_m)
                    if _hw_key not in _INDEXER_TRACE_SEEN or _hw_dt > 0.2:
                        _INDEXER_TRACE_SEEN.add(_hw_key)
                        try:
                            with open(os.path.join(_INDEXER_TRACE_PATH, f"indexer_trace_{os.getpid()}.log"), "a") as _f:
                                _f.write(f"{_time.time():.6f} head M={_hw_m} dt={_hw_dt:.4f} slow={int(_hw_dt > 0.2)}\n")
                        except Exception:
                            pass
                weights = weights * (self.softmax_scale * self.n_head**-0.5)
            if os.environ.get("DSA_IDXPRO_DELAY") == "1":
                # Timing-only probe: one extra ~20 us device matmul per layer,
                # folded back through a *0 add so the values stay bit-identical
                # while the kernel cannot be DCE'd.
                _dly = torch.matmul(
                    hidden[:num_tokens].float(), self._head_weight_f32[:128].T
                )
                # Always-false select on the matmul result: value-transparent,
                # not constant-foldable, and it keeps the extra kernel alive.
                weights = torch.where(
                    _dly[:, : self.n_head] < -1e30, weights, weights
                )

        indexer_cache, *scale_caches = self._bound_caches(self.k_cache)
        (tail_cache,) = self._bound_caches(self.tail_cache)
        restore_indices = indexer_metadata.pcp_hidden_restore_indices
        if restore_indices is not None:
            padding = indexer_metadata.pcp_local_token_count - k_hidden.shape[0]
            if padding < 0:
                raise ValueError("KPool PCP keys exceed the rank-local padded token count.")
            if padding:
                k_hidden = F.pad(k_hidden, (0, 0, 0, padding))
            gathered_hidden = get_pcp_group().all_gather(k_hidden.contiguous(), dim=0)
            k_hidden = torch.index_select(gathered_hidden, 0, restore_indices)
        return self._forward_cann(
            k_hidden,
            q_values,
            weights,
            indexer_cache,
            tail_cache,
            indexer_metadata,
            tail_metadata,
            compute_topk=compute_topk,
            indexer_scale_cache=scale_caches[0] if scale_caches else None,
            query_descale=q_descale,
        )

    def _init_cann_ops(self) -> None:
        try:
            import_module("cann_ops_transformer")
            adapters = import_module("vllm_ascend.ops.cann_keypool")
            fused = import_module("vllm_ascend.ops.triton.glm5_next_cann_keypool")
            self._gather_retained_hidden = adapters.gather_retained_hidden
            self._pack_keypool_indices = fused.pack_keypool_indices
            self._prepare_keypool_state = adapters.prepare_keypool_state
            self._write_keypool_caches = fused.write_keypool_caches
            self._key_pool = torch.ops.cann_ops_transformer.key_pool
            self._pool_key_indexer = adapters.pool_key_indexer_nonempty
            self._cann_pool_key_indexer = torch.ops.cann_ops_transformer.pool_key_indexer
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "GLM-5.3-Flash KPool requires cann_ops_transformer with key_pool and pool_key_indexer, "
                "the matching CANN ops-transformer operator package and Triton cache/index adapters."
            ) from exc

    def _pool_key_indexer_fp8(
        self,
        query: torch.Tensor,
        *args,
        k_descale: torch.Tensor,
        q_descale: torch.Tensor | None = None,
        **kwargs,
    ):
        if q_descale is None:
            query, q_descale = torch_npu.npu_dynamic_quant(query, dst_type=torch.float8_e4m3fn)
            # Zero rows, including the sentinel, use a unit descale.
            q_descale.masked_fill_(q_descale == 0, 1.0)
        elif q_descale.shape[0] < query.shape[0]:
            # The fused prologue quantizes its own T rows; the nonempty adapter
            # appended the sentinel row to the query only. CANN requires the
            # descale to carry the same T1, and the zero sentinel row uses a
            # unit scale, exactly like the masked zero rows above.
            missing = query.shape[0] - q_descale.shape[0]
            q_descale = torch.cat(
                (
                    q_descale,
                    torch.ones(
                        (missing,) + tuple(q_descale.shape[1:]),
                        dtype=q_descale.dtype,
                        device=q_descale.device,
                    ),
                ),
                dim=0,
            )
        out = self._cann_pool_key_indexer(
            query, *args, q_descale=q_descale, k_descale=k_descale, quant_mode=0, **kwargs
        )
        _parity = _IDXPRO_PARITY["pending"] if q_descale is not None else None
        if _parity is not None:
            _IDXPRO_PARITY["pending"] = None
            try:
                _pt = _parity["t"]
                _pw = _parity["w"].reshape(_pt, -1)
                _pw_pad = torch.cat(
                    (_pw, torch.zeros((1, _pw.shape[1]), dtype=_pw.dtype, device=_pw.device)),
                    0,
                )
                _pq = _parity["q"].reshape(_pt, self.n_head, self.head_dim)
                _pq_pad = torch.cat(
                    (_pq, torch.zeros((1,) + tuple(_pq.shape[1:]), dtype=_pq.dtype, device=_pq.device)),
                    0,
                )
                # The CANN op may hand back a shared output buffer, so snapshot
                # the fused result before the native call overwrites it.
                _idx_f = (out[0][:_pt] if isinstance(out, (tuple, list)) else out[:_pt]).clone()
                _nq8, _ndsc = torch_npu.npu_dynamic_quant(_pq_pad, dst_type=torch.float8_e4m3fn)
                _ndsc.masked_fill_(_ndsc == 0, 1.0)
                _nat_args = (args[0], _pw_pad) + tuple(args[2:])
                _out_nat = self._cann_pool_key_indexer(
                    _nq8.view_as(query),
                    *_nat_args,
                    q_descale=_ndsc,
                    k_descale=k_descale,
                    quant_mode=0,
                    **kwargs,
                )
                _idx_n = (_out_nat[0][:_pt] if isinstance(_out_nat, (tuple, list)) else _out_nat[:_pt]).clone()
                _diff = (_idx_f != _idx_n).sum().item()
                _tot = _idx_f.numel()
                _wdiff = (args[1][:_pt] != _pw_pad[:_pt]).sum().item()
                logger.info(
                    "DSA_IDXPRO_PARITY T=%d topk_diff=%d/%d (%.4f%%) weights_diff=%d/%d",
                    _pt, _diff, _tot, 100.0 * _diff / max(_tot, 1),
                    _wdiff, _pt * _pw.shape[1],
                )
                _IDXPRO_PARITY["done"] += 1
            except Exception as exc:  # pragma: no cover - diagnostic
                logger.warning("DSA_IDXPRO_PARITY compare failed: %r", exc)
        if CASE_DUMP_ENABLED and query.shape[0] <= 64:
            maybe_dump_case(
                "pool_key_indexer",
                query=query,
                q_descale=q_descale,
                k_descale=k_descale,
                key_cache=args[0] if len(args) > 0 else None,
                weights=args[1] if len(args) > 1 else None,
                pool_tail=args[2] if len(args) > 2 else None,
                actual_seq_q=kwargs.get("actual_seq_q"),
                actual_seq_k=kwargs.get("actual_seq_k"),
                block_table=kwargs.get("block_table"),
                layout_q=kwargs.get("layout_q"),
                layout_k=kwargs.get("layout_k"),
                topk=kwargs.get("topk"),
                pool_size=kwargs.get("pool_size"),
                mask_mode=kwargs.get("mask_mode"),
                quant_mode=0,
                output=out,
            )
        return out

    def _forward_cann(
        self,
        hidden_states: torch.Tensor,
        q_values: torch.Tensor | None,
        weights: torch.Tensor | None,
        indexer_cache: torch.Tensor,
        tail_cache: torch.Tensor,
        indexer_metadata: AscendIndexerKPoolMetadata,
        tail_metadata: AscendIndexerKPoolTailMetadata,
        *,
        compute_topk: bool,
        indexer_scale_cache: torch.Tensor | None = None,
        query_descale: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        cache_metadata = indexer_metadata.write_metadata or indexer_metadata
        num_tokens = q_values.shape[0] if q_values is not None else indexer_metadata.positions.shape[0]
        output_width = self.topk_tokens + self.index_kpool - 1
        if compute_topk and self.topk_indices_buffer is not None:
            if (
                self.topk_indices_buffer.ndim != 2
                or self.topk_indices_buffer.dtype != torch.int32
                or self.topk_indices_buffer.device != hidden_states.device
                or self.topk_indices_buffer.stride(1) != 1
                or (num_tokens > 1 and self.topk_indices_buffer.stride(0) < self.topk_indices_buffer.shape[1])
            ):
                raise ValueError("GLM KPool output buffer requires int32 contiguous columns on the query device.")
            if self.topk_indices_buffer.shape[0] < num_tokens or self.topk_indices_buffer.shape[1] < output_width:
                raise ValueError("GLM KPool output buffer must cover the token rows and top-k width.")
        if self.index_kpool <= 0 or self.topk_tokens <= 0 or self.topk_tokens % self.index_kpool:
            raise ValueError("KPool top-k must be divisible by its positive pool size.")
        if hidden_states.shape[0] == 0:
            if not compute_topk:
                return None
            if self.topk_indices_buffer is not None:
                return self.topk_indices_buffer[:0, :output_width].unsqueeze(1)
            return torch.empty((0, 1, output_width), dtype=torch.int32, device=hidden_states.device)
        if (
            cache_metadata.cum_query_lens is None
            or cache_metadata.query_start_loc is None
            or cache_metadata.start_pos is None
            or cache_metadata.pool_tail is None
            or cache_metadata.pooled_slot_mapping is None
            or tail_metadata.cann_inputs is None
        ):
            raise ValueError("GLM KPool metadata requires CANN request boundaries and pooled-key row indices.")
        quantized = indexer_cache.dtype == torch.float8_e4m3fn
        if indexer_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError("GLM KPool compressed cache must be bfloat16 or float8_e4m3fn.")
        if quantized and (indexer_scale_cache is None or indexer_scale_cache.dtype != torch.float32):
            raise ValueError("GLM KPool FP8 cache requires FP32 per-pool scales.")
        if not quantized and indexer_scale_cache is not None:
            raise ValueError("GLM KPool BF16 cache must not have quantization scales.")
        if tail_cache.dtype != torch.float32:
            raise TypeError("GLM KPool compressor tail must be float32.")
        if tail_cache.ndim != 3 or tail_cache.shape[1] < self.index_kpool or tail_cache.shape[2] != 2 * self.head_dim:
            raise ValueError("GLM KPool tail requires [blocks, capacity, 2 * head_dim] K/gate storage.")
        if tail_metadata.block_size != tail_cache.shape[1]:
            raise ValueError("GLM KPool tail metadata capacity must match the bound cache.")
        if (
            self.index_kpool_compress_ape.shape != (self.index_kpool, self.head_dim)
            or self.index_kpool_compress_ape.dtype != torch.float32
        ):
            raise ValueError("GLM KPool APE must be FP32 with shape [pool_size, head_dim].")

        if compute_topk and (q_values is None or weights is None):
            raise ValueError("GLM KPool top-k requires query and head weights.")

        # Keep history separate: CANN can save the tail before other cores
        # finish reading history. Whole-pool shifts preserve the pooling result.
        norm_eps = getattr(self.k_norm, "eps", getattr(self.k_norm, "variance_epsilon", 1e-6))
        state = self._prepare_keypool_state(tail_cache, cache_metadata.start_pos, tail_metadata, self.index_kpool)
        key_pool_out = self._key_pool(
            hidden_states,
            self._key_weight,
            self._gate_weight,
            self.index_kpool_compress_ape,
            state,
            cache_metadata.keypool_state_table,
            cache_metadata.keypool_start_offsets,
            norm_weight=self._norm_weight_f32,
            norm_bias=self._norm_bias_f32,
            cu_seqlens=cache_metadata.query_start_loc,
            cmp_ratio=self.index_kpool,
            norm_eps=norm_eps,
        )
        # The token_kv candidate returns (pooled_key, token_kv); the legacy op
        # returns the pooled key only and falls back to the re-projection below.
        if isinstance(key_pool_out, (tuple, list)):
            pooled_key, token_kv = key_pool_out[0], key_pool_out[1]
        else:
            pooled_key, token_kv = key_pool_out, None
        if CASE_DUMP_ENABLED and hidden_states.shape[0] <= 64:
            maybe_dump_case(
                "key_pool",
                hidden_states=hidden_states,
                key_weight=self._key_weight,
                gate_weight=self._gate_weight,
                compress_ape=self.index_kpool_compress_ape,
                state=state,
                state_table=cache_metadata.keypool_state_table,
                start_offsets=cache_metadata.keypool_start_offsets,
                norm_weight=self._norm_weight_f32,
                norm_bias=self._norm_bias_f32,
                cu_seqlens=cache_metadata.query_start_loc,
                cmp_ratio=self.index_kpool,
                norm_eps=norm_eps,
                output=pooled_key,
                token_kv=token_kv,
            )
        tail_key = tail_gate = None
        if tail_metadata.cann_inputs.retained_indices is not None:
            if token_kv is not None and token_kv.dim() == 2:
                retained_kv = token_kv.index_select(0, tail_metadata.cann_inputs.retained_indices.flatten())
                tail_key = retained_kv[:, : self.head_dim].float()
                if self._norm_weight_f32 is not None:
                    tail_key = F.layer_norm(
                        tail_key, (self.head_dim,), self._norm_weight_f32, self._norm_bias_f32, norm_eps
                    )
                tail_gate = retained_kv[:, self.head_dim :].float()
            else:
                # Re-project the live MTP rollback window missing from CANN state.
                tail_hidden = self._gather_retained_hidden(hidden_states, tail_metadata.cann_inputs.retained_indices)
                tail_key = F.linear(tail_hidden, self._key_weight).float()
                if self._norm_weight_f32 is not None:
                    tail_key = F.layer_norm(
                        tail_key, (self.head_dim,), self._norm_weight_f32, self._norm_bias_f32, norm_eps
                    )
                tail_gate = F.linear(tail_hidden, self._gate_weight).float()
        self._write_keypool_caches(
            tail_cache,
            indexer_cache,
            tail_key,
            tail_gate,
            pooled_key,
            cache_metadata,
            tail_metadata,
            state,
            scale_cache=indexer_scale_cache,
        )
        # Sharing top-k still advances the compressed cache and raw tail.
        if not compute_topk:
            return None
        # Empty batches must update caches but skip CANN's unsafe no-work path.
        # FULL capture retains selection because replay may have live queries.
        if num_tokens == 0 or (
            indexer_metadata.num_actual_tokens == 0
            and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
        ):
            if self.topk_indices_buffer is not None:
                output = self.topk_indices_buffer[:num_tokens]
                output.fill_(-1)
                return output[:, :output_width].unsqueeze(1)
            return torch.full((num_tokens, 1, output_width), -1, dtype=torch.int32, device=hidden_states.device)
        assert q_values is not None and weights is not None
        # Under TP row sharding the scorer and packer address the rank's
        # slice only; every sliced row still scores its full visible key
        # history, so the packed indices are bitwise-equal to the
        # replicated path before the exchange restores the global row order.
        row_shard = indexer_metadata.indexer_row_shard
        if row_shard is not None:
            scoring: AscendIndexerKPoolRowShard | AscendIndexerKPoolMetadata = row_shard
            output_buffer: torch.Tensor | None = (
                self.topk_indices_buffer[row_shard.start :] if self.topk_indices_buffer is not None else None
            )
        else:
            scoring = indexer_metadata
            output_buffer = self.topk_indices_buffer
        if quantized:
            assert indexer_scale_cache is not None
            query = q_values
            indexer_op = partial(
                self._pool_key_indexer_fp8,
                k_descale=indexer_scale_cache[..., 0],
                q_descale=query_descale,
            )
        else:
            query = q_values.to(indexer_cache.dtype)
            indexer_op = self._cann_pool_key_indexer
        indices, _ = self._pool_key_indexer(
            indexer_op,
            query,
            indexer_cache,
            weights.to(torch.bfloat16),
            scoring.pool_tail,
            actual_seq_q=scoring.cum_query_lens,
            actual_seq_k=scoring.seq_lens,
            block_table=row_shard.block_table if row_shard is not None else indexer_metadata.block_table,
            layout_q="TND",
            layout_k="PA_BBND",
            topk=self.topk_tokens,
            pool_size=self.index_kpool,
            mask_mode=3,
        )
        if CASE_DUMP_ENABLED and not quantized and query.shape[0] <= 64:
            maybe_dump_case(
                "pool_key_indexer",
                query=query,
                key_cache=indexer_cache,
                weights=weights.to(torch.bfloat16),
                pool_tail=scoring.pool_tail,
                actual_seq_q=scoring.cum_query_lens,
                actual_seq_k=scoring.seq_lens,
                block_table=row_shard.block_table if row_shard is not None else indexer_metadata.block_table,
                layout_q="TND",
                layout_k="PA_BBND",
                topk=self.topk_tokens,
                pool_size=self.index_kpool,
                mask_mode=3,
                output_indices=indices,
            )
        output = self._pack_keypool_indices(indices, scoring, self.topk_tokens, self.index_kpool, output_buffer)
        if row_shard is not None and self.topk_indices_buffer is not None:
            _exchange_row_shard_topk(self.topk_indices_buffer, row_shard, output_width)
            return self.topk_indices_buffer[: sum(row_shard.sizes), :output_width].unsqueeze(1)
        return output
