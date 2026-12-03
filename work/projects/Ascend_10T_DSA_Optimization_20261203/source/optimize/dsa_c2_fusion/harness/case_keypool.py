"""Frozen KeyPool decode case derived from the GLM-10T DP0 trace.

Trace source: optimize/_prof_extract/dp0_20261114/kernel_details.csv,
KeyPool row (1121 identical calls in the DP0 window, median 35.06 us):
  hidden_states [32,6144] BF16
  wk            [128,6144] BF16
  gate_weight   [128,6144] BF16
  ape           [4,128]  FLOAT
  state_cache   [9,4,256] FLOAT
  block_table   [4,3]    INT32
  start_pos     [4]      INT32
  norm_weight   [128]    FLOAT
  norm_bias     [128]    FLOAT
  cu_seqlens    [5]      INT32
  pooled_key    [12,128] BF16
attrs: TH layout, cmp_ratio=4, norm_eps=1e-6, rotary_mode=1.

Layout derivation (matches the model metadata builder):
  * 4 requests x 8 draft tokens = 32 tokens, TH layout, cu_seqlens
    [0,8,16,24,32].
  * start_pos is the compression-group offset, not the absolute position: the
    model passes `keypool_start_offsets = start % cmp_ratio` (see
    `_forward_cann` and `_build_keypool_metadata_kernel`).  With absolute
    start 262136 (mod 4 = 0) the primary case uses start_pos = 0.
  * state table = [[1,5,5],[2,6,6],[3,7,7],[4,8,8]] (block 0 reserved),
    block_num = 9, state capacity = cmp_ratio = 4 rows per block.
  * pooled rows: (start+8)//4 - start//4 = 2 per request -> 8 valid rows;
    TH output is [min(T, T//4 + B), D] = [12,128], last 4 rows uninitialized.

Secondary case `--unaligned`: start_pos = 262134 (start % 4 = 2) exercises the
history read + partial-tail state-cache write path.  The primary case is the
aligned trace shape.
"""

import os
import sys

import torch

D = 128
H = 6144
TOKENS = 32
REQUESTS = 4
TOKENS_PER_REQ = 8
CMP_RATIO = 4
STATE_BLOCKS = 9
STATE_CAP = 4
TABLE_COLS = 3
POOLED_ROWS = 12
NORM_EPS = 1e-6
START_ALIGNED = 0     # 262136 % 4
START_UNALIGNED = 2   # 262134 % 4


def _state_block_table():
    rows = torch.arange(1, REQUESTS + 1, dtype=torch.int32)
    table = (rows + REQUESTS)[:, None].expand(REQUESTS, TABLE_COLS).clone()
    table[:, 0] = rows
    return table.contiguous()


def make_inputs(seed=20261119, device=None, aligned=True):
    """Build the frozen case on CPU and optionally move tensors to `device`."""
    g = torch.Generator().manual_seed(seed)
    start = START_ALIGNED if aligned else START_UNALIGNED
    hidden = torch.randn((TOKENS, H), generator=g, dtype=torch.float32).to(torch.bfloat16)
    wk = (torch.randn((D, H), generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    gate = (torch.randn((D, H), generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    ape = torch.randn((CMP_RATIO, D), generator=g, dtype=torch.float32) * 0.1
    state = torch.randn((STATE_BLOCKS, STATE_CAP, 2 * D), generator=g, dtype=torch.float32) * 0.1
    block_table = _state_block_table()
    start_pos = torch.full((REQUESTS,), start, dtype=torch.int32)
    norm_weight = torch.randn((D,), generator=g, dtype=torch.float32)
    norm_bias = torch.randn((D,), generator=g, dtype=torch.float32)
    cu_seqlens = torch.tensor(
        [i * TOKENS_PER_REQ for i in range(REQUESTS + 1)], dtype=torch.int32
    )
    inputs = dict(
        hidden_states=hidden,
        wk=wk,
        gate_weight=gate,
        ape=ape,
        state_cache=state,
        cache_block_table=block_table,
        start_pos=start_pos,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        cu_seqlens=cu_seqlens,
        cmp_ratio=CMP_RATIO,
        norm_eps=NORM_EPS,
        rotary_mode=1,
    )
    if device is not None:
        for name, value in inputs.items():
            if torch.is_tensor(value):
                inputs[name] = value.to(device)
    return inputs


def clone_inputs(inputs):
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}


def load_custom_op():
    """Load only the KeyPool PyTorch wrapper.

    The upstream public loader stubs the package so unrelated operator
    wrappers are not JIT-built.  Vendor resolution uses
    ASCEND_CUSTOM_OPP_PATH, same as the full-package import.
    """
    cann_py = "/usr/local/Ascend/cann-9.2.1/python/site-packages"
    if os.path.isdir(cann_py) and cann_py not in sys.path:
        sys.path.insert(0, cann_py)
    import torch_npu  # noqa: F401

    task_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    loader_dir = os.path.join(task_dir, "source", "baseline", "tests", "pytest")
    if loader_dir not in sys.path:
        sys.path.insert(0, loader_dir)
    from key_pool_public_loader import load_key_pool_public_api

    return load_key_pool_public_api().key_pool


def call_op(inputs, op=None):
    if op is None:
        op = load_custom_op()
    return op(
        inputs["hidden_states"],
        inputs["wk"],
        inputs["gate_weight"],
        inputs["ape"],
        inputs["state_cache"],
        inputs["cache_block_table"],
        inputs["start_pos"],
        norm_weight=inputs["norm_weight"],
        norm_bias=inputs["norm_bias"],
        cu_seqlens=inputs["cu_seqlens"],
        cmp_ratio=inputs["cmp_ratio"],
        norm_eps=inputs["norm_eps"],
        rotary_mode=inputs["rotary_mode"],
    )


def valid_counts(inputs):
    lengths = inputs["cu_seqlens"].detach().cpu().diff().tolist()
    starts = inputs["start_pos"].detach().cpu().tolist()
    ratio = inputs["cmp_ratio"]
    return [(int(s) + int(l)) // ratio - int(s) // ratio for s, l in zip(starts, lengths)]


if __name__ == "__main__":
    x = make_inputs()
    for key, value in x.items():
        if torch.is_tensor(value):
            print(f"{key:18s} {tuple(value.shape)} {value.dtype}")
        else:
            print(f"{key:18s} {value}")
    print("valid counts", valid_counts(x))
