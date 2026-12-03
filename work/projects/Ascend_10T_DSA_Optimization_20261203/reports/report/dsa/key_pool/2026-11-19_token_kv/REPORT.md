# KeyPool per-token K/Gate output (token_kv) — op extension + model tail replacement

| item | value |
|---|---|
| date | 2026-11-19 |
| operator | `KeyPool` (CANN ops-transformer), candidate `kp_tokenkv` |
| baseline | `final_ops/key_pool` `small-decode-core6-v1` (kernel `befecf9b…`, 6 cores, 16.368 µs) |
| candidate source | `optimize/key_pool/source/candidate_tokenkv` (core6 + `token_kv` output) |
| package/vendor | `build/install_pkgs/kp_tokenkv/vendors/kp_tokenkv_transformer` |
| platform | Ascend950DT_9582, CANN 9.2.1, torch_npu 2.10.0.post7, device 4 |
| status | op-level precision + kernel timing PASS; model patch applied and imports; **independent verification PASS** (fresh non-author agent, 2026-11-19); **full model E2E NOT_RUN** |

## 1. Why

The model's MTP rollback tail (`indexer_kpool.py`, speculative branch) re-projects
the last `WIDTH` decode tokens per request:

```
GatherV2 + 2×MatMulV3 + LayerNormV4 + 2×Cast
```

Trace cost 25.73 µs/layer (2×MatMulV3 14.8, Gather 3.25, LN 6.48, Cast 3.24).
The KeyPool op **already computes** those per-token K/Gate projections, but only
persists the incomplete tail to `state_cache`; the complete-pool tokens are
pooled and discarded. Verified on the frozen case: with `start_pos=0`,
8 tokens/request, the updated `state_cache` is bit-identical to the input
(0/36 entries changed). A free gather from the state cache is therefore not
possible; the op must emit the per-token values.

## 2. Op change (`candidate_tokenkv`)

- New required output `token_kv` (hidden dtype) shaped like the hidden token
  axes with a `2*D` last dim: `[T, 2D]` (TH) / `[B, S, 2D]` (BSH).
  - `[0:D]` = raw (pre-LayerNorm) K projection;
  - `[D:2D]` = raw (pre-APE) Gate projection.
  Both rounded to the hidden dtype, matching the model's BF16 `F.linear`
  outputs; the model keeps its FP32 LayerNorm, preserving the baseline
  numerics.
- `op_host/key_pool_def.cpp`, `key_pool_infershape.cpp`: output shape/dtype;
  generated aclnn header contains `tokenKvOut`.
- `op_kernel/key_pool.cpp`, `arch35/key_pool_kernel.h`,
  `arch35/key_pool_block_vec.h`: `tokenKvOut` threaded to the vector block.
  - `StoreTokenKvBlock` runs per `DealVec1BaseBlock`, reads the raw K
    (`kvMm1ResGm_`) and raw Gate (`scoreMm1ResGm_`) workspaces, casts to the
    hidden dtype and writes `tokenKv[row, 0:D]/[D:2D]` with
    `row = cu_seqlens[bIdx] + sIdx + r` (TH) or `bIdx*S + sIdx + r` (BSH).
  - `StoreTokenKvRows` also writes the incomplete-tail rows from the
    `PrepareNormalizedKv` tail path (raw K from `kvDBMm1ResGm`, raw Gate from
    `scoreDbMm1ResGm`). Gate buffers use `tmpBuff1` (TBuf); an earlier version
    used an unbalanced `inputQue2.AllocTensor` without EnQue/DeQue and caused
    an AI Core timeout — fixed and re-tested.
  - The full-load template accepts but does not write the output (the decode
    case selects the normal template; documented).
- `torch_extension`: schema returns `(pooled_key, token_kv)`; csrc allocates
  and passes both; used through an isolated overlay package
  (`build/cann_ops_transformer_tokenkv`).

## 3. Op-level results (frozen case, device 4)

Aligned (`start_pos=0`, 8 tokens/request):

| check | result |
|---|---|
| `pooled_key` vs core6 baseline | **bit-exact** (max_abs 0) |
| Gate slice vs `F.linear(hidden, gate_weight)` | **bit-exact** |
| K slice vs `F.linear(hidden, wk)` | max_abs 3.9e-3 (1 BF16 ulp), mean_abs 9.5e-7 |
| `state_cache` | unchanged |
| kernel Duration | **17.95 µs** median (core6 16.368) → store cost **+1.58 µs** |

Unaligned (`start_pos=2`, 2 tail rows/request):

| check | result |
|---|---|
| `pooled_key` vs `run_core6_unaligned` | **bit-exact** |
| `state_cache` vs `run_core6_unaligned/state_out.pt` | **bit-exact** |
| Gate / K vs `F.linear` (all 32 rows incl. tail) | Gate bit-exact; K max_abs 3.9e-3 |

Evidence: `optimize/key_pool/results/tokenkv/check_aligned.json`,
`check_unaligned.json`, `profile/profile_summary.json`,
`logs/tokenkv_*.log`.

Independent re-run (fresh non-author agent,
`results/tokenkv/independent/`): all six checks PASS. It reproduced the
aligned/unaligned parity, measured kernel Duration min 17.806 / median
**18.114** µs, confirmed the source diff is limited to the 8 expected files,
the vendor kernels `KeyPool_a7ca8982…` (`b9314685…`) /
`KeyPool_dcb155be…` (`18e69803…`) (core6 was `befecf9b…`), and verified the
model patch by reverse-patching to the original
`indexer_kpool.py.bak_framework` (`d1f25387…`). Report:
`results/tokenkv/independent/REPORT.md`.

## 4. Model integration

Patch `optimize/key_pool/integration_tokenkv/indexer_kpool_tokenkv.patch`
(backup `indexer_kpool.py.bak_framework`) applied to
`network/framework/vllm-ascend/vllm_ascend/attention/indexer_kpool.py`:

- unpacks `key_pool_out` into `(pooled_key, token_kv)` with a single-output
  fallback;
- in the retained-window branch, replaces
  `gather_retained_hidden + 2×F.linear` with
  `token_kv.index_select(0, retained_indices.flatten())`; keeps the existing
  FP32 LayerNorm and float casts;
- falls back to the old path when the op returns a single tensor or
  `token_kv` is not 2-D.

`py_compile` and a module import in the venv-e2e environment PASS.

## 5. Expected gain

- Removed from the model: 2×MatMulV3 (14.8 µs) + Gather (3.25 µs) = **18.05
  µs/layer**.
- Added by the op: **1.58 µs/layer** (store).
- Net ≈ **16.5 µs/layer**; 19 layers ≈ **0.31 ms/forward**, ≈ **0.69%** of the
  45.402 ms end-to-end (device-time basis). The LayerNorm (6.48 µs) and casts
  (3.24 µs) remain in the model; emitting post-LN K (FP32) could remove the
  LN too, but changes numerics and is not attempted here.

## 6. Caveats / next steps

- Full model E2E (same-session paired A/B, precision/eval) **NOT_RUN**; the
  model patch is applied to the framework copy only. Run it on the cluster
  (`network/RUNBOOK_E2E.md`).
- Independent non-author verification **PASS** (fresh agent; see §3).
- `final_ops/key_pool` was refreshed to **`token-kv-v1`** on owner request
  (2026-11-19) before the full-model E2E; the previous core6 payload is
  archived at `optimize/key_pool/final_ops_archive_core6/`. E2E and full
  regression are still **NOT_RUN**; if they fail, restore the archive.
- The op's K is 1 BF16 ulp away from PyTorch `F.linear` on a few elements; the
  tail path's LN and the top-k boundary tolerance must be checked at model
  level.
- Full-load template does not emit `token_kv`; keep the decode tiling on the
  normal template (verified) or extend the full-load path before other shapes.
- The previous Triton tail fusion (`final_ops/key_pool_tail_fusion`) becomes
  redundant for this path once the model uses `token_kv` (it saved only
  ~3.1 µs kernel-level); keep it as a fallback.
