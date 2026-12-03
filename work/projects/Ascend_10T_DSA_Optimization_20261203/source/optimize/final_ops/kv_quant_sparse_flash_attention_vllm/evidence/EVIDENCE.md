# fp8-quadmerge-v1 — evidence

## 1. Paired cold-cache replay (2026-11-24, node .192, device 0)

Same real dump, same session, 40 KV copies, 5 profiled calls, Level1 kernel
`Duration` median.

| vendor | kernel sha256 | Duration median (µs) | AIV scalar | AIV MTE2 | AIV vec | AIC MAC |
|---|---|---:|---:|---:|---:|---:|
| reference `325a0bec` | `69eea9a6…` | 83.151 | 0.908 | 0.735 | 0.344 | 0.276 |
| pair-merge `39139077` | `39139077…` | 68.570 | 0.735 | 0.693 | 0.426 | 0.347 |
| **quad-merge `e02f712d`** | `e02f712d…` | **60.754** | 0.813 | 0.610 | 0.456 | 0.372 |

- quad / reference = **1.369×**; quad / pair-merge = **1.114×** (−7.82 µs).
- Absolute AIV MTE2 47.5 → 37.1 µs; AIV scalar ~50 → 49 µs (unchanged).
  Gain is the DMA-issue reduction; the kernel is now scalar-bound (~49 µs).
- Raw rows: `replay_20261124/replay_summary.json`,
  `replay_20261124/kernel_details.csv`, `replay_20261124/step_trace_time.csv`.

## 2. Precision on the real dump

- `torch.equal(out_quad, out_ref) == True`; 0 of 1,048,576 BF16 elements differ.
- Files: `precision/out_ref.pt`, `precision/out_quad.pt`.

## 3. Tests

Full KQSFAV test file with the quad vendor prepended:
**44 passed / 34 skipped / 0 failed** (same pass set as pair-merge).
The reference test file is copied under `tests/`.

## 4. What is NOT verified

- **Independent non-author verification: NOT_RUN.**
- **Full-model E2E: NOT_RUN.** The 2026-11-24 R1→quad→R2 attempt aborted before
  R1 at service start (`ModuleNotFoundError: orjson` in the shared venv); the
  run dir `network/stack/results/ep8_quad_20261124/` only has R1 prep logs.
- **Full regression: NOT_RUN.**
- Do not quote the op-level 1.369× as an end-to-end gain.

## 5. Journal excerpt (kernels_update.md, 2026-11-24 lifecycle 3)

> Real-data structure (measured on the dump): PoolKeyIndexer topk = 512 pools ×
> 4 consecutive tokens; 99.85% of valid topk tokens form contiguous physical
> runs of exactly 4 (only 7 tail runs of length 1–3; no runs ≥5). pair-merge v1
> only merges 2 adjacent rows, so half the DMA issue count remains.
>
> Trial `fp8_precompute_pairmerge_v2` (source header SHA-256 `994e0284…`): in
> `ProcessSparseKv`'s `IS_VEC_S2PHYADDR` branch, look ahead one pair; when all
> four precomputed physical addresses are contiguous and monotonic, issue one
> `DataCopyPad(blockCount=4, srcStride=0)`; otherwise fall back to the pair
> path. No op_host/tiling change (tiling keys unchanged).
>
> Vendor: `network/stack/pure_ops/kqsfa_quadmerge/vendors/custom_transformer`
> (KQSFAV kernel file `864730273c…` = `e02f712d…`). E2E **NOT_RUN**.
> Next discriminating action: E2E window A/B (R1 → quad → R2, same node and
> session). The only remaining structural direction is FP8 cube matmul with
> per-128-tile scale accumulation (journal estimate ~1.4× further, gather floor
> ~35 µs).

## 6. Notes

- The kernel file name `…_864730273c….o` is shared with the reference build;
  compare content SHA-256 (`e02f712d…` quad vs `69eea9a6…` reference).
- Pair-merge v1 (`39139077…`) was itself 1.223–1.228× vs reference cold and is
  the fallback if quad ever regresses.
- The earlier `fp8-fullchunk-fastpath-v1` was withdrawn after the full-model
  E2E regression (KQSFAV 84.63 → 101.96 µs); archive:
  `optimize/kv_quant_sparse_flash_attention_vllm/final_ops_archive_fp8fullchunk/`.
