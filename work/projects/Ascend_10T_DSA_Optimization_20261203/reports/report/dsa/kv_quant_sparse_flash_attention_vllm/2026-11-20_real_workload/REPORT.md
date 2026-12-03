# KQSFAV real-workload rejection and real-case cycle (2026-11-20)

## E2E result (full vendor, clean control)

| item | cases | full optimized vendor | delta |
|---|---:|---:|---:|
| KQSFAV | 84.63 µs | **101.96 µs** | **+17.33 (+20.5%)** |
| 41-op/layer | 515.80 µs | 532.41 µs | +16.61 (+3.22%) |
| 19 layers | 9.800 ms | 10.116 ms | +0.316 ms |

The other 40 ops moved by −0.7 µs in total, so the regression is the KQSFAV
kernel, not the vendor rebuild. Evidence:
`network/stack/results/phase2_kqsfa_full/` (`CONCLUSION.md`, `summary.json`,
`41op_kqsfa_full.md`).

## Why the op-level 1.5x did not transfer

- The frozen case came from the profiler's **shapes**; the profiler has no
  tensor values. The harness synthesized `block_table = arange` and independent
  `randperm` indices, with no shared anchor topk / pool-4 grouping / `-1`.
- Kernel time matched the trace (84.96 vs 83.705 µs, +1.5%), but the pipe mix
  did not: synthetic AIV scalar 0.916 / MTE2 0.651; trace 0.839 / 0.784.
  The synthetic case is scalar-bound; the real trace is MTE2-bound. The
  precompute/fullchunk optimization reduces scalar and adds MTE2, so its
  gain is specific to the synthetic pattern.

## Decision

- Withdraw `fp8-fullchunk-fastpath-v1` from `final_ops`
  (archived at `optimize/kv_quant_sparse_flash_attention_vllm/final_ops_archive_fp8fullchunk/`).
- The reference kernel (`325a0bec…` in E2E, `69eea9a6…` locally) is the
  real-workload baseline.
- Re-optimize from the baseline on a faithful case:
  1. paged block_table (22960 blocks, width 2100);
  2. PoolKeyIndexer topk pattern: 512 pools × 4 consecutive tokens + tail,
     8 draft tokens sharing the anchor topk per request;
  3. validate time **and** pipe ratios against the trace;
  4. target MTE2/gather: shared-topk K/V reuse first; then pool-4 locality /
     paged-address gather.
- Only after a positive faithful-case op-level A/B and a confirmed MTE2
  reduction, re-run the E2E.

## Evidence

- `optimize/kv_quant_sparse_flash_attention_vllm/kernels_update.md` (2026-11-20)
- `network/stack/results/phase2_kqsfa_full/`
- `optimize/kv_quant_sparse_flash_attention_vllm/trial/baseline_clean_custom_opp/`
  (baseline kernel `69eea9a6…`)
