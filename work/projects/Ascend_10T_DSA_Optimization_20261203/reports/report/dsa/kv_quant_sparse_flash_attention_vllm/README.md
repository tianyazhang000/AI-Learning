# KvQuantSparseFlashAttentionVllm 优化报告索引

- [2026-11-18 / fp8-precompute-v1](2026-11-18_fp8-precompute-v1/REPORT.md)
  - kernel 84.960 → 59.885 µs（1.419x），device_event 110.886 → 94.020 µs
  - 独立验证通过；完整回归 44 passed / 34 skipped / 0 failed
  - trial 2 hoisted merge 负结果已回退

- [2026-11-20 / real-workload rejection](2026-11-20_real_workload/REPORT.md)
  - full vendor E2E: KQSFAV 84.63 → 101.96 µs (+20.5%), 41-op +3.22%;
  - op-level case was synthetic (arange block_table, independent indices) and
    its pipe mix was scalar-bound vs the real MTE2-bound trace;
  - `final_ops` entry withdrawn/archived; new baseline-based real-case cycle.
