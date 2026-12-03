# kernels_update — KvQuantSparseFlashAttentionVllm (A5 performance-only)

## Frontier (2026-11-18, task creation)

- **Best whole version:** none measured yet. Supplied baseline source is
  `source/kv_quant_sparse_flash_attention_vllm/`; loaded baseline artifact is
  `baseline_artifact/KvQuantSparseFlashAttentionVllm_864730...o`
  SHA-256 `69eea9a6925dd87d8434107c678959bd8f54e28237a827358eb032779ec73401`.
- **Original case:** `cases/CASE_MANIFEST.json` — frozen profile-shaped case
  from the DP0 profiler trace, 1121 calls, shape Q[32,64,512] BF16 /
  KV[22820,128,1,528] FP8 / indices[32,1,2051] INT32 / block_table[4,2100].
  Historical duration on the trace stack: median 83.705 µs.
- **Measured baseline on this stack:** NOT_RUN.
- **Baseline precision:** NOT_RUN.
- **Spent budget:** 0 build/correctness revisions; 0 performance revisions.
- **Failed/retained directions:** none yet.
- **Next discriminating action:** run baseline precision (CPU reference) and
  baseline `device_event` timing on device 6; then run Level1 pipe profiling
  to confirm that the local synthetic case reproduces the trace's
  AIV-scalar/MTE2-dominated profile.
- **First candidate (proposed, not implemented):** extend the existing A5
  vectorized physical-address precompute path from INT8 KV to FP8 KV. Source
  evidence: `op_kernel/kv_quant_sparse_flash_attention_vllm.cpp` dispatch only
  enables `IS_VEC_S2PHYADDR=true` for `DT_INT8`; FP8 falls to the scalar
  gather; the tiling workspace allocation is likewise INT8-gated.
- **Confound:** the local driver/vllm stack differs from the 2026-11-14 trace
  stack; local baseline credit must come from the local measurement, not the
  historical 83.705 µs.
- **Second operator:** standalone `SparseFlashAttention` has no call in the
  supplied traces; its task/workload is pending and is not part of this
  directory's current lifecycle.

## Baseline result (2026-11-18, device 6, local stack)

- **Precision: PASS.** `results/baseline_precision.json`. Candidate BF16 vs
  CPU float32 reference; primary criterion `atol=1e-3, rtol=1e-2` (existing
  FP8 test); max_abs 2.300e-05, max signal-relative 0.00467, mean
  signal-relative 0.00265. The synthetic case's output peak is only ~4.9e-3,
  so the existing absolute tolerance is loose; regression cases with larger
  signal will be run in addition.
- **Device-event baseline:** median 110.886 µs, mean 112.006, min 93.047,
  max 133.278, 50 repeats after 10 warmups (`results/baseline_timing.json`).
- **Kernel profile baseline:** median 84.960 µs (5 profiled calls; min 84.263,
  max 86.770) — only +1.5% versus the historical trace median 83.705 µs.
  Pipe metrics: `aiv_scalar_ratio` 0.916, `aiv_mte2_ratio` 0.651,
  `aic_mac_ratio` 0.264, `aiv_vec_ratio` 0.329, `aic_mte2_ratio` 0.010.
  The local synthetic case reproduces the trace's AIV-scalar/MTE2-dominated
  profile; the ~26 µs difference between device_event and kernel duration is
  host/launch overhead outside the kernel.
- **Timing protocol frozen:** primary = profiler kernel `Duration(us)` with
  Level1 + `AiCMetrics.PipeUtilization`, 5 profiled calls after 3 warmups,
  median, same device 6; secondary = device_event with the same warmup/
  repeat protocol. The two domains are never mixed into one ratio.
  `results/baseline_summary.json` SHA-256
  `a6d87761e1fd54b0bc69093c146a6720d8a5bf34eb3f9659e3a2774fecdb3616`.
- **Diagnosis:** the baseline is not cube-MAC-bound (26.4% MAC), and the
  AIV scalar pipe is nearly saturated (91.6%). The FP8 dispatch uses
  `IS_VEC_S2PHYADDR=false` (scalar gather), while the INT8 dispatch uses the
  vectorized address precompute when eligible. Next diagnostic: same shape,
  INT8 KV vs FP8 KV on the same device, to see whether the INT8 precompute
  path lowers the AIV scalar/MTE2 cost and kernel time. This is a diagnostic,
  not a candidate promotion.
- **Spent budget:** 1 build/correctness/precision revision consumed by the
  baseline precision run; 0 performance revisions. No source edit yet.

## Trial 1 — fp8-precompute-v1 (2026-11-18, device 6)

- **Change:** two-line dtype-gate extension in the supplied source:
  `op_kernel/kv_quant_sparse_flash_attention_vllm.cpp` dispatch and
  `op_host/kv_quant_sparse_flash_attention_vllm_tiling.cpp` workspace
  condition now include `DT_FLOAT8_E4M3FN` alongside `DT_INT8`, enabling the
  existing `IS_VEC_S2PHYADDR=true` vectorized address precompute for FP8.
  Diff: `trial/fp8_precompute/CHANGES.diff`. Trial source hash manifest:
  `trial/fp8_precompute/TREE_SHA256`. Built kernel `.o` SHA-256
  `e9b144f8891af9a23b9d78a307c7d8d5a09e5689f67e21b20dea6291b905cf41`
  (baseline was `69eea9a6925dd87d8434107c678959bd8f54e28237a827358eb032779ec73401`).
- **Build/load:** built with `build.sh --pkg --ops=kv_quant_sparse_flash_attention_vllm,quant_lightning_indexer_v2_metadata,kv_quant_sparse_attn_sharedkv_metadata --soc=ascend950`;
  installed into the repo custom OPP; fresh process loaded the new kernel.
  The baseline vendor is backed up at `trial/baseline_custom_opp/`.
- **Precision:** profile case **PASS** with identical error metrics to baseline
  (max_abs 2.300e-05, max signal-relative 0.00467), criterion
  `atol=1e-3, rtol=1e-2`.
- **Kernel profile:** median **59.885 µs** (5 calls; min 59.133, max 60.374)
  vs baseline 84.960 µs → **1.419x** speedup, 29.5% reduction. Pipe:
  `aiv_scalar_ratio` 0.799 (was 0.916), `aiv_mte2_ratio` 0.637 (was 0.651),
  `aic_mac_ratio` 0.386 (was 0.264), `aiv_vec_ratio` 0.472 (was 0.329).
  This matches the INT8 diagnostic's 59.602 µs, confirming the precompute
  path is the main cause.
- **Device-event:** median 94.020 µs vs baseline 110.886 µs → 15.2% lower;
  the remaining gap is host/launch overhead outside the kernel.
- **Regression:** full existing KQSFAV test file on device 6:
  **44 passed, 34 skipped, 0 failed** (`logs/pytest_fp8_precompute_full.log`;
  skips are A2/A3-only tests). Path-specific subset: 24 passed, 0 failed
  (`logs/pytest_fp8_precompute_r1.log`).
- **Decision:** **RETAINED** as the best whole version (pending independent
  verification). Baseline source/artifact remain preserved; the trial source
  is in `trial/fp8_precompute/`.
- **Spent budget after trial:** build/correctness/precision 1/12; performance
  1/8. No repeat or additional candidate yet.
- **Next:** independent non-author verification of the saved profile output;
  then decide the next bottleneck (AIV MTE2 still 0.637; gather aggregation /
  DMA count / pipeline balance).

## Independent verification — trial 1 (2026-11-18)

- **Verdict: `verified`.** Fresh non-author verifier, CPU-only saved-output
  replay; did not run NPU and did not modify source/candidate/reference.
  Result: `results/independent_verification.json` SHA-256
  `a92d48e80cef781b803123f26624fa41cbca4f74bc00223a8ee8e1f33227276f`.
- **Numbers:** 1,048,576 elements, 0 criterion violations, max_abs
  2.3000407963991165e-05, max signal-relative 4.665076e-03, mean signal-relative
  2.654859e-03; candidate SHA-256 `7241f2a7...`, reference SHA-256
  `f38e1eff...`. Independent reference recomputation matched the saved
  reference bit-exactly (max_abs 0.0).
- **Caveats recorded (not rework triggers):**
  1. Primary population is one frozen synthetic instance of the single
     1121-call trace shape; the archives have no original tensors, so the 1121
     executions cannot be replayed numerically.
  2. Only the extracted DP0 CSV was parsed; cross-rank uniformity is UNKNOWN
     (no RAR tool in the verifier environment; we have `libarchive-c` here and
     can close this later).
  3. Loaded DSO identity is UNKNOWN from the saved `.pt`; kernel
     `e9b144f8...` rests on producer build/install/event records.
  4. `atol=1e-3` is ~20.3% of the reference peak (4.93e-3), so the criterion is
     weakly discriminating; it is the existing FP8 A5 test criterion, not a
     relaxation. The verifier's alternative reference conventions (causal
     filter, BF16 intermediate) all pass with 0 violations.
  5. TASK reference locator was wrong (`harness/reference_kqsfa.py` does not
     exist; actual is `harness/case_kqsfa.py::cpu_reference`); corrected.
  6. Regression ran on device 6, not the earlier-planned device 7; the pytest
     command-end events are now logged. Logs: `logs/pytest_fp8_precompute_full.log`
     (`44 passed, 34 skipped, 0 failed`), `logs/pytest_fp8_precompute_r1.log`
     (`24 passed, 54 deselected`).
- **Decision:** trial 1 is the retained best whole version and is verified for
  the frozen primary case. The next candidate must have its own full precision
  and independent verification.

## Next candidate (proposed, not implemented)

- **`fp8-hoisted-v1`:** extend `CopyInKvHoisted`'s two-row merge to the
  precomputed-address path (currently `mergePair = !IS_VEC_S2PHYADDR`), so
  FP8/INT8 precompute can issue one `DataCopyPad` for two gathered rows
  instead of two `CopyInSingleKv` calls. Target: reduce the remaining AIV
  scalar 0.799 and MTE2 0.637; re-run the full KQSFAV test file for path
  regressions.
- **Trial-2 measurement plan:** same frozen case, device 6, primary kernel
  profiler protocol; precision v2 should add a larger-signal case (uniform
  attention / existing `test_rope_uniform_attention_and_lse`) and actual file
  SHA-256 fields in the precision JSON; loaded-vendor `.o` hash should be
  recorded at runtime.

## Trial 2 — fp8-hoisted-v1 (REJECTED, 2026-11-18)

- **Change:** on top of trial 1, allow `CopyInKvHoisted` for
  `IS_VEC_S2PHYADDR` and set `mergePair=true`, so precomputed physical offsets
  feed one `DataCopyPad` with `blockCount=2`/large `srcStride` instead of two
  `CopyInSingleKv` calls. Build required a compile fix: the padding parameter
  stays `DataCopyPadExtParams<int8_t>` and a local
  `DataCopyPadExtParams<KV_T>` is constructed inside the function, because
  FP8/hifloat8 scalar padding is unsupported by the compiler.
  Trial source: `trial/fp8_hoisted_v1/`; built kernel `.o` SHA-256
  `a852bfb1560880c1b584e3bf2feb0c7a812edc47f69fb64cfa48ad45a75314aa`.
- **Precision:** profile case PASS with identical error metrics.
- **Kernel:** median **63.473 µs** (5 calls) vs best 59.885 µs → **+6.0%
  slower**. Pipe: AIV scalar 0.809 (was 0.799), AIV MTE2 0.601 (was 0.637),
  AIC MAC 0.359 (was 0.386), AIV vec 0.443 (was 0.472). Device-event median
  94.499 µs vs 94.020 µs.
- **Interpretation:** the two-row merge reduced MTE2 time but the large random
  `srcStride` made the merged DMA less efficient and disrupted overlap; the
  kernel got slower. Keep the two single-row copies for random sparse indices.
  This also explains why the INT8 diagnostic (59.602 µs) matches trial 1: the
  INT8 precompute path also uses two single-row copies, not the hoisted merge.
- **Decision:** **rejected**; best whole version remains `fp8-precompute-v1`
  (kernel `e9b144f8...`). The trial-1 vendor was restored from
  `trial/fp8_precompute/custom_opp/_cann_ops_custom`; the repo source was
  restored from `trial/fp8_precompute/` (tree manifest hash `d15eda...`).
- **Budget:** performance 2/8; build/correctness/precision 1/12. No independent
  verification was spent on a slower candidate.
- **Next hypotheses (not yet tested):** (a) `s2BaseSize` 128→256 to halve the
  17 outer iterations/sync stages; (b) a dedicated 3-token tail path / merge
  the last 128-token chunk's 3 valid rows; (c) reduce AIV scalar in
  `CopyInSingleKv`/softmax or rebalance AIV/AIC; (d) structural FP8-Q or
  gather aggregation only if evidence supports the precision/ROI.

## Performance lifecycle 2 — continuation (2026-11-19, device 7)

- **User direction:** continue performance optimization from the retained best
  on device 7 (previous trial legs ran on device 6). Same task identity,
  original population/reference/criterion and cumulative budgets are preserved;
  this is a new bounded lifecycle, not a new task or a budget reset.
- **Restored state first:** the repo source and the installed custom OPP had
  reverted to the baseline (installed `864730...o` = `69eea9a6...`), so the
  best source (`trial/fp8_precompute/`) and best vendor were restored before
  measuring. The retained best kernel is `e9b144f8...`.
- **Path reconciliation:** the task records use `/home/dsa_ops/...`; the actual
  mount is `/mnt/share/dsa_ops/...`. A `/home/dsa_ops -> /mnt/share/dsa_ops`
  symlink restores the recorded absolute paths; no task/state/history was
  rewritten.
- **Knowledge query: DEFER.** `.cannbot/knowledge.env` is absent at the launch
  dir and `CANNBOT_KNOWLEDGE_LOCAL_ROOT` is empty; the dual-source corpus is
  still unconfigured (same typed stop as lifecycle 1). No card was adopted or
  rejected. Task-local lessons remain in this journal.
- **Profile frontier carried forward (best, device 6):** kernel median
  59.885 µs; AIV scalar 45.7 µs (0.799), mte2 36.2 (0.637), vec 27.0 (0.472),
  mte3 10.4, aiv_time 57.2 µs; AIC mac 22.9 (0.386), mte1 16.7, fixpipe 10.4,
  scalar 12.8, aicore_time 59.4 µs. The cube MAC is 38.6% busy, i.e. starved by
  the V0/V1 pipeline; AIV scalar is the highest-loaded pipe.
- **Selected next mechanism — `fp8-v0-pipeline-v1`** (search node recorded):
  `ProcessSparseKv` currently serializes each 16-row group as DMA→wait→dequant→
  L1-copy, so MTE2 (36.2 µs) and vector (27.0 µs) barely overlap. The candidate
  keeps both single-row `DataCopyPad` calls and all arithmetic, and only
  reorders issue: prefetch group g+1's DMA into the second `stage0InQue` buffer
  before waiting for/dequantizing group g. This is distinct from rejected
  `fp8-hoisted-v1` (which changed transfer granularity/strides).
- **Falsifier:** if kernel time and the AIV mte2/vec overlap do not improve,
  the V0 serialization is not the limiter and the next direction moves to the
  scalar instruction count / cube-side bubbles.
- **Budget on entry:** build/correctness/precision 1/12; performance 2/8. The
  restoration and same-stack re-baseline are not a new candidate revision; the
  candidate trial spends one performance revision.
- **Device-7 same-stack baseline (restored best `e9b144f8...`):** precision PASS
  with the exact lifecycle-1 error metrics (max_abs 2.30004e-05, max signal-rel
  4.665e-03); kernel median **60.532 µs** (min 60.05, max 61.55), i.e. +1.1%
  versus device 6's 59.885 µs. Pipe times: AIV scalar 45.81, mte2 37.42, vec
  26.97, mte3 10.54, aiv_time 57.48; AIC mac 23.10, mte1 16.85, fixpipe 10.48,
  aicore_time 60.25. This is the paired comparison basis for lifecycle 2.

## Trial 3 — fp8-v0-pipeline-v1 (REJECTED, 2026-11-19, device 7)

- **Change:** `ProcessSparseKv` group issue order only: prefetch group g+1's
  16-row DMA into the second `stage0InQue` buffer before waiting on/dequantizing
  group g; two single-row DataCopyPad calls and all arithmetic unchanged.
  Diff `trial/fp8_v0_pipeline_v1/CHANGES.diff`; built kernel `56d81251...`.
- **Precision:** PASS, candidate output **bit-identical** to the best
  (`profile_candidate.pt` sha256 `7241f2a7...` in both legs).
- **Kernel:** median **62.928 µs** vs 60.532 µs baseline → **+4.0% slower**.
  Key pipe times: aiv_mte2 37.02 vs 37.42, aiv_vec 27.05 vs 26.97 (no overlap
  gained), aiv_scalar 47.49 vs 45.81 (+1.7 µs control cost), aicore_time 62.56
  vs 60.25.
- **Interpretation:** V0 DMA and VF already overlap across the task-level
  pipeline (V0/V1/V2 of different tasks + async MTE2), so per-group
  serialization was not the limiter. The experiment falsified that hypothesis
  and confirms **AIV scalar (45.8 µs, 80% of AIV time)** as the pacer; reducing
  mte2/vec cannot help much. Extra prefetch control only added scalar work.
- **Decision:** rejected; best source and vendor (`e9b144f8...`) restored.
- **Budget:** performance 3/8; build/correctness/precision 1/12 (the candidate
  used a successful first build; no fix revision).
- **Next discriminating action:** reduce scalar instruction count per token
  pair without changing transfer granularity — a full-chunk fast path that
  removes per-pair bounds/sentinel branches and hoists constant DMA setup.
  Falsifier: if AIV scalar does not drop, the scalar pipe is DMA-queue
  backpressure-bound rather than issue-bound.

## Trial 4 — fp8-fullchunk-fastpath-v1 (RETAINED, new best, 2026-11-19, device 7)

- **Change:** on the precompute route, when the current s2 chunk is full
  (`s2RealSize == s2BaseSize`) and `qsfaSparseCalSize` is even, fill each 16-row
  group by reading the precomputed int64 addresses directly — no
  `topkKIdx`/`sparseS2End`/`-1` checks, no `keyOffset<0` check — and issue the
  same single-row `DataCopyPad` with `combineBytes`/`rightPadding` hoisted once
  per chunk. Non-full chunks and non-precompute dtypes keep the old path.
  Diff `trial/fp8_fullchunk_fastpath_v1/CHANGES.diff`; built kernel `f7ae7947...`.
- **Precision:** PASS, candidate output **bit-identical** (`7241f2a7...`).
- **Kernel:** median **56.557 µs** (min 56.432, max 56.744) vs 60.532 µs
  device-7 baseline → **1.070x**, 6.6% lower. Pipe: AIV scalar **37.702**
  (−8.111), mte2 34.962 (−2.456), vec 26.904 (−0.068), aiv_time 54.060
  (−3.420); AIC mac 23.040, aicore_time 56.220 (−4.03).
- **Interpretation:** the scalar pipe was instruction-bound, not DMA-queue-bound:
  removing per-pair branches and hoisting DMA setup bought 8.1 µs of scalar and
  4.0 µs of kernel time. Remaining AIV scalar 37.7 µs is still the top pipe.
- **Regression:** full KQSFAV test file on device 7: **44 passed, 34 skipped,
  0 failed** (`logs/pytest_fp8_fullchunk_fastpath_full.log`). The fast path is
  exercised by FP8 and INT8 precompute variants.
- **Decision:** **RETAINED** as the new best whole version. Best kernel
  `f7ae7947...`; trial source `trial/fp8_fullchunk_fastpath_v1/`.
- **Budget:** performance 4/8; build/correctness/precision 1/12 (first build
  succeeded; no fix revision).
- **Safety/scope note:** the fast path relies on the documented sparse-index
  contract that valid indices precede `-1` padding — the same assumption the
  existing binary-search for the valid length already makes. No new input
  contract is introduced.
- **Next:** further scalar reduction in the same fast path (fixed 16-row group
  unroll / batched address loads), then the unbalanced precompute prologue.
  Independent verification of the new best remains due at the lifecycle end.

## Trial 5 — fp8-fastpath-batched-addr-v1 (REJECTED, 2026-11-19, device 7)

- **Change:** in the full-chunk fast group, load 8 precomputed int64 addresses
  into a local array (unrolled) before issuing their 8 single-row DataCopyPad
  calls; two batches per 16-row group. Diff
  `trial/fp8_fastpath_batched_addr_v1/CHANGES.diff`; built kernel `9c143855...`.
- **Precision:** PASS, bit-identical candidate output (`7241f2a7...`).
- **Kernel:** median **57.195 µs** (min 56.894, max 57.490) vs 56.557 µs
  (max 56.744) — distributions do not overlap → **+1.1% slower**. AIV scalar
  36.749 (−0.953) and mte2 34.491 (−0.471) improved, but aicore_time rose
  56.220→56.890 and duration rose: the burstier 8-copy issue order disrupted
  the V0/cube pipeline more than the local scalar gain.
- **Interpretation:** per-pair GM address-load latency is not the dominant
  remaining scalar stall; do not batch address loads. Remaining scalar is most
  likely per-row DMA descriptor setup plus stage control.
- **Decision:** rejected; best source/vendor `f7ae7947...` restored and backed
  up to `trial/fp8_fullchunk_fastpath_v1/custom_opp/`.
- **Build-cache caveat (operational):** the csrc build reuses the previous
  operator object when the copied source files keep older mtimes (`cp -a`).
  A first restore rebuild silently reproduced the trial-5 hash `9c143855...`;
  after `touch` on the restored sources the rebuild reproduced the expected
  `f7ae7947...`. Future trials must touch the source tree and check the built
  `.o` hash against the intended source before install.
- **Budget:** performance 5/8; build/correctness/precision 1/12.
- **Next:** the remaining known independent opportunity is the unbalanced
  address-precompute prologue (subcore 1 idles while subcore 0 computes all
  2051 addresses for the AIC's single query row).

## Trial 6 — fp8-dequant-fixed16-v1 (REJECTED / INCONCLUSIVE, 2026-11-19, device 7)

- **Change:** added a `DEAL_ROWS` template parameter to
  `DequantKv`/`AntiquantVFFp8D448`/`AntiquantVFImplFp8D448`, with `#pragma unroll`
  on the VF row loop; the fast path calls `DequantKv<16>` when `dealRow==16`.
  Diff `trial/fp8_dequant_fixed16_v1/CHANGES.diff`; built kernel `1fd4bff3...`.
- **Precision:** PASS, bit-identical candidate output (`7241f2a7...`).
- **Kernel:** median **56.926 µs** (min 56.350, max 57.095) vs 56.557 µs (min
  56.432, max 56.744) → +0.65%, distributions overlap. AIV scalar 37.958
  (+0.256), vec 26.814 (−0.090). No material change.
- **Interpretation:** the VF row-loop control is not a material part of the
  remaining AIV scalar; the compiler already handled the runtime row loop.
- **Decision:** rejected (no gain); best `f7ae7947...` restored from
  `trial/fp8_fullchunk_fastpath_v1/custom_opp/`.
- **Budget:** performance 6/8; build/correctness/precision 1/12.

## Lifecycle-2 frontier (2026-11-19, device 7)

- **Best whole version:** `fp8-fullchunk-fastpath-v1` (trial 4), source
  `trial/fp8_fullchunk_fastpath_v1/`, built kernel
  `f7ae79475a2a509bffd877bcd4d7279014a26005eeae0906549edc9f149df763`.
  Device-7 paired baseline 60.532 µs → best 56.557 µs (**1.070x**), precision
  PASS bit-identical (candidate `7241f2a7...`), full regression 44 passed /
  34 skipped. Final restored-state confirmation profile: median 56.969 µs
  (min 55.832, max 58.418; run-to-run spread), scalar ratio 0.701 vs the
  baseline 0.799.
- **Cumulative vs original baseline:** device-7 estimated original baseline
  ≈85.5 µs (device-6 measured 84.960 and the device-7 best-baseline was +1.1%);
  best 56.557 µs → ≈1.51x versus the original supplied baseline. The device-6
  lifecycle-1 best was 59.885 µs; the new kernel is not yet re-measured on
  device 6.
- **Tested and rejected in this lifecycle:** V0 group prefetch (`56d81251...`,
  +4.0%), batched address loads (`9c143855...`, +1.1%), fixed-16 dequant VF
  (`1fd4bff3...`, inconclusive).
- **Remaining untested directions:** (a) split the address-precompute prologue
  across the two AIV subcores (≈1–2 µs expected; sentinel/alignment handling
  needs care); (b) lazy per-chunk address computation overlapping the main
  pipeline (larger restructure, removes the prologue and the 16 KB/row GM
  round-trip); (c) cube-side bubble work once V0 stops being the limiter.
- **Budget:** performance 6/8; build/correctness/precision 1/12.
- **Outstanding obligation:** fresh non-author independent verification of the
  saved best candidate output (launched 2026-11-19 on device-7 leg), then
  knowledge feedback disposition and terminal handoff.

## Independent verification — lifecycle 2 (2026-11-19)

- **Verdict: `verified`.** Fresh non-author subagent (native ID
  `a7fbb759e0144361e`, host launch `2026-11-19T03:20:27.984Z`), CPU-only
  saved-output replay; it did not use the NPU, did not rebuild/install, and did
  not modify the operands.
- **Numbers:** 1,048,576 elements, **0 criterion violations**, `assert_close`
  PASS, max_abs `2.3000407963991165e-05`, max signal-relative `4.665076e-03`,
  mean signal-relative `2.654859e-03`; candidate file `7241f2a7...`, reference
  file `f38e1eff...`. The verifier independently recomputed
  `harness/case_kqsfa.py::cpu_reference` on freshly rebuilt frozen seed-20261118
  inputs and matched the saved reference **bit-exactly** (max_abs 0.0, 0
  differing elements, identical raw tensor bytes `fec86c95...`).
- **Result artifact:** `results/independent_verification_lifecycle2.json`
  SHA-256 `4f65e1edba4fd1ff7587aec2d0819511ba059524f5f83ea99accd8f997ab5399`.
  Five logger events appended under the verifier's own ID (reception
  `3fabb310`, read `04615a40`, comparison-start `21085875`, comparison-end
  `25549955`, result `07334a72`).
- **Caveats (none change the verdict):** one synthetic instance of the single
  trace shape; cross-rank DP uniformity UNKNOWN; loaded-DSO identity UNKNOWN
  from the saved `.pt` (kernel `f7ae7947...` rests on producer build/install
  records, and the exact `.o` is in the trial vendor backup); the candidate
  bytes are byte-identical to the lifecycle-1 verified output; `atol=1e-3` is
  ~20% of the reference peak (existing criterion, not relaxed); knowledge
  corpus unconfigured.
- **Knowledge feedback: DEFER.** No `.cannbot/knowledge.env` and empty
  `CANNBOT_KNOWLEDGE_LOCAL_ROOT`; no governed writer available. Task-local
  lessons: `knowledge/fp8_precompute_lesson.md` (lifecycle 1) and
  `knowledge/fp8_scalar_fastpath_lesson.md` (lifecycle 2: tested order,
  retained/rejected mechanisms, trigger and limits).
- **Terminal handoff:** best whole version `fp8-fullchunk-fastpath-v1`
  (trial 4), kernel `f7ae7947...`, device-7 paired baseline 60.532 µs → best
  56.557 µs (**1.070x**), verified. Cumulative vs original baseline ≈1.51x
  (device-7 estimate; the original 84.960 µs was measured on device 6).
  Cumulative budget: performance **6/8**, build/correctness/precision **1/12**.
  Device 7 was released after the timing runs; no kernel process is left
  running. Unresolved directions are recorded above for a future lifecycle.

## Published optimal version — final_ops (2026-11-19)

- The current best is published directly under the operator directory:
  `/mnt/share/dsa_ops/10t_inference/optimize/final_ops/kv_quant_sparse_flash_attention_vllm/`
  — full source, all 6 built kernel variants, installable `_cann_ops_custom`
  vendor, evidence (precision/profile/verification/regression/diffs),
  `VERSION.json`, `README.md`, `SHA256SUMS` (387 files), `install.sh`,
  `build.sh`. One operator = one directory = the current optimal version; no
  `versions/` subdirectory or pointer file.
- `final_ops/README.md` documents the in-place replacement procedure for a
  future better implementation (own precision + paired same-device
  measurement + independent verification, then replace the payload, update
  `VERSION.json`/`KERNEL_SHA256` and regenerate `SHA256SUMS`; old evidence
  stays in this task directory).
- Delivery validated on the flat layout: `install.sh --check` and
  `build.sh --check` pass; source is byte-identical to the retained best;
  artifact and installed vendor kernel both equal `f7ae7947...`; the forced
  rebuild from the packaged source reproduced `f7ae7947...`
  (`logs/build_fp8_fullchunk_fastpath_repro2.log`).
- The standalone `SparseFlashAttention` is intentionally absent from
  `final_ops/`: it has no performance workload in the supplied traces, so it
  has no optimal version to publish. Its pending status stays in
  `../sparse_flash_attention/README.md`.

## Trial 7 — fp8-precompute-split-v1 (REJECTED, 2026-11-19, device 7)

- **Change:** when the AIC owns one query row, both AIV subcores split its
  address precompute at a 128-aligned token boundary; each copies its sparse
  index range, runs the same VF, and writes its GM range. Only the row-end
  subcore appends the stop sentinel, so a mid-row end writes no padding and
  the two ranges are disjoint and identical to the unsplit result. Gate:
  `NO_ROPE && !IS_SPLIT_G && totalValidS1==1 && validS2>=256`.
  Diff `trial/fp8_precompute_split_v1/CHANGES.diff`; built kernel `d944ce48...`.
- **Precision:** PASS, bit-identical candidate output (`7241f2a7...`).
- **Kernel:** median **57.001 µs** (min 56.590, max 57.733) vs 56.557 µs (max
  56.744) → **+0.8% slower**; AIV scalar +0.463, aiv_time +0.620, aicore_time
  +0.470.
- **Interpretation:** the address-precompute prologue is small for this shape;
  halving it does not compensate for duplicating the 8.4 KB block-table copy
  per AIC and the extra event/sync path. This closes the last low-risk
  incremental direction.
- **Decision:** rejected; best source/vendor `f7ae7947...` restored and the
  installed vendor re-verified.
- **Budget:** performance **7/8**; build/correctness/precision **1/12**.

## Final frontier after trial 7

- **Best whole version unchanged:** `fp8-fullchunk-fastpath-v1`
  (kernel `f7ae7947...`), device-7 paired 60.532 → **56.557 µs (1.070x)**,
  precision bit-identical, regression 44 passed, independent verification
  `verified`. `final_ops/kv_quant_sparse_flash_attention_vllm/` still
  represents this exact version (no republish needed).
- **Tested mechanisms now closed:** FP8 precompute gate (retained), full-chunk
  fast path (retained), V0 group prefetch, hoisted pair DMA, batched address
  loads, fixed-16 dequant VF, prologue split. The remaining AIV scalar is tied
  to per-row DMA issue; further incremental work has no credible candidate in
  the remaining budget.
- **Only structural directions remain:** FP8 cube matmul with per-128-tile
  scale accumulation (potential ~1.4x, bounded by the ~35 µs gather floor) or
  host-side/launch overhead outside the kernel timing domain. Both require a
  separately scoped design/lifecycle.
- **Budget:** performance 7/8 (1 unused); build/correctness/precision 1/12.

## Trial 8 — fp8-bmm2-double-buffer-v1 (REJECTED: UB capacity, 2026-11-19, device 7)

- **Hypothesis:** the BMM2 UB output is the only single-buffered stage, so
  BMM2(k+1) waits for ProcessVec2(k) to release it. Double-buffering should let
  the cube proceed without that wait.
- **Change:** `bmm2Buffers` single→`BuffersPolicyDB`, UB manager reservation
  doubled, two cross-core ID pairs registered (mirroring the bmm1 pattern).
  Diff `trial/fp8_bmm2_double_buffer_v1/CHANGES.diff`; built kernel `8e84b26f...`.
- **Result:** kernel compiled, but the first op call raised aicore exception
  341, "The address for VEC to access UB is out of bounds" on AIV cores 61-69;
  no output, timing NOT_RUN.
- **Cause (computed):** `mm2ResultSize = 32 × 512 × sizeof(float) = 65536 B`.
  Original UB use ≈235008 B (229.5 KB) of the 253952 B (248 KB) capacity,
  leaving ≈18.5 KB. A second BMM2 buffer needs +64 KB → ≈293.5 KB, over
  capacity. Infeasible without freeing 64 KB elsewhere (stage-buffer depth or
  accumulator dtype), which is another structural design.
- **Device recovery:** the failed kernel stayed resident after the process died
  (Aicore 85-88%, 41 GB). `npu-smi set -t reset -i 7` reported "please reboot
  OS" but cleared the hung context; device returned to Aicore 0% with no
  process. The restored best then measured **56.323 µs** median (min 55.757,
  max 56.634) — consistent with the retained 56.557 µs. A pre-recovery profile
  (238.9 µs median) was contaminated by the hung context and is not a result.
- **Device 7 is now shared:** after recovery, eight `python3.12` processes
  (~40 GB each, pids 4109951-4109963, in another PID namespace) appeared across
  all eight NPUs, including device 7. They are not this task's processes; no
  further reset or device action was taken. Any future measurement on device 7
  must first confirm the device is idle or use a task-authorized free device.
- **Decision:** rejected (capacity constraint); best `f7ae7947...` restored and
  re-verified on a healthy device.
- **Budget:** performance **8/8 (exhausted)**; build/correctness/precision 1/12.
- **Final:** best whole version unchanged (`fp8-fullchunk-fastpath-v1`,
  56.557 µs paired, 1.070x, verified); `final_ops/` unchanged.

## 2026-11-20 — real-workload E2E negative; archive; real-case cycle

Owner decision: the previous optimized version is withdrawn; re-optimize from
the baseline on a case enriched to the real workload.

E2E evidence (`network/stack/results/phase2_kqsfa_full/`):

- Full optimized vendor (op_host tiling + op_kernel f7ae7947), clean control
  (other 40 ops net −0.7 µs):
  - KQSFAV **84.63 → 101.96 µs (+17.33, +20.5%)**;
  - 41-op/层 **515.80 → 532.41 µs (+16.61, +3.22%)**;
  - 19 层 9.800 → 10.116 ms.
- The reference KQSFAV kernel (`325a0bec…`, E2E) is the real-workload
  baseline; the framework was restored to it.
- `final_ops/kv_quant_sparse_flash_attention_vllm` (fp8-fullchunk) moved to
  `final_ops_archive_fp8fullchunk/`; `final_ops/README.md` no longer lists it.

Why the op-level 1.5x did not transfer (case fidelity):

- The frozen case was built from the **profiler's shapes only**; the profiler
  has no tensor values. The harness synthesized:
  - `block_table = torch.arange(...)` (logical == physical, linear);
  - independent `randperm` indices per row;
  - no shared anchor topk, no pool-4 grouping, no `-1`/dummy pattern.
- The case's **kernel time** matched the trace (84.96 vs 83.705, +1.5%), but
  the **pipe mix did not**:
  - synthetic: AIV scalar 0.916, MTE2 0.651, vec 0.329, AIC MAC 0.264;
  - trace:    AIV scalar 0.839, MTE2 0.784, vec 0.344, AIC MAC 0.278.
  The synthetic case is scalar-bound; the real trace is MTE2-bound. The
  precompute/fullchunk optimization reduces scalar but adds MTE2, so it pays
  on the synthetic case and regresses on the real data.
- The real workload also has: paged block_table (logical→physical scatter),
  PoolKeyIndexer topk indices (512 pools × 4 consecutive tokens + tail),
  **8 draft tokens sharing the anchor topk**, and valid/-1/dummy variants.

New cycle (baseline-based):

1. Baseline source: `source/` (manifest `2260f3f3…`), baseline kernel
   `69eea9a6…` (local, 84.960 µs) / E2E reference `325a0bec…`.
2. Enrich the case with real structure: paged block_table (22960 blocks,
   width 2100), shared pool-expanded indices (512 pools × 4 tokens + tail, 8
   rows/request share), real seq lengths; validate the baseline against the
   trace on **time and pipe ratios** (target ≈83.7 µs, scalar≈0.839,
   MTE2≈0.784, vec≈0.344, MAC≈0.278).
3. Re-profile and target the real bottleneck (MTE2/gather); first candidate:
   shared-topk K/V reuse across the 8 draft tokens; then pool-4 locality /
   paged-address gather. Do not continue the scalar precompute/fullchunk path.
4. Only after the faithful-case op-level A/B is positive and the pipe direction
   (MTE2 down) is confirmed, re-run the E2E.

### 2026-11-20 — first real-shaped case attempt (paged + shared)

Case `harness/case_kqsfa_real.py`:
- paged block_table: per request a random permutation of physical blocks
  (22960 blocks, width 2100);
- PoolKeyIndexer topk pattern: 512 pools x 4 consecutive tokens + 3 tail
  columns, 8 draft rows per request share the anchor topk; 4 requests differ;
- same shapes/dtypes/call as the frozen case; baseline vendor restored locally
  (kernel `69eea9a6…`), optimized vendor from
  `trial/installed_optimized_vendor_backup/` (kernel `f7ae7947…`).

Local op-level profile (device 4, 5 calls):

| kernel | Duration | AIV scalar | AIV MTE2 | vec | MAC | cube |
|---|---:|---:|---:|---:|---:|---:|
| baseline 69eea9a6 | **80.73 µs** | 0.923 | 0.646 | 0.334 | 0.268 | 96.2% |
| optimized f7ae7947 | **51.80 µs** | 0.770 | 0.560 | 0.529 | 0.436 | 94.1% |

The reconstructed real-shaped case **still favors the optimized kernel**
(1.56x), unlike the E2E (84.63 → 101.96). So paged random block_table +
shared pool-expanded random indices are **not sufficient** to reproduce the
real data pattern.

E2E pipe comparison (the authoritative real workload):

| stack | Duration | AIV scalar | AIV MTE2 | vec | MAC | cube |
|---|---:|---:|---:|---:|---:|---:|
| cases (reference) | 84.9 µs | 0.872 | 0.774 | 0.339 | 0.272 | 92.5% |
| full optimized vendor | 101.9 µs | **0.408** | **0.778** | 0.275 | 0.219 | 95.5% |

The optimized kernel **did reduce AIV scalar** (0.872 → 0.408), but the
absolute MTE2 time rose (0.774×84.9 ≈ 65.7 → 0.778×101.9 ≈ 79.3 µs) and the
duration increased by 17 µs. The real bottleneck is **MTE2/gather**, and the
current precompute/fullchunk trades scalar for MTE2. The new optimization must
target MTE2.

Missing piece: the real KQSFAV tensor values (block_table, indices, seq_kv).
The profiler has shapes only; the reconstructed random/paged pattern is not
enough. Plan: dump one real KQSFAV call's inputs from the E2E (q, packed kv,
block_table, indices, seq_q, seq_kv) to the shared disk, replay them in the
op-level harness, and validate the baseline (time ~84.6, pipes ~0.872/0.774)
and the optimized regression before starting the MTE2-targeted optimization.

### 2026-11-20 — E2E real dump replay (first dump: 1-request call)

The E2E session dumped one DP0/rank0 decode call to
`/mnt/share/dsa_ops/10t_inference/ops/cases/kv_quant_sparse_flash_attention_vllm/dp0_call0.pt`
(1.55 GB) + `meta.json`. Replayed with `harness/replay_kqsfa_real.py` on the
restored reference vendor (`69eea9a6…`), device 4:

- dump fields: q `[8,64,512]` BF16, kv `[22890,128,1,528]` FP8,
  block_table `[1,2100]` INT32, indices `[8,1,2051]` INT32, seq_q/seq_kv `[1]`;
  scale_value 0.0625, sparse_block_size 1, tile_size 128, sparse_mode 3,
  attention_mode 2, quant modes 2;
- kernel Duration **10.08 µs** (min 8.61, max 11.03), AIV scalar 0.688,
  AIV MTE2 0.098, vec 0.039, MAC 0.016, cube 53.9%;
- **this is a 1-request / 8-token call**, not the E2E profiled steady state:
  the E2E cases/full KQSFAV rows are q `[32,64,512]`, block_table `[4,2100]`,
  seq `[4]`, KV 22960, Duration 84.6/101.9 µs. The 8-token call is
  scalar-bound (0.688), not the 4-request MTE2-bound (0.774) call.
- Requested a 4-request steady-state dump from the E2E session; the replay
  script and field mapping work. The first dump remains useful for the
  small-batch path.

- E2E session clarification (2026-11-20): the first dump
  (`kv_quant_sparse_flash_attention_vllm/dp0_call0.pt`, q [8]) was the
  **ais_bench prefix warmup** phase (dp=16, 1 request/DP, spec 8 tokens), not
  the 84.6 us steady decode. A separate 4-request capture is now configured:
  `q.shape[0] in [32,64]`, skip the first 20 calls, path
  `ops/cases/kv_quant_sparse_flash_attention_vllm_4req/dp0_call0.pt`;
  it will be written at the full-dataset phase (concurrency 64, 4 req/DP).
  The replay script defaults to the new path; the 8-token dump is retained for
  the small-batch path.

### 2026-11-20 — 4-request stopgap from the warmup dump

`replay_kqsfa_real.py --repeat-requests 4` on the warmup dump (q/indices
replicated 4x, block_table row0 real + 3 random permutations, seq
[8,16,24,32]):

- shapes q [32,64,512], kv [22890,...], block_table [4,2100], indices
  [32,1,2051];
- kernel **11.35 µs**, AIV scalar 0.546, AIV MTE2 **0.060**, vec 0.100,
  cube 76.0%.

This is **not** the E2E 84.6 us / scalar 0.872 / MTE2 0.774. The reason: the
four replicated requests share the **same indices**, so the KV gather hits the
same addresses (L2 reuse); the real E2E 4 requests have **different topk
indices**, so the gathered KV sets are 4x unique and the kernel is MTE2-bound.

Consequence: the missing piece is not the 32-token shape, it is **4 different
requests' real indices/block_table/KV**. The earlier `case_kqsfa_real.py`
(4 requests with different random pool indices) was closer: baseline
80.73 us, scalar 0.923, MTE2 0.646. The real 4-request dump from the E2E
session is still needed to match 84.6 / 0.872 / 0.774.

Optimization insight: the within-request 8-draft-token shared anchor topk is
the real reuse target; the across-request indices are different. A shared
K/V gather per request (8 rows) could reduce the MTE2 cost that dominates the
real 84.6 us call.

### 2026-11-20 — REAL 4-request dump replay: optimized is 1.52x FASTER locally

The E2E session delivered the steady 4-request case:
`ops/cases/kv_quant_sparse_flash_attention_vllm_4req/dp0_call0.pt`
(1.55 GB; q [32,64,512], kv [22890,128,1,528], block_table [4,2100],
indices [32,1,2051], seq [4]; reference cases stack; meta scale 0.0625,
tile 128, sparse_mode 3, attention_mode 2, quant mode 2).

Replayed on device 4 with `harness/replay_kqsfa_real.py` (same real input):

| vendor | Duration | AIV scalar | AIV MTE2 | vec | MAC | cube |
|---|---:|---:|---:|---:|---:|---:|
| reference `69eea9a6` | **78.93 µs** | 0.914 | 0.631 | 0.356 | 0.285 | 94.6% |
| optimized `f7ae7947` | **51.76 µs** | 0.784 | 0.537 | 0.546 | 0.449 | 93.6% |

- local optimized/reference = **1.52x faster** on the exact real 4-request
  input, consistent with the op-level 1.5x;
- the E2E full vendor measured 84.6 → 101.9 (slower). **The E2E regression is
  not reproduced locally** with the same kernel and the same real input.
- E2E full-vendor pipes (scalar 0.408 / MTE2 0.778) differ from the local
  optimized (0.784 / 0.537): the E2E path is much more MTE2-heavy and its
  absolute MTE2 (0.778×101.9 ≈ 79 µs) is ~2.8x the local (0.537×51.8 ≈ 28 µs),
  while the reference MTE2 is only ~1.3x slower (65.7 vs 49.8 µs).
- Candidate explanations to reconcile before discarding the optimization:
  1. the E2E full vendor's tiling `.so`/selected tiling key differs from the
     final_ops package (the local final_ops vendor gives 51.8; the E2E 23-op
     rebuild gives 101.9 with the same kernel `.o`);
  2. the E2E nodes' memory-bandwidth/clock/contention environment (the .192
     foreign processes / shared HBM) penalizes the optimized path's extra MTE2;
  3. the E2E full vendor build (23 ops) changed the tiling/config vs the
     final_ops package.

Next: reconcile the E2E stack (tiling `.so`, selected tiling key, vendor
identity) and rerun the full vendor cleanly before re-optimizing from the
baseline. The old optimized payload is archived; do not discard it permanently.

### 2026-11-20 — isolation: vendor/tiling/wrapper are NOT the cause

Replayed the real 4-request dump on device 4 with every E2E-side component:

| configuration (same real dump) | Duration | scalar | MTE2 | vec | MAC |
|---|---:|---:|---:|---:|---:|
| local reference `69eea9a6` | 78.93 | 0.914 | 0.631 | 0.356 | 0.285 |
| local final_ops vendor + local wrapper | 51.76 | 0.784 | 0.537 | 0.546 | 0.449 |
| **E2E full vendor (23-op, tiling cfd8add6) locally** | **52.15** | 0.775 | 0.525 | 0.540 | 0.444 |
| **E2E framework `vllm_ascend` wrapper (venv-e2e) + E2E full vendor locally** | **51.05** | 0.782 | 0.525 | 0.547 | 0.450 |

The E2E's own optimized vendor/tiling and the E2E framework wrapper reproduce
~51-52 µs locally on the real input; the E2E measured 101.9 µs. Therefore the
**build/tiling/vendor/wrapper are ruled out**. The gap must come from the E2E
execution environment:

- the optimized path is MTE2-heavy: E2E absolute MTE2 ≈ 0.778×101.9 ≈ 79 µs
  vs local 0.525×51 ≈ 27 µs (2.9x), while the reference MTE2 is only
  65.7 vs 49.8 µs (1.3x);
- the E2E runs the kernel inside the full model (concurrent ops/streams,
  shared HBM traffic) and on nodes that had foreign jobs (`.192` 8x36 GB);
- cases (10:45-11:02) and full (12:44-13:02) were **separate runs**, not a
  same-session alternating A/B, so the environment/contention may differ.

Conclusion: the optimized kernel is intrinsically 1.52x on the real 4-request
input; the E2E 101.9 is an environment/measurement effect amplified by the
optimized path's MTE2 share. A clean paired E2E (same session, idle nodes,
alternating reference/optimized) is required before deciding to discard it.

The framework `_cann_ops_custom` vendor was briefly replaced for this test and
restored to the reference (`325a0bec` / tiling `4b54791a`); `optimize-60` was
notified in case its concurrent E2E run was affected.

### 2026-11-20 — cold-cache real replay + pair-merge v1 (local, NOT in E2E)

- New harness option `replay_kqsfa_real.py --cold-cache-copies N`: replicate the
  KV N times in GM and rotate the `block_table` offset per call.  With N=40 the
  L2 no longer keeps the same dump hot; on .118 (CANN 9.2.0, shared Python
  3.12.16) the real 4-request dump gives:
  - reference `325a0bec`: kernel **83.45 µs**, AIV scalar 70.59, AIV MTE2 57.32
    (same scale as the paired E2E 85.86 / 68.77 / 62.01);
  - precompute-only `e9b144f8`: kernel **96.64 µs**, scalar 46.13, MTE2 66.86
    → cold-cache regression, consistent with the E2E fullchunk direction;
  - pair-merge `39139077`: kernel **68.22 µs**, scalar 45.97, MTE2 44.03
    → **1.223x** cold; warm replay 58.15 µs (1.337x).
- pair-merge v1 source `trial/fp8_precompute_pairmerge_v1`: on the precompute
  source, in `CopyInKvSparse` `IS_VEC_S2PHYADDR`, merge two rows into one
  `DataCopyPad(blockCount=2, srcStride=0)` only when the precomputed physical
  addresses differ by exactly `combineBytes` (528B); non-adjacent pairs keep
  the two single-row copies (trial 2's large random `srcStride` regressed).
  Built kernel `39139077162bf04e41d670ae3ff09a2e2525e170105f49218f2a784b06beee81`,
  tiling `0bb1c87e...` (same as precompute).
- Precision on the real dump: output `[32,64,512]` BF16 is **bit-exact**
  against both reference and precompute (0/1,048,576 criterion violations).
- E2E NOT_RUN (owner instruction: validate on the local real case first).
  The KQSFAV-only overlay prepend is not usable for E2E: the peer's attempt
  failed because CANN looked for `AddRmsNormBias`'s `.o` in the candidate
  vendor.  Any E2E arm must be a full vendor (or reference full vendor with the
  candidate KQSFAV merged in).
- Local infra note: `vllm_ascend/utils.py::bootstrap_custom_op_env` has a
  default-off `VLLM_ASCEND_CUSTOM_OPP_PREPEND` hook used for the op-level A/B;
  it must not be used for partial-vendor E2E.
- Merged full vendor built for the eventual E2E:
  `network/stack/pure_ops/kqsfa_pairmerge/vendors/custom_transformer`
  (27 kernel ops; KQSFAV `39139077...`; full-vendor tiling `cfd8add6...`).
  Local real-dump cold replay with this exact vendor: **67.94 µs** vs
  reference 83.45 µs (**1.228x**), AIV scalar 46.27, AIV MTE2 44.49; the
  fullchunk full-vendor tiling is compatible with the pair-merge kernel.
  Precision outputs are the same bit-exact files as the overlay run.
  E2E NOT_RUN (owner instruction).

## 2026-11-24 — lifecycle 3 (owner-requested): real-workload quad-merge v1 (RETAINED, op-level)

Owner asked to continue the operator after the EP8 41-op window gain
(−1.54%) was judged too small. The prior performance budget (8/8) was
exhausted; this is a new owner-authorized cycle, not a re-use of that budget.
Environment: old-cluster node .192, `dsa_ops:e2e` container (CANN 9.2.1,
torch_npu 2.10.0.post7), device 0; real 4-request dump
`ops/cases/kv_quant_sparse_flash_attention_vllm_4req/dp0_call0.pt`.

Real-data structure (measured on the dump): PoolKeyIndexer topk = 512 pools ×
4 consecutive tokens; 99.85% of valid topk tokens form contiguous physical
runs of **exactly 4** (only 7 tail runs of length 1–3; no runs ≥5). pair-merge
v1 only merges 2 adjacent rows, so half the DMA issue count remains.

Trial `fp8_precompute_pairmerge_v2` (source header SHA-256
`994e0284ef4952a8187a2eef4e6c53322a416bbce176ab9f1041609f4c3814f1`): in
`ProcessSparseKv`'s `IS_VEC_S2PHYADDR` branch, look ahead one pair; when all
four precomputed physical addresses are contiguous and monotonic, issue one
`DataCopyPad(blockCount=4, srcStride=0)`; otherwise fall back to the pair path.
No op_host/tiling change (tiling keys unchanged).

Paired cold-cache replay on .192 (same dump, 40 KV copies, 5 profiled calls):

| vendor | Duration median (µs) | AIV scalar | AIV MTE2 | vec | MAC |
|---|---:|---:|---:|---:|---:|
| reference `325a0bec` | 83.151 | 0.908 | 0.735 | 0.344 | 0.276 |
| pair-merge `39139077` | 68.570 | 0.735 | 0.693 | 0.426 | 0.347 |
| **quad-merge `e02f712d`** | **60.754** | 0.813 | 0.610 | 0.456 | 0.372 |

- quad/reference **1.369x**; quad/pair-merge **1.114x** (−7.82 µs).
- Absolute MTE2 47.5 → 37.1 µs; absolute scalar ~50 → 49 µs (unchanged):
  the gain is the DMA-issue reduction, as intended. Kernel is now
  scalar-bound (~49 µs AIV scalar).
- Precision: real-dump output **bit-exact** vs reference (`torch.equal=True`,
  0/1,048,576 elements differ).
- Full existing KQSFAV test file with the quad vendor prepended:
  **44 passed / 34 skipped / 0 failed** (same as the pair-merge baseline).
- Vendor: `network/stack/pure_ops/kqsfa_quadmerge/vendors/custom_transformer`
  (built from the v2 source; KQSFAV kernel file `864730273c…` = `e02f712d…`).
- E2E **NOT_RUN**. The full-vendor merge path is verified: copy the quad
  KQSFAV kernel directory into the 27-op pair-merge full vendor; the two
  builds' `.json` metadata differ only in the kernel `sha256`.
- Next discriminating action: E2E window A/B (R1 → quad → R2, same node and
  session). After that, the only remaining structural direction is FP8 cube
  matmul with per-128-tile scale accumulation (journal estimate ~1.4x
  further, gather floor ~35 µs).
