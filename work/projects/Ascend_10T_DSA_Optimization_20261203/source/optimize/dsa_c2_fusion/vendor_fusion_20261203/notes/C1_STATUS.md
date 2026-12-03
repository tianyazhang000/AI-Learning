# C1 — fused indexer-query prologue (snapshot 2026-12-01 night)

Self-contained copy of the C1 work that lives (and is still edited) in
`/mnt/share/t00893162/10t_inference/optimize/indexer_prologue_qw_glm/`.
That tree is also reachable from dsa_ops through
`qmlap_work_20261130/optimize -> /mnt/share/t00893162/10t_inference/optimize`.

## What it is

One CANNBot-DSL kernel replaces the GLM-5.3 DSA indexer query path per layer:

```
native:  npu_quant_matmul(qr @ wq_b)      7.3 us
         F.linear(hidden, head_w_f32)     7.9 us
         npu_dynamic_quant(q, e4m3)       4.7 us
         + Cast / Mul / MaskedFill / Equal ~7.9 us
fused:   indexer_prologue_qw (E4M3 port) 9.4-12.4 us  (one kernel)
```

Kernel durations measured with the CANN profiler on A5-124 (median of 5,
`torch.npu.Event.elapsed_time` returns 2**64 on that build):

| T | fused kernel | native three-op sum | saving/layer |
|---|---:|---:|---:|
| 8 | 9.51 us | 18.26 us | 8.9 us |
| 16 | 9.35 | 18.90 | 9.6 |
| 32 | 10.55 | 19.86 | 9.3 |
| 64 | 12.38 | 21.98 | 9.6 |

With the glue kernels the fused op also removes, net ~15-17 us/layer;
19 DSA layers => ~0.30-0.33 ms/step (~0.8-0.9% of the ~37 ms forward).
Graph capture verified: the kernel replays at 10.48 us inside
`torch.npu.NPUGraph`. Host wrapper is 754 us/call, so it must only run inside
the captured decode graph (T <= 64); prefill/mixed and T > 64 fall back to
native.

Accuracy: E4M3 + fp32 per-(token, head) descale (absmax/448, zero rows -> 1.0),
cosine 0.99967 vs native qproj at T=8/16/32/64 (E4M3 3-bit mantissa floor).
Head weight runs bf16 (checkpoint says FLOAT, max |w| error 0.17%); topk
parity check still pending.

## Integration state (not yet E2E-measured)

`DSA_IDXPRO_FUSED=1` in `vllm_ascend/attention/indexer_kpool.py`:
weights prepared at load (`_init_idxpro_fused`, 4 buckets T=16/32/48/64
prewarmed), fused branch only while `torch.npu.is_current_stream_capturing()`
with 1 <= T <= 64, native fallback intact.

Three capture/init failures were found and fixed on 2026-12-01:

1. `logger` undefined in indexer_kpool.py -> `init_logger(__name__)`
   (see integration/indexer_kpool_c1.diff).
2. Triton `prepare_nonempty_keypool_inputs` cannot lower
   `tl.load(..., other=0)` on an fp8 query (native passes bf16 there) ->
   copy through a uint8 view and view the result back
   (see integration/prepare_nonempty_keypool_inputs.c1.py).
3. CANN `PoolKeyIndexer` tiling `q_descale T1(64) != query T1(65)` (the
   nonempty adapter appends one sentinel query row) -> pad q_descale with one
   unit row inside `_pool_key_indexer_fp8`; fix applied but **not yet run**.

Also one-line runner change: `run_main_arm_a5_fusion.sh` forwards
`DSA_IDXPRO_FUSED` into the service env.

## How to run next time

```
cd /mnt/share/t00893162/10t_inference/network/stack/results/ep8_qmlap_main_20261125
set -a; . arm_env_a5/C1_idxpro.env; set +a
STAMP=C1IDX_$(date +%m%d_%H%M%S) bash run_main_arm_a5_fusion.sh Q1
```

Compare `STEP_TIMING` window medians (1 req/DP, num_tokens=8) against the
B5 R2 baseline recorded 2026-12-01: forward 37.256 ms, step 39.648 ms
(QMLAP-only baseline was 36.702 / 39.142). C1 is expected to land ~0.2-0.3 ms
below the QMLAP-only baseline.

## Files

- `source/indexer_prologue_qw.py` — probe copy (GLM geometry, MXFP4 sample,
  plan buckets limited to T<=64).
- `source/indexer_prologue_qw_e4.py` — the E4M3/NoPE port used by the model.
- `harness/` — probe/profile scripts (`profile_kernel.py` for the sample,
  `profile_e4.py` for the port, `bench_probe.py` native-vs-fused).
- `results/probe_results.json` — all measured numbers + integration attempts.
- `logs/prof_*` — profiler CSVs (kernel_details) for the numbers above.
- `integration/` — diff + full patched files + arm env.

## 2026-12-02 A5-124 E2E results (same-session, 1 req/DP, 8 tokens)

Pure-decode floor (forward min/p10 in ms) and TPOT:

| arm | TPOT | out tok/s | min | p10 |
|---|---:|---:|---:|---:|
| R1 baseline | 35.6 | 448.4 | 36.99 | 37.23 |
| QA QMLAP-only | 32.2 | 487.0 | 36.36 | 36.49 |
| R2 baseline | 33.1 | 481.0 | 36.72 | 36.96 |
| QB QMLAP+C1 | 76.7 | 305.3 | 39.21 | 39.41 |
| QC QMLAP+C1+tokenkv | 77.0 | 304.5 | 39.13 | 39.33 |
| DQB C1 repeat | 69.5 | 327.3 | 39.03 | 39.41 |
| FQ C1 gate-fix | 59.2 | 354.8 | 39.07 | 39.38 |
| C1OP C1 custom_op | 72.3 | 323.8 | 39.48 | 39.73 |

- QMLAP-only is a real, reproducible gain: a second independent pair
  (13:22 stage) gave R1 36.75/36.97 vs QA 36.06/36.23, i.e. ~0.7 ms/step
  (~1.8-2.0% of the decode step).
- C1 in-model is +2.7-3.1 ms/step in four variants; the 9.5 us kernel win is
  not realized.  Removing the `is_current_stream_capturing()` gate and wrapping
  the call in `torch.library.custom_op` changed nothing, so the loss is not a
  Python graph break.  Next: in-model profiler via the `/start_profile` HTTP
  endpoint (the launch `--profiler-config` alone records nothing).
- C2-lite (tokenkv without C1) was not measured this round.
- The live files remain in t008 (this dir is a snapshot).  Top-level scripts
  for the A5-124 runs are in `a5_stack/` (runner, stage, controller, envs,
  analysis).

## 2026-12-02 root cause of the C1 in-model loss: q quantized from the FP32 accumulator

The pool op's native reference is `npu_quant_matmul(..., output_dtype=bf16)`
followed by `npu_dynamic_quant` on that BF16 tensor (inside
`_pool_key_indexer_fp8` when `q_descale is None`).  The e4 kernel quantized its
FP32 cube accumulator directly, so every quantization boundary that the BF16
rounding would have moved ended up one E4M3 ulp away:

| parity vs native (real QMLAP qr/descale, T=32) | before | after BF16 RNE round |
|---|---|---|
| dequant q cosine | 0.999925 | **0.999997** |
| q rel error median / p99 | 0.00126 / 0.08319 | **0.00000 / 0.00000** |
| descale max abs / ratio median | 3.4e-5 / 0.999990 | **9.3e-10 / 1.000000** |

Fix: `_rope_amax` in `indexer_prologue_qw_e4.py` rounds each accumulator
register to BF16 (add 0x7FFF + mantissa LSB, mask low 16 bits = RNE) before the
absmax/quant pass and persists the rounded value for `_quant_e4m3`.

The W path needed no kernel change: the pool call already passes
`weights.to(torch.bfloat16)` (`indexer_kpool.py:1501`), and
`softmax_scale * n_head**-0.5 = 2**-6` is an exact power of two, so applying it
in the fixpipe before the cast equals the native `bf16(linear) * 2^-6`.

Parity harness: `indexer_prologue_qw_glm/harness/parity_indexer.py` (op-level)
and `parity_topk.py` (top-2100 set overlap on the real QMLAP query).

## 2026-12-02 late: acceptance collapse is NOT the fused values

Same-window .114 A/B (4 req/DP benchmark + 1 req/DP floor, all with the
BF16-rounded kernel):

| arm | acceptance median | floor min/p10 (ms) | TPOT |
|---|---:|---:|---:|
| QA2 pure QMLAP (21:37) | 5.245 | 39.32 / 39.59 | 33.4 |
| QA QMLAP (20:01) | 5.52 | 39.34 / 39.51 | 33.5 |
| PAR QMLAP+C1 (T64=0) | 2.39 | 42.02 / 42.33 | — |
| C1F QMLAP+C1 (free,T64=1) | 1.0 | 45.51 / 46.25 | 77.0 |
| **NOUT C1 kernel runs, native q/w fed to PoolKeyIndexer** | **2.37** | **42.74 / 43.38** | — |

NOUT still runs the e4 kernel every call but discards its outputs and feeds
the pool op the native `npu_quant_matmul` q + native bf16 weights.  Acceptance
and floor stay exactly at the C1 arm's numbers, so the regression is caused by
**the fused kernel's execution itself**, not by its q/descale/weights:

- In-model A/B at T=64 (real CANN op, fused inputs vs native recompute):
  `topk_diff=0/131264`, `weights_diff=0/2048` (one layer 9/2048 1-ulp).
- Standalone: `parity_graph.py` shows ~0.12% of E4M3 codes differ by 1 ulp at
  T=8/16/32 and NPUGraph capture/replay tracks new inputs exactly.
- Cost: the C1 arms add ~3-3.4 ms/step over QA at the same T bucket
  (19 calls => ~160-180 us/call vs the 9.5 us kernel), so the op is paying a
  per-call host/serialization cost in-model that also perturbs timing.

Next: kernel-level profiler arm (C1P) to count the e4 kernel in the steady
decode window and see whether it is inside the captured FULL graph or runs as
an eager host launch each step.  If it is eager, the fix is a capture-safe
launch (no per-call drain), not more numerics work.

## 2026-12-03 00:30 收口：C1 在干净节点 .180 复现为负，根因=执行组成敏感性

.180（干净节点、同会话、R1→QMLAP→C1 三臂）：

| 臂 | acceptance median | p90 | floor min/p10 (ms) | TPOT |
|---|---:|---:|---:|---:|
| R1 基线 | 5.4 | 5.85 | 39.68 / 39.78 | 33.3 |
| QMLAP | 4.3 | 7.57 | 38.95 / 39.04 | 30.9 |
| C1（fused 值，带 QDIFF/parity 探针） | 2.29 | — | 42.03 / 42.40 | — |

运行时 `QDIFF` 探针（同一调用点重算 native q，无配对缺陷）：
T=8/16/24/32/40/48/56/64 全部 bucket 的 q 码差中位 0.05–0.07%、max 0.37%，
descale 差 ≤2.9e-11，weights 差 ≤9/2048。即模型里融合 q 的数值正确。

`parity` 探针在 T=24 出现的 7–37% topk 差异为探针 pairing 缺陷伪影
（同时出现的 `weights_diff=512/768` 证明 pending 被跨调用消费），已由
QDIFF（无配对）推翻。

结合 .114 的 NOUT（kernel 跑、native 值）2.37 与 DUMMY_T（kernel 只跑
1 行）2.30：acceptance 崩塌由**e4 kernel 在 indexer 路径中的执行本身**
（kernel 集合/时序变化）触发，与数值无关；该 benchmark 的 spec-decode
acceptance 对 indexer 路径执行组成极端敏感。C1 需 bit-exact 且不改变
任何 kernel 节点，当前实现不可行，不进入 best version。
