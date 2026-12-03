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
