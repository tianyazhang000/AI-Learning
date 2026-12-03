# C1 — fused indexer query prologue for GLM-5.3 (design note)

Target: fold the three DSA indexer-query ops of `Glm5NextKPoolIndexerBackend`
into one kernel, using the upstream CANNBot-DSL sample `indexer_prologue_qw`
(2708 lines) as the base.

## Current native path (per DSA layer, T≈32, from dp0 trace)

| op | kernel | avg µs |
| --- | --- | --- |
| qproj `qr @ wq_b` | QuantBatchMatmulV3 (MXFP8, E8M0 paired) | 12.77 |
| head `hidden @ wh` | MatMulV3 (FP32 weights) | ~7.0 |
| query quantize | DynamicQuantV2 (E4M3 + fp32 per-(token,head)) | 5.23 |
| layout glue | TensorMove / ConcatD | ~4.4 |
| **total** | | **~29** |

Fused target: ~8–10 µs/layer → save ~20 µs/layer ≈ 0.38 ms/step at 19 DSA
layers.  (v4.1 reference: 24.7 → 7.2 µs at T=5, +3.0% D throughput.)

## GLM geometry vs the sample's frozen case

| axis | sample | GLM |
| --- | --- | --- |
| dim (hidden) | 5120 | 6144 |
| q_lora (qr) | 1280 | 2048 |
| N heads | 32 | 32 |
| D head dim | 128 | 128 |
| Dr rope | 64 | **0** (`qk_rope_head_dim=0`, KPool asserts NoPE) |
| q output | MXFP4 packed + E8M0 group scale | **E4M3 + fp32 per-(token,head)** |
| weight `ww` | BF16 | currently FP32 (`_head_weight_f32`) |

## Kernel changes

1. `Plan` already takes (dim, q_lora, n_heads, d, dr); only the frozen
   constants (`FROZEN_DIM/Q_LORA/DR`) need the GLM values.  K tiling:
   q_lora 2048 / 16 K-slices = 128 per slice — same shape class as 1280.
2. `VectorQ._rope_amax` → drop the RoPE block (dr=0) and reduce the four
   per-32-group maxima of each 128-wide head row to one row max.
3. `_e8m0_scales` → replace with fp32 `scale = max(amax / QUANT_MAX, MIN)`,
   written to an F32 [rows, N] descale buffer.  QUANT_MAX must match
   `torch_npu.npu_dynamic_quant` E4M3 semantics (measure once on device).
4. `_pack_e2m1` → clamp to ±448 and `vcast` to `float8_e4m3fn` (RN), store
   128 bytes/row.  `_quantize_cast` in `quant_mla_prolog.py` is the
   reference for the cast idiom.
5. Host: drop `rope_sin/cos` and the LUT; allocate q (T,N,D) fp8 and
   descale_q (T,N) fp32; `w` stays (T,N) fp32.
6. `_arg_specs`: q spec `(rows, n_heads*d)` fp8/u8; dsc `(rows, n_heads)` F32.

## Integration

In `indexer_kpool.py::Glm5NextKPoolIndexerBackend.forward`, when
`DSA_IDXPRO_FUSED=1` and `q_c` is the QMLAP tuple:

```python
q_fp8, q_descale, weights = indexer_prologue_qw_glm(
    hidden, qr_fp8, wq_b_nz, head_w_bf16, qr_scale, wq_b_scale,
    softmax_scale=self.softmax_scale * self.n_head**-0.5)
```

then pass `query=q_fp8, q_descale=q_descale` straight to
`pool_key_indexer` (skip `npu_dynamic_quant`).  Fallback to the native path on
any failure keeps the serving stack safe.

## Validation plan

1. Op probe (`harness/bench_probe.py`): native three-op vs sample kernel at
   T=8/32/128 on one NPU.  Sample runs with Dr=64 identity RoPE (conservative).
2. After the E4M3/NoPE port: parity vs native on a frozen case
   (`harness/` harness of `optimize/dsa_c2_fusion`): q fp8/dscale within one
   E4M3 ulp per value; pool_key_indexer indices identical or ≤1 element diff.
3. Model A/B: FULLGRAPH R1/Q1/R2 with `DSA_IDXPRO_FUSED=1`, step timing on.

## 2026-12-01 late update — E4M3 port works, kernel times measured

The E4M3/NoPE port was implemented as `source/indexer_prologue_qw_e4.py`
(geometry 6144/2048/32/128, Dr=64 identity RoPE kept as a placeholder).
`VectorQ` now computes one fp32 scale per head row (`absmax/448`, zero rows ->
1.0) and casts to E4M3 with `vcast(RN)`, writing 128 bytes/row plus an fp32
`(T, N)` descale.

Measured on A5-124 device 4 with the CANN profiler (kernel Duration, median of
5 calls):

| T | fused e4 kernel | native qproj | native head | native quant | native 3-op |
|---|---|---|---|---|---|
| 8 | 9.51 | 6.80 | 7.39 | 4.07 | 18.26 |
| 32 | 10.64 | 7.36 | 8.00 | 3.89 | 19.25 |

Accuracy vs the native `npu_quant_matmul` output: cosine 0.99967 at T=8/16/32/64
(E4M3 3-mantissa-bit floor; a pure-torch emulation of per-row E4M3 quant gives
the same 3.0% max error against the bf16 reference).

Graph capture: one fused call inside `torch.npu.NPUGraph` replays as
`IndexerPrologueQwKernel` at 10.48 us — the host wrapper only runs at capture.

Host wrapper cost is 754 us/call in eager (per-call plan + allocations), so the
model integration must gate it to the captured decode graph (`T <= 64`), with
the native path for prefill/mixed and T>64.

Integration was added to `vllm_ascend/attention/indexer_kpool.py` behind
`DSA_IDXPRO_FUSED=1` (weights prepared at load, four decode buckets prewarmed,
fused branch only while `torch.npu.is_current_stream_capturing()`), with the
native fallback intact.

## Integration run log (2026-12-01 night)

Three attempts inside the A5-124 reservation, each with a concrete failure:

1. `NameError: logger is not defined` in `_init_idxpro_fused` (the module had no
   logger). Fixed with `init_logger(__name__)`.
2. Prewarm OK (152 lines), capture failed at 75%: the Triton
   `prepare_nonempty_keypool_inputs` cannot lower `tl.load(..., other=0)` on an
   fp8 pointer. Native passes it a bf16 query (the quantize happens inside the
   partial); the fused path passes fp8. Fixed host-side by copying through a
   `uint8` view and viewing back.
3. Prewarm OK, capture failed at 75%:
   `q_descale T1(64) must match query T1(65)` — the nonempty adapter appends a
   sentinel query row, and the fused path's own descale has only T rows.
   **Next fix:** in `_pool_key_indexer_fp8`, when `q_descale` is provided, pad it
   with one row of 1.0 (`torch.cat([q_descale, ones_like(q_descale[:1])], 0)`)
   before the CANN call. Not yet tested.

## 2026-12-02 10:14-10:24 — .184 (old cluster, dsa_ops tree) C1 arm

Ran from /mnt/share/dsa_ops on node 141.62.17.184 (container dsa_ops_ep8_184,
runner run_main_arm_any.sh, env arm_env/C1_idxpro.env, STAMP C1IDX184_1202_101130):

- prewarm OK at 10:16:34 (8 workers x 19 layers, "DSA_IDXPRO_FUSED prepared").
- 32/32 FULL graphs captured (100%) — the previous two failures (Triton fp8
  pad cast at 75%, and CANN PoolKeyIndexer "q_descale T1(64) != query T1(65)")
  are fixed.
- health OK 10:23:21; stopped by request at 10:24:55 during the warmup benchmark,
  so no measured TPOT / step timing for C1 yet.
- Evidence copied to results/ep8_qmlap_main_20261125/C1_184_20261202/.

## 2026-12-02 A5-124 E2E result — C1 is negative in-model

Same-session, 1 req/DP, 8 tokens, FULL_DECODE_ONLY (step-timing pure-decode floor):

| arm | TPOT | out tok/s | forward min | p10 | tail |
|---|---:|---:|---:|---:|---:|
| R1 baseline | 35.6 | 448.4 | 36.99 | 37.23 | 37.65 |
| QA QMLAP-only | 32.2 | 487.0 | 36.36 | 36.49 | 36.75 |
| R2 baseline | 33.1 | 481.0 | 36.72 | 36.96 | 37.17 |
| QB QMLAP+C1 (orig) | 76.7 | 305.3 | 39.21 | 39.41 | 43.25 |
| QC QMLAP+C1+tokenkv | 77.0 | 304.5 | 39.13 | 39.33 | 43.61 |
| DQB C1 repeat | 69.5 | 327.3 | 39.03 | 39.41 | - |
| FQ C1, gate fix (no is_current_stream_capturing) | 59.2 | 354.8 | 39.07 | 39.38 | 45.57 |
| C1OP C1, torch.library.custom_op | 72.3 | 323.8 | 39.48 | 39.73 | 42.92 |

Conclusions:
- QMLAP-only is a real gain: floor 36.36 vs 36.72-36.99 baselines (~0.4-0.6 ms/step).
- C1's E2E is +2.7-3.1 ms/step in four different integration variants.  The
  fused kernel is 9.5 us standalone, so the loss is not the kernel's own
  duration and not the Python graph break (removing the capturing gate and
  registering an opaque custom op changed nothing).  The per-step overhead is
  device-side or structural and needs an in-model profiler capture
  (`/start_profile` API; the launch `--profiler-config` alone records nothing).
- C2-lite alone (tokenkv, no C1) was not measured this round (arm killed to
  prioritize the C1 fix).
