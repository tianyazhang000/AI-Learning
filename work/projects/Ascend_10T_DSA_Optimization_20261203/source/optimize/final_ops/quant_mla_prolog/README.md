# quant_mla_prolog — verified fused MLA prolog

This directory records a **verified reference implementation** of the fused MLA
prolog from CANNBot-DSL on the GLM-10T DP0 trace shape. It is not a vllm-ascend
integration yet; it is the operator-level source, configuration, precision
evidence and same-device performance measurement that the integration can start
from.

| field | value |
|---|---|
| version | `cannbotdsl-34cc00f-mxfp8-c8-v1` (2026-11-19) |
| upstream | `https://gitcode.com/cann/cannbot-dsl.git`, commit `34cc00f3e40bf6d16419f445f6bb8a80b6670082` |
| operator source | `source/quant_mla_prolog.py` (9138 lines, SHA-256 `ab0876c2…`) |
| CPU golden / tests | `source/test_quant_mla_prolog.py` (SHA-256 `3c064f03…`) |
| DSL runtime used | CANNBot-DSL 0.8.0 dev tree `/mnt/share/y00882530/pr-maintainer-20261114/dsl080` |
| kernel | `QuantMlaPrologKernel`, Block 32 / Mix 64, one MIX kernel per call |
| precision | **PASS** against the upstream CPU golden (Q/QR/cache/acceptance checks) |
| performance | **31.5–31.9 µs** (64-block) / **32.33 µs** (22820-block); same-device baseline 66.51 µs → **2.06–2.11x** |

## What it fuses

The trace's MLA prolog chain (#-29..-19, 11 kernels, 83.27 µs in the captured
environment):

```
q_a+kv_a QbMM -> Slice q_c/kv -> RMSNorm q_c -> MX quant q_c -> q_b QbMM
-> W_KB absorption -> RMSNorm kv -> block quant kv -> pack 528B -> scatter cache
```

becomes **one mixed AIC/AIV kernel**: Q projection, KV projection, RMSNorm,
MXFP8/block quantization, Q up-projection, W_KB absorption, KV cache packing and
in-place scatter, plus the QR output for the Indexer.

## Configuration match with the trace

| trace requirement | fused operator support | match |
|---|---|:---:|
| MXFP8 E4M3 + E8M0 input/weights | MXFP8 E4M3 + E8M0 | yes |
| `qkv_quant_mode=1`: Q BF16, KV nope FP8 E4M3 group128, KR BF16 | same definition | yes |
| PA_BSND, Dr=0, 528 B/slot | PA_BSND, Dr=0 → 528 B | yes |
| NoPE (Dr=0) | `(Dn,Dr)=(256,0)` + `RopeMode.NONE` | yes |
| dim 6144, q_lora 2048, kv_lora 512, N 64 | 6144 / 2048 / 512 / N 1–128 | yes |
| three FP8 NZ projection weights + BF16 WKB | three weights ND or real NZ + WKB ND BF16 | yes |
| **Indexer consumes BF16 q_c (QR)** | **QR output is quantized E4M3 + E8M0 descale** | **no** |

The QR mismatch is the only gap: either adapt the Indexer q projection to the
quantized QR (`samples/attention/indexer_prologue_qw/` in the same repo, with
its fixed geometry adapted from 5120/1280/Dr64 to 6144/2048/Dr0), or use the
BF16-weight variant `mla_prolog`/`mla_prolog_v4`, whose QR is BF16.

## Measured result

| item | value |
|---|---:|
| fused kernel, 64-block cache | 31.862 µs median (31.283–32.179) |
| fused kernel, 22820-block trace cache | 32.332 µs median (32.096–32.814) |
| same-device decomposed baseline (11 kernels) | 66.510 µs |
| **same-session speedup** | **2.06–2.11x** |
| trace chain #-29..-19 (captured environment) | 83.27 µs (cross-env ratio 2.57–2.64x) |
| projection: savings per layer / 19 layers | 34.2–42.8 µs / 0.65–0.82 ms |
| end-to-end (19 layers, 45.402 ms) | 1.4–1.8% |

Baseline breakdown per call: QbMM×2 26.96, RMSNorm×2 10.43, W_KB absorption
7.23, Slice×2 5.34, DynamicBlockQuant 5.93, DynamicMxQuant 4.11, ConcatD 3.21,
ScatterPaCache 3.31 µs. The baseline is a same-device reconstruction using
vllm-ascend's MXFP8 `npu_quant_matmul` and `torch_npu.npu_transpose_batchmatmul`
on the same shapes/quant modes; the trace's exact binary was not replayed.

## Contents

```
source/quant_mla_prolog.py          operator implementation (upstream, verbatim)
source/README.md                    upstream operator specification
source/test_quant_mla_prolog.py     upstream CPU golden and tests
source/SOURCE.md                    repo/commit/DSL/symbol provenance
artifact/KERNEL_IDENTITY            kernel name, block/mix, compile and timing identity
evidence/precision_profile_64block.json    precision PASS + 64-block profiler rows
evidence/profile_22820block.json           22820-block profiler rows
evidence/baseline_summary.json             same-device decomposed baseline
evidence/mla_prolog_fusion_benchmark_20261119.md   full benchmark report
evidence/harness/run_qmlap.py       reproduction harness (fused op)
evidence/harness/run_baseline.py    reproduction harness (decomposed baseline)
VERSION.json                        machine-readable identity, config, metrics, provenance
SHA256SUMS                          manifest of every file in this directory
install.sh                          copy the operator source to a target and print PYTHONPATH
build.sh                            verify the source/DSL and compile+run the trace case
```

## Install

```bash
./install.sh --check          # verify manifest, print target and DSL requirement
./install.sh                  # copy to ./install
# or: ./install.sh --target /path/for/quant_mla_prolog
```

Then run with the matching DSL:

```bash
export PYTHONPATH=/path/for/quant_mla_prolog:$CANN_DSL_ROOT
```

`CANN_DSL_ROOT` defaults to
`/mnt/share/y00882530/pr-maintainer-20261114/dsl080` (0.8.0 dev, has
`cannbotdsl.tensor.reinterpret`). The released `cannbot_dsl-0.8.2` wheel lacks
that symbol; the sample does not import with it.

## Build / verify

```bash
./build.sh --check            # manifest + source/DSL import check
ASCEND_RT_VISIBLE_DEVICES=4 ./build.sh
```

`build.sh` runs the fused operator on the exact trace shape with the upstream
CPU golden, verifies `precision_pass`, and prints the kernel identity/compile
time. The AOT compile happens on the first call (~8.7 s in the recorded run);
there is no standalone `.o` in this directory.

## Replacing this entry

Only after a new candidate has its own full precision, paired same-device
performance and a fresh independent verification: replace `source/`, `artifact/`
and `evidence/`, update `VERSION.json`/`README.md`, regenerate `SHA256SUMS`, then
run `./install.sh --check` and `./build.sh`.

## Caveats

- Reference/benchmark entry, not a deployable vllm-ascend operator: model-side
  weight organization, call-site replacement, graph/stream adaptation and full
  GLM-5.3 precision regression are not done.
- The baseline is a same-device reconstruction; the same-session ratio is the
  valid claim. The trace's 83.27 µs is a cross-environment reference.
- Inputs/weights are the upstream test harness's random tensors at the trace
  shape; precision is against the operator's CPU golden, not the model output.
- The 22820-block run was timed only; precision PASS is from the 64-block run.
- The fused operator covers #-29..-19; the input RMSNorm+MX quant
  (#-31/#-30) and the Indexer q/head/KeyPool chains are outside it.

Provenance: task `/mnt/share/dsa_ops/10t_inference/optimize/fusion_mla_prolog`,
report `report/dsa/mla_prolog_fusion_benchmark_20261119.md`.
