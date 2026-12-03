# KvQuantSparseFlashAttentionVllm — optimal version (`fp8-quadmerge-v1`)

This directory holds the **current best implementation** of the A5
`KvQuantSparseFlashAttentionVllm` operator on the real GLM-10T decode case
(`ops/cases/kv_quant_sparse_flash_attention_vllm_4req/dp0_call0.pt`). It is the
FP8 precompute path plus a **quad-row DMA merge**: one `DataCopyPad(
blockCount=4)` for each contiguous run of four physical KV rows.

> **Replacement status (2026-11-26).** Op-level precision, paired same-device
> kernel timing and the full KQSFAV test file pass. **Independent verification,
> full-model E2E and full regression are NOT_RUN.** The previous
> `fp8-fullchunk-fastpath-v1` was withdrawn after an E2E regression and stays
> archived at
> `../../kv_quant_sparse_flash_attention_vllm/final_ops_archive_fp8fullchunk/`.
> If the E2E fails, fall back to the reference KQSFAV kernel (`325a0bec…`) or to
> pair-merge (`39139077…`, `network/stack/pure_ops/kqsfa_pairmerge`).

| field | value |
|---|---|
| version | `fp8-quadmerge-v1` (2026-11-26) |
| platform | Ascend950DT, CANN 9.2.1, torch_npu 2.10.0.post7 (node .192, `dsa_ops:e2e`) |
| primary kernel | `KvQuantSparseFlashAttentionVllm_864730273c….o` sha256 `e02f712d…` |
| tiling | `vendor/.../op_tiling/liboptiling.so` sha256 `0bb1c87e…` (unchanged vs pair/precompute) |
| paired result | reference `325a0bec` **83.151 µs** → pair-merge `39139077` 68.570 → **quad `e02f712d` 60.754 µs** (**1.369×** ref, 1.114× pair) |
| pipe at quad | AIV scalar 0.813, AIV MTE2 0.610, AIV vec 0.456, AIC MAC 0.372 |
| precision | real-dump output **bit-exact** vs reference (0 / 1,048,576) |
| kernel tests | 44 passed / 34 skipped / 0 failed |
| independent verification | **NOT_RUN** |
| full model E2E / regression | **NOT_RUN** |

## What changed vs the reference / pair-merge

`ops/cases` 的真实 dump 里 PoolKeyIndexer topk = **512 pool × 4 连续 token**，
99.85% 的有效行是**恰好 4 行**的连续物理段（只有 7 个 1–3 行的尾巴段，没有 ≥5 行）。
pair-merge 只把 2 行合并成一次 `DataCopyPad(blockCount=2)`，还剩一半 DMA issue；
quad-merge 在 `IS_VEC_S2PHYADDR` 分支里多 look-ahead 一对：

1. 新增 `CopyInKvSparse4()`：当 4 个预计算物理地址连续且单调时，发一次
   `DataCopyPad(blockCount=4, srcStride=0)`；
2. `ProcessSparseKv` 优先走 4 行路径，非连续段回退到 pair/single 路径；
3. **op_host / tiling 不变**（tiling key、host tiling 库字节相同）。

收益来自 DMA issue 数减半：AIV scalar 从 pair 的 0.735 降到 0.610（绝对值 ~49 µs 不变），
AIV MTE2 绝对从 47.5 → 37.1 µs；kernel 现在是 scalar-bound（~49 µs AIV scalar）。

## Contents

```
source/kv_quant_sparse_flash_attention_vllm/   full op source (quad-merge v2)
source/CHANGES.diff                            v1→v2 diff (CopyInKvSparse4 + look-ahead)
artifact/ascend950/kv_quant_sparse_flash_attention_vllm/  6 kernel variants (.o + .json)
artifact/KERNEL_SHA256                         kernel / tiling identities
vendor/custom_transformer/                     extracted single-op OPP vendor (23 MB)
evidence/replay_20261124/                       quad arm replay summary + kernel_details
evidence/precision/                             out_ref.pt / out_quad.pt (bit-exact)
evidence/tests/                                 reference KQSFAV test file (44P/34S)
evidence/EVIDENCE.md                            paired table, pipe, journal excerpt, caveats
integration/README.md                           how to merge into the 27-op full vendor
install.sh, build.sh, VERSION.json, SHA256SUMS
```

## Install / build

```bash
./install.sh --check
./install.sh [--target DIR]        # installs <target>/vendors/custom_transformer
```

`install.sh` copies the extracted vendor and prints:

```bash
export ASCEND_CUSTOM_OPP_PATH=<target>/vendors/custom_transformer:$ASCEND_CUSTOM_OPP_PATH
export LD_LIBRARY_PATH=<target>/vendors/custom_transformer/op_api/lib:$LD_LIBRARY_PATH
```

This is a **single-operator vendor**. For a full-model E2E arm use the 27-op
drop-in `network/stack/pure_ops/kqsfa_quadmerge_full/vendors/custom_transformer`
(the two builds differ only in the KQSFAV kernel `sha256`); a helper is in
`integration/README.md`. The reference run also used the vllm-ascend csrc OPP
loader, so a partial vendor can make CANN look for other custom ops — use the
full vendor for serving.

Rebuild from source:

```bash
VLLM_ASCEND_CSRC_ROOT=/path/to/vllm-ascend/csrc ./build.sh --check
VLLM_ASCEND_CSRC_ROOT=/path/to/vllm-ascend/csrc ./build.sh [--jobs N]
```

The build lands in `csrc/build_out/cann-ops-transformer-custom_linux-aarch64.run`;
expected kernel content sha256 is `e02f712d…` and tiling `0bb1c87e…`.

## Verification basis and caveats

- Case: `ops/cases/kv_quant_sparse_flash_attention_vllm_4req/dp0_call0.pt`
  (real 4-request steady-state dump; 8-token warmup case is the other dump).
- Paired cold-cache replay on the same node/device (40 KV copies, 5 profiled
  calls): reference 83.151 → pair 68.570 → quad 60.754 µs; quad min 59.745,
  max 65.666. Device-event timing is host/launch-noisy (121.07 µs median) and
  is not used for the ratio.
- Output `[32,64,512]` BF16 is bit-exact against the reference on the real dump.
- Full KQSFAV test file with the quad vendor prepended: 44 passed / 34 skipped.
- **Independent non-author verification: NOT_RUN.** **Full model E2E and full
  regression: NOT_RUN.** The 2026-11-24 R1→quad→R2 attempt aborted before R1
  because the shared venv was missing `orjson`; that is an environment failure,
  not a kernel result. Treat the E2E gain as unmeasured.
- Do not compare the file name `864730273c….o` alone: the reference build uses
  the same file name with content sha `69eea9a6…`; quad is `e02f712d…`.
- Remaining structural headroom: FP8 cube matmul with per-128-tile scale
  accumulation (journal estimate ~1.4× further, gather floor ~35 µs).

## Provenance

- Task `kv_quant_sparse_flash_attention_vllm`, lifecycle 3 (owner-authorized),
  trial `trial/fp8_precompute_pairmerge_v2`, journal
  `../../kv_quant_sparse_flash_attention_vllm/kernels_update.md` (2026-11-24).
- Results: `results/realcase/replay_quadmerge_20261124/`,
  `results/realcase/quad_precision/` (copied under `evidence/`).
- Pair-merge fallback vendor: `network/stack/pure_ops/kqsfa_pairmerge/vendors/custom_transformer`.
- Full 27-op drop-in: `network/stack/pure_ops/kqsfa_quadmerge_full/vendors/custom_transformer`.
- Withdrawn fullchunk version: `../../kv_quant_sparse_flash_attention_vllm/final_ops_archive_fp8fullchunk/`.
