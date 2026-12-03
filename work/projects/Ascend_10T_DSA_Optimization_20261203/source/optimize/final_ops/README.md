# final_ops — optimal operator versions

One directory per operator, containing the **current best verified
implementation**. When a better implementation is found, replace the operator
directory's payload in place; the task histories keep the old evidence.

## Operators

| operator | version | kernel SHA-256 | paired result | verification |
|---|---|---|---|---|
| `KeyPool` | `token-kv-v1` | `b9314685...` (BF16) / `18e69803...` (FP16); tiling `8c48bb19...` (same core6) | core6 16.368 → **17.95 µs** op (+1.58 store; independent 18.114); removes the model tail Gather+2×MatMulV3 (≈18.05 µs/layer) → net ≈**16.5 µs/layer**, 19 layers ≈0.31 ms/forward (≈0.69% E2E estimate) | aligned/unaligned pooled & state bit-exact, Gate bit-exact, K ≤1 BF16 ulp; independent `verified`; **full model E2E/regression NOT_RUN** |
| `KeyPool tail fusion` (vllm-side companion) | `triton-tail-v1` | — (Triton kernel) | kernel 25.73 → **22.59 µs** (1.14x); event p10 86.4 → **57.5 µs** (1.50x) | key/gate PASS; integrated module-level; full E2E **NOT_RUN**. Superseded for the model path by the KeyPool `token_kv` candidate; kept as fallback |
| `quant_mla_prolog` | `cannbotdsl-34cc00f-mxfp8-c8-v1` | n/a: CANNBot-DSL AOT (`QuantMlaPrologKernel`, 32 AIC / 64 AIV) | fused MLA prolog **31.5–31.9 µs** vs same-device decomposed **66.51 µs** (2.06–2.11x); trace chain 83.27 µs | upstream CPU golden PASS (Q/QR/cache/acceptance); reference implementation, not integrated; independent **NOT_RUN** |
| `KvQuantSparseFlashAttentionVllm` | `fp8-quadmerge-v1` | `e02f712d...` (`KvQuantSparseFlashAttentionVllm_864730273c...o`); tiling `0bb1c87e...` (unchanged) | real 4-request dump: reference 83.151 → pair-merge 68.570 → **quad 60.754 µs** (1.369× ref, 1.114× pair); output bit-exact | full KQSFAV test file 44 passed / 34 skipped; **independent verification + full E2E/regression NOT_RUN** |

`KvQuantSparseFlashAttentionVllm` now has an entry: **`fp8-quadmerge-v1`**
(2026-11-26; op-level verified on the real 4-request dump, independent
verification and full E2E NOT_RUN). The entry ships a single-op vendor
(`vendor/custom_transformer`); for a serving arm use the 27-op drop-in
`network/stack/pure_ops/kqsfa_quadmerge_full/vendors/custom_transformer`. Its
previous `fp8-fullchunk-fastpath-v1` was withdrawn and archived to
`../kv_quant_sparse_flash_attention_vllm/final_ops_archive_fp8fullchunk/`
after the full-model E2E showed a regression: the full optimized vendor
(KQSFAV 84.63 → **101.96 µs, +20.5%**; 41-op 515.80 → 532.41 µs, +3.22%).
The op-level 1.07x/≈1.51x was measured on a same-shape **synthetic** case
(`block_table = arange`, independent random indices), whose pipe mix is
scalar-bound (AIV scalar 0.916 / MTE2 0.651) while the real trace is
MTE2-bound (0.839 / 0.784). The reference KQSFAV kernel (`325a0bec…`) is the
real-workload baseline. The new faithful-case cycle produced `fp8-quadmerge-v1`
(entry above): real-dump paired replay 83.151 → 60.754 µs with bit-exact
output; full E2E and independent verification remain NOT_RUN. Journal:
`../kv_quant_sparse_flash_attention_vllm/kernels_update.md`.

`PoolKeyIndexer` is intentionally absent. Its `3437a42c-u16` candidate was
**archived** to `../pool_key_indexer/final_ops_archive_3437a42c/` after a paired
same-device A/B showed **1.00x and bit-identical output** against the deployed
cases vendor (`8011a1cd` / kernel `bf50abe3…`, 8 tokens: 110.556 vs 110.774 µs
min, p10 111.327 vs 111.275 µs). The latest deployed source `8011a1cd` is now
the baseline for new work; no accepted optimization exists yet.

## Layout

Every operator directory follows the same contract; the payload layout depends
on how the operator is delivered:

```
final_ops/
  README.md
  <operator>/
    README.md                  summary, usage, replacement procedure, caveats
    VERSION.json               identity, platform, metrics, provenance
    SHA256SUMS                 manifest of every file in the directory
    install.sh                 install/overlay the vendor (per-op target)
    build.sh                   rebuild from source (per-op repo root)
    source/                    full operator source tree
    artifact/ascend950/        built kernel variants (.o + .json)
    vendor/                    extracted/installable custom OPP vendor
    evidence/                  precision/profile/verification/regression/diffs
```

- `key_pool` is a CANN ops-transformer op: `install.sh` installs the `.run`
  package to `<target>/vendors/<vendor>/`; source the generated
  `bin/set_env.bash` to put the vendor before the built-in op.
- `quant_mla_prolog` is a CANNBot-DSL **reference** operator: `source/` is one
  Python DSL file + its CPU golden/test; `build.sh` compiles/runs it through the
  matching DSL (no OPP vendor, no standalone `.o` in the payload). It requires
  `CANN_DSL_ROOT` (default `/mnt/share/y00882530/pr-maintainer-20261114/dsl080`).

## Quick use

```bash
cd final_ops/key_pool
./install.sh --check
./install.sh
OPS_TRANSFORMER_ROOT=/path/to/ops-transformer ./build.sh --check

cd ../quant_mla_prolog
./install.sh --check
CANN_DSL_ROOT=/path/to/dsl080 ./build.sh --check
ASCEND_RT_VISIBLE_DEVICES=4 CANN_DSL_ROOT=/path/to/dsl080 ./build.sh
```

`install.sh` verifies `SHA256SUMS` before installing and prints the vendor
`set_env.bash`. `build.sh` verifies the manifest, copies the source into the
operator repo, rebuilds, and prints the produced kernel identities; the
operator-specific README states whether kernel bytes or only the kernel-meta
key set must be reproduced.

## Replacement rules

- A replacement is allowed only after its own full precision run, paired
  same-device performance measurement, full regression, and fresh independent
  verification.
- Replace the payload in place; update `VERSION.json`, `README.md`,
  `artifact/KERNEL_SHA256`, and regenerate `SHA256SUMS`.
- Do not mix measurements from different devices or runs into one speedup.
  Record the paired baseline in `VERSION.json`.
- Old evidence stays in the task directory (`trial/`, `results/`,
  `kernels_update.md`); do not delete it.

## Provenance

- `KvQuantSparseFlashAttentionVllm`: current entry `fp8-quadmerge-v1`
  (2026-11-26), task `../kv_quant_sparse_flash_attention_vllm` lifecycle 3,
  trial `trial/fp8_precompute_pairmerge_v2`, journal
  `../kv_quant_sparse_flash_attention_vllm/kernels_update.md`; full 27-op E2E
  vendor
  `../../network/stack/pure_ops/kqsfa_quadmerge_full/vendors/custom_transformer`.
  The previous `fp8-fullchunk-fastpath-v1` is archived at
  `../kv_quant_sparse_flash_attention_vllm/final_ops_archive_fp8fullchunk/`
  after the real-workload E2E regression (KQSFAV 84.63 → 101.96 µs, +20.5%;
  41-op 515.80 → 532.41 µs, +3.22%). The reference kernel (`325a0bec…`) remains
  the real-workload baseline.
- `PoolKeyIndexer` (**no optimized entry**): the `3437a42c-u16` candidate is
  archived at `../pool_key_indexer/final_ops_archive_3437a42c/`; its paired A/B
  vs the deployed cases vendor (`8011a1cd` / `bf50abe3…`) was 1.00x with
  bit-identical output (8 tokens, device 4). New work starts from the
  `8011a1cd` baseline; see `../pool_key_indexer/kernels_update.md` and
  `../../report/dsa/pool_key_indexer/2026-11-19_3437a42c/REPORT.md` §0.6.
- `KeyPool`: task `kp_a5_20261119` / run `run1`, supplied source `7c856cf6a`
  plus `SMALL_INPUT_CORE_LIMIT 8->6`, journal
  `../key_pool/kernels_update.md`, report
  `../../report/dsa/key_pool/2026-11-19_keypool_core_sweep/REPORT.md`.
- `KeyPool tail fusion`: task `key_pool_tail_fusion` (2026-11-19), Triton
  `triton-tail-v1`, report
  `../../report/dsa/key_pool_tail_fusion/2026-11-19_triton_v1/REPORT.md`; the
  two duplicate projections remain, so the full ~25 µs/layer needs the KeyPool
  op output extension.
- `quant_mla_prolog`: upstream `cannbot-dsl` commit `34cc00f`, benchmark task
  `../fusion_mla_prolog/`, report
  `../../report/dsa/mla_prolog_fusion_benchmark_20261119.md`.
