# PoolKeyIndexer — baseline reset to 8011a1cd and remaining-gain evaluation

| item | value |
|---|---|
| date | 2026-11-19 |
| operator | `PoolKeyIndexer` (CANN ops-transformer) |
| baseline source | `8011a1cd18390e9bad9567cdb6f51d1c38f40b0a` (gitcode `cann/ops-transformer`) |
| baseline kernel | `PoolKeyIndexer_5f3cfd…o`, SHA-256 `bf50abe3…` (deployed cases vendor, byte-identical to the rebuild) |
| platform | Ascend950DT_9582, CANN 9.2.1, torch_npu 2.10.0.post7, device 4 |
| task dir | `optimize/pool_key_indexer/` |
| status | baseline established; old candidate archived; **no accepted new optimization** |

## 0. Why the baseline was reset

The earlier `3437a42c-u16` candidate was removed from `final_ops` (archived to
`optimize/pool_key_indexer/final_ops_archive_3437a42c/`). A paired A/B against
the deployed cases vendor (`8011a1cd` / `bf50abe3`) gave **1.00x**, with
**bit-identical output** on the frozen 8-token case (min 110.556 vs 110.774 µs;
p10 111.327 vs 111.275 µs; `output.pt` SHA-256 `aa6fe73b…` both). The
historical 3.41x/2.43x was parent `7c856cf6a` → `3437a42c`, already included in
the cases vendor.

`final_ops/` no longer lists PoolKeyIndexer as an optimized operator.

## 1. Exact baseline reproduction

- Fetched `8011a1cd` into `/home/y00899261/ops-transformer` (read-only fetch),
  extracted the op source to `source/baseline_8011a1cd/` (60 files, manifest
  `bceae54b…`), and checked out the **full-tree** `8011a1cd` in
  `build/ops-base8011`.
- Built with
  `bash build.sh --pkg --soc=ascend950 --ops=pool_key_indexer --vendor_name=pki_base8011 -j16`
  → exit 0. Package
  `build/ops-base8011/build/cann-ops-transformer-pki_base8011_linux-aarch64.run`,
  SHA-256 `d797185c…`; installed to
  `build/install_pkgs/pki_base8011/vendors/pki_base8011_transformer/`.
- **All five rebuilt kernel `.o` files are byte-identical to the deployed
  cases vendor:**

| kernel | SHA-256 |
|---|---|
| `070bd9f9…` (fp16) | `bd2508f6…` |
| `382d5c5c…` (bf16) | `1acf45ae…` |
| `5f3cfd46…` (fp8) | `bf50abe3…` |
| `66ba2a2e…` (fp8) | `e2ef0d5d…` |
| `b66f7f61…` (int8) | `a642158f…` |

The rebuilt `5f3cfd` kernel-meta JSON also reports `sha256 = bf50abe3…`.

Runtime A/B, deployed vs rebuilt (8 tokens, device 4, 2 rounds, 60 samples
each): min **110.876 vs 110.975 µs**, p05 111.409 vs 111.417, p10
**111.579 vs 111.716**, median 112.381 vs 112.534 — identical within 0.15%.
The baseline is therefore exact and reproducible from source.

## 2. Baseline profile (8 tokens, device 4, 5 iters)

| metric | value |
|---|---|
| Duration median | **112.757 µs** (min 110.927) |
| Block / Mix Block | 32 / 64 |
| cube utilization | **49.8%** |
| aic_mac | 0.478 |
| aic_mte2 | 0.561 |
| aic_fixpipe | 0.588 |
| aiv_scalar / aiv_vec | 0.512 / 0.517 |

The kernel is balanced across pipes; no single pipe is saturated, and the same
kernel bytes were already tested against the earlier tiling/grouping levers
(core 24, trunkLen 32768, K-reuse group-8), all rejected. Since the baseline
kernel is byte-identical to the rejected `3437a42c` kernel for this case, those
negative results carry over.

## 3. The one remaining op-level lever: compact indices (V2)

`8011a1cd` adds handwritten `aclnnPoolKeyIndexer` (V1, legacy layout) and
`aclnnPoolKeyIndexerV2` (exposes `sparse_indices_mode`: 0=legacy, 1=compact).
Compact writes the causal tail immediately after the expanded history and
leaves all `-1` at the row end — exactly the layout the model currently
produces with the Triton `_pack_indices_kernel`.

A V2-capable torch extension was built from the baseline
(`torch_extension`, entry point `cann_ops_transformer.ops`), installed isolated
at `build/pki_torch_ext_v2/`; the schema then contains
`int sparse_indices_mode=0`.

Op-level FP8 parity (`harness/compact_parity.py`,
`results/compact/parity.json`):

- **Frozen 8 tokens/request, long history:** mode0 and mode1 outputs are
  **bit-identical** (0 mismatches over `[33,2051]`).
- **1 token/request, short history (4 pools), tails 0..3:** compact output is
  **bit-identical to the `_pack_indices` reference** (0 mismatches) when
  `pool_tail` matches the positions. (With inconsistent synthetic metadata,
  e.g. `pool_tail=0` but positions indicating tail tokens, only the 3 tail
  columns differ — expected, the pack is position-driven and the op is
  `pool_tail`-driven.)
- Op timing: mode0 vs mode1 = min 111.38 vs 111.70 µs, p10 111.70 vs 112.04 µs
  — same within noise (same kernel).

Deployed `_pack_indices_kernel` cost from the DP0 trace: **3.84 µs/layer
median** (p10 3.69; 1121 calls, 19/forward). Removing it saves ≈ **73 µs per
forward**, i.e. **≈0.16% of the 45.402 ms end-to-end** on device-time basis.
Local event timing of the same Triton kernel is ~56 µs because it includes the
host launch gap; the trace kernel duration is 3.5–4.4 µs.

Integration requirements:

1. Install the V2-capable `cann_ops_transformer` extension (built from
   `8011a1cd`) in the runtime; the shared CANN 9.2.1 package schema lacks
   `sparse_indices_mode`.
2. Patch `vllm_ascend/ops/cann_keypool.py` to pass
   `sparse_indices_mode=1`, and `vllm_ascend/attention/indexer_kpool.py` to
   return the compact op output directly, skipping `_pack_keypool_indices`.
3. The TP row-shard path (`_exchange_row_shard_topk`) expects the packed
   buffer; the compact path must either write into the shard slice or be
   limited to the non-sharded path. This is the main integration risk.
4. Full model precision/E2E must be run on the cluster; **NOT_RUN** here.

## 4. Conclusion

- The latest baseline is reproduced exactly (source, all five kernel hashes,
  timing) and is now the zero point for any further PoolKeyIndexer work.
- Relative to that baseline, the old `3437a42c` candidate has no gain; the
  kernel is balanced and the previously tested tiling/grouping levers remain
  negative.
- The only remaining PoolKeyIndexer lever is compact indices, worth ~3.8 µs per
  layer (≈0.16% E2E device time) with a nontrivial model/extension integration.
- Higher-value DSA work is outside this operator: KeyPool tail fusion and the
  KeyPool op output extension (~22–25 µs/layer potential), and KQSFAV
  follow-ups.

Evidence: `optimize/pool_key_indexer/results/ab_rebuilt/`,
`results/compact/`, `results/profile_base8011_deployed/`,
`logs/build_base8011.log`, `kernels_update.md`.
