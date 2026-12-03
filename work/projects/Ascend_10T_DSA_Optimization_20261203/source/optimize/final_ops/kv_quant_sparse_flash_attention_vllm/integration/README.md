# KQSFAV fp8-quadmerge-v1 — full-model integration

`vendor/custom_transformer` in this directory is a **single-operator** vendor
(KQSFAV only). Serving needs the other custom ops, so use the 27-op drop-in:

```
/mnt/share/t00893162/10t_inference/network/stack/pure_ops/kqsfa_quadmerge_full/vendors/custom_transformer
```

That tree is the validated pair-merge full vendor with the quad KQSFAV kernel
merged in (KQSFAV kernel `864730273c….o` content `e02f712d…`; all other 26 ops
byte-identical to the reference vendor).

## Merge procedure (reproduce)

```bash
QUAD=network/stack/pure_ops/kqsfa_quadmerge/vendors/custom_transformer
FULL=network/stack/pure_ops/kqsfa_quadmerge_full/vendors/custom_transformer
K=kernel/ascend950/kv_quant_sparse_flash_attention_vllm

cp -a "$QUAD/op_impl/ai_core/tbe/kernel/ascend950/kv_quant_sparse_flash_attention_vllm/." \
      "$FULL/op_impl/ai_core/tbe/$K/"
# sanity: only the KQSFAV .o/.json differs; host tiling stays 0bb1c87e...
sha256sum "$FULL/op_impl/ai_core/tbe/$K/KvQuantSparseFlashAttentionVllm_864730273c….o"
```

## Env / launch

```bash
source <vllm-ascend-env>
export ASCEND_CUSTOM_OPP_PATH=$FULL:$ASCEND_CUSTOM_OPP_PATH
export LD_LIBRARY_PATH=$FULL/op_api/lib:$LD_LIBRARY_PATH
```

The full vendor's own `bin/set_env.bash` currently contains stale `dsa_ops`
paths; override the two variables above rather than sourcing it on this tree.

## E2E status

**NOT_RUN.** The planned R1 → quad → R2 window A/B
(`network/stack/results/ep8_quad_20261124/`) aborted before R1 because the
shared venv lacked `orjson`. Before promoting this vendor into a serving arm:

1. fix the venv (`venv-e2e/bin/pip install orjson`);
2. run R1 → quad → R2 on the same node/session;
3. judge on the 41-op window (expected ~−7.8 µs/layer vs reference,
   ~−0.15 ms/forward over 19 layers) and confirm no main-model regression;
4. only then update this `final_ops` entry's status / E2E evidence.

Fallback if the E2E regresses: the reference KQSFAV kernel (`325a0bec…`) or
pair-merge (`39139077…`, `network/stack/pure_ops/kqsfa_pairmerge`).
