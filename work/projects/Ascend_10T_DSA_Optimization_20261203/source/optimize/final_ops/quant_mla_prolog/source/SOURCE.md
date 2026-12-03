# quant_mla_prolog — tested source snapshot

| item | value |
|---|---|
| repo | https://gitcode.com/cann/cannbot-dsl.git (Huawei Ascend CANNBot-DSL) |
| local clone used | /mnt/share/y00882530/cannbotdsl-pr-20261103/cannbot-dsl |
| commit | 34cc00f3e40bf6d16419f445f6bb8a80b6670082 |
| operator source | samples/quant_mla_prolog/quant_mla_prolog.py (9138 lines) |
| README | samples/quant_mla_prolog/README.md |
| CPU golden / tests | test/quant_mla_prolog/test_quant_mla_prolog.py (5174 lines) |
| matching DSL used | /mnt/share/y00882530/pr-maintainer-20261114/dsl080 (0.8.0 dev, has `cannbotdsl.tensor.reinterpret`) |
| released wheel caveat | the 0.8.2 wheel in /mnt/share/z00911889/cannbot-dsl-wheels lacks `reinterpret`; the sample does not import with it |

The operator is one Python file: a CANNBot-DSL kernel implementation
(`_QuantMlaPrologKernel`, `_program`, AOT export `quant_mla_prolog`), not an
AscendC .cpp/.h tree. Non-empty calls launch one MIX kernel
(`QuantMlaPrologKernel`); T=0 returns from host without launching.

Key symbols:
- `_QuantMlaPrologKernel` (line 6500)
- `_program` (line 8057)
- `quant_mla_prolog_precheck` (line 8421)
- `quant_mla_prolog` (line 8839)
- `@_aot.export("quant_mla_prolog")` (line 9130)

Other variants in the same repo/fork:
- official `samples/mla_prolog/mla_prolog.py` — BF16-weight version
- fork clone `/mnt/share/z00911889/cannbot-dsl/samples/attention/mla_prolog_v4/mla_prolog_v4.py`
  — newer rename/version; requires a newer DSL (imports `cannbotdsl.from_tensor`)
- `samples/attention/indexer_prologue_qw/`, `indexer_prologue_k/`,
  `attn_prologue/`, `attn_epilogue/`, `mega_mla/` — related fusions
