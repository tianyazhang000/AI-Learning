# Ascend 10T DSA 推理优化 — 源码改动与报告备份（2026-12-03）

备份自工作树 `/mnt/share/t00893162/10t_inference`，参考树为
`/mnt/share/dsa_ops/10t_inference`（后者是 2026-11-19/20 的快照，仅作参考，不再更新）。
本目录用于归档截至 2026-12-03 的源码改动、实验源码和重要报告。

## 基线

| 组件 | upstream commit | 说明 |
|---|---|---|
| `vllm` | `4ba787ec9959e566d3b587a796dff07673324da5` | 工作树另加了 2 个文件的本地改动 |
| `vllm-ascend` | `80eef2fc3700cdff6c9f12a11f9288101cd556e8` | 工作树有 17 个文件的本地改动 |
| `optimize` | — (非 git) | 以 `dsa_ops` 为参考，见下 |

## 改动概览

### vllm（2 个文件，均仅 t00893162 有）

- `vllm/v1/worker/gpu/async_utils.py` — `VLLM_STEP_TIMING=1` 的步级计时
  （forward / drafter / step，含 capture 跳过逻辑）
- `vllm/v1/worker/gpu/model_runner.py` — 3 个计时 hook

### vllm-ascend（17 个 tracked 改动 + 1 个未跟踪源文件）

- `vllm_ascend/attention/sfa_v1.py` — QMLAP prewarm（`DSA_QMLAP_PREWARM`）、
  trace、NoPE hybrid 回退、native op 分支、graph capture 统计
- `vllm_ascend/attention/indexer_kpool.py` — `indexer_prologue_qw_e4`
  custom op、`_qmlap_indexer_capture` NPUGraph 捕获、`_pool_key_indexer_fp8`
  增加 `q_descale` 参数
- `vllm_ascend/attention/indexer.py` — QMLAP FP8 权重直通（`_qmlap_wq_b_fp8`）
- `vllm_ascend/ops/triton/prepare_nonempty_keypool_inputs.py` — FP8 query
  走 uint8 view 的 Triton 修复
- `vllm_ascend/ops/case_dump.py` — 未跟踪但被上述代码 import，已一并备份
- `vllm_ascend/device/device_op.py`、`vllm_ascend/utils.py`
- `csrc/attention/kv_quant_sparse_flash_attention_vllm/` — quad-merge
  kernel/tiling/vendor 改动（11 个文件）
- 未纳入：`.bak_*` 备份文件、`csrc/...refbak/`、`glm53_flash_ep64/`
  运行时验证 json

### optimize（与 dsa_ops 参考树相比）

改动的共享源码：

- `final_ops/README.md` — 新增 KQSFAV `fp8-quadmerge-v1` 条目
- `final_ops/quant_mla_prolog/source/quant_mla_prolog.py` — `QMLAP_FORCE_COMPACT` 实验开关
- `final_ops/quant_mla_prolog/evidence/harness/run_qmlap.py` — `nz=False` + 枚举适配
- `kv_quant_sparse_flash_attention_vllm/kernels_update.md` — quad-merge 实验记录
- `key_pool/build/ops-base/.../key_pool_tiling.cpp` — `SMALL_INPUT_CORE_LIMIT` 6 → 32

t00893162 新增的实验目录（已选录源码/笔记，未收录日志与构建产物）：

- `final_ops/kv_quant_sparse_flash_attention_vllm/` — quad-merge 源码、
  CHANGES.diff、EVIDENCE.md（vendor/artifact 二进制未收录）
- `indexer_prologue_qw_glm/` — C1 indexer prologue 融合源码、
  DESIGN.md、harness、integration
- `dsa_c2_fusion/` — C2 融合实验 README/BEST_VERSION、harness、
  vendor_fusion_20261203 的 notes/scripts/results（vendor_packages 未收录）
- `final_ops/quant_mla_prolog/source/_native/` — 未收录（内含 provider.so）

## 目录结构

```text
.
├── README.md
├── source/
│   ├── patches/
│   │   ├── vllm.working-tree.patch          # vllm 工作区 diff
│   │   ├── vllm-ascend.working-tree.patch   # vllm-ascend 工作区 diff
│   │   └── optimize.vs.dsa_ops.patch        # optimize 共享源码 vs dsa_ops
│   ├── vllm/                 # 改动文件的完整副本（保留仓库内相对路径）
│   ├── vllm-ascend/          # 同上（含 case_dump.py）
│   └── optimize/             # optimize 改动/新增源码与说明
└── reports/
    ├── report/               # report/ 下全部 md、pptx、xlsx、PR 材料（去 .bak）
    └── best_version_20261201/  # 2026-12-01 最佳版本快照（env + 启动脚本 + 报告）
```

## 如何应用 patch

```bash
# 在对应仓库根目录（基线 commit 见上表）
git apply /path/to/source/patches/vllm.working-tree.patch
git apply /path/to/source/patches/vllm-ascend.working-tree.patch
# optimize 无 git，按 patch 手工合入；完整文件可直接从 source/optimize/ 取
```

## 说明

- 构建产物（`build/`、`CMakeFiles`、`*.o`、`*.so`、torch_extensions 缓存、
  kernel metadata json）与实验日志/结果数据均未收录。
- 本备份记录的是 2026-12-03 的状态；之后工作树继续演进时请新建备份目录，
  不要覆盖本目录。
