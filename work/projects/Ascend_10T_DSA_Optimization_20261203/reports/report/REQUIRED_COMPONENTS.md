# 整网验证组件清单（GLM-5.3-Flash 10T / Ascend950DT）

- 整理日期：2026-11-19
- 用途：在另一套集群核对是否具备复现 cases（2026-11-14 EP16 profiling）整网验证所需的组件
- 来源环境：Node0 `141.61.45.124` / `172.27.27.124`，Node1 `141.61.45.118` / `172.27.27.118`，两节点各 8× Ascend950DT
- 所有路径均为采集环境共享盘 `/mnt/share/l00887471/10t/` 下的真实路径

---

## 1. 框架与版本（必须精确匹配）

| 组件 | 版本 / 分支 | Commit | 本机目录 | 大小（去 `.git`） |
|---|---|---|---|---|
| vLLM | v0.33.0 | **`4ba787ec9959e566d3b587a796dff07673324da5`** | `/mnt/share/l00887471/10t/vllm` | 433M |
| vLLM-Ascend | 分支 `ljt/glm53-dspark-kda8` | **`80eef2fc3700cdff6c9f12a11f9288101cd556e8`** | `/mnt/share/l00887471/10t/vllm-ascend` | 1.2G |
| vLLM-Ascend 当前 HEAD | — | `b88bbbce01eb671ca74d9dfbcf92184e3f6761c7` | 同上 | 仅说明：**不要用这个 HEAD**，采集之后还有改动 |

> ⚠️ vLLM-Ascend 仓库当前工作树在 `b88bbbc`，但 `80eef2f` 在本地对象库中。使用前必须：
> ```bash
> git -C vllm-ascend checkout 80eef2fc3700cdff6c9f12a11f9288101cd556e8
> ```
> 仓库来源：报告记录为私仓 `luo-rabbit/vllm-ascend` 分支 `ljt/glm53-dspark-kda8`；本机 clone 的 origin 是 `github.com/vllm-project/vllm-ascend`，分支为本地分支。

---

## 2. 运行时环境（必须匹配）

| 项目 | 要求 | 本机值 / 来源 |
|---|---|---|
| CANN | **9.2.1**（ascend950） | `/usr/local/Ascend/cann -> /usr/local/Ascend/cann-9.2.1` |
| CANN ops_transformer 构建时间 | `20261026_000125081` | `/usr/local/Ascend/cann-9.2.1/share/info/ops_transformer/version.info` |
| 驱动 / npu-smi | 25.6.rc3 | `npu-smi` |
| ATB / nnal | 需存在 `set_env.sh` | `/usr/local/Ascend/nnal/atb/set_env.sh` |
| Python | 3.12.x | 3.12.16 |
| torch | 2.10.0+cpu | `pip list` |
| torch_npu | **2.10.0.post7** | `pip list` |
| vllm | 0.33.0+empty（editable 指向 `10t/vllm`） | `pip list` |
| triton | 3.6.0 | `pip list` |
| 容器镜像（可选） | `quay.io/ascend/vllm-ascend:nightly-main-a5`<br>镜像 ID `sha256:b6d694b7c62c1ae5232f94c4d19bcfd726c1c7ecc1f53d3b5d4b9c796f1c3188` | profiling 报告 §4 |
| Python 环境目录 | `/mnt/share/l00887471/10t/.venv-312`（906M） | 内含绝对路径，跨集群建议用同镜像重建，不直接拷 venv |

---

## 3. 模型配置（不拷权重）

| 目录 / 文件 | 用途 | SHA256（关键文件） |
|---|---|---|
| `/mnt/share/l00887471/10t/glm5.3-flash/configs/glm5.3-flash-10T-ep16-l78-w4a4c8-kda8/` | cases 使用的 78 层 / 6144 / 112 专家 / topk16 外推配置 | `config.json`：`5beb42d18ae303559fdfd65bd1d4a0b791446d874896f9679a4a50c85d85a0af`<br>`quant_model_description.json`：`eaebae53884c0b0f791bacabcba2d2bb8fc3a8e9b375af16e6bde8b1fee59b79` |
| `/mnt/share/l00887471/10t/glm5.3-flash/configs/draft-glm53-dspark-swa-dummy-spec7/` | DSpark/SWA 草稿模型配置 | — |
| `/mnt/share/l00887471/10t/glm5.3-flash/glm5.3-flash-10T.json` | 10T 顶层结构定义 | — |
| `/mnt/share/l00887471/10t/glm5.3-flash/configs/glm5.3-flash-10T-ep16/` | 旧版 `run_node0.sh` 使用的配置目录（含 78 层 config + tokenizer 符号链接） | — |
| `/mnt/weight/GLM-5.3-Flash-BF16/` 下 5 个小文件：`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`、`generation_config.json`、`processor_config.json` | 配置目录的符号链接目标；**只拷这 5 个文件，不拷 safetensors** | — |

> 10T 模型启动参数是 `--load-format dummy`，**不需要模型权重**。
> 真实权重（仅精度验证需要，不拷贝）：`/mnt/weight/GLM-5.3-Flash-BF16`（45L/288E/BF16，约 600G）；78L 量化版可参考 `/mnt/share/weights/GLM-5.3-0day-W8A8C8-MXFP8-A5`、`/mnt/share/weights/GLM-5.3-W8A8C8-mxfp8`。

---

## 4. 启动 / 采集脚本

| 目录 / 文件 | 用途 | 备注 |
|---|---|---|
| `/mnt/share/l00887471/10t/glm5.3-flash/overnight/poolkey_optimized_swa_20261113_114646/shared_off/` | **cases 实际使用的 shared-expert OFF 启动脚本**（`node0.sh`、`node1.sh`、`benchmark.sh`、`settings.json`） | `settings.json` SHA256：`39f5f490d4454d630044bb42936bf7426d926027665c9b61a510a94da72f767b` |
| `/mnt/share/l00887471/10t/glm5.3-flash/overnight/poolkey_optimized_swa_20261113_114646/shared_on/` | shared-expert ON 版本 | — |
| `/mnt/share/l00887471/10t/glm5.3-flash/scripts/` | `run_profile.sh`、`profile_decode.sh`、`check_npu.sh`、`send_workload.py`、`run_single.sh` 等 | 1.7M |

关键启动参数（脚本中已写死，另一套环境需改 IP/网卡/路径）：

- 拓扑：`--tensor-parallel-size 1 --data-parallel-size 16 --data-parallel-size-local 8 --enable-expert-parallel`
- `--load-format dummy`
- `--max-model-len 264192`，`--max-num-batched-tokens 512`，`--gpu-memory-utilization 0.93`
- 草稿：`--speculative-config '{"num_speculative_tokens": 7, "method": "deepseek_mtp", ...}'`
- 网络：Node0 `172.27.27.124`（API + DP0-7），Node1 `172.27.27.118`（DP8-15），NIC `data0.3001`，RPC `12321`

---

## 5. Custom OPP（cases 实际版本）

### 5.1 PoolKeyIndexer vendor（`ljt_poolkey_transformer`）

| 项目 | 值 |
|---|---|
| 目录 | `/mnt/share/l00887471/10t/custom_ops/poolkey/20261113_114646_cann921/` |
| **源码 commit** | **`8011a1cd18390e9bad9567cdb6f51d1c38f40b0a`**（不是 `3437a42c`） |
| 运行 vendor | `runtime/ljt_poolkey_transformer/`（87M） |
| 加载入口 | `with_poolkey.sh` + `launch/` |
| 完整源码 | `source/`（1.6G；其中 `source/attention/pool_key_indexer/`） |
| 安装包 | `source/build_out/cann-ops-transformer-ljt_poolkey_linux-aarch64.run`，SHA256 `f5d363769652e8975c4f120cac8da817a8b98fe7bb571b6f1c7975c57639e76c` |
| 关键 kernel | `.../kernel/ascend950/pool_key_indexer/PoolKeyIndexer_5f3cfd469fd0ccae448ace5798e11b09.o`<br>SHA256 `bf50abe3a30852764cb07dfca6efe6598384fe66566f40ac4d5c3d228756548d` |
| 加载证明 | `loading_proof.json`、`INSTALLATION_REPORT.md`、`logs/` |

### 5.2 custom_transformer vendor（HcPre / HcPost / KvQuantSparseFlashAttentionVllm）

| 项目 | 值 |
|---|---|
| 目录 | `/mnt/share/l00887471/10t/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/`（86M） |
| 源码 | vllm-ascend `csrc/`（`csrc/moe/hc_pre`、`csrc/moe/hc_post`、`csrc/attention/kv_quant_sparse_flash_attention_vllm`） |
| HcPre kernel | `HcPre_6c9f0fa710253eff38b1c0e6be6a67be.o`，SHA256 `05addc75f740429ab111312dfde377793edc6e164045b4040424f749011133c9` |
| HcPost kernel | `HcPost_d2fe6614722b27afa6f8d964c215447e.o`，SHA256 `4508230c80160f04172e3ff47bff1c4a211459c0d4cd270fb88425289e5deb41` |
| KQSFA kernel | `KvQuantSparseFlashAttentionVllm_864730273c710e2b0c30576585c0e682.o`，SHA256 `325a0becf72646ca14c9bb253f4978c35cdc000d61248afb2e857ea568f70d0e` |
| 说明 | 该 vendor 在 vllm-ascend 仓库树内；复制 vllm-ascend 时不要漏掉 `_cann_ops_custom/` |

### 5.3 A5Ops 新 candidate（可选 A/B，不是 cases 版本）

| 项目 | 值 |
|---|---|
| 目录 | `/mnt/share/dsa_ops/10t_inference/optimize/final_ops/pool_key_indexer/`（258M） |
| 源码 | `hicann/ops-transformer` `3437a42c6`（`feat:pool_key_indexer support int8 and perf`） |
| 变体 | `3437a42c-u16`（默认）、`3437a42c-u32-exact` |
| 包 SHA256 | u16：`b43028b5107036ee2238512022c053aa2bd300c75f6dfa225ecdf600e8f35e57`；u32：`17f810b87e12cacaeba9958411958191c7ffc78975f1b481988b3d74b26726c3` |
| 注意 | 与 cases 的 `8011a1cd` 差 18 个文件 / 697 行；A/B 时不要混为一谈 |

---

## 6. 压测 / 精度 harness

| 目录 | 用途 | 大小 |
|---|---|---|
| `/mnt/share/l00887471/aisbench_auto_tools_prefix/` | 压测与精度入口（`aisbench_test.py`、`ais.py`、`GSM8K.jsonl`、`config.py`） | 700M |
| `/mnt/share/l00887471/benchmark/` | ais_bench 源码（`config.WORK_PATH`） | 161M |

`config.py` 中需按新环境修改：`DATASET_PATH`、`WORK_PATH`、`MODEL_PATH`、`HOST_IP`、`HOST_PORT`、`MODEL_NAME`。

---

## 7. 不需要拷贝的内容

| 内容 | 原因 |
|---|---|
| `/mnt/weight/GLM-5.3-Flash-BF16/model-*.safetensors` | 10T 性能验证用 `--load-format dummy`，不需要权重；精度验证按真实模型路径引用 |
| `/mnt/share/weights/` 下真实权重 | 数百 GB，按路径引用 |
| `ops/cases/` 的 1.5G RAR | profiling 原始证据，运行不需要 |
| `.git`（可选） | 若需 pin commit 可保留；不需要历史时可删 |
| `overnight/` 下 logs / prof_data | 历史证据，运行不需要 |

---

## 8. 在另一套环境核对是否齐全

```bash
# --- 1. 框架 commit ---
git -C <vllm> rev-parse HEAD
# 期望 4ba787ec9959e566d3b587a796dff07673324da5

git -C <vllm-ascend> cat-file -t 80eef2fc3700cdff6c9f12a11f9288101cd556e8
# 期望输出 commit
git -C <vllm-ascend> rev-parse HEAD
# 期望 80eef2f...（若为 b88bbbce... 说明还在分支 HEAD，需要 checkout）

# --- 2. 运行环境 ---
grep timestamp /usr/local/Ascend/cann-9.2.1/share/info/ops_transformer/version.info
# 期望 20261026_000125081

<venv>/bin/python - <<'PY'
import torch, torch_npu, vllm, triton
print(torch.__version__, torch_npu.__version__, vllm.__version__, triton.__version__)
PY
# 期望 2.10.0+cpu 2.10.0.post7 0.33.0+empty 3.6.0

# --- 3. custom OPP kernel 指纹 ---
sha256sum <pki-vendor>/op_impl/ai_core/tbe/kernel/ascend950/pool_key_indexer/PoolKeyIndexer_5f3cfd469fd0ccae448ace5798e11b09.o
# 期望 bf50abe3a30852764cb07dfca6efe6598384fe66566f40ac4d5c3d228756548d

sha256sum <vllm-ascend>/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend950/hc_pre/HcPre_6c9f0fa710253eff38b1c0e6be6a67be.o
# 期望 05addc75f740429ab111312dfde377793edc6e164045b4040424f749011133c9

sha256sum <vllm-ascend>/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend950/hc_post/HcPost_d2fe6614722b27afa6f8d964c215447e.o
# 期望 4508230c80160f04172e3ff47bff1c4a211459c0d4cd270fb88425289e5deb41

sha256sum <vllm-ascend>/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend950/kv_quant_sparse_flash_attention_vllm/KvQuantSparseFlashAttentionVllm_864730273c710e2b0c30576585c0e682.o
# 期望 325a0becf72646ca14c9bb253f4978c35cdc000d61248afb2e857ea568f70d0e

# --- 4. 模型配置 ---
sha256sum <configs>/glm5.3-flash-10T-ep16-l78-w4a4c8-kda8/config.json
# 期望 5beb42d18ae303559fdfd65bd1d4a0b791446d874896f9679a4a50c85d85a0af
sha256sum <configs>/glm5.3-flash-10T-ep16-l78-w4a4c8-kda8/quant_model_description.json
# 期望 eaebae53884c0b0f791bacabcba2d2bb8fc3a8e9b375af16e6bde8b1fee59b79
```

**组件齐全勾选：**

- [ ] CANN 9.2.1（ascend950）+ 驱动 25.6.rc3
- [ ] torch 2.10.0+cpu / torch_npu 2.10.0.post7
- [ ] vllm @ `4ba787ec`
- [ ] vllm-ascend @ `80eef2f`（不是 `b88bbbc`）
- [ ] vllm-ascend `_cann_ops_custom/vendors/custom_transformer`（HcPre/HcPost/KQSFA）
- [ ] PKI vendor `20261113_114646_cann921`（source `8011a1cd`，kernel `5f3cfd`）
- [ ] 78L 10T 配置 + draft 配置 + tokenizer 5 文件
- [ ] overnight `shared_off` / `shared_on` 脚本
- [ ] harness（aisbench + benchmark）
- [ ] （精度验证才需要）真实权重路径

---

## 9. 到新环境必须改的内容

1. 脚本绝对路径：`BASE`、`MODEL`、`DRAFT`、venv、`ROOT`、`POOLKEY_VENDOR`
2. 双机网络：`LOCAL_IP`、`NODE0_IP`、`NIC_NAME`、`RPC_PORT`（当前 `172.27.27.x` / `data0.3001` / `12321`）
3. `with_poolkey.sh` 内 `/usr/local/Ascend/cann/set_env.sh`、`/usr/local/Ascend/nnal/atb/set_env.sh`
4. `custom_transformer/bin/set_env.bash` 的绝对路径（或直接设 `ASCEND_CUSTOM_OPP_PATH`）
5. 模型配置里的 tokenizer 符号链接（当前指向 `/mnt/weight/GLM-5.3-Flash-BF16/...`）
6. `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`（每节点 8 卡）
7. 性能验证保留 `--load-format dummy`；精度验证换真实权重并去掉 dummy

---

## 10. 两个容易踩的坑

1. **cases 的 PKI 源码是 `8011a1cd`，不是 `3437a42c`**。两者编出的 kernel 名同为 `PoolKeyIndexer_5f3cfd…`，但源码不等价（18 文件/697 行差异）。整网复现 cases 用 `20261113_114646_cann921`；`3437a42c` 是 A5Ops 的新 candidate。
2. **cases 是“已优化”整网**（`poolkey_optimized_swa_…`），不是 CANN 原始 baseline。做 A/B 时 baseline 应取 `overnight/swa_no_shared_nostack_20261111_204917` 这类不装 custom OPP 的实验，而不是把 cases 当 baseline。
