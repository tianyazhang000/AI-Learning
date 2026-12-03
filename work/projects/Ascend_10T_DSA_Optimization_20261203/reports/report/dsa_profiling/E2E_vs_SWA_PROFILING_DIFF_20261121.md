# 我们的 E2E 实验 vs `SWA_nostack_profiling_report.md`：一致项、差异项与引用边界

> 日期：2026-11-21  
> 目的：明确两份工作的口径关系，避免把 SWA profiling 报告当成我们 E2E 收益、精度或绝对时间的背书。
>
> 文档关系：
> - SWA 报告：`/mnt/share/t00893162/10t_inference/requirement/SWA_nostack_profiling_report.md`
> - 我们的主报告：`../dsa/EP16_E2E_BEST_GAIN_20261121.md`
> - 证据与环境：`../dsa/EP16_E2E_EVIDENCE_20261121.md`
> - 未完成实验：`../dsa/EP16_E2E_PENDING_8CARD_20261121.md`
> - PPT 数据：`/mnt/share/t00893162/10t_inference/requirement/GLM-10T…V2.1.pptx`

---

## 0. 一句话结论

**模型/量化/负载/框架/镜像的配置描述一致；但实验条件、用途、优化 vendor 和采集节点不同，绝对值和精度结论不能互相引用。**

- 可以直接复用：模型结构、量化路径、dummy 加载方式、EP16/7-expert/topk16、spec7、4 req/DP 负载、profiler 设置、框架 commit、镜像。
- 不能直接复用：SWA 报告的绝对耗时、吞吐结论、精度结论，以及对 KeyPool tokenkv / PKI 优化臂的正确性背书。
- 我们的 4.45% 只在 **同 pair / 同 session** 的 DSA 41 项窗口内成立；它不是整网收益，也不是精度验收。

---

## 1. 三套数据的关系（先避免混淆）

| 数据集 | 日期 | 节点对 | 驱动 | 主要目的 / 口径 | 关键结果 |
|---|---|---|---|---|---|
| SWA profiling OFF/ON | 2026-11-11 | 124 + 118（172.27.27.x） | 25.6.rc3 | dtype / 执行路径核对；OFF/ON 共享专家多流；不是吞吐报告 | 32 份 CSV 的算子 dtype/shape 与量化 JSON 对齐；DP0 后半段混入 prefill |
| PPT 10T 外推数据 | 2026-11-14 | 124 + 118（11-14 实验 `poolkey_new_ep16_swa_out4k_share_20261114_165923`） | 同新集群（按 SWA 报告环境记录为 25.6.rc3） | DSA 41 项基线 + 78 层外推 | DSA 516.56 µs/层、19 层约 9.81 ms、e2e 45.402 ms；dummy 权重 |
| 我们的 EP16 E2E | 2026-11-20 | 122 + 184（ALLON 同 pair；tokenkv-only 为 122 + 118） | **25.1.rc3.1（旧集群）** | cases 参考栈 vs pki_opt + KeyPool tokenkv 的性能 A/B | DSA 41 项 538.37 → 514.42 µs（−4.45%）；19 层 −0.449 ms；e2e 粗算上限约 −0.99% |

三点直接结论：

1. SWA 报告和 PPT 数据都在 **124 + 118** 这一对节点上；我们的 16 卡 E2E 在 **122 + 184**，不是同一对节点。
2. SWA 报告是 **11-11 的 dtype 核对**；PPT 是 **11-14 的 DSA 外推基线**；我们的 E2E 是 **11-20 的优化 A/B**。三者时间、目的都不同。
3. 唯一可以互相引用的是“配置/执行路径描述”；绝对值、性能收益、精度都不能跨数据集引用。

---

## 2. 一致项（可以互相引用）

| 项 | 双方取值 | 证据 |
|---|---|---|
| 主模型配置目录 | `glm5.3-flash-10T-ep16-l78-w4a4c8-kda8` | 两边同目录 |
| `config.json` SHA256 | `5beb42d18ae303559fdfd65bd1d4a0b791446d874896f9679a4a50c85d85a0af` | 双方逐字节一致 |
| `quant_model_description.json` SHA256 | `eaebae53884c0b0f791bacabcba2d2bb8fc3a8e9b375af16e6bde8b1fee59b79` | 双方逐字节一致 |
| 草稿 `config.json` SHA256 | `90d086be34488a78ce9273627bd57ccf7f8b10598065fa6437eaf63aa6b15fd6` | 双方逐字节一致 |
| 模型结构 | 78 层 = 59 KDA + 19 DSA；hidden 6144；112 routed experts；topk 16；EP16 每 rank 7 experts；前 3 层 dense；MoE intermediate 4096；shared experts 1 | `config.json` 的 `num_experts_per_tok=16` 与 SWA 报告 §2.1 一致 |
| 量化 | 路由专家 W4A4_MXFP4；共享/dense/KDA/DSA 投影 W8A8_MXFP8；indexer/keypool 部分 FLOAT；主 KV cache FP8；indexer KV FP8 | SWA 报告 §2.1/§6；我们的 settings/quant 一致 |
| 权重加载 | target + draft 均 `--load-format dummy` | SWA 报告 §2.1/2.2；我们的 `settings.json` 和启动脚本 |
| 草稿 | `draft-glm53-dspark-swa-dummy-spec7`，DSpark，spec7，draft eager，BF16 draft KV | 双方同配置 |
| 并行 | TP1 / DP16 / EP16 / PP1 / DCP1；每机 DP8 | 双方启动参数 |
| 调度/图模式 | `FULL_DECODE_ONLY`；主模型 MRV2；`--async-scheduling` | 双方启动参数 |
| 运行参数 | MBT 512；max_model_len 264192；gpu_memory_utilization 0.93；HCCL_BUFFSIZE 1024；seed 1024 | 我们的 `shared_off/settings.json` 与 SWA 报告 §2.3/§5 |
| 功能开关 | `enable_fused_mc2=0`、`enable_force_eplb=true`、`multistream_overlap_shared_expert=false`（OFF） | SWA 报告 OFF 组；我们的 cases 参考栈 |
| 负载 | 4 req/DP，input 262132 / output 1024，concurrency 64，data_num 256，prefix_cache，3 s profile | SWA 报告 §5；我们的 workload |
| 框架 | vLLM `4ba787ec`（v0.33.0）；vllm-ascend `80eef2f` | SWA 报告 §3；我们的 `EP16_E2E_EVIDENCE_20261121.md` §2 |
| 镜像/基础环境 | `quay.io/ascend/vllm-ascend:nightly-main-a5`（ID `b6d694b7c62c`）；CANN 9.2.1；Python 3.12.16；torch 2.10.0+cpu；torch-npu 2.10.0.post7 | 双方记录一致 |
| 硬件 | 每机 8×Ascend950DT，共 16 卡；每卡 HBM 98304 MB | 双方记录一致 |
| profiler | torch profiler；`with_stack=false`；`record_shapes=true`；`ignore_frontend=true`；3 s | SWA 报告 §5；我们的 settings |

> 注意：SWA 报告里写的“关闭堆栈”指 `torch_profiler_with_stack=false`（不采集 Python 堆栈），不是关闭模型执行栈。双方这一点也一致。

---

## 3. 差异项（不能混用）

| 项 | SWA profiling 报告 | 我们的 EP16 E2E | 影响 |
|---|---|---|---|
| 日期 | 2026-11-11 采集，11-12 整理 | 2026-11-20 采集，11-21 整理 | 不同 session，不能配对 |
| 节点对 | 124 + 118 | **122 + 184**（ALLON） | 跨 pair 参考值差约 4%，绝对时间不可比 |
| 驱动 | 25.6.rc3 | **25.1.rc3.1（旧集群）** | 同一份代码/配置下绝对值也会不同 |
| 实验目的 | 两组 OFF/ON 共享专家多流的 dtype / 执行路径核对 | cases 参考栈 vs pki_opt + KeyPool tokenkv 的性能 A/B | 报告结论类型不同 |
| 实验臂 | `multistream_overlap_shared_expert=false`（OFF）与 `true`（ON） | 只用 **OFF**；ALLON 再加 `pki_opt` + `kp_tokenkv_transformer` + tokenkv overlay | 我们的实验不覆盖 SWA 的 ON 臂 |
| 优化 vendor | 明确没有 PKI `3437a42c`、没有 PoolKeyIndexer override、没有 KeyPool token_kv 输出 | ALLON 使用 `pki_opt`（kernel `99527e39…`）和 `kp_tokenkv_transformer`（Block 6 / Mix 12，输出 `pooled_key[12,128] + token_kv[32,256]`） | SWA 的 dtype 表不覆盖我们新增的 `token_kv` 与 tail 替换 |
| 分析指标 | CSV 的 dtype/shape/调用次数核对；不是吞吐报告 | 41 项 DSA 窗口的 median/mean；19 层合计；e2e 算术上限 | 不可直接把 dtype 结论当性能结论 |
| 采集窗口 | 明确写 DP0 后半段有 prefill 补入，不能当纯 decode | 触发条件是 4 req/DP 稳态 decode，但分析里没有显式过滤 prefill 窗口 | 两边的“稳态”都需要同一 caveat；我们的纯 decode 口径尚未证明 |
| 结果性质 | dtype 与执行路径核对；主动停止压测，不是 256 条完整吞吐 | dummy 权重性能 A/B；不是 serving e2e，也不是精度验收 | 不能互相背书 |

---

## 4. 为什么不能直接比较绝对值

1. **节点对不同**：SWA/PPT 在 124+118，我们在 122+184。我们自己的报告已经记录：跨 pair 的参考值差约 4%（另一对节点 cases 参考 515.80 µs vs 本 pair 538.37 µs）。因此 PPT 的 516.56 µs 与我们的 538.37 µs 不能相减。
2. **驱动不同**：SWA 报告记录 25.6.rc3；我们的 16 卡 E2E 是旧集群 25.1.rc3.1。绝对值会受驱动影响，只有同 session 的 delta 有效。
3. **优化 vendor 不同**：SWA 环境没有 PKI 优化提交，也没有 KeyPool `token_kv` 输出。它的 dtype 核对只能证明基线算子的执行路径，不能证明我们的 tokenkv K/Gate 数值、tail 替换或 topk 行为。
4. **SWA 报告不是性能报告**：它核对的是 32 份 CSV 的 dtype/shape/调用次数，并明确说采集成功后主动停止压测，不是 256 条请求完整跑完的吞吐报告。不能拿它证明任何吞吐收益。
5. **prefill 污染是共同 caveat**：SWA 报告 §1 明确写 DP0 后半段有请求补入 prefill，“不能把整个采集窗口当作纯 decode”。我们的 E2E 触发时是 4 req/DP 稳态，但 3 s 窗口内是否混入 prefill，目前没有在分析里过滤；在对外声称“纯 decode 41 项”之前，需要先按 shape/seq 条件过滤并重算。
6. **dummy 权重不是精度数据**：双方都是 dummy。SWA 报告自己也写“dummy 权重 + force EPLB 的真实服务调度/算子路径采集，不能用来判断真实 checkpoint 精度、scale 数值正确性、自然专家路由、真实接受率或最终服务吞吐”（§9）。我们的 E2E 同样只能是性能口径。

---

## 5. 可以怎么写 / 不可以怎么写

### 可以

> “我们的 E2E 与 SWA profiling 报告使用相同的 10T 外推模型配置、量化方案、dummy 加载、EP16/7-expert/topk16、spec7 和 4 req/DP 负载；框架 commit、镜像、CANN/torch-npu 版本一致。SWA 报告用于确认基线执行路径和量化 dtype；我们的收益只在同 pair/同 session 的 DSA 41 项窗口内报告，不与 SWA/PPT 的绝对值直接比较。”

### 不可以

- ❌ “SWA 报告验证了我们的 KeyPool tokenkv / E2E 结果。”
- ❌ “SWA 的 516.56 µs 就是我们的基线。”
- ❌ “我们的 3 s 窗口是纯 decode。”——除非补了 prefill 过滤证据。
- ❌ “4.45% 是 GLM-5.3 整网收益。”——它是 DSA 层口径；整网算术上限约 −0.99%，不是实测。
- ❌ “dummy 权重下精度和 PPT 对齐。”——双方都没有精度验收；SWA 的 dtype 核对不等于模型精度。

---

## 6. 待确认 / 建议

1. **给 41 项窗口加纯 decode 过滤**：例如只保留 32-token（4 req × 8 token）shape 的窗口，排除 prefill/混合窗口，然后重算 median/mean；确认 4.45% 是否仍然成立。
2. **真权重精度验收**：换真实 checkpoint、去掉 dummy，至少检查 topk 集合/顺序、attention 输出、logits 和业务 eval；KeyPool tokenkv 的 K 存在 1 BF16 ulp 差异，topk 边界需要专门覆盖。
3. **补齐 FULL_LOAD 模板**：当前 full-load 模板不写 `token_kv`，模型侧 fallback 只检查 tuple/维度，无法识别“2-D 但未写入”的情况；在生产 shape 覆盖前需要 guard 或实现写入。
4. **核对 11-14 PPT 数据的节点/驱动**：如果要在正式文档里引用 516.56 µs，建议把该实验的 node pair 和驱动版本也写清楚，避免与 11-20 的 538.37 µs 混用。
5. **修正过期文档**：`/mnt/share/l00887471/10t/glm5.3-flash/README.md` 第 7 行写 topk 24，但实际 config 是 topk 16（与 SWA 报告一致）；引用时以 `config.json` 为准。

---

## 7. 证据路径

| 内容 | 路径 |
|---|---|
| SWA profiling 报告 | `/mnt/share/t00893162/10t_inference/requirement/SWA_nostack_profiling_report.md` |
| 我们的主报告 | `/mnt/share/t00893162/10t_inference/report/dsa/EP16_E2E_BEST_GAIN_20261121.md` |
| 我们的环境/证据 | `/mnt/share/t00893162/10t_inference/report/dsa/EP16_E2E_EVIDENCE_20261121.md` |
| 未完成实验 | `/mnt/share/t00893162/10t_inference/report/dsa/EP16_E2E_PENDING_8CARD_20261121.md` |
| cases 参考栈配置 | `/mnt/share/dsa_ops/10t_inference/network/stack/launch/poolkey_optimized_swa_20261113_114646/shared_off/settings.json` |
| 模型 config | `/mnt/share/l00887471/10t/glm5.3-flash/configs/glm5.3-flash-10T-ep16-l78-w4a4c8-kda8/config.json` |
| 量化描述 | 同上目录 `quant_model_description.json`（SHA256 `eaebae53…`） |
| 11-14 PPT 基线实验 | `/mnt/share/l00887471/10t/glm5.3-flash/overnight/poolkey_new_ep16_swa_out4k_share_20261114_165923/` |

---

### 变更记录

| 日期 | 内容 |
|---|---|
| 2026-11-21 | 初版：对比 SWA profiling 报告、PPT 11-14 基线与 11-20 EP16 E2E；明确一致项、差异项和引用边界 |
