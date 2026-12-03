# EP16 整网验证：当前最优收益（2026-11-21）

> 文档关系：
> - 主报告：本文件
> - 证据索引与复现：`EP16_E2E_EVIDENCE_20261121.md`
> - 未完成实验与 8 卡方案：`EP16_E2E_PENDING_8CARD_20261121.md`
> - 旧汇总：`../FINAL_DSA_OPTIMIZATION_20261120.md`（§6 的 MTE2 结论有勘误，见本文 §7）
> - 方法论：`end_to_end_validation_plan_20261119.md`
>
> 本文只使用**同一节点对、同一 session** 的配对 A/B；跨 pair 的绝对值一律不相减。
> 所有整网运行均为 `--load-format dummy`，只代表性能，不代表模型精度。

---

## 0. 一句话结论

当前唯一可信的整网（DSA 41 项窗口）最优组合是：

**cases 参考栈 + KeyPool token_kv（`kp_tokenkv_transformer`）+ `pki_opt` + reference KQSFAV**

在 `141.62.17.122` + `141.62.17.184` 同一 pair、连续 R1 → R2 → ALLON 下：

| 指标 | 参考（R1/R2） | ALLON | Δ |
|---|---:|---:|---:|
| 41 项 median | **538.37 µs** | **514.42 µs** | **−23.95 µs（−4.45%）** |
| 41 项 mean | 537.91 µs | 514.28 µs | −23.63 µs（−4.39%） |
| 19 层合计 | 10.220 ms | **9.771 ms** | **−0.449 ms** |

收益主体是 KeyPool token_kv（34.79 → 23.36 µs，−11.43）加上每层 2 个 tail
re-projection MatMul 消失（4 → 2）；PKI 在这套组合里中性；KQSFAV 用 reference。

**这不是 serving e2e 的百分比**：45.402 ms 口径没有做 ALLON 的同 pair serving A/B；
按 DSA 19 层占比粗算的上限约 −1.0%，只能作为参考，不能直接写进 PPT。

---

## 1. 口径

| 维度 | 取值 |
|---|---|
| 模型 | GLM-5.3-Flash 10T，78 层（59 KDA + 19 DSA），EP16/DP16、TP1、spec7、MBT512 |
| workload | 4 req/DP 稳态 decode；input 262132 / output 1024；concurrency 64；prefix_cache |
| 权重 | `--load-format dummy`（性能口径；精度不适用） |
| 图模式 | `cudagraph_mode = FULL_DECODE_ONLY` |
| 指标 | DP0 的 41 项 DSA 窗口（每层 41 个条目）之和；KQSFAV/PKI/KeyPool 单项；每窗口 MatMul 数 |
| A/B | 同一 pair、同一 session、连续 R1 → R2 → ALLON；报 median/mean/p10/p90 |
| 基线 | **同 pair 的 R1/R2 是唯一基线**；cases 参考栈的 515.80 µs 来自另一对节点，不能与 538.37 相减 |

> 为什么强调同 pair：本轮已经观测到跨 pair 的参考值差约 4%
> （另一对节点 cases 参考 515.80 µs vs 本 pair 参考 538.37 µs）。
> 早期 `516.83 vs 515.80（+0.20%）` 的 all-on 结论就是跨 pair 比较，已作废。

---

## 2. 最优组合的配置

| 项 | 配置 |
|---|---|
| 参考栈 | `poolkey_optimized_swa_20261113_114646/shared_off`（cases 栈） |
| PKI | `pki_opt_transformer`，KQSFAV 参考 vendor 下的 PKI kernel `99527e39…` |
| KeyPool | `kp_tokenkv_transformer` + `cann_ops_transformer_tokenkv` overlay + `vllm_ascend/attention/indexer_kpool.py` 模型 patch |
| KQSFAV | reference `KvQuantSparseFlashAttentionVllm_864730…o`，SHA `325a0bec…` |
| vendor 顺序 | `ASCEND_CUSTOM_OPP_PATH = FLA : PKI : [KeyPool] : built-in` |
| 并行 | EP16/DP16，TP1，每 rank 7 experts |
| MatMul | tokenkv 双输出 (`pooled_key[12,128] + token_kv[32,256]`) 消掉 2 个 tail re-projection MatMul |

---

## 3. 同 pair 结果

节点对：`.122` + `.184`；同一 session，R1 → R2 → ALLON 连续采集；
profile 窗口 3 s，等待 4 req/DP 稳态 decode，排除 warmup。

| arm | 41 项 median µs | 41 项 mean µs | KeyPool µs | PKI µs | KQSFAV µs | windows |
|---|---:|---:|---:|---:|---:|---:|
| R1 reference | 538.096 | 537.156 | 34.869 | 136.681 | 85.781 | 1026 |
| R2 reference | 538.653 | 538.656 | 34.712 | 137.980 | 86.128 | 969 |
| **ALLON** | **514.420** | **514.277** | **23.357** | 137.536 | 85.692 | 969 |

- 参考中位数取 R1/R2 平均：538.3745 µs；ALLON 514.420 µs
  → **−23.9545 µs（−4.4494%）**；
- 参考均值 537.9060 µs；ALLON 514.2773 µs
  → **−23.6287 µs（−4.3927%）**；
- 19 层合计：10.2202 → **9.7713 ms（−0.4489 ms）**；
- 每层 MatMul 数：**4.0 → 2.0**；
- 窗口数：R1 1026（多出的窗口来自预热段），R2/ALLON 各 969；
  结论用 median/mean，不依赖单窗口。

---

## 4. 收益归因

| 来源 | 变化 | 说明 |
|---|---:|---|
| KeyPool token_kv | **34.79 → 23.36 µs（−11.43）** | Block Num 6 / Mix 12；双输出 `pooled_key[12,128] + token_kv[32,256]` 已生效 |
| tail re-projection MatMul | **4 → 2 个/层** | token_kv 版本消掉 2 个 MatMul，这是另一半收益 |
| PKI `pki_opt` | 137.33 → 137.54（+0.21） | 在这套组合里**中性**；单独测试的 −1.27% 是跨 pair，不可归因 |
| KQSFAV reference | 85.96 → 85.69（−0.26） | 未变，属于 session 噪声 |

**严格性说明**：最终 ALLON 臂是 `pki_opt + KeyPool tokenkv`，没有做同 pair 的
`cases ↔ tokenkv-only` 四臂 A/B。因此：

- “KeyPool tokenkv + 2 个 tail MatMul”是收益主体，这一点由 KeyPool 单项
  −11.43 µs 和 MatMul 4→2 直接支持；
- 但不能把 −4.45% 在统计上完全拆成 KeyPool 的贡献；
- 若要写进正式对照表，建议补一臂同 pair 的 `tokenkv-only`（或明确把 ALLON
  定义为组合收益）。

---

## 5. 被否 / 未计入的候选

| 候选 | 证据 | 结论 |
|---|---|---|
| KQSFAV full vendor（27 op，`f7ae7947…`） | `phase2_kqsfa_full`、`phase_kqsfa_ab` | **回退，排除**：KQSFAV +20.5%（isolated）/ +26.0%（paired）；41 项 +3.22% / +4.2% |
| KQSFAV 23-op / tiling `cfd8add6` | peer 本地 replay 52.15/51.05 µs | **未进 E2E**；与 27-op 构建不是同一产物，不能混算 |
| KQSFAV pair-merge v1（`39139077…`） | 真实 4req 冷缓存 68.22 vs 83.89 µs（1.23x，输出 bit-exact） | **E2E 未做**；不计入当前收益 |
| PKI `pki_opt`（`99527e39…`） | `phase2_pki` | 单独 −1.27% 是跨 pair；ALLON 里中性；**保留但不计收益** |
| PKI `3437a42c` | `final_ops/pool_key_indexer/evidence/ab_cases` | 对 cases 的 `8011a1cd` 是 **1.00x、逐 bit 一致**；没有剩余 E2E 增量 |
| KeyPool core6（只改 tiling） | `phase2_pure/CONCLUSION.md` | 不能 drop-in；最终部署形态是 tokenkv bundle |
| quant_mla_prolog | 算子级 2.06–2.11x（31.86/32.33 vs 66.51 µs） | **未进 E2E**；QR/scale 与 Indexer 路径未验证；不计入 |
| KeyPool token_kv | `phase3_allon_samepair` | **计入；当前最优组合的唯一确定性增量** |

---

## 6. 收益换算与边界

1. **DSA 层口径**（本文结论）：19 层 10.220 → 9.771 ms，−0.449 ms。
2. **e2e 粗算上限**：按 PPT 的 45.402 ms 端到端口径，
   `0.449 / 45.402 ≈ 0.99%`。这是“DSA 收益完全不被 overlap 掩盖”的上限，
   **不是实测 e2e 收益**。
3. **没有 ALLON serving A/B**：现有 serving 压测是 baseline/cases 的不同
   session/栈，不能配对，不能报 tokens/s、TTFT/TPOT 的 all-on 收益。
4. **没有精度验收**：全部整网运行是 dummy 权重；topk 集合/顺序、attention、
   logits、业务 eval 都未做。精度要换真实权重（599G）后再验。
5. **环境差**：本轮 16 卡结果在旧集群驱动 `25.1.rc3.1` 上采集，清单要求
   `25.6.rc3`；绝对值会与参考集群有差异，只有同 session 的 delta 有效。

---

## 7. 勘误（重要）

### 7.1 KQSFAV full vendor 的回退是 MTE2，不是“MTE2 略低”

`../FINAL_DSA_OPTIMIZATION_20261120.md` §6 写“O1 的 MTE2 反而略低、回退不在
MTE2”，取的是 **AIC** 的 `aic_mte2_time`（0.530 → 0.515 µs）；gather 在
**AIV** 的 `aiv_mte2_time`。按 AIV 列重新取数：

| arm | KQSFAV median µs | AIV scalar µs | AIV MTE2 µs | AIV vec µs | AIC MAC µs |
|---|---:|---:|---:|---:|---:|
| R1 reference | 85.86 | 68.77 | **62.01** | 26.72 | 22.98 |
| O1 full vendor | 108.19 | 39.91 | **80.92** | 26.93 | 22.42 |
| R2 reference | 86.16 | 68.96 | **63.02** | 26.71 | 22.94 |
| Δ O1−R1 | **+22.3（+26%）** | −28.9 | **+18.9（+30.5%）** | +0.2 | −0.6 |

- scalar 降 28.9 µs，MTE2 涨 18.9 µs，一涨一跌净亏 22.3 µs；
- **回退的 85% 由 AIV MTE2 解释**；这也正是 pair-merge v1 针对的瓶颈；
- `results/phase_cases/kqsfa_metrics.py` 需要改为读 AIV 列，否则后续判断会被误导。

### 7.2 早期跨 pair all-on 结论作废

`phase3_allon` 的 `516.83 vs 515.80（+0.20%）` 是跨 pair（另一对节点）比较，
不是同 pair 结果；同 pair 参考是 538.37 µs。最终结论以本文 §3 的
`538.37 → 514.42（−4.45%）` 为准。

### 7.3 当前 framework vendor 不是 reference

截至 2026-11-21，`network/framework/vllm-ascend/.../custom_transformer` 里的
KQSFAV 是 pair-merge `39139077…`，不是本文使用的 reference `325a0bec…`。
复现本文 ALLON 结果前，先执行 `use_vendor.sh ref` 恢复 reference。

---

## 8. 证据路径

> 当前目录 `/mnt/share/t00893162/10t_inference` 是 `/mnt/share/dsa_ops/10t_inference`
> 的镜像副本；两份内容一致，下面的相对路径在两边都存在。

| 内容 | 路径 |
|---|---|
| ALLON 最终结果 | `../../network/stack/results/phase3_allon_samepair/{41op.md,summary.json,watch_profile.jsonl}` |
| KQSFAV paired A/B | `../../network/stack/results/phase_kqsfa_ab/{README.md,summary.json}` |
| KQSFAV full vendor | `../../network/stack/results/phase2_kqsfa_full/CONCLUSION.md` |
| PKI `pki_opt` | `../../network/stack/results/phase2_pki/CONCLUSION.md` |
| KeyPool tokenkv 单独 | `../../network/stack/results/phase3_keypool_tokenkv/{41op.md,summary.json}` |
| 跨 pair all-on（作废） | `../../network/stack/results/phase3_allon/{41op.md,summary.json}` |
| cases 基线 | `../../network/stack/results/phase1_cases/summary.json` |
| 原始 profile | `../../network/stack/prof/kqsfa_ab/{R1,R2,ALLON}/node0/dp0_*/ASCEND_PROFILER_OUTPUT/kernel_details.csv` |
| 复现说明 | `EP16_E2E_EVIDENCE_20261121.md` |

---

## 9. 当前状态

- 本文的最优结果记录于 **2026-11-20 17:47**；之后没有新的 E2E 数据。
- 11-20 晚的 `P1` / `QMLAP` / `PM1` 三个 arm 没有产出 profile：
  `P1` 启动失败（缺 `AddRmsNormBias_*.o`），`QMLAP` 被 guard 挡住，
  `PM1` 服务起来但 0 个 POST，未采集。
- 2026-11-21 对 `141.61.45.124` 的只读探测：8×950DT、驱动 25.6.0/固件
  25.6.rc3、同 NFS/同镜像、venv 可用；但 10:26 驱动升级后 hot reset 处于
  abort 状态，`npu-smi -8007`，**当前不可跑**；未做任何变更。
- 未完成实验（KQSFAV pair-merge E2E、quant_mla_prolog E2E）及 8 卡方案见
  `EP16_E2E_PENDING_8CARD_20261121.md`。

---

### 变更记录

| 日期 | 内容 |
|---|---|
| 2026-11-21 | 从 `phase3_allon_samepair` 及各 phase 结果整理；新增 MTE2 勘误、跨 pair 作废说明、当前 framework vendor 提醒 |
