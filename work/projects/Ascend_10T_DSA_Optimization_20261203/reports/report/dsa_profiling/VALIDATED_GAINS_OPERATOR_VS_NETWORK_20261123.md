# 已验证收益：算子级 vs 接入整网后

> 日期：2026-11-23
> 范围：两项已完成同机、同 session 配对 A/B 的 DSA 优化
> - 实验 A：KQSFAV pair-merge（EP8，2026-11-23）
> - 实验 B：KeyPool `token_kv` + tail fusion（EP16，2026-11-20）
>
> 结论类型：性能 delta。全部为 `--load-format dummy`，**不是精度验收**；也**不是 serving 吞吐**。
>
> 相关文档：
> - EP8 实验 A 汇总：`../../network/stack/results/ep8_slots/EXPERIMENT_A_R1_O1_R2_20261123.md`
> - EP16 实验 B 主报告：`../dsa/EP16_E2E_BEST_GAIN_20261121.md`
> - EP16 证据/环境：`../dsa/EP16_E2E_EVIDENCE_20261121.md`
> - EP16 未完成实验与 8 卡方案：`../dsa/EP16_E2E_PENDING_8CARD_20261121.md`
> - 与 SWA profiling 报告的引用边界：`E2E_vs_SWA_PROFILING_DIFF_20261121.md`
>
> 命名说明：本报告的“实验 A / 实验 B”是两个已验证收益的案例（EP8 pair-merge / EP16 KeyPool token_kv）。EP8 计划文档里的“实验 B”指 quant_mla_prolog，其结果见 §7.1（负收益，未纳入收益案例）。

---

## 0. 一句话结论

**两项优化的算子级收益都明确；接入整网后仍是正收益，但只在 DSA 41 项窗口口径成立，且幅度按“单算子 → 层窗口 → 19 层 → 整网 step”逐级衰减。**

### 0.1 三个数一眼看清：算子加速比 / 预期整网 / 实际整网

| 项目 | 实验 A：KQSFAV pair-merge（EP8） | 实验 B：KeyPool `token_kv` + tail fusion（EP16） |
|---|---|---:|
| **算子级加速比（实测）** | **1.23x**（83.89 → 68.22 µs，真实 4req 冷回放）；AIV scalar −35.2%、MTE2 −23.0%；输出 bit-exact | 没有单 kernel 加速比：KeyPool 16.368 → 17.95 µs（多写 `token_kv`，耗时 +9.7%）；被替换的模型尾部按 trace 25.73 µs 扣掉净收益后约 9.3 µs，**等效约 2.8x**；净 **−16.5 µs/层** |
| **预期整网收益** | **41 项窗口 −2.8%~−3.3%**（约 −14.4 ~ −17.0 µs/层；计划对应 KQSFAV 整网 86 → 70–73 µs） | 19 层 **−0.31 ms/forward**，按 45.402 ms 口径约 **−0.69% e2e**（算术预期） |
| **实际整网收益（实测）** | **41 项窗口 −1.539%**（−7.92 µs/层）；19 层 **−0.150 ms/step**；KQSFAV 整网 86.0 → 75.4 µs（**1.14x**） | **41 项窗口 −4.45%**（−23.95 µs/层）；19 层 **−0.449 ms/forward**；按 45.402 ms 口径的 e2e 上限约 **−0.99%**（非 serving 实测） |
| **预期 vs 实际** | 兑现约 **47%~55%**（−1.539% ÷ −2.8%~−3.3%） | 按 e2e 算术口径，实际上限 −0.99% 高于预期 −0.69%；但两者都不是 serving 实测，且实际窗口 delta 含 KeyPool core6 bundle，不是纯 `token_kv` |

**读表注意**：

1. 本项目的“整网收益”= **DSA 41 项窗口**（每层 41 个条目之和），不是 serving e2e 百分比；只有实验 B 有 45.402 ms 的端到端口径可做**算术折算**，且明确标注为上限。
2. 实验 A 的“预期整网 −2.8%~−3.3%”来自 `../dsa/EP16_E2E_PENDING_8CARD_20261121.md` §4.3；实验 B 的“预期 −0.69% e2e”来自 `../dsa/key_pool/2026-11-19_token_kv/REPORT.md` §5。
3. 两项实验的机器、驱动、并行度、图模式、workload 都不同，**绝对值和百分比不能横向比较**；只报各自同机、同 session 的 delta。

**一句话复述**：

- **实验 A**：算子 **1.23x** → 预期整网窗口 **−2.8%~−3.3%** → 实际 **−1.539%**（兑现约 47%~55%）。
- **实验 B**：尾部融合等效 **~2.8x**、净 **−16.5 µs/层** → 预期 19 层 **−0.31 ms（约 −0.69% e2e，算术）** → 实际窗口 **−4.45%**（19 层 −0.449 ms；e2e 上限约 −0.99%，非 serving 实测）。

### 0.2 实验配置与整网口径

| 实验 | 优化 | 机器 / 并行 | 图模式 | 整网口径 |
|---|---|---|---|---|
| A | KQSFAV pair-merge | A5-124，8×950DT，TP1×DP8×EP8 | `--enforce-eager` | EP8 8 卡，DP0 的 DSA 41 项窗口，171 窗口/arm |
| B | KeyPool `token_kv` + tail fusion（bundle） | `.122`+`.184`，16×950DT，TP1×DP16×EP16 | `FULL_DECODE_ONLY` | EP16 16 卡，DP0 的 DSA 41 项窗口，969–1026 窗口/arm |

---

## 1. 口径定义（先避免把三种收益混为一谈）

| 口径 | 定义 | 能回答什么 | 不能回答什么 |
|---|---|---|---|
| 算子级 | 忠实真实 workload 的 case（冷缓存回放 / 冻结 case），测单 kernel Duration + AIV/AIC pipe，并做输出一致性校验 | 这个 kernel 本身快了多少、省在哪个 pipe | 整网会不会兑现 |
| 整网 41 项窗口 | 真实服务、4 req/DP 稳态 decode、3 s torch profile；DP0 的 `HcPre … HcPost` 41 个条目求和，每个 DSA 层一个窗口 | 在真实服务里，这一层 DSA 块快了多少 | serving tokens/s、TTFT/TPOT |
| 整网 step / serving | 整个 decode step 或压测吞吐（tokens/s、TPOT 等） | 用户可见收益 | —— |

本项目的有效判据：

1. **只认同机、同 session 的 R → X → R 配对**；跨机器、跨 session、跨驱动的绝对值不相减。
2. 效应必须明显大于同臂 R1/R2 漂移（同机噪声约 0.3–0.5%；本轮 EP8 实测漂移 0.198%）。
3. `41 项窗口` 是 **DSA 单层口径**，19 个 DSA 层才是每个 decode step 的 DSA 部分；它不是整网 e2e 百分比。
4. 全部 dummy 权重；精度验收要换真实 checkpoint，另做。

---

## 2. 实验 A：KQSFAV pair-merge（EP8，2026-11-23）

### 2.1 算子改了什么

KQSFAV 的稀疏 KV gather 在 `CopyInKvSparse` 里逐行 copy。pair-merge v1 的改动：

- 当两行的预计算物理地址正好相差 `combineBytes = 528B` 时，把两次单行 `DataCopyPad` 合并成一次 `DataCopyPad(blockCount=2, srcStride=0)`；
- 非相邻的 pair 仍走原来的两次单行 copy（避免随机 `srcStride` 的回退）。

目标：降低 AIV scalar（逐行 copy 的调度开销）和 AIV MTE2（gather 搬运）。

| arm | KQSFAV kernel SHA |
|---|---|
| reference | `325a0bec…` |
| pair-merge | `39139077…` |

### 2.2 算子级收益（真实 4 req dump，冷缓存回放）

| arm | Duration (µs) | AIV scalar (µs) | AIV MTE2 (µs) |
|---|---:|---:|---:|
| reference `325a0bec` | 83.89 | 70.93 | 57.15 |
| **pair-merge `39139077`** | **68.22** | **45.97** | **44.03** |
| pair-merge 完整 vendor 冷回放 | 67.94 | 46.27 | 44.48 |

- Duration **−15.67 µs（−18.7%，1.23x）**；
- AIV scalar **−24.96 µs（−35.2%）**；
- AIV MTE2 **−13.12 µs（−23.0%）**；
- 真实 dump 输出 `[32,64,512]` BF16 对 reference 和 precompute **bit-exact**（0/1,048,576 判据违例）；
- 同一 dump 冷缓存是更接近整网的数；warm replay 58.15 µs（1.337x）偏乐观，不作为整网预期。

### 2.3 整网收益（EP8 8 卡，R1 → O1 → R2）

环境：A5-124，8× Ascend950DT，driver 25.6.0；GLM-5.3-Flash 10T（78L = 59 KDA + 19 DSA，56 experts / 7 per rank），TP1×DP8×EP8，4 req/DP，input 262132 / output 1024，concurrency 32，spec7，MBT512，`--enforce-eager`；DP0 的 DSA 41 项窗口，每个 arm 171 个窗口（= 19 DSA 层 × 9 个稳态 decode step）。

| 指标 | R1 | O1（pair-merge） | R2 | O1 vs mean(R1,R2) |
|---|---:|---:|---:|---:|
| 41 项窗口 median（µs） | 514.831 | **506.405** | 513.813 | **−7.917 µs（−1.539%）** |
| 19 层合计（µs） | 9,781.8 | **9,621.7** | 9,762.4 | **−149.7 µs** |
| KQSFAV Duration（µs） | 85.995 | **75.419** | 84.982 | **−10.07 µs（−11.8%）** |
| KQSFAV AIV scalar（µs） | 70.370 | **47.006** | 69.454 | **−22.91 µs（−32.8%）** |
| KQSFAV AIV MTE2（µs） | 63.534 | **51.124** | 63.194 | **−12.24 µs（−19.3%）** |
| KeyPool（µs） | 33.686 | 34.260 | 33.203 | +0.82 µs（+2.4%） |
| PoolKeyIndexer（µs） | 133.660 | 134.676 | 133.929 | +0.88 µs（+0.66%） |

可信度：

- R1/R2 同臂漂移 **−0.198%**；效应 −1.539%，约 **7.8× 漂移**；
- 171 个 fixed-41op 窗口分布很紧（p10–p90 约 ±1%），三个 arm 一致；
- 171 = 19 DSA 层 × 9 步；profile 里 675 个 MoE gate = 75 个 MoE 层 × 9 步，互相印证是稳态 decode。

**预期 vs 实际**：

| 项 | 数值 |
|---|---:|
| 算子级加速比（冷回放） | **1.23x**（83.89 → 68.22 µs） |
| 预期整网（计划 §4.3） | **41 项窗口 −2.8%~−3.3%**（−14.4 ~ −17.0 µs/层，对应 KQSFAV 86 → 70–73 µs） |
| 实际整网（本次实测） | **41 项窗口 −1.539%**（−7.92 µs/层）；19 层 **−0.150 ms/step**；KQSFAV 整网 **1.14x**（86.0 → 75.4 µs） |
| 兑现率 | 约 **47%~55%** |

### 2.4 为什么整网只有 −1.54%，而不是计划预期的 −2.8%~−3.3%

41 项窗口的净变化可以拆成：

```
−10.07 µs  KQSFAV Duration（算子收益）
+ 0.82 µs  KeyPool
+ 0.88 µs  PoolKeyIndexer
+ ~0.45 µs 其余 38 个条目
= −7.92 µs/层窗口（−1.54%）
```

关键差异：

1. **算子收益没有全额兑现**：冷回放 Duration −15.67 µs，整网只掉 −10.07 µs；整网 O1 的 KQSFAV 是 75.42 µs，比冷回放的 68.22 µs 多约 **7.2 µs**（reference 整网 86.0 vs 冷回放 83.9，只多 2.1 µs）。
2. **MTE2 已经达到计划区间**：整网 MTE2 51.1 µs，落在预期的 48–53 µs；但 Duration 没有同步下降，说明剩下的 ~7 µs 主要不是 MTE2，而是 scalar/同步/其他 pipe/并发争用。
3. **周围算子小幅反向**：KeyPool +0.82、PKI +0.88，合计抵消约 1.7 µs。

结论：**pair-merge 接入成功、方向为正、可复现；但整网只兑现了算子级收益的约 64%，且被周围算子抵消一部分。** 下一步若要继续压，应针对整网内比冷回放多出的 ~7 µs（同步/其他 pipe），而不是继续压 MTE2。

---

## 3. 实验 B：KeyPool `token_kv` + tail fusion（EP16，2026-11-20）

### 3.1 算子改了什么

模型 MTP 回滚尾部（`indexer_kpool.py` 的 speculative 分支）每个 retained token 重新做：

```
GatherV2 + 2×MatMulV3 + LayerNormV4 + 2×Cast
```

trace 成本约 **25.73 µs/层**（2×MatMulV3 14.8、Gather 3.25、LN 6.48、Cast 3.24）。

KeyPool 本身已经算出这些 per-token K/Gate，但只把不完整的 tail 写进 `state_cache`，完整 pool 的 token 被 pooling 后丢弃。`token_kv` 版本：

- 新增输出 `token_kv [T, 2D]`：`[0:D]` = 原始（pre-LN）K，`[D:2D]` = 原始（pre-APE）Gate，按 hidden dtype 写出；
- 模型侧把 `Gather + 2×F.linear` 替换成 `token_kv.index_select(0, retained_indices)`；
- 模型保留 FP32 LayerNorm 和 float cast，数值路径不变。

部署形态是 **bundle**：`small-decode-core6-v1` tiling + `token_kv` 输出 + 模型 patch（不是单独一个 store 改动）。

### 3.2 算子级收益（冻结 case，单卡）

| 项 | 结果 |
|---|---:|
| `token_kv` kernel Duration | 17.95 µs（core6 16.368）→ store 成本 **+1.58 µs/层** |
| 模型尾部移除 | 2×MatMulV3 14.8 + Gather 3.25 = **−18.05 µs/层** |
| 净收益 | **约 −16.5 µs/层**；19 层约 **−0.31 ms/forward** |
| 折算（45.402 ms 口径） | 约 **−0.69%**，仅算术参考 |

精度（独立复跑 PASS）：

- `pooled_key` 对 core6 **bit-exact**；
- Gate 对 `F.linear` **bit-exact**；
- K 对 `F.linear` max_abs 3.9e-3（1 BF16 ulp），mean_abs 9.5e-7；
- `state_cache` 不变；aligned/unaligned 两种 start_pos 都验证。

### 3.3 整网收益（EP16，同 pair / 同 session，R1 → R2 → ALLON）

环境：`.122` + `.184`，16× Ascend950DT，driver `25.1.rc3.1`（旧集群）；GLM-5.3-Flash 10T（78L，112 experts / 7 per rank），TP1×DP16×EP16，4 req/DP，concurrency 64，spec7，`FULL_DECODE_ONLY`；3 s profile。

ALLON = `pki_opt` + KeyPool `token_kv` bundle + **reference KQSFAV**。

| arm | 41 项 median（µs） | 41 项 mean（µs） | KeyPool（µs） | PKI（µs） | KQSFAV（µs） | windows |
|---|---:|---:|---:|---:|---:|---:|
| R1 reference | 538.096 | 537.156 | 34.869 | 136.681 | 85.781 | 1026 |
| R2 reference | 538.653 | 538.656 | 34.712 | 137.980 | 86.128 | 969 |
| **ALLON** | **514.420** | **514.277** | **23.357** | 137.536 | 85.692 | 969 |

- 参考中位数 = mean(R1,R2) = 538.3745 µs；ALLON = 514.420 µs → **−23.9545 µs（−4.45%）**；
- 19 层合计：**10.220 → 9.771 ms（−0.449 ms/forward）**；
- 每层 MatMul 数：**4 → 2**（token_kv 消掉 2 个 tail re-projection MatMul）；
- R1/R2 漂移约 **0.10%**；效应 4.45%，约 40× 漂移。

归因：

| 来源 | 变化 | 说明 |
|---|---:|---|
| KeyPool bundle | 34.79 → 23.36 µs（−11.43） | 参考取 R1/R2 均值；core6 tiling + `token_kv` 双输出已生效 |
| tail re-projection MatMul | 4 → 2 个/层（约 −14.8 µs） | token_kv 版本消掉 2 个 MatMul |
| PKI `pki_opt` | 137.33 → 137.54（+0.21） | 在这套组合里**中性** |
| KQSFAV reference | 85.96 → 85.69（−0.26） | 未变，属于 session 噪声 |

**归因边界**：ALLON 是组合臂，没有做同 pair 的 `cases ↔ tokenkv-only` 四臂 A/B。因此“−4.45%”是 **KeyPool bundle + 2 个 tail MatMul** 的组合收益；PKI 中性，不计入；不能把 −4.45% 在统计上完全拆成 `token_kv` 存储本身。

**预期 vs 实际**：

| 项 | 数值 |
|---|---:|
| 算子级加速比 | 无单 kernel 加速比：KeyPool 16.368 → 17.95 µs（多写 `token_kv`，耗时 +9.7%）；模型尾部按 trace 25.73 µs 扣掉净收益后约 9.3 µs，等效约 **2.8x**；净 **−16.5 µs/层** |
| 预期整网（算子报告 §5） | 19 层 **−0.31 ms/forward**，按 45.402 ms 口径约 **−0.69% e2e**（算术预期） |
| 实际整网（本次实测） | **41 项窗口 −4.45%**（−23.95 µs/层）；19 层 **−0.449 ms/forward**；e2e 算术上限约 **−0.99%**（非 serving 实测） |
| 比较说明 | 实际窗口 delta 大于算子级净收益，主要因为 ALLON 的 KeyPool 参考值 34.79 µs 是整网值，且 34.79 → 23.36 含 core6 tiling bundle，不是纯 `token_kv` store 的 +1.58 µs |

### 3.4 e2e 上限（算术，不是实测）

按 PPT 的 45.402 ms 端到端口径：

```
0.449 ms / 45.402 ms ≈ 0.99%
```

这是“DSA 收益完全不被 overlap 掩盖”的**上限**；本轮没有做 ALLON 的 serving A/B，**不能写成实测 e2e 收益**。

---

## 4. 收益级联：为什么整网收益远小于算子收益

| 层级 | 实验 A（KQSFAV pair-merge） | 实验 B（KeyPool token_kv bundle） |
|---|---|---|
| 单算子 | 83.89 → 68.22 µs（−18.7%，1.23x） | 尾部 −18.05、算子 +1.58，净约 −16.5 µs/层 |
| 整网单层窗口 | 514.32 → 506.41 µs（−1.54%） | 538.37 → 514.42 µs（−4.45%） |
| 19 个 DSA 层 / step | **−0.150 ms** | **−0.449 ms** |
| 整网 step | 未测（EP8 是 enforce-eager，且 benchmark 在 profile 后终止） | 45.402 ms 口径上限约 −0.99%，非实测 |
| serving 吞吐 | 未测 | 未测 |

衰减来自四层：

1. **窗口里不只有目标算子**：KQSFAV 只占 41 项窗口约 16.7%，它自己降 11.8%，窗口只能降约 2.0%；再被 KeyPool/PKI 反向抵消，落到 −1.54%。
2. **DSA 层只占整网 step 的一部分**：19 个 DSA 层 / 78 层；DSA 之外还有 59 个 KDA 层、MoE、通信等，不会跟着变小。
3. **整网内有额外开销**：并发流、共享 HBM、同步/调度；EP8 的 KQSFAV 整网 75.4 µs vs 冷回放 68.2 µs 就是这部分。
4. **口径越往上越不可加**：41 项窗口 → step → tokens/s 不是线性关系；overlap、bubble、调度都会吃掉收益。

---

## 5. 可以怎么写 / 不可以怎么写

### 可以

- “KQSFAV pair-merge 在 EP8 同机 R1→O1→R2 中，把 DSA 41 项窗口降低 **1.54%**（7.92 µs/层，19 层约 0.150 ms/step）；KQSFAV 整网 Duration −11.8%、AIV scalar −32.8%、MTE2 −19.3%；算子冷回放 1.23x，输出 bit-exact。”
- “EP16 同 pair、同 session 的 ALLON（KeyPool token_kv bundle + 2 个 tail MatMul）把 DSA 41 项窗口降低 **4.45%**（23.95 µs/层，19 层 0.449 ms/forward）；KeyPool 34.79→23.36 µs，MatMul 4→2；PKI 在该组合中性。”
- “两项都是 dummy 权重下的性能口径；精度需真实权重另验。”

### 不可以

- ❌ “整网 e2e / serving 提升 1.54% 或 4.45%。”——这是 DSA 41 项窗口，不是 tokens/s 或端到端百分比。
- ❌ “EP8 的 506.4 µs 比 EP16 的 514.4 µs 快。”——机器/驱动/并行/图模式不同，绝对值不可比。
- ❌ “pair-merge 整网也是 1.23x。”——整网 KQSFAV 是 1.14x，窗口是 −1.54%。
- ❌ “KeyPool token_kv 单独贡献 4.45%。”——ALLON 是组合臂，且 KeyPool 34.79→23.36 包含 core6 tiling bundle。
- ❌ “精度已经验证。”——dummy 权重，没有做 topk 集合/顺序、attention、logits、业务 eval。

---

## 6. 两项实验的配置对照（说明为什么不能横向比较）

| 项 | 实验 A（EP8） | 实验 B（EP16） |
|---|---|---|
| 日期 | 2026-11-23 | 2026-11-20 |
| 机器 | A5-124，8× Ascend950DT | `.122` + `.184`，16× Ascend950DT |
| 驱动 | 25.6.0 | 25.1.rc3.1（旧集群） |
| 模型 | 78L = 59 KDA + 19 DSA；56 experts / 7 per rank | 78L = 59 KDA + 19 DSA；112 experts / 7 per rank |
| 并行 | TP1 × DP8 × EP8 | TP1 × DP16 × EP16 |
| 图模式 | `--enforce-eager` | `FULL_DECODE_ONLY` + async scheduling |
| 负载 | 4 req/DP，input 262132 / output 1024，concurrency 32，spec7，MBT512 | 4 req/DP，input 262132 / output 1024，concurrency 64，spec7，MBT512 |
| profile | 3 s，DP0，171 个 fixed-41op 窗口 | 3 s，DP0，969–1026 个窗口 |
| 基线 | 同机 R1/R2（漂移 −0.198%） | 同 pair R1/R2（漂移约 +0.10%） |
| 结果 | 41 项 −1.54%；KQSFAV −11.8% | 41 项 −4.45%；KeyPool −32.9%；MatMul 4→2 |

---

## 7. 未纳入本报告的候选与下一步

> **命名说明**：本报告的“实验 A / 实验 B”是两个已验证收益的案例（EP8 pair-merge / EP16 KeyPool token_kv）。EP8 计划文档里的“实验 A / 实验 B”是 pair-merge / quant_mla_prolog；其中 quant_mla_prolog 已完成整网验证，但结果是**负收益**，因此不作为收益案例纳入。

### 7.1 quant_mla_prolog（EP8 计划里的实验 B，Q1）：已完成，负收益

| 项 | 结果 |
|---|---:|
| 算子级预期 | 2.06–2.11x（31.86/32.33 vs 66.51 µs） |
| `QuantMlaPrologKernel` | **52.614 µs**（171 次） |
| prolog 段（HcPre → 第一个 MatMulV3） | 103.7 µs / 14 ops → **146.4 µs / 20 ops** |
| HcPre→HcPost 窗口 median（R1/R2 41 ops；Q1 47 ops） | 514.322 → **554.671 µs（+40.349 µs，+7.845%）** |
| 19 层合计 | **+0.767 ms**（预期是 −0.65~−0.82 ms） |

- **原因**：当前 checkpoint 的 indexer `wq_b_scale=False`，走 BF16 反量化 fallback；为让 E8M0 scale 在当前 torch_npu 上可运行，`sfa_v1.py` 增加了 E8M0 解码（BitwiseAnd / LeftShift / Cast / Equal / Fill / SWhere），再叠加 RepeatInterleave / Mul，prolog 段净多 6 个 op、共 16 个额外 op，glue 中位约 61.4 µs/层，完全抵消 QMLAP kernel 的收益。
- **归因**：QMLAP 替换 11-op prolog 链中位 80.8 → 52.6 µs，**算子本身省 28.2 µs/层**；fallback glue 花 61.4 µs/层，链级净 **+33.4 µs/层**。主因是接入/配置路径，不是融合算子本身；次因是 QMLAP 整网 52.6 µs vs 孤立 32.3 µs（1.63x，baseline 链的环境因子约 1.21x）。即使 kernel 跑到 32.3 µs，带着 61.4 µs glue 仍是负收益，所以应先解决 glue。
- **接入过程**：第一次 Q1（15:01）因 `aclnnInplaceCopy 561103` 失败；`sfa_v1.py` 改为 E8M0 位解码后，第二次 Q1（15:16）成功，`reasons=[]`。
- **口径**：R3（Q 之后的 reference）按用户要求 15:30 停止，未采集；baseline 用同机 R1/R2（漂移 −0.198%），因此是 Q1 vs R1/R2，不是完整 R→Q→R。
- **证据**：`network/stack/results/ep8_slots/EXPERIMENT_B_Q1_20261123.md`、`1123_151611_Q1/Q1/analyze.json`、`Q1_varlen_summary.json`。

**若要转正，至少需要一项**：

1. 换 `wq_b_scale=True` 的 indexer query projection checkpoint，走原生 QMLAP 快路径；
2. 把 E8M0 decode / repeat_interleave / mul 融合进 QMLAP kernel 或 indexer GEMM；
3. 在 load 阶段预反量化 QR scale，避免每 forward 做。

### 7.2 其他未纳入

- KQSFAV full vendor `f7ae7947…`：已确认回退（整网 +20.5%~+26.0%），不计入。
- PKI `pki_opt`：ALLON 里中性（+0.21 µs），不单独计收益。

**下一步**：

1. **补纯 decode shape 过滤**：当前 41 项窗口靠触发条件和窗口结构约束，尚未按 Input Shapes 显式排除 prefill；对外声称“纯 decode”前需要补上过滤并重算。
2. **补 serving A/B**：要报 tokens/s、TTFT/TPOT，需要一次能完整跑完的压测；当前 benchmark 在 profile 窗口结束后就被终止，`POST=32 RECV=0`，没有吞吐数据。
3. **pair-merge 的下一个瓶颈**：整网 KQSFAV 75.4 µs vs 冷回放 68.2 µs，差约 7 µs；MTE2 已到 48–53 µs 预期区间，优先查同步/其他 pipe，而不是继续压 MTE2。
4. **quant_mla_prolog**：按 §7.1 的三个方向之一先做算子级验证，再决定是否重跑整网；当前配置不要计入收益。
5. **精度验收**：换真实 checkpoint，至少覆盖 topk 集合/顺序、attention 输出、logits 和业务 eval。

---

## 8. 证据路径

### 实验 A（EP8 pair-merge）

| 内容 | 路径 |
|---|---|
| 实验汇总 | `network/stack/results/ep8_slots/EXPERIMENT_A_R1_O1_R2_20261123.md` |
| R1 分析 | `network/stack/results/ep8_slots/1123_142718_R1/R1/analyze.json` |
| O1 分析 | `network/stack/results/ep8_slots/1123_144149_O1/O1/analyze.json` |
| R2 分析 | `network/stack/results/ep8_slots/1123_145111_R2/R2/analyze.json` |
| 原始 profile | `network/stack/prof/ep8_slots/1123_{142718_R1,144149_O1,145111_R2}/.../ASCEND_PROFILER_OUTPUT/kernel_details.csv` |
| 算子级冷回放 | `optimize/kv_quant_sparse_flash_attention_vllm/kernels_update.md`（2026-11-20 节） |
| 预期与判据 | `report/dsa/EP16_E2E_PENDING_8CARD_20261121.md` §4 |

### 实验 B（EP16 KeyPool token_kv）

| 内容 | 路径 |
|---|---|
| 主报告 | `report/dsa/EP16_E2E_BEST_GAIN_20261121.md` |
| 证据索引 | `report/dsa/EP16_E2E_EVIDENCE_20261121.md` |
| ALLON 结果 | `network/stack/results/phase3_allon_samepair/{41op.md,summary.json,watch_profile.jsonl}` |
| KeyPool 算子级 | `report/dsa/key_pool/2026-11-19_token_kv/REPORT.md` |
| tail fusion 方案 | `report/dsa/key_pool_tail_fusion/2026-11-19_triton_v1/REPORT.md` |
| 原始 profile | `network/stack/prof/kqsfa_ab/{R1,R2,ALLON}/node0/dp0_*/ASCEND_PROFILER_OUTPUT/kernel_details.csv` |

---

### 变更记录

| 日期 | 内容 |
|---|---|
| 2026-11-23 | 初版：汇总 EP8 KQSFAV pair-merge 与 EP16 KeyPool token_kv 两项已验证收益实验；区分算子级与整网 41 项窗口口径，明确引用边界 |
