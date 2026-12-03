# GLM-10T DSA 算子分析报告：算子清单、热点分布与行动建议

- 整理日期：2026-11-17
- 材料来源：
  - `GLM-10T数据校准V2.1.pptx`（葛子康 / 梁钰岚 / 胡锦浩），Slide 4（DSA 层算子分解）、Slide 7（EP256 外推汇总）
  - `SWA_nostack_profiling_report.md`（2026-11-11 采集，TP1/DP16/EP16，Ascend950DT ×16，vLLM v0.33.0 + vllm-ascend `80eef2f`，CANN 9.2.1）
- 口径说明：PPT 中 DSA 单层耗时为 EP16 实测 516.56 µs；profiling 报告提供同一批算子的量化 dtype / shape 证据。除特别注明外，本文所有耗时均为 EP16 单层（单 rank、decode 段）数值。

---

## 1. 结论速览

1. **DSA 算子已经找齐**：PPT Slide 4 给出 DSA 层 41 项算子级实测明细（合计 516.56 µs，逐行求和验证一致），profiling 报告 §6.2/§6.3 对其中核心算子给出了量化 dtype/shape 交叉证据。全景清单见本文 §3。
2. **热点极度集中**：Top 10 算子占 73.0%。`PoolKeyIndexer` 一项 135.2 µs 占 26.2%，是 DSA 层也是整个模型单层中最大的算子；`KvQuantSparseFlashAttentionVllm` 82.97 µs 占 16.1%。
3. **碎皮开销不可忽视**：单项 <7 µs 的小算子共 29 项，合计 122.87 µs，占整层 23.8% —— 与第一大算子 PoolKeyIndexer 同量级。
4. **本次最重要的发现（实测 vs 仿真模块级对账）**：41 行实测算子可精确切分为 PPT 仿真的 8 个模块。Indexer 三大模块（KPoolIndexProlog / LightningIndexer / SparseFlashAttn）仿真与实测**逐 µs 完全一致**；全部 +53.93 µs（+11.7%）的校准缺口来自 **MLAProlog（+31.67）、MLAEpilog（+12.16）、MHCPre（+7.02）、RmsNorm（+3.30）** —— 即投影/量化/搬运碎皮段，仿真明显低估。
5. **需要做什么**（详见 §7）：① 优先合入 PoolKeyIndexer 的 int8+perf 优化提交（profiling 报告已确认当前环境缺失该提交）；② 修正仿真模型中 MLAProlog/MLAEpilog/mHC 的碎皮项，否则 EP256 外推 462.63 µs 偏乐观约 11.7%；③ 消除 Indexer 链路的 Cast/Gather/Slice 碎皮（约 95 µs/层）。

---

## 2. DSA 层结构回顾（来自 profiling 报告 §2）

| 项目 | 配置 |
|---|---|
| 层数 | 78 层主干中 19 层为 DSA（`deepseek_sparse_attention`），其余 59 层 KDA |
| 主 attention | 64 heads，q_lora_rank=2048，kv_lora_rank=512，NoPE（逻辑 q/k head_dim=256，RoPE dim=0） |
| Indexer | 32 heads × 128，key-pool 压缩因子 4，index_topk=2048，保留 tail |
| mHC | 开启，hc_mult=4（体现为 HcPre/HcPost 算子） |
| 量化 | q_a/kv_a/q_b/o 投影 MXFP8（W8A8）；kv_b 吸收变换 BF16；KV cache FP8；indexer 线性投影 FLOAT（BF16/FP32），打分 Q/K 用 FP8 |
| 每层每次前向调用次数 | 19 层 × 每轮 1 次；OFF/ON 两组 16 rank 计数 798/874 = 19×42 / 19×46，与结构完全吻合（算子清单完备性已验证） |

### 2.1 层级关系：DSA 是"层类型"，不是单个算子

"DSA"指 19 层 `deepseek_sparse_attention` 结构（与 59 层 KDA 平级），不是一个独立算子。每层的一次前向由 41 次算子调用组成：

```text
模型（78 层）
├── KDA 层 × 59（linear_attention）
└── DSA 层 × 19（deepseek_sparse_attention）   ← DSA 是层类型，不是算子
     └── 每层每次前向 = 41 次算子调用（41 条目 / 25 个算子名）
          ├─ DSA 专属算子：8 个名称 / 9 条，298.67 µs（57.8%）
          ├─ Indexer 链上的通用名实例：17 条，82.55 µs（16.0%）
          ├─ mHC（78 层共享）：2 条，19.70 µs（3.8%）
          └─ 其余通用算子：13 条，115.63 µs（22.4%）
```

两个计数口径先说明：

- **条目**：§3 表的一行 = 一层前向里的一次 kernel 调用；41 项 = 41 条目。
- **算子名**：去重后的算子身份；41 条目对应 25 个名字（16 条是同一算子在链上不同位置的重复调用，如 Cast×4、MatMulV3×4、RmsNorm×3）。

归属说明：mHC 的 HcPre/HcPost 虽出现在 DSA 层执行链上，但 config 中 `mhc: True` 是 78 层全局开关（源码 `vllm_ascend/models/glm5next/model.py` 公共解码层 `if self.mhc and not is_mtp_layer`，KDA 层同样执行），**不计入"DSA 专属"**。专属算子的完整清单与占比见 §4.4。

---

## 3. DSA 算子全景清单（EP16 实测 41 项，按执行顺序）

实测耗时来源：PPT Slide 4；仿真来源：PPT Slide 4 模块级仿真表（逐算子口径见文末 †）；dtype/shape 证据来源：profiling 报告 §6.2/§6.3（DP0 CSV 行号 OFF/ON 一致，位于 133–190 行区间）。

| # | 算子 | 实测 (µs) | 占比 | 仿真 (µs)† | 功能归属 | 量化 dtype / shape 证据 |
|---|---|---:|---:|---:|---|---|
| 1 | HcPre | 13.820 | 2.68% | 6.803 | mHC 前处理 | — |
| 2 | RmsNorm | 5.639 | 1.09% | 2.335 | attention 前 norm | BF16 输入/输出，FP32 统计量 |
| 3 | DynamicMxQuant | 4.760 | 0.92% | — | 激活量化 BF16→FP8 | BF16 → FP8 + E8M0 scale |
| 4 | QuantBatchMatmulV3（q_a+kv_a 融合） | 12.424 | 2.41% | — | MXFP8 低秩投影 | 激活 [32,6144] FP8 × FP8 权重（NZ 物理 [80,384,16,32]）→ [32,2560] BF16（2048+512） |
| 5 | Slice | 3.490 | 0.68% | — | q_a / kv_a 切分 | — |
| 6 | RmsNorm | 5.397 | 1.04% | — | q_a lora norm | — |
| 7 | Slice | 2.747 | 0.53% | — | 切分 | — |
| 8 | RmsNorm | 5.141 | 1.00% | — | kv_a lora norm | — |
| 9 | DynamicBlockQuant | 6.670 | 1.29% | — | latent KV 动态量化 | [32,1,512] BF16 → FP8 + [32,1,4] FP32 scale |
| 10 | DynamicMxQuant | 4.491 | 0.87% | — | 激活量化 | — |
| 11 | QuantBatchMatmulV3（q_b） | 18.046 | 3.49% | — | MXFP8 Q 投影 | [32,2048] FP8 × FP8 → [32,16384] BF16 |
| 12 | TransposeBatchMatMul（kv_b 吸收） | 15.242 | 2.95% | — | latent 反 absorbed，FLOAT | [32,64,256] BF16 × [64,256,512] BF16 → [32,64,512] BF16 |
| 13 | ConcatD | 4.700 | 0.91% | — | 拼接 | — |
| 14 | ScatterPaCache | 4.956 | 0.96% | — | KV cache 写入（FP8） | [32,1,528] FP8 → cache [2938880,1,1,528] FP8（528 为物理打包宽度） |
| 15 | MatMulV3 | 14.350 | 2.78% | 14.350 | indexer query 投影，FLOAT | [32,2048] BF16 × [4096,2048] BF16 → [32,4096] BF16（32 heads×128） |
| 16 | Cast | 4.075 | 0.79% | 4.075 | dtype 转换 | — |
| 17 | MatMulV3 | 8.606 | 1.67% | 8.606 | indexer 打分权重投影，FLOAT | [32,6144] FP32 × [32,6144] FP32 → [32,32] FP32 |
| 18 | Cast | 2.233 | 0.43% | 2.233 | dtype 转换 | — |
| 19 | Muls | 1.593 | 0.31% | 1.593 | 标量乘 | — |
| 20 | GatherV2 | 3.981 | 0.77% | 3.981 | 收集 | — |
| 21 | KeyPool | 34.995 | 6.78% | 34.995 | key 压缩/池化，FLOAT | hidden [32,6144] BF16；key/gate 权重 [128,6144] BF16 → pooled key [12,128] BF16 |
| 22 | GatherV2 | 3.253 | 0.63% | 3.253 | 收集 | — |
| 23 | MatMulV3 | 8.229 | 1.59% | 8.229 | indexer 投影 | — |
| 24 | Cast | 1.669 | 0.32% | 1.669 | dtype 转换 | — |
| 25 | LayerNormV4 | 6.478 | 1.25% | 6.478 | norm | — |
| 26 | MatMulV3 | 6.590 | 1.28% | 6.590 | indexer 投影 | — |
| 27 | Cast | 1.565 | 0.30% | 1.565 | dtype 转换 | — |
| 28 | _write_keypool_caches_kernel（Triton） | 4.542 | 0.88% | 4.542 | keypool cache 写入 | — |
| 29 | _prepare_nonempty_keypool_inputs_kernel（Triton） | 4.184 | 0.81% | 4.184 | 空输入补位（33=32+1 的来源） | — |
| 30 | DynamicQuantV2 | 5.023 | 0.97% | 5.023 | indexer query 动态量化 | [33,32,128] BF16 → FP8 + FP32 scale |
| 31 | Equalscalar | 2.907 | 0.56% | 2.907 | 补位判断 | — |
| 32 | MaskedFill/descale | 2.769 | 0.54% | 2.769 | 掩码/反缩放 | — |
| 33 | **PoolKeyIndexer** | **135.201** | **26.17%** | **135.201** | pooled-key 打分 + topk 选取 | Q [33,32,128] FP8；key cache [22960,32,1,128] FP8；head weights [33,32] BF16 → indices [33,2051] INT32 |
| 34 | _pack_indices_kernel（Triton） | 4.075 | 0.79% | 4.075 | indices 打包 | — |
| 35 | TensorMove | 4.684 | 0.91% | 4.684 | 搬运 | — |
| 36 | Slice | 4.547 | 0.88% | 4.547 | indices 对齐 | — |
| 37 | **KvQuantSparseFlashAttentionVllm** | **82.965** | **16.06%** | **82.965** | 稀疏 attention 主核 | Q [32,64,512] BF16；K/V cache [22960,128,1,528] FP8；indices [32,1,2051] INT32 → [32,64,512] BF16 |
| 38 | TransposeBatchMatMul | 12.514 | 2.42% | — | 输出吸收反变换，BF16 | 反向宽度浮点 BMM |
| 39 | DynamicMxQuant | 4.824 | 0.93% | — | 激活量化 | — |
| 40 | QuantBatchMatmulV3（o_proj） | 37.301 | 7.22% | — | MXFP8 输出投影 | [32,16384] FP8 × FP8 → [32,6144] BF16 |
| 41 | HcPost | 5.884 | 1.14% | 6.106 | mHC 后处理 | — |
| | **合计** | **516.56** | 100% | **462.63** | | |

> † **仿真列口径**：逐算子仿真值只在模块级仿真能唯一落到算子时给出——
> ① **单算子模块直接对应**：HcPre=6.803、#2 RmsNorm=2.335、HcPost=6.106（对应 MHCPre / RmsNorm / MHCPost 三个模块）；
> ② **已校准模块**：KPoolIndexProlog（102.159）、LightningIndexer（154.159）、SparseFlashAttention（92.196）仿真=实测，其内 23 项（#15–#37）逐项取实测值；
> ③ **仅模块级**：MLAProlog（#3–#14）与 MLAEpilog（#38–#40）PPT 只给出模块级仿真（56.395 / 42.4784），无逐算子拆分，标"—"，模块对账见 §5。
>
> 覆盖情况：26 项可逐算子对应（实测 373.86 / 仿真 363.76），15 项仅模块级（实测 142.70 / 仿真 98.87），仿真总计 462.63 = 363.76 + 98.87。

> dtype 相关结论（引自 profiling 报告）：主 DSA **不能整体称为"所有算子 W8A8"** —— 指定投影是 MXFP8，kv_b 变换保留 BF16，attention 核是 BF16 query + FP8 KV，indexer 线性投影是 FLOAT、打分 Q/K 是 FP8。

---

## 4. 热点分析

### 4.1 Top 10 算子（合计 376.86 µs，占 73.0%）

| 排名 | 算子 | 耗时 (µs) | 占比 |
|---|---|---:|---:|
| 1 | PoolKeyIndexer | 135.201 | 26.17% |
| 2 | KvQuantSparseFlashAttentionVllm | 82.965 | 16.06% |
| 3 | QuantBatchMatmulV3（o_proj） | 37.301 | 7.22% |
| 4 | KeyPool | 34.995 | 6.78% |
| 5 | QuantBatchMatmulV3（q_b） | 18.046 | 3.49% |
| 6 | TransposeBatchMatMul（kv_b） | 15.242 | 2.95% |
| 7 | MatMulV3（indexer q 投影） | 14.350 | 2.78% |
| 8 | HcPre | 13.820 | 2.68% |
| 9 | TransposeBatchMatMul（输出反变换） | 12.514 | 2.42% |
| 10 | QuantBatchMatmulV3（q_a+kv_a） | 12.424 | 2.41% |

### 4.2 按功能分组

| 功能段 | 算子范围 | 耗时 (µs) | 占比 |
|---|---|---:|---:|
| Indexer 链路（#15–#36） | 投影+KeyPool+PoolKeyIndexer+辅助 | 265.55 | 51.4% |
| ┖ 其中 PoolKeyIndexer | #33 | 135.20 | 26.2% |
| ┖ 其中 KeyPool | #21 | 35.00 | 6.8% |
| ┖ 其余小算子（22 项） | Cast/Gather/MatMul/LN/Triton 等 | 95.35 | 18.5% |
| MLA 投影/量化/cache（#2–#14） | 三投影+量化+norm+写入 | 93.70 | 18.1% |
| 稀疏 attention 主核（#37） | KvQuantSparseFlashAttentionVllm | 82.97 | 16.1% |
| Epilog（#38–#40） | 反变换+量化+o_proj | 54.64 | 10.6% |
| mHC（#1+#41） | HcPre+HcPost | 19.70 | 3.8% |

### 4.3 碎皮开销

单项耗时 <7 µs 的算子共 **29 项**，合计 **122.87 µs，占整层 23.8%**（Cast×4、Slice×3、RmsNorm×3、DynamicMxQuant×3、Gather×2、Triton 辅助核×3、LayerNorm/Muls/ConcatD/ScatterPaCache/Equalscalar/MaskedFill/TensorMove/DynamicQuantV2/HcPost 等）。其中 Indexer 链路内的 22 项碎皮（95.35 µs）已接近稀疏 attention 主核本身的耗时。

### 4.4 DSA 专属算子：8 个名称 / 9 个执行条目，合计 298.67 µs（57.8%）

指**只有 DSA 层会执行**的算子（KDA/MoE/dense 层均不产生）：

| 排名 | 算子 | §3 条目 | 单层耗时 (µs) | 占整层 |
|---|---|---:|---:|---:|
| 1 | PoolKeyIndexer | #33 | 135.201 | 26.17% |
| 2 | KvQuantSparseFlashAttentionVllm | #37 | 82.965 | 16.06% |
| 3 | KeyPool | #21 | 34.995 | 6.78% |
| 4 | TransposeBatchMatMul（×2：kv_b 吸收 + 输出反变换） | #12 + #38 | 27.756 | 5.37% |
| 5 | ScatterPaCache | #14 | 4.956 | 0.96% |
| 6 | _write_keypool_caches_kernel | #28 | 4.542 | 0.88% |
| 7 | _prepare_nonempty_keypool_inputs_kernel | #29 | 4.184 | 0.81% |
| 8 | _pack_indices_kernel | #34 | 4.075 | 0.79% |
| **合计** | **8 个名称 / 9 条** | | **298.674** | **57.8%** |

说明：

1. **8 个名称对应 9 个条目**：TransposeBatchMatMul 在层内调用两次——Prolog 的 kv_b 吸收（#12，[32,64,256]×[64,256,512]）与 Epilog 的输出反变换（#38，反向收回 latent），两次权重与 shape 不同，无法合并。
2. **其余 32 条为通用算子名**（RmsNorm、QuantBatchMatmulV3、Cast、MatMulV3、Slice 等，KDA/MoE 层同样使用）；其中 Indexer 链上的 17 条实例（MatMulV3×4、Cast×4、GatherV2×2、LayerNormV4、Muls、DynamicQuantV2、Equalscalar、MaskedFill、TensorMove、Slice，合计 82.55 µs）功能上仅服务 DSA，是 §7 P1-1 碎皮治理的主要对象。
3. 因此严格口径下"DSA 优化收益"的上限为这 8 个算子（57.8%）；若加上 Indexer 链通用名实例，则为 26 条 / 381.23 µs（73.8%）。
4. 归属提醒：HcPre/HcPost（mHC）不在此列——`mhc: True` 为 78 层全局开关，KDA 层同样执行（见 §2.1）。

---

## 5. 实测 vs 仿真：模块级对账（本次关键发现）

PPT Slide 4 的仿真表只有 8 个模块。将 41 行实测算子按执行顺序切分后，**分段求和可与 PPT 图中标注值逐 µs 对齐**（图中标注 88.064 / 102.159 / 154.159 / 92.196 / 54.639 µs 即各模块实测对标值）：

| 仿真模块 | 仿真 (µs) | 实测分段（对应 §3 行号） | 实测 (µs) | 差值 | 状态 |
|---|---:|---|---:|---:|---|
| MHCPre | 6.803 | #1 HcPre | 13.820 | **+7.017** | 仿真低估 2 倍 |
| RmsNorm | 2.335 | #2 | 5.639 | **+3.304** | 仿真低估 2.4 倍 |
| MLAProlog: Q/KV | 56.395 | #3–#14（DMQ→ScatterPaCache） | 88.064 | **+31.669** | **最大缺口，仿真低估 56%** |
| KPoolIndexProlog | 102.159 | #15–#28（indexer q 投影→write_keypool） | 102.159 | 0.000 | ✅ 已校准 |
| LightningIndexer | 154.159 | #29–#34（prepare→pack_indices，含 PoolKeyIndexer） | 154.159 | 0.000 | ✅ 已校准 |
| SparseFlashAttention | 92.196 | #35–#37（TensorMove+Slice+KQSFAV） | 92.196 | 0.000 | ✅ 已校准 |
| MLAEpilog | 42.478 | #38–#40（TbMM+DMQ+o_proj） | 54.639 | **+12.161** | 仿真低估 29% |
| MHCPost | 6.106 | #41 HcPost | 5.884 | −0.222 | 基本一致 |
| **合计** | **462.63** | | **516.56** | **+53.93 (+11.7%)** | |

解读：

1. **Indexer 三大模块已精确校准**（KPoolIndexProlog / LightningIndexer / SparseFlashAttention 仿真=实测，误差 0.000 µs）。PPT 作者显然已用实测值校准过这三个模块 —— 这也意味着 26.2% 的 PoolKeyIndexer 耗时是可信的实测值。
2. **缺口全部在"投影 + 量化 + 搬运"碎皮段**：MLAProlog 差 +31.67 µs，主要是仿真未覆盖 Slice/RmsNorm/ConcatD/ScatterPaCache/量化等 12 项小算子；MLAEpilog 差 +12.16 µs；mHC 差 +6.8 µs。
3. **对 EP256 外推的直接影响**：Slide 7 的 DSA EP256 外推值 462.63 µs 直接沿用仿真值。若按实测校准比例修正，DSA EP256 应约 516.56 µs 量级（+11.7%），19 层合计约 +1.02 ms，端到端 52.619 ms 的外推将上修约 2%。**仿真模型中 MLAProlog/MLAEpilog/MHCPre/RmsNorm 四个模块需要用本次实测值重新校准**，否则外推系统性偏乐观。

> 对账方法说明：分段边界由 PPT 图中标注值反推并对 41 行求和验证，五处标注全部精确匹配（误差 <0.01 µs），对账可信。此映射为本报告推导，非 PPT 原文，建议与 PPT 作者确认一次。

---

## 6. EP256 外推视角（Slide 7，仅 DSA 口径）

| 口径 | EP16 实测 | EP16 仿真 | EP32 实测 | EP256 外推 | 外推假设 |
|---|---:|---:|---:|---:|---|
| DSA 单层 | 516.56 | 462.63 | 536 | 462.63 | 与 EP 无关（TP1 下 DSA 无专家并行通信，仿真表 AllReduce=0） |

- DSA 19 层合计：EP16 实测 9.81 ms（占端到端 45.402 ms 的 **21.6%**）；EP256 外推 19 × 462.63 = 8.79 ms（占 52.619 ms 的 16.7%）。
- 不确定度：o_proj（37.3 µs）/q_b（18.0 µs）等大 GEMM 属 PPT 所述"matmul 算子增量"类；TP1 下 DSA 目前无 AllReduce，EP256 若并行策略变化（如引入 TP/SP），DSA 的通信与 matmul 形状都会变，外推假设需在确定部署拓扑后复核。

---

## 7. 需要做什么：行动清单（按优先级）

### P0-1 合入 PoolKeyIndexer 优化提交并重测
- 依据：该算子占 DSA 层 26.2%（135.2 µs），是全模型单算子最大热点；profiling 报告 §4 已确认本次环境**未包含** ops-transformer 2026-10-30 优化提交 [`3437a42c`](https://github.com/hicann/ops-transformer/commit/3437a42c600979a7022b0ad70a1d8e5abebd6e66)（`feat:pool_key_indexer support int8 and perf`，两阶段 u16 radix TopK / group weight cache）。
- 动作：升级 CANN ops 包或以自定义 OPP 覆盖方式合入该提交 → 用与 11-11 相同的采集方法重跑 profile → 更新 LightningIndexer 模块耗时 → 重新外推。若该优化兑现 20–30%，DSA 单层可省 27–40 µs，端到端约省 0.5–0.8 ms（~1.5%）。

### P0-2 修正仿真模型 DSA 的四个未校准模块
- 依据：§5 对账，MLAProlog（+31.67）/ MLAEpilog（+12.16）/ MHCPre（+7.02）/ RmsNorm（+3.30），合计 +53.93 µs（+11.7%）。
- 动作：在仿真模型中为 MLAProlog/MLAEpilog 补上碎皮算子项（Slice/RmsNorm/ConcatD/ScatterPaCache/动态量化等，见 §3 #3–#14、#38–#40），修正 MHCPre/RmsNorm 的耗时模型；EP256 端到端外推 52.619 ms 预计上修约 2%。

### P1-1 Indexer 链路碎皮治理（约 95 µs/层，18.5%）
- Cast×4 + Gather×2 + Slice + Muls + TensorMove + Triton 辅助核×3 等共 22 项。方向：indexer 投影算子融合（多个 MatMulV3+Cast 链）、KeyPool 与 PoolKeyIndexer 融合（profiling 报告 §6.3 指出当前是"压缩/池化与打分分开的两个 kernel"，融合是明确候选）、Triton 辅助核合并。

### P1-2 KvQuantSparseFlashAttentionVllm 参数敏感性
- 82.97 µs（16.1%）。检查 index_topk=2048 与 tail 保留策略对耗时的影响，评估 topk 自适应/分层裁剪的收益空间。

### P2 其他
- o_proj（37.3 µs）与 q_b（18.0 µs）大 GEMM：属 Slide 7 指出的"matmul 增量"不确定度，EP256 拓扑确定后复核其形状与耗时假设。
- mHC：HcPre 实测 13.82 µs 显著高于仿真 6.803 µs，且其实现（hc_mult=4）值得单独看一眼是否有优化空间。

---

## 8. 复测与验证方法（沿用 profiling 报告 §8）

1. 采集窗口避开各 DP 补入的 prefill 段（选 DP0 首个 `prepare_prefill` 之前、4 请求稳定 decode 的片段；排除 start 边界与 4→3 请求变化）。
2. 完备性校验：每 rank `PoolKeyIndexer` / `KvQuantSparseFlashAttentionVllm` 调用数应 = 19 × 窗口轮数（本次 OFF/ON 为 798/874）。
3. 代表 CSV：OFF DP0 行号区间 133–190 覆盖 §3 全部 DSA 算子，可直接 diff 复查。
4. 环境身份：vllm-ascend `80eef2f`（`ljt/glm53-dspark-kda8`）+ CANN 9.2.1 + 驱动 25.6.rc3；若合入 P0-1 优化，需记录新 ops-transformer 版本并重新做源码级核对（方法见 profiling 报告 §4）。

---

## 附录：数据出处

| 数据 | 出处 |
|---|---|
| DSA 41 项算子实测耗时（EP16，516.56 µs） | PPT Slide 4 实测表（逐行求和 = 516.56，验证一致） |
| 仿真 8 模块耗时（462.63 µs） | PPT Slide 4 仿真表（EP16 仿真与 EP256 仿真同值） |
| 图中标注 88.064/102.159/154.159/92.196/54.639 µs | PPT Slide 4；本报告验证为各模块实测分段和 |
| EP32 实测 536 µs、EP256 外推 462.63 µs（DSA 行） | PPT Slide 7 |
| 算子 dtype/shape 证据、层结构、量化配置、环境版本 | SWA_nostack_profiling_report.md §2/§4/§6.2/§6.3/§7 |
| PoolKeyIndexer 优化提交缺失结论 | SWA_nostack_profiling_report.md §4（源码级对比，非版本号推测） |
| 模块对账表（§5） | 本报告推导：41 行按执行顺序切分求和，与图中标注逐 µs 匹配 |
