# GLM-5.3-Flash-10T 模型结构与基线算子链（2026-11-24）

> **范围**：本文只描述**基线（reference baseline）**的模型结构与算子执行顺序，不包含
> 任何已交付的优化版本（QMLAP / quant_mla_prolog、KeyPool token_kv、KQSFAV
> pair-merge、PoolKeyIndexer 变体等）。优化版本的收益与接入见
> `report/dsa_profiling/` 与 `report/dsa/` 下的专项报告。
>
> **依据**：
> - 模型配置：`network/stack/model/configs/glm5.3-flash-10T-ep8-l78-w4a4c8-kda8/config.json`
>   （`text_config`）
> - 模型/算子实现：`network/framework/vllm-ascend`（HEAD `80eef2fc3`）
> - 算子顺序与耗时：`optimize/_prof_extract/dp0_20261114/kernel_details.csv`
>   （decode 代表窗口，1121 次 DSA 层调用，介质数）
>
> **耗时口径**：每层、每算子 median（µs），decode（T≈32 token/rank）。
> 该 trace 的 MoE 段为 **EP16 规模**（router 112 logits，7 个 local expert）；
> EP8 为 56 experts。**算子顺序与职责不随 EP 规模变化**，MoE 段耗时仅作量级参考。

---

## 0. 一句话总结

GLM-5.3-Flash-10T 是 **78 层混合注意力**模型：**59 层 KDA（线性注意力） + 19 层 DSA
（稀疏 MLA）**，按 `K K K D` 的规律交错；每层共享同一个 **MoE FFN**（前 3 层为 dense）；
每个子层（attention / FFN）外面都包一层 **4 流 mHC（HcPre/HcPost）**。
DSA 层的计算分五段：**MLA prolog → Indexer（Q/W 投影 + KeyPool + PoolKeyIndexer）
→ 稀疏 attention（KQSFAV）→ 输出投影 → MoE**。

---

## 1. 模型规格

| 项 | 值 |
|---|---|
| 层数 | 78（`num_hidden_layers`） |
| 层类型 | 59 × KDA（`linear_attention`）+ 19 × DSA（`deepseek_sparse_attention`），DSA 层位于 3, 7, 11, …, 75 |
| hidden | 6144 |
| MLA | 64 heads；`q_lora=2048`、`kv_lora=512`、`qk_nope=256`、`qk_rope=0`（**NoPE**）、`v_head=256` |
| Indexer | 32 heads × 128 维；`index_topk=2048`（token 空间）/ `pool_size=4` → 512 个 pool；`index_kpool=4`；always-select-tail |
| KDA | Gated DeltaNet 类线性注意力；64 heads × 128；short-conv 核宽 4；gate 下界 −5 |
| MoE | 56 routed（EP8）/ 112（EP16）+ 1 shared；每 token top-16；`moe_intermediate=4096`；dense 层 `intermediate=12288`；sigmoid + `noaux_tc` 偏置；`routed_scaling=2.5`；`swiglu_limit=10` |
| mHC | `hc_mult=4`（4 条 residual stream），Sinkhorn 20 iters，`hc_eps=1e-6` |
| 词表 / 长度 | 154880 / 1048576 |
| 部署 | DP8/16 × TP1 × EP8/16；主 KV cache FP8；indexer KV cache FP8；DSpark draft + 7 spec tokens；`FULL_DECODE_ONLY` |

---

## 2. 全模型执行顺序

```
input_ids
  → Embedding
  → 78 × DecoderLayer（每个子层边界都有 mHC：HcPost 写回 4 流 → HcPre 混合）
  → Final RMSNorm
  → LM Head（logits）
```

单个 DecoderLayer：

```
        ┌─ attention 子层 ─────────────────────────────┐   ┌─ FFN 子层 ──────────────┐
x ──► HcPost(上一个子层写回) → HcPre(混合) → RMSNorm → Attention ──► HcPost → HcPre → RMSNorm → MLP/MoE ──► HcPost
                                                       （DSA 或 KDA）                              （MoE 或 dense）
```

- **mHC 的状态沿层传递**：`hc_post_pre` 把“上一个子层的 HcPost + 本子层的 HcPre”
  连在一起执行；`residual` 是 `[T, 4, 6144]`（4 条流），层 0 用 `hc_expand`
  复制 4 份，最后一层用 `hc_contract` 取平均。
- 每个子层各有一套 mHC 参数（attn / ffn），`mix_hc=(2+4)×4=24`，即 trace 里的
  `[24, 24576]` 权重。

---

## 3. DSA 层（19 层）：按执行顺序拆算子

耗时 = 基线 41-op 窗口的 median，T=32，单位 µs（`dp0_20261114`）。
段小计见每节末尾。

### 3.1 前置：mHC + 输入归一化/量化

| # | 算子（trace 名） | 形状 | 作用 | µs |
|---|---|---|---|---:|
| 1 | `HcPre`（npu_hc_pre_v2） | `[32,4,6144] × [24,24576]` | 4 流 hyper-connection 混合（Sinkhorn 权重），产出子层输入 | 14.18 |
| 2 | `RmsNorm` | `[32,6144]` | attention 输入 RMSNorm（gamma 6144） | 5.89 |
| 3 | `DynamicMxQuant` | `[32,6144]` | 隐状态 → MXFP8（E4M3 + E8M0/32）供 prolog 使用 | 5.42 |

> 小计 **25.49**。注意 HcPre 与 RMSNorm 是两个 kernel（`npu_hc_pre_v2` 只做混合）。

### 3.2 MLA prolog（基线拆解版，11 个 kernel）

| # | 算子 | 形状 | 作用 | µs |
|---|---|---|---|---:|
| 4 | `QbMM`（QuantBatchMatmul） | `[32,6144]×[2560,6144]` | 融合的 q_a(2048) + kv_a(512) 投影（W8A8 MXFP8，FP32 累加） | 12.70 |
| 5 | `Slice` | `[32,2560]→[32,2048]` | 切出 q_a | 3.00 |
| 6 | `RmsNorm` | `[32,2048]` | q_a RMSNorm → **q_c**（同时作为 indexer Q 投影的输入） | 5.45 |
| 7 | `Slice` | `[32,2560]→[32,512]` | 切出 kv_a（NoPE，无 k_pe） | 3.00 |
| 8 | `RmsNorm` | `[32,1,1,512]` | KV latent RMSNorm | 5.23 |
| 9 | `DynamicBlockQuant` | `[32,1,512]` | KV → FP8，每 128 元素一组，4 个 FP32 scale | 7.47 |
| 10 | `DynamicMxQuant` | `[32,2048]` | q_c → MXFP8（q_b 的输入） | 4.55 |
| 11 | `QbMM` | `[32,2048]×[16384,2048]` | q_b 上投影 → 64 heads × 256（NoPE） | 16.06 |
| 12 | `TransposeBatchMatMul` | `[32,64,256]×[64,256,512]` | **吸收 W_UK**（kv_b 的 K 部分乘进 Q）→ `[32,64,512]` | 15.23 |
| 13 | `ConcatD` | `[32,512]+[32,16]` | KV 写入 payload：512B FP8 latent + 4×FP32 descale = **528 B** | 4.65 |
| 14 | `ScatterPaCache` | `[32,1,528]` | 按 slot 分散写入主 MLA paged cache（`[blocks,128,1,528]` FP8） | 4.36 |

> 小计 **81.70**。prolog 还会把 q_c（BF16）交给 indexer，并写 KV cache。

### 3.3 Indexer prolog（Q 投影 + head weights）

| # | 算子 | 形状 | 作用 | µs |
|---|---|---|---|---:|
| 15 | `MatMulV3` | `[32,2048]×[4096,2048]` | indexer Q：wq_b @ q_c → `[32,32,128]`（基线为 BF16） | 13.83 |
| 16 | `Cast` | `[32,6144]` | hidden BF16 → FP32 | 4.38 |
| 17 | `MatMulV3` | `[32,6144]×[32,6144]` | head 权重（`hidden @ W_head^T`，FP32 输出） | 8.65 |
| 18 | `Cast` | `[32,32]` | head 权重 → BF16 | 1.93 |
| 19 | `Muls` | `[32,32]` | × `softmax_scale · N^-0.5` | 1.94 |

> 小计 **30.73**。输出是 PKI 的 `query`（Q，32 heads × 128）和 `weights`（每 token 32 个 head 权重）。

### 3.4 Indexer K 路径：KeyPool + tail 重投影 + cache 写

| # | 算子 | 形状 | 作用 | µs |
|---|---|---|---|---:|
| 20 | `GatherV2` | `[102386,256]` | 读取 tail/未完成 pool 的历史 K/G 状态 | 3.68 |
| 21 | **`KeyPool`** | `[32,6144]×[128,6144]×[128,6144]` | hidden 分别做 **K 投影 + Gate 投影**（各 128 维），LayerNorm，再按 **4 token 一组** 用 `softmax(G+ape)` 加权池化成 1 个 128 维 pooled key；未满组的状态写入 state cache | 35.05 |
| 22 | `GatherV2` | `[32,6144]` | 收集 MTP 回滚窗口的 retained hidden | 3.31 |
| 23 | `MatMulV3` ×2 | `[32,6144]×[128,6144]` | 对 tail token 重算 K 和 Gate（KeyPool 之外的部分） | 15.30 |
| 24 | `Cast` ×2 | `[32,128]` | FP32 → BF16 | 3.16 |
| 25 | `LayerNorm` | `[32,128]` | tail K 归一化 | 6.06 |
| 26 | `_write_keypool_caches`（Triton） | — | 把 pooled key（FP8 + per-pool descale）写入 indexer cache `[blocks,32,1,128]`，把 tail 的原始 K/G（FP32）写入 tail cache | 4.56 |

> 小计 **71.12**。KeyPool 是“4 token → 1 个 128 维 key”的压缩器，indexer 的
> 打分空间因此是 **pool 空间**（序列长度 /4）。

### 3.5 PoolKeyIndexer 适配层 + PKI + 索引打包

| # | 算子 | 形状 | 作用 | µs |
|---|---|---|---|---:|
| 27 | `_prepare_nonempty_keypool_inputs`（Triton） | — | 追加一个 dummy request，规避 CANN PKI 的 zero-work 路径；生成 per-request 的 seq/tail/block_table | 4.16 |
| 28 | `DynamicQuantV2` | `[33,32,128]` | Q 按 (token, head) 动态量化 → FP8 + per-row descale | 5.19 |
| 29 | `Equal` | `[33,32]` | `q_descale == 0` | 2.88 |
| 30 | `MaskedFill` | `[33,32]` | 零 scale 行置 1.0（PKI 要求 descale 为正） | 2.81 |
| 31 | **`PoolKeyIndexer`** | Q `[33,32,128]` × pool cache `[22820,32,1,128]` | pool 级打分：`Σ_h w·ReLU(q·k)`，causal 可见性，top-2048 token = **top-512 pool**，每个 pool 展开成 4 个 token 索引，再追加尾部 token → `[33,2051]` | 135.42 |
| 32 | `_pack_indices`（Triton） | — | 把索引写进共享 topk buffer `[MBT512, 2176]`（2048+3 向上取整到 128 的倍数） | 3.84 |

> 小计 **154.30**。PKI 是全层最大的单算子（约占 DSA 层 1/4）。

### 3.6 稀疏 attention（KQSFAV）

| # | 算子 | 形状 | 作用 | µs |
|---|---|---|---|---:|
| 33 | `TensorMove`（Cat） | `[32,64,512]` | 吸收后的 Q 拷成 SFA 需要的连续布局（2 MB） | 4.35 |
| 34 | `Slice` | `[512,2176]→[32,2051]` | 从共享 topk buffer 取本 step 的索引 | 4.71 |
| 35 | **`KvQuantSparseFlashAttentionVllm`** | Q `[32,64,512]` BF16；KV `[22820,128,1,528]` FP8；idx `[32,1,2051]`；`pool_size=4` | 稀疏 MLA（吸收式、NoPE）：按索引取 512 个 pool × 4 = 2048 个 KV token + tail，做 FP8 KV 的 flash attention；每个 pool 的 4 个连续 token 合并读取 | 83.70 |

> 小计 **93.06**（含前两项）。

### 3.7 输出投影（MLA epilogue）

| # | 算子 | 形状 | 作用 | µs |
|---|---|---|---|---:|
| 36 | `TransposeBatchMatMul` | `[32,64,512]×[64,512,256]` | **吸收 W_UV**（kv_b 的 V 部分）→ `[32,64,256]` | 12.76 |
| 37 | `DynamicMxQuant` | `[32,16384]` | attention 输出 → MXFP8 | 5.33 |
| 38 | `QbMM` | `[32,16384]×[6144,16384]` | o_proj → `[32,6144]` | 37.11 |

> 小计 **55.20**。o_proj 是带宽 roofline 大 GEMM。

### 3.8 子层收尾

| # | 算子 | 作用 | µs |
|---|---|---|---:|
| 39 | `HcPost`（npu_hc_post） | attention 输出按 post_mix/comb 写回 4 条 residual 流 | 5.94 |

### 3.9 DSA 层合计

| 段 | µs |
|---|---:|
| mHC + 输入归一化/量化 | 25.49 |
| MLA prolog | 81.70 |
| Indexer prolog（Q/W） | 30.73 |
| Indexer K 路径（KeyPool/tail/cache） | 71.12 |
| PKI 适配 + PKI + pack | 154.30 |
| SFA 前 glue | 9.06 |
| 稀疏 attention | 83.70 |
| 输出投影 | 55.20 |
| HcPost | 5.94 |
| **合计** | **517.24** |

（与既有 41-op 窗口口径 516.56 µs 一致。）

---

## 4. KDA 层（59 层）：按执行顺序拆算子

KDA 是 Gated DeltaNet 类线性注意力（Kimi Delta Attention），每层维护**请求级
recurrent state + conv state**，decode 时逐 token 递推，不需要 KV cache 增长。

| # | 算子 | 形状 | 作用 | µs |
|---|---|---|---|---:|
| 1 | `HcPre` | — | mHC 混合（同 DSA） | 14.18 |
| 2 | `RmsNorm` | `[32,6144]` | 输入归一化 | 5.89 |
| 3 | `DynamicMxQuant` | `[32,6144]` | 输入 → MXFP8 | 5.42 |
| 4 | `QbMM` | `[32,6144]×[24896,6144]` | **融合的 q/k/v/b/f_a/g_a 投影**（6 个投影一次 GEMM）：3×8192 + 64 + 128 + 128 = 24896 | 76.62 |
| 5 | `Slice` ×4 | `[32,24896]` | 切出 q/k/v（24576）、b=beta（64）、f_a（128）、g_a（128） | 11.04 |
| 6 | `DynamicMxQuant` ×2 | `[32,128]` | f_a/g_a → MXFP8 | 10.16 |
| 7 | `QbMM` ×2 | `[32,128]×[8192,128]` | **f_b_proj**（低秩 decay/dt 投影）与 **g_b_proj**（低秩输出门投影） | 7.76 |
| 8 | `CausalConv1d` | `[32,24576]`，FP32 权重 | q/k/v 合并的 depthwise 短卷积（核宽 4，带 conv state） | 18.64 |
| 9 | `RecurrentKda` | — | **gated delta-rule 递推**：用 beta、decay gate、A_log/dt_bias 更新请求级 recurrent state，输出 `[32,64,128]` | 68.73 |
| 10 | `ScatterUpdate` | `[32,64,128]` | 把新的 recurrent state 写回 state cache（spec-decode 时按 accepted tokens 回滚） | 4.31 |
| 11 | `layer_norm_gated_fwd` | `[32,64,128]` | 输出 RMSNorm + sigmoid 门控（g_b 分支） | 5.21 |
| 12 | `DynamicMxQuant` | `[32,8192]` | 输出 → MXFP8 | 5.28 |
| 13 | `QbMM` | `[32,8192]×[6144,8192]` | o_proj → `[32,6144]` | 20.11 |
| 14 | `HcPost` | — | mHC 写回 | 5.94 |

> attention 段小计 **239.2**（不含 Hc）；含 Hc 约 **259.3**。
> KDA 的 state 是 **FP32**；spec-decode 还要保留 RecoverSSM 的 float32 修正记录，
> 因此 KDA 层不写主 KV cache，也不做 topk。

---

## 5. FFN 子层：MoE（第 3 层之后） / dense（前 3 层）

### 5.1 MoE 块（EP16 口径，每层）

| # | 算子 | 形状 | 作用 | µs |
|---|---|---|---|---:|
| 1 | `HcPre` | — | FFN 子层 mHC 混合 | 14.18 |
| 2 | `RmsNorm` | `[32,6144]` | FFN 输入归一化 | 5.89 |
| 3 | `MatMulV3`（router） | `[32,6144]×[112,6144]` | gate 打分（FP32 logits；56 routed 为 EP8） | 9.36 |
| 4 | `MoeGatingTopK` | `[32,112]` | sigmoid + `e_score_correction_bias` + group topk + 重归一化 + `routed_scaling=2.5` → top-16 experts | 5.09 |
| 5 | `MoeDistributeDispatchV3` | — | EP all-to-all：把 token 发往持有其专家的 rank | 37.76 |
| 6 | `GroupedMatmulSwigluQuantV2` | `[3584,6144]×7×[8192,6144]` | 7 个 local expert 的 **gate+up 合并 GEMM + SwiGLU + clamp(10) + 量化** | 95.03 |
| 7 | `GroupedMatmulV4` | `[3584,4096]×7×[6144,4096]` | 7 个 local expert 的 **down 投影** | 46.54 |
| 8 | `MoeDistributeCombineV3` | — | all-to-all 收回 + 按 gating 权重求和 | 47.03 |
| 9 | `ForeachAddListV2` | `[32,6144]` | residual 相加（共享专家结果也在此合入） | 6.93 |
| 10 | `HcPost` | — | mHC 写回 | 5.94 |

> 小计 **273.75**（EP16 trace；EP8 的 dispatch/combine 规模更小）。
> **共享专家**（1 个，intermediate 4096）在**独立 stream** 上与 routed MoE 并行计算
> （`npu_stream_switch(shared_experts_calculation_stream)`），所以在主 stream 的
> 窗口里看不到它的 kernel。

### 5.2 dense FFN（前 3 层）

`hidden → gate/up 12288 → SwiGLU + clamp → down 6144`，走普通 `Glm5NextMLP`，
不是 MoE（无 dispatch/combine）。

---

## 6. 缓存与元数据（DSA 层）

| 缓存 | 形状 / dtype | 写入者 | 消费者 |
|---|---|---|---|
| 主 MLA KV cache | `[blocks,128,1,528]` FP8（512B latent + 4×FP32 descale） | prolog `ScatterPaCache` | KQSFAV |
| indexer pool cache | `[blocks,32,1,128]` FP8（block=32 pool=128 token） | `_write_keypool_caches` | PoolKeyIndexer |
| indexer scale cache | `[blocks,32,1]` FP32（per-pool descale） | `_write_keypool_caches` | PoolKeyIndexer |
| KeyPool state cache | `[...,2×128]`（K/G 历史） | `KeyPool` | `KeyPool`（下个 step） |
| tail cache | `[blocks, cap, 2×128]` FP32 | `_write_keypool_caches` | 下一 step 的 KeyPool/tail 重投影 |
| topk indices buffer | `[MBT512, 2176]` INT32（2048+3 向上取整 128） | `_pack_indices` | KQSFAV |
| KDA conv/recurrent state | FP32（per request, mamba cache） | `CausalConv1d`/`RecurrentKda`/`ScatterUpdate` | 下一个 token |

---

## 7. 关键概念速查

- **吸收式 MLA（NoPE）**：`qk_rope_head_dim=0`，KV 只存 `kv_lora=512` 的 latent；
  Q 侧先把 `q_b` 的 nope 部分乘上 `W_UK`（`[64,256,512]`）变成 512 维，attention
  直接在 latent 空间做点积；输出再用 `W_UV`（`[64,512,256]`）还原成 256 维/head。
- **C8 / 528B**：主 KV cache 每 token 的 payload = 512 个 FP8 字节（latent）+
  4 个 FP32 scale（每 128 元素一组）= 528 B。SFA 和 LI（indexer）都用 FP8。
- **Pool（池化）**：indexer 的 Key 侧按 4 个连续 token 压缩成 1 个 128 维 key
  （KeyPool：K 投影 + LayerNorm + `softmax(G+ape)` 加权）。因此 PKI 在 **pool 空间**
  选 top-512，再展开成 2048 个 token 索引；不足一组的尾部 token 直接追加（≤3 个）。
- **topk 宽度 2051 / 2176**：逻辑宽度 = `index_topk(2048) + pool_size-1(3) = 2051`；
  共享 buffer 按 128 对齐到 2176，SFA 取 `[T,2051]`。
- **mHC（multi-way hyper-connections）**：residual 流从 1 条变成 4 条；
  `HcPre` 用 Sinkhorn 求子层输入/残差的混合系数，`HcPost` 把子层输出写回 4 条流；
  L 层首尾分别做 `hc_expand` / `hc_contract`。
- **KDA 递推 state**：每请求一份 FP32 recurrent state + conv state，decode 时逐 token
  更新；spec-decode 用 accepted-token 数回滚（RecoverSSM 另存 float32 修正记录）。
- **MTP / DSpark**：checkpoint 有 1 个 MTP 层；实际部署用 DSpark draft 模型做 7 token
  投机解码（`num_speculative_tokens=7`）。`index_share_for_mtp_iteration=true`：MTP
  迭代层复用同一份 topk 索引（`compute_topk=False`，只更新 cache 不重算 topk）。
- **EP 规模**：同层专家数随 EP 变化（EP8: 56 routed = 7/rank；EP16: 112 = 7/rank），
  router logits 数与 dispatch 规模随之变化；模型其余结构不变。

---

## 8. 基线耗时汇总（decode，每层）

| 层类型 | 段 | µs |
|---|---|---:|
| DSA（19 层） | attention 子层（41-op 窗口，含 HcPre/HcPost） | **517.2** |
| KDA（59 层） | attention 子层（含 HcPre/HcPost） | **≈259.3** |
| 每层（3 层之后） | FFN 子层 MoE（含 HcPre/HcPost，EP16 口径） | **≈273.8** |

> 说明：以上是**串行流**上的算子时间之和，用来回答“钱花在哪”；
> 不同 stream 之间（如共享专家、部分通信/计算重叠）不能直接相加成端到端。
> DSA 层的 517 µs 中，PoolKeyIndexer（135）+ KQSFAV（84）+ o_proj（37）已占约一半；
> prolog（82）+ indexer Q/W（31）+ KeyPool/tail（71）是主要的“小算子串行”段。

---

## 9. 算子职责一句话版

| 算子 | 一句话 |
|---|---|
| `HcPre` / `HcPost` | 4 流 hyper-connection 的混合 / 写回（每个子层各一对） |
| `RmsNorm` | 每行 RMS 归一化（hidden / q_a / kv / KDA 输出） |
| `DynamicMxQuant` | 动态 MXFP8 量化：E4M3 + 每 32 元素一个 E8M0 scale |
| `DynamicBlockQuant` | KV 分组 FP8 量化：每 128 元素一个 FP32 scale（写 528B cache） |
| `QbMM`（QuantBatchMatmulV3） | 量化权重 GEMM（W8A8/MXFP8，FP32 累加） |
| `MatMulV3` | BF16 GEMM（indexer Q、head weights、router、tail K/G） |
| `TransposeBatchMatMul` | 带转置的批量 GEMM（MLA 的 W_UK / W_UV 吸收） |
| `ConcatD` | 拼接 KV latent 与 4 个 FP32 scale → 528B |
| `ScatterPaCache` | 按 slot 分散写 paged KV cache |
| `KeyPool` | hidden → K/G 投影 + LayerNorm + 4-token 池化（pooled key）+ 写 state |
| `PoolKeyIndexer` | pool 级相关性打分 + causal top-k（512 pool）→ 展开 2048 token 索引 + tail |
| `KvQuantSparseFlashAttentionVllm` | FP8 KV 的稀疏 flash attention（吸收式 MLA，按 pool 展开 4 token） |
| `DynamicQuantV2` | per-(token,head) FP8 动态量化（PKI 的 Q 输入） |
| `MoeGatingTopK` | sigmoid 打分 + 偏置 + group top-k + 重归一化 + 缩放 |
| `MoeDistributeDispatchV3` / `CombineV3` | EP all-to-all 收发 token |
| `GroupedMatmulSwigluQuantV2` | 多专家 gate/up GEMM + SwiGLU + 量化 |
| `GroupedMatmulV4` | 多专家 down GEMM |
| `RecurrentKda` | gated delta-rule 线性注意力递推（含 per-request state） |
| `CausalConv1d` | KDA 的短因果卷积（核宽 4） |
| `layer_norm_gated_fwd` | RMSNorm + sigmoid 门控（KDA 输出） |

---

## 10. 参考

- 优化空间与已交付算子：`report/dsa/dsa_fusion_analysis_20261119.md`、
  `report/dsa_profiling/REPORT_20261123_EP8_MAIN_AND_QMLAP_V3.md`
- 已交付算子清单：`optimize/final_ops/README.md`
- 基线 trace：`optimize/_prof_extract/dp0_20261114/kernel_details.csv`
- 模型配置：`network/stack/model/configs/glm5.3-flash-10T-ep8-l78-w4a4c8-kda8/config.json`
