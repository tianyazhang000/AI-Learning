# DSA 算子融合机会分析（2026-11-19）

- 目的：从**算子融合**角度回答"DSA 还有哪些优化点"。只分析，不改代码。
- 数据基础：`optimize/_prof_extract/dp0_20261114/kernel_details.csv` 的 41 项
  DSA 代表窗口（516.56 µs/层，19 层，端到端 45.402 ms）、
  `report/dsa/dsa_optimization_candidates_20261118.md`、
  `report/dsa/dsa_operators_analysis.md`，以及本机 vllm-ascend
  `009bdfdb4`（main）与 ops-transformer/CANN 9.2.1 源码。
- 已完成（按 2026-11-19 更新后的 ops 版本核对）：`KvQuantSparseFlashAttentionVllm`
  82.97 → ~57-60 µs、`KeyPool` 35.06 → 18.64 µs（trace 折算）。
  **`PoolKeyIndexer` 的 trace kernel 是 `5f3cfd…` = 3437a42c，即 profiling
  部署已经使用该版本**；本任务的 A/B 基线是 CANN 内置的 7c856cf6a
  （`b5b71179…`），不是 profiling 实际运行的 kernel，因此 PKI 的
  "135.2 → 40" 不能算作线上增量。当前 DSA 层按 kernel 级优化粗算
  **~474-477 µs**（516.56 − KQSFA ~23-26 − KeyPool 16.4）。
- **重要前提（版本漂移）**：trace 采集自 vllm-ascend `80eef2f`；本机 main
  是 `009bdfdb4`。main 已经内置了多项大融合（PROLOG_V3、multistream、
  `rms_norm_dynamic_quant`、共享 hidden quant）。如果部署会升级到 main，
  一部分"trace 里的融合机会"已经不存在；如果继续用 trace 分支，则应优先
  升级/回移这些融合，而不是手写小融合。**动手前必须先确认部署分支并重采
  41 项窗口。**

---

## 0. 结论速览

| 场景 | 融合空间（估计） | 最大单项 |
|---|---:|---|
| **更新后 ops（2026-11-19）** | **~88-117 µs/层**（当前 ~474 µs 层的 19-25%） | `mla_prolog_v3` 整段 prolog+C8 KV 写 30-45；KeyPool v2（tail+head）34-42；PKI 适配层 13-17 |
| 不升级 prolog（只做 KPool 链） | ~76-94 µs/层（16-20%） | KeyPool v2 34-42；PKI 适配层 13-17；epilogue/pre 11-13 |

> 以 §9 的"基于更新后 ops"重估为准；§1-§7 保留较早的分链分析，
> 其中 PKI "135.2 → 40/56" 已被 §8/§9 修正为 **保持 135.2**。

- 单算子优化已经做完的三个（KQSFAV / PoolKeyIndexer / KeyPool）不再重复；
  下面全部是**跨算子边界**的机会。
- 不建议融合：`o_proj`/`q_b` 等带宽 roofline GEMM（2.1-2.7 TB/s）、
  3 个 BF16 GEMM 的 tiling 问题、HcPre/HcPost（全模型共享，另立任务）。

---

## 1. trace 41 项按"融合链"分组

（µs/层，来自 41 行窗口；已优化的三项标注优化后值。）

| 链 | trace # | 算子 | 现状 µs | 优化后 µs |
|---|---|---|---:|---:|
| **A. MLA prolog 输入链** | 2,3 | RmsNorm[32,6144] + DynamicMxQuant | 10.40 | main: PROLOG_V3 |
| | 4 | QuantBatchMatmulV3 q_a+kv_a | 12.42 | 同左（融合进 prolog） |
| | 5,6,7 | Slice + RmsNorm[32,2048] + Slice | 11.64 | 同左 |
| | 8,9,10 | RmsNorm[32,512] + DynamicBlockQuant + DynamicMxQuant | 16.30 | 同左 |
| | 11,12 | QbMM q_b + TbMM kv_b | 33.29 | 同左 |
| | 13,14 | ConcatD + ScatterPaCache | 9.66 | 同左 |
| **B. Indexer 输入链** | 15 | MatMulV3 indexer q 投影 | 14.35 | 不变 |
| | 16-19 | Cast + MatMulV3 head weights + Cast + Muls | 16.51 | 不变 |
| | 20 | GatherV2 state | 3.98 | 不变 |
| **C. KeyPool 链** | 21 | **KeyPool** | 35.06 | **18.64** |
| | 22-27 | Gather + MatMul key + Cast + LayerNorm + MatMul gate + Cast（tail 重投影） | 27.79 | 不变 |
| | 28 | `_write_keypool_caches` | 4.54 | 不变 |
| **D. PoolKeyIndexer 适配层** | 29-32 | `_prepare_nonempty` + DynamicQuantV2 + Equal + MaskedFill | 14.88 | 不变 |
| | 33 | **PoolKeyIndexer** | 135.20 | **135.20（trace 已是 3437a42c）** |
| | 34 | `_pack_indices` | 4.08 | 不变 |
| **E. SFA 前后** | 35,36 | TensorMove + Slice | 9.23 | 待确认 main |
| | 37 | **KvQuantSparseFlashAttentionVllm** | 82.97 | **~57-60** |
| | 38,39 | TbMM out + DynamicMxQuant | 17.33 | 不变 |
| **F. Epilog** | 40 | QbMM o_proj | 37.30 | 不变（roofline） |
| | 41 | HcPost | 5.88 | 共享，另立任务 |

---

## 2. main / PROLOG_V3 场景的融合机会（推荐主战场）

### F1. KeyPool tail 重投影 + cache 写融合（最大单项）

- **现状**：`indexer_kpool.py::_forward_cann` 在 KeyPool 之后再算
  `tail_hidden = gather(hidden, retained_indices)`、
  `tail_key = F.linear(tail_hidden, key_weight)` + LayerNorm +
  `tail_gate = F.linear(tail_hidden, gate_weight)`，然后
  `_write_keypool_caches` 写 tail/indexer cache。trace 27.79 + 4.54 = 32.3 µs。
- **融合点**：KeyPool 内部**已经**用同一个 hidden 算了 `hidden @ [wk; gate]`
  和 LayerNorm，只是不输出 per-token K/G。扩展 KeyPool 输出
  （per-token K、gate，或按 retained_indices 的 tail 两项）+ 在 epilogue
  直接写 cache，调用方删掉 Gather + 2×MatMul + LayerNorm + 2×Cast +
  `_write_keypool_caches`。
- **预计节省**：**24-28 µs/层**。
- **代价/风险**：KeyPool 输出契约变更（新增输出 tensor，带宽很小
  2×T×128×4B）；tail 数值路径（LayerNorm 顺序）需要 CPU golden；
  MTP 回滚窗口语义必须保持。
- **依赖**：KeyPool 已完成 6 核优化，可在同一算子上做 v2，不重复已有工作。

### F2. head-weight 投影并入 KeyPool 的现有 GEMM

- **现状**：`weights = F.linear(hidden.float(), _head_weight_f32) * scale`
  （trace #16-#19 = 16.51 µs：Cast + MatMul + Cast + Muls）。
- **融合点**：KeyPool 的 GEMM 已经加载了 `hidden` 和 `[wk; gate]` 权重；
  把 `W_head`（n_head×hidden）拼进同一个 B 矩阵，N 从 256 增到
  256+n_head（约 +12-25%），**hidden 不再二次加载**，GEMM 多出的计算可忽略；
  head weights 作为新输出直接给 PoolKeyIndexer。
- **预计节省**：**10-14 µs/层**（删掉 4 个 kernel 的 launch 和 GM 往返）。
- **代价/风险**：当前 head 投影是 **FP32**（`_head_weight_f32`），KeyPool
  的 GEMM 是 BF16。改 BF16 会改变 topk 边界分数，需要按 PKI 的
  "pool set/topk 重合率 + 边界分数" 口径验证；也可保留 FP32 小 GEMM 在
  KeyPool 内单独做（省 launch 但省不了 FP32 计算）。
- **备选**：把 hidden + W_head 作为 PoolKeyIndexer 的新输入，在 op 内部算
  FP32 小 GEMM；省 10-12 µs，精度风险更低，但 op 输入更重。

### F3. PoolKeyIndexer 适配层融合（承接已完成的 PKI 优化）

- **现状**（trace #29-#34 + #20）：
  `_prepare_nonempty` 4.18 + `DynamicQuantV2` 5.02 + `Equal` 2.91 +
  `MaskedFill` 2.77 + `_pack_indices` 4.08 + `GatherV2 state` 3.98
  = **22.94 µs**，全部只服务于 PoolKeyIndexer 的输入/输出适配。
- **融合点**：
  1. Q 量化：让 PoolKeyIndexer 直接吃 BF16 Q（内部量化），或把量化融进
     indexer q 投影的 epilogue；
  2. Equal/MaskedFill：`mask_mode=3` 语义已经内置，删除调用方 mask；
  3. `_pack_indices`：用 `3437a42c` 的 `sparse_indices_mode=1`（compact），
     输出直接是目标布局；
  4. `_prepare_nonempty`：先在 A5 上确认 zero-work 路径是否已修复，修复则
     直接删除；否则并入 op 的 dummy 处理；
  5. state Gather：把 `tail_cache + 索引` 直接传给 KeyPool/PoolKeyIndexer，
     由 op 内部加载。
- **预计节省**：**13-17 µs/层**（其中 compact 4.08 和 dummy 4.18 是几乎
  确定的；其余需要 op 契约改动）。
- **代价/风险**：PoolKeyIndexer 已优化过 topk kernel，本项只动输入/输出
  适配，不重复 kernel 工作；需保持 mask/topk 语义逐项等价。

### F4. SFA 前的 TensorMove + Slice

- **现状**（trace #35,#36 = 9.23 µs）：absorbed Q 的 2 MB TensorMove +
  索引/布局 Slice。
- **融合点**：让 TbMM/上游直接写 KQSFAV 需要的布局，或 KQSFAV 接受
  TbMM 的输出 stride；Slice 前移到 `_pack_indices` 的输出布局。
- **预计节省**：**7-8 µs/层**。
- **前提**：先在 main 上确认这两个 op 是否仍存在（PROLOG_V3 路径可能已经
  消除了 TensorMove）；若已消除，本项归零。

### F5. Epilogue：TbMM out + DynamicMxQuant

- **现状**：trace #38+#39 = 17.33 µs；quant 的输入就是 TbMM 的输出（2 MB）。
- **融合点**：把 DynamicMxQuant 融进 TbMM 的 fixpipe/vector epilogue，
  省一次 2 MB GM 往返 + launch。
- **预计节省**：**4-5 µs/层**。
- **风险**：TbMM 是 builtin；需要自定义 epilogue 或 CANN 增强，改动风险中等。

### F6. 小算子 launch 地板

- 41 项里 29 项 <10 µs（122.87 µs，占 23.8%），绝大多数是 32×128 级数据，
  主成本是 launch/同步（1.5-2 µs/核）。把 3-5 个碎皮并进相邻 kernel，
  即使合并后 kernel 不变快，也能省 **5-10 µs/层**。
- 候选：Cast/Muls（并入 GEMM epilogue）、Slice（并入 norm/GEMM 偏移输入）、
  ConcatD（并入 quant/scatter）、Gather（并入 op 输入加载）。
- 这一项分散，适合在 F1-F5 落地时顺带做，不单独立项。

---

## 3. trace 旧分支场景：prolog 大融合（升级/回移优先）

如果部署仍停留在 trace 的 `80eef2f`（NATIVE prolog），那么 **#2-#14
共 93.71 µs/层** 是最大的融合空间，但正确动作是**升级/回移 main 已有的
融合路径**，而不是自己手写小融合：

1. **PROLOG_V3 单算子融合**（`sfa_v1.py:1443`）：
   `npu_mla_prolog_v3` 一次完成 q_a/q_b/kv_a/kv_b 投影、RMSNorm、RoPE、
   **C8 KV cache 写**（`kv_cache_quant_mode=3` + `ckvkr_repo_mode=1` +
   `quant_scale_repo_mode=1`）。trace 的 #2-#14（RmsNorm/quant/QbMM/TbMM/
   Concat/Scatter）在 main 上大多由 1 个 op 替代。保守估计 **省 30-45 µs/层**。
2. **multistream overlap**（`dsa_v1.py:2746`）：把 Vector 量化与 Cube GEMM
   分 3 段并行、共享 hidden quant，不是严格融合但同样省时（数 µs，需实测）。
3. **norm+quant 现成融合**：`rms_norm_dynamic_mx_quant` /
   `npu_rms_norm_dynamic_quant`（CANN 已提供；main 的 W8A8/MX 路径已在用）。
   两个 MX 对（#2+#3、#6+#10）可省 **7-8 µs/层**。
4. **C8 KV 写链独立融合**（若不能升级 PROLOG_V3）：
   `RmsNorm + DynamicBlockQuant + interleave_rope + Concat(scale) +
   ScatterPaCache` 现在是 4-5 个 kernel（trace 21.5 µs，main 还多一个
   interleave_rope）。CANN 的 `kv_rmsnorm_rope_cache` 不支持 C8 block quant，
   但可作为实现参考；做一个 C8 版本可省 **9-12 µs/层**。这是旧分支上
   最值得写的自定义 kernel。
5. **Slice 折叠**：#5+#7（6.24 µs）→ norm 直接吃带 offset 的输入，
   省 **3-4 µs/层**。

---

## 4. 不建议/低优先级

| 项 | 原因 |
|---|---|
| o_proj（37.30）、q_b（18.05）融合 | 权重带宽已接近 roofline（2.7/2.1 TB/s），融合只省一次 launch（≤2 µs） |
| 3 个 BF16 GEMM 的 tiling | 不是融合问题；有效带宽 1.5-1.8 TB/s，属 tiling/布局，收益不确定 |
| HcPre/HcPost（全模型 3.2 ms/forward） | 全模型共享，不属于 DSA 专项；可另立任务 |
| 把整个 DSA 层做成一个 mega-kernel | 跨 cube/vector 多阶段、跨 4 个请求，同步/workspace 风险极高，不建议 |

---

## 5. 精度与验证风险（融合特有）

1. **norm+quant 融合**改变 MX/block scale 的舍入 → 会改变 indexer/topk 的
   边界分数。不能只看 tensor 误差，要按 PoolKeyIndexer 的
   "pool set + topk 重合率 + 边界分数" 口径验证。
2. **head-weight 投影 BF16 化**直接影响 topk 权重，属于精度敏感路径；
   优先考虑在 op 内保留 FP32。
3. **tail 融合**改变 LayerNorm/累加顺序，需要 CPU golden + 非对齐 state case。
4. 每个融合候选都要走完整流程：全量精度 → 同 device 配对性能 →
   独立复核；不能把不同 session 的绝对耗时混在一个加速比里。

---

## 6. 建议路线

**Phase 0（先做，0.5-1 天）**
- 确认 GLM-10T 的部署分支/backend（trace `80eef2f` vs main `009bdfdb4`），
  在 main 上用同一冻结 case 重采 41 项窗口，标出哪些 trace 算子已消失
  （PROLOG_V3 已融合）。这一步决定后面做"升级"还是"新融合"。

**Phase 1（main 场景，确定性最高）**
1. **F1 KeyPool tail + cache 写融合**：24-28 µs/层。
2. **F3 PKI 适配层融合**（compact + mask + dummy + state gather）：
   13-17 µs/层；紧接着已完成的 PKI 优化。
3. **F2 head-weight 并入 KeyPool GEMM**：10-14 µs/层（与 F1 同一个 op，
   建议合并成一个 KeyPool v2 任务）。

**Phase 2**
4. **F5 epilogue quant 融合**：4-5 µs/层。
5. **F4 TensorMove/Slice 消除**（先确认 main 是否仍有）：7-8 µs/层。
6. **F6 小算子合并**：5-10 µs/层。

**Phase 3（若部署停在旧分支）**
7. 升级/回移 **PROLOG_V3 + multistream**（30-45 µs/层），优先级高于手写
   norm+quant 小融合。
8. 若不能升级，写 **C8 KV 写融合 kernel**（9-12 µs/层）。

**粗算总收益**：main 场景 **~60-80 µs/层**（当前 ~474 µs 层的 13-17%，
端到端约 19 层 × 70 µs ≈ 1.3 ms，~2.9%）；旧分支场景再加 40-60 µs/层。

---

## 7. 关键源码位置

```
/vllm-workspace/vllm-ascend/vllm_ascend/
  models/glm5next/attention.py         # wk+head 权重合并容器、Indexer 定义
  attention/indexer_kpool.py           # KeyPool/PoolKeyIndexer 调用链、tail 重投影
  ops/triton/glm5_next_cann_keypool.py # _prepare_nonempty/_pack_indices/_write_keypool_caches
  attention/sfa_v1.py                  # PROLOG_V3（npu_mla_prolog_v3）、C8 KV 写
  attention/dsa_v1.py                  # _mla_prolog_multistream、norm+quant 融合调用
  compilation/passes/norm_quant_fusion_pass.py   # 现成 norm+quant pattern
/usr/local/Ascend/cann-9.2.1/opp/built-in/op_impl/ai_core/tbe/impl/
  ops_transformer/ascendc/kv_rms_norm_rope_cache/   # 非 C8 的融合参考
  ops_transformer/ascendc/rope_quant_kvcache/       # rope+quant+cache 参考
  ops_transformer/ascendc/pool_key_indexer/         # 已优化算子
  ops_transformer/ascendc/key_pool/                 # 已优化算子
  ops_nn/ascendc/rms_norm_dynamic_mx_quant/         # 现成 norm+MX 融合
  ops_nn/ascendc/dynamic_quant_update_scatter/      # quant+scatter 参考
```

> 所有"预计节省"是工程估算，不是实测；每个候选落地时必须按
> KQSFAV/KeyPool 的流程记录 kernel median、pipe、精度和独立复核。

---

## 8. 2026-11-19 ops 版本核对（与本分析相关）

`ops/` 已在 2026-11-19 更新并与 `ops/cases` 的 profiling 对齐；核对结果：

| 算子 | 更新后 ops 中的版本 | 与已交付版本的关系 | 结论 |
|---|---|---|---|
| `KvQuantSparseFlashAttentionVllm` | `ops/vllm_ascend_csrc/attention/kv_quant_sparse_flash_attention_vllm/`（vllm-ascend 009bdfdb4） | 与任务基线 `trial/baseline_repo_source` 逐文件一致；`final_ops` 源码与其差 3 个文件（即优化本身），且 `final_ops` 源码 == `trial/fp8_fullchunk_fastpath_v1` | **基于正确版本**；优化是真增量 |
| `KeyPool` | `ops/cann921_ascend950_ops_transformer/attention/key_pool/`（7c856cf6a） | 与任务 `source/baseline` 逐文件一致；`final_ops/source` 仅差 `SMALL_INPUT_CORE_LIMIT 8U→6U` | **基于正确版本**；优化是真增量 |
| `PoolKeyIndexer` | `ops/.../attention/pool_key_indexer/` = **3437a42c**；基线另存为 `pool_key_indexer_baseline_7c856cf6a/` | 交付的 `final_ops/pool_key_indexer/source` 与更新后的 `pool_key_indexer/` 逐文件一致；任务 `source/baseline` 与 `pool_key_indexer_baseline_7c856cf6a/` 一致 | 交付源码正确；**但 profiling 的 kernel 是 `PoolKeyIndexer_5f3cfd…`（=3437a42c），不是 CANN 内置的 7c856cf6a（`b5b71179…`）** |

**PKI 的影响（必须修正之前的折算）**：
- 本任务 A/B 的 baseline 是 CANN 内置 7c856cf6a（本地 175.66 µs），candidate 是
  3437a42c（本地 50.09 µs）；3.41x 是**同 host 的版本间对比**。
- 但 cases 的 trace 已经是 3437a42c，所以 trace 的 135.2 µs **不是** 7c856cf6a
  的 135.2 µs，不能再用 "135.2 / 3.41 = 40 µs、省 95 µs/层" 折算线上收益。
  正确的说法是：**线上 PKI 增量约为 0（u16 已在 profiling 部署中）**；
  u32 变体（bit-exact，70.98 µs 本地）比已部署的 u16 慢，是精度取舍，不是加速。
- 本任务对 PKI 的真实增量是：验证/打包了 3437a42c、提供了 bit-exact 的 u32
  变体、以及 compact `sparse_indices_mode=1` 的后续项（可删 `_pack_indices`
  4.08 µs，尚未落地）。
- 因此，本文档前面把 PKI 当作 "135.2 → 40/56" 的写法仅适用于
  "CANN 内置 7c856cf6a 作为 baseline" 的假设；**按 profiling 对齐后应改为
  PKI 保持 135.2，当前 DSA 层约 474-477 µs**。

---

## 9. 基于更新后 ops 的融合重估（2026-11-19）

更新后的 `ops/` 给出了 profiling 实际使用的源码，也把两个此前只按"main
可能有"处理的融合算子坐实为**同目录下可读、可用的实现**。结合同一窗口的
真实 shape（`kernel_details.csv`，第 6 个 PoolKeyIndexer 前后），重排如下。

### N1（P0）`mla_prolog_v3` / cannbot-dsl `quant_mla_prolog`：MLA prolog + C8 KV 写

> **已有实现（2026-11-19 核对）**：cannbot-dsl（`gitcode.com/cann/cannbot-dsl`）
> 的 `samples/attention/quant_mla_prolog` 与 `samples/attention/mla_prolog_v4`
> 已经实现了这条融合，且支持 trace 的精确配置：dim=6144、q_lora=2048、
> kv_lora=512、N=64、(Dn,Dr)=(256,0) NoPE、C8（mode 1）528 字节 Cache。
> 详见 §10。因此 N1 的正确动作是**采用/移植现成实现**，不是新写 kernel。

**现状**（#-31..-19，13 个 kernel，合计 **93.73 µs**）：

```
RmsNorm[32,6144] 5.55 + DynamicMxQuant 4.91
+ QbMM q_a+kv_a [32,6144]x[2560,6144] 12.68
+ Slice[32,2560] 3.20 + RmsNorm[32,2048] 5.68 + Slice 2.41
+ RmsNorm[32,1,1,512] 5.58 + DynamicBlockQuant[32,1,512] 7.90
+ DynamicMxQuant[32,2048] 4.46
+ QbMM q_b [32,2048]x[16384,2048] 16.39
+ TbMM q 吸收 [32,64,256]x[64,256,512] 15.41
+ ConcatD[32,512]+[32,16] 4.95 + ScatterPaCache 4.61
```

**覆盖范围说明**：融合算子覆盖的是 **#-29..-19（83.27 µs）**；最前面的
输入 RmsNorm[32,6144] + DynamicMxQuant（#-31/#-30，10.46 µs）是模型层
输入归一化，不在 prolog 算子内，可用现成 `rms_norm_dynamic_mx_quant`
单独融合（省 ~4 µs）。两者合计仍是 93.7 µs → ~30-45 µs 的节省空间。

**更新后 ops 的 `mla_prolog_v3` 正好覆盖 #-29..-19**（源码
`ops/.../attention/mla_prolog_v3/`）：

- `queryNormFlag` 输出 `query_norm`（= q_c）和量化 scale —— 正是 Indexer
  q 投影需要的输入；
- `weightQuantMode=3` 是 mxfp8 per-32-group（对应 trace 的
  DynamicMxQuant + QbMM）；
- `kvCacheQuantMode` + `ckvkrRepoMode=1` + `quantScaleRepoMode=1` +
  `tileSize=128` 直接写 C8 packed cache（512 nope + 4 个 FP32 scale = 528，
  与 trace 的 KV `[22820,128,1,528]` 一致）；
- `ckvkrRepoMode=1` 时要求 `krCache` 为空 tensor，正好对应 GLM 的 NoPE；
- `doRope` 开关控制是否做 RoPE。

这条路径在 main 的 `sfa_v1.py` 里已经用 C8 参数验证过，属于"现成融合算子 +
模型侧接入"，不是新写 kernel。**预计省 30-45 µs/层**（13 个 kernel → 1 个，
主要是 launch、GM 往返和 V/C 串行）。

**前提/风险**：权重需要按该 op 的 W_DQ/W_UQ/W_QR/W_UK/W_DKV/W_KR 重新组织
（main 的 SFA 路径已有先例）；q_lora_rank=2048、kv_lora_rank=512、NoPE 的
组合要逐项验证。文档明确 `doRope=false`（不传 rope_sin/cos）会跳过 RoPE，
且 `ckvkrRepoMode=1` 要求 krCache 为空；但 **rope_dim=0 时 weight_dkv_kr 的
形状/是否可省**没有写明，需要先用一个小 case 验证。精度按 MXFP8/C8 参考比对。
**若采用 N1，下面 N6 里的 norm+quant、Slice、Concat+Scatter 都被包含，
不要重复做。**

### N2（P1）KeyPool v2：tail 重投影 + head-weight 投影

- **tail**：#-11..-7（Gather 3.15 + MatMul key 7.75 + Cast 1.62 +
  LayerNorm 6.24 + MatMul gate 6.76 + Cast 1.57 = 27.09）+ `_write_keypool_caches`
  4.52。KeyPool 内部已经算过 `hidden @ [wk; gate]` 和 LayerNorm，扩展输出
  per-token K/G（或按 retained_indices 的 tail 两项）并在 epilogue 写 cache，
  调用方删 7 个 kernel。**预计省 24-28 µs/层。**
- **head weights**：#-17..-14（Cast 3.94 + MatMul 8.60 + Cast 1.91 + Muls
  2.16 = 16.61）。把 W_head 拼进 KeyPool 现有 GEMM（N 256→288），hidden
  已加载，head 权重作为新输出给 PoolKeyIndexer。**预计省 10-14 µs/层。**
- 两项同一个算子、同一份 hidden，建议合并成 **KeyPool v2** 一个任务。
- 风险：输出契约变更；head 目前是 FP32（可保留 op 内 FP32 小 GEMM）；
  tail 的 LayerNorm/累加顺序需要 CPU golden + 非对齐 state case。

### N3（P1）PoolKeyIndexer 适配层（基于 3437a42c 的现成能力）

3437a42c 源码已支持：`sparse_indices_mode`（compact）、`mask_mode=3`、
quant_mode -1/0/1/2、`return_value=False`。剩余适配层：

| 现状 | 做法 | 预计省 |
|---|---|---:|
| `_pack_indices` 3.93 | 用 compact `sparse_indices_mode=1` | 3.9 |
| Equal + MaskedFill [33,32] 5.42 | 权重 mask 内置/新增输入；dummy 行权重置零 | ~5.4 |
| DynamicQuantV2 [33,32,128] 5.05 | PKI 新增"吃 BF16 Q、内部量化"模式，或融进 indexer q 投影 epilogue | ~5.0 |
| `_prepare_nonempty` 4.14 | A5 上确认 zero-work 是否修复；修复则删 | ~4.1 |
| GatherV2 state 3.52 | state 加载并入 KeyPool/PKI 输入 | ~3.5 |
| 合计 | | **~13-17** |

注意：PKI kernel 本身已经是 profiling 的 3437a42c，不再有 kernel 级增量；
这里全是调用方/契约融合。

### N4（P2）Epilogue quant 融合

#+5 TbMM out [32,64,512]×[64,512,256] 13.05 + #+6 DynamicMxQuant
[32,16384] 5.32：quant 的输入就是 TbMM 输出（2 MB），融进 TbMM 的
fixpipe/vector epilogue，省一次 GM 往返 + launch。**预计省 4-5 µs/层。**
o_proj (#+7, 37.36) 本身是 roofline，不动。

### N5（P2）KQSFA 前 TensorMove + Slice

#+2 TensorMove [32,64,512] 5.20（2 MB absorbed Q 再拷贝）+
#+3 Slice [512,2176] 4.96。让 Q 吸收 TbMM 直接写 SFA 布局，Slice 前移到
`_pack_indices` 输出。**预计省 7-8 µs/层。**

### N6（P3）不采用 N1 时的小融合

- RmsNorm[32,6144] + MxQuant（#-31+#-30，10.46）→ 现成
  `rms_norm_dynamic_mx_quant`，省 ~4；
- RmsNorm[32,2048] + MxQuant（#-27+#-23，10.14）→ 同上，省 ~3.7；
- RmsNorm[32,512] + BlockQuant（#-25+#-24，13.48）→ 自定义
  norm+blockquant，省 ~4-5；
- Slice #-28/#-26（5.61）→ 折进 norm/GEMM 偏移输入，省 ~3；
- ConcatD + Scatter（#-20+#-19，9.56）→ 并进 blockquant/scatter，省 ~4-5。
- 合计 **~18-22 µs/层**；采用 N1 后这些全部不需要。

### N7（不建议）

- **原生 `kv_quant_sparse_flash_attention_v2` 不是 drop-in**：它的 NoPE 模式
  (`rope_head_dim=0`) 只支持 `key/value_quant_mode=2`、INT8 KV、KV_D=528；
  trace 的 `KvQuantSparseFlashAttentionVllm` 是 **FP8_E4M3 KV**（Q_D=512,
  KV_D=528, NoPE）。除非新增 FP8 NoPE 模式，否则不要替换。
- **KQSFA v2 的 rope=64 模式**要求 Q_D=576/KV_D=656，与 trace 的 512/528 不符。
- HcPre/HcPost 全模型共享（trace 中 attention 段 13.94+6.14），属跨模型任务。
- o_proj/q_b、3 个 BF16 GEMM：带宽 roofline，不是融合问题。

### 组合收益

| 组合 | 预计省/层 | 占当前 ~474 µs 层 |
|---|---:|---:|
| **N1 + N2 + N3 + N4 + N5** | **88-117 µs** | **19-25%** |
| N2 + N3 + N4 + N5 + N6（不升 prolog） | 76-94 µs | 16-20% |

按 19 层折算，端到端约 **1.7-2.2 ms（3.7-4.8%）**；所有数字仍为工程估算，
每项落地都要按"全量精度 → 同 device 配对性能 → 独立复核"执行。

---

## 10. cannbot-dsl 中已有的融合实现（2026-11-19 核对）

用户提示的仓库已找到：**CANNBot-DSL**，华为昇腾（HiSilicon/CANN 社区）的
DSL 算子仓，远端 `https://gitcode.com/cann/cannbot-dsl.git`。本机克隆：

| 位置 | 说明 |
|---|---|
| `/mnt/share/y00882530/cannbotdsl-pr-20261103/cannbot-dsl` | 官方 `gitcode.com/cann/cannbot-dsl` 克隆，HEAD `34cc00f`（2026-11-03） |
| `/mnt/share/z00911889/cannbot-dsl` | 较新的 fork 克隆（远端 `zhangsicheng/cannbot-dsl`），HEAD `a14ff68`（2026-11-13），含 `mla_prolog_v4`、`mega_mla` |
| `/home/j00896742/cannbot-skills_5171/plugins-community/cannbot-dsl` | cannbot-skills 插件形态 |

### 10.1 与 trace 链的对应关系

| trace 链 | cannbot-dsl sample | 融合内容 | 与 trace 几何的关系 |
|---|---|---|---|
| **#-29..-19**（prolog + C8 KV 写，83.27 µs） | `samples/attention/quant_mla_prolog`（W8A8 MXFP8）<br>`samples/attention/mla_prolog_v4` / `mla_prolog`（BF16 权重） | **一个 MIX kernel**：x@WQA、RMSNorm、WQB、W_UK 吸收、KV/KR 归一化与量化、Cache 原地写；输出 q、descale_q、qr | **精确匹配**：dim=6144、q_lora=2048、kv_lora=512、N=64、(Dn,Dr)=(256,0) NoPE、`QkvQuantMode.mode1`（KV nope FP8 E4M3 group128，Dr=0 为 **528 B** Cache）；`return_qr=True` 直接给 Indexer 的 q_c |
| #-18 + #-17..-14 + Q quant（Indexer 输入链，35.49 µs） | `samples/attention/indexer_prologue_qw` | MXFP8 Q GEMM + 尾部 RoPE + 量化 + **BF16 W GEMM × softmax_scale**（即 head-weight 投影） | 固定几何 `dim=5120, q_lora=1280, N=32, D=128, Dr=64`；trace 是 6144/2048/Dr=0 → 需几何适配，但融合结构就是 F2/N2 |
| #-25..-19（KV 写链） | `samples/attention/indexer_prologue_k` | matmul + RMSNorm + RoPE + MXFP4 量化 + 分页 Cache 写 | MXFP4/Dr=64；trace 是 FP8 block quant/Dr=0 → 作为融合模板参考 |
| 生产版 prolog | `samples/attention/attn_prologue` | MXFP8 QA/KV 投影 + RMSNorm + QR 动态量化 + QB 投影 + 尾部 RoPE + KV cache 写 | 固定 `(H,R,N,D,Dr)=(5120,1280,64,512,64)`；与 trace 6144/2048 不同，但结构一致 |
| **#+5..+7**（TbMM out + MxQuant + o_proj，55.73 µs） | `samples/attention/attn_epilogue` | inverse RoPE + 两次 MXFP8 量化 + WoA/WoB 两级 Matmul，一个 kernel | 固定 `DIM=5120, F=4096, O_LORA=1024`；**实测 16 点全部收益，1.189–2.194×**（对 5-kernel 原生链，L2 驱逐、48 样本中位） |
| prolog + cache + attention | `samples/attention/mega_mla` | Q/KV 投影、RMSNorm、RoPE、window cache 更新、双路稀疏 Attention 合成一次 mixed AIC/AIV kernel | DeepSeek V4.1 专用；GLM KPool/Indexer 不同，作为"上限"参考 |

### 10.2 对融合计划的影响

1. **N1 不需要新写 kernel**：`quant_mla_prolog`（W8A8 MXFP8）就是 trace
   prolog 的精确匹配实现；`mla_prolog_v4` 是 BF16 权重版本。生产接入可以
   二选一：直接用 cannbot-dsl 的 AOT kernel，或用 CANN 原生
   `mla_prolog_v3`（同为 C8/MXFP8/queryNorm）。剩余工作是模型侧权重布局、
   调用点和精度验证，不是 kernel 研发。
2. **F2/N2 的 head-weight 融合也已有参考**：`indexer_prologue_qw` 已经把
   "Q GEMM + 量化 + W GEMM" 融在一个 kernel 里，并且 W GEMM 就是 BF16
   （我们之前建议的 head 权重 BF16 化）；把几何从 5120/1280/Dr64 适配到
   trace 的 6144/2048/Dr0 即可。
3. **Epilogue 融合有实测收益**：`attn_epilogue` 在 Ascend950DT 上 16 点
   全部优于 5-kernel 原生链，1.189–2.194×；这比我们之前对 trace epilogue
   的 4-5 µs 估算更积极（其原生链含 5 个 kernel，trace 的 o_proj 是
   roofline 大 GEMM，实际收益需按 trace 形状复测）。
4. **仍然原创的部分**：GLM-5.3 KPool 专属链（KeyPool tail/head、PKI 适配层、
   `_write_keypool_caches`、`_pack_indices`/mask/dummy），cannbot-dsl 的
   samples 不覆盖 `indexer_kpool.py` 这条路径；这部分我们之前的 N2/N3 仍然成立。
5. **`mega_mla` 是上限参考**：它把 prolog + cache + 双路稀疏 attention
   合成一个 kernel；GLM 的 KPool + Indexer 路径要做同等融合，需要先把
   KPool/Indexer 也纳入同一个 kernel 契约，风险高，不建议作为第一步。

### 10.3 落地前要确认

- `quant_mla_prolog` 的输入是 **MXFP8 激活/权重**，输出 `qr` 是**量化后的
  qr + descale**；trace 的 Indexer q 投影当前是 BF16 MatMulV3。若采用
  quant_mla_prolog，Indexer 侧要走 `indexer_prologue_qw` 的量化 Q 路径
  （或改用 `mla_prolog_v4` 的 BF16 qr，代价是 prolog 权重回到 BF16）。
- `indexer_prologue_qw` / `attn_epilogue` 是**固定几何**实现；trace 的
  6144/2048/Dr=0 与 16384 维 o_proj 需要几何适配或新配置。
- 这些是 CANNBot-DSL 的 AOT kernel 样例，接入 vllm-ascend 还要做权重
  转换、调用点替换、CPU golden/全量精度和配对性能；不能把样例的
  1.19–2.19× 直接当作 GLM trace 的收益。
- 版本：官方克隆 HEAD `34cc00f` 有 `mla_prolog`/`quant_mla_prolog`；
  `mla_prolog_v4`/`mega_mla` 在较新的 fork 克隆 `a14ff68` 中。落地时以
  目标镜像实际安装的 cannbot-dsl 版本（0.8.0/0.8.2）为准。

### 10.4 实测结果（2026-11-19）

已把官方 `samples/quant_mla_prolog` 拿过来，在 trace 同 shape
（T=32, dim=6144, q_lora=2048, N=64, (256,0), C8 528B, MXFP8, return_qr）
上实测：

| 项 | 结果 |
|---|---:|
| 融合 kernel（一个 MIX kernel） | **31.51 µs**（64-block cache）/ **32.33 µs**（trace 的 22820-block cache） |
| 同 device 分解基线（11 kernel 之和） | **66.51 µs** |
| **同 session 加速比** | **2.06–2.11x** |
| trace 分解链 #-29..-19 | 83.27 µs（跨环境比值 2.57–2.64x） |
| 精度 | **PASS**（sample 自带 CPU golden，q/descale/qr/cache 全部判据） |

同 session 每层省 ~34 µs；按 trace 环境折算 ~43 µs/层；19 层约
**0.65–0.82 ms/forward（端到端 1.4–1.8%）**。这还没有算输入
RmsNorm+MxQuant（#-31/#-30，10.46 µs）用 `rms_norm_dynamic_mx_quant`
再融合的 3–4 µs。

完整记录：`report/dsa/mla_prolog_fusion_benchmark_20261119.md`，
任务目录 `optimize/fusion_mla_prolog/`（harness、results、logs）。
