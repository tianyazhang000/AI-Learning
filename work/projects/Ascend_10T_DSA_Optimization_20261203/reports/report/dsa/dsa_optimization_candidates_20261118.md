# DSA 剩余算子优化机会分析（2026-11-18）

- 目的：在 `KvQuantSparseFlashAttentionVllm` 已完成 `fp8-precompute-v1`（84.96 → 59.89 µs，1.42x）之后，回答"**还有哪些算子可以优化**"，给出按收益/可行性排序的候选清单。
- 数据基础：
  - `optimize/_prof_extract/dp0_20261114/kernel_details.csv`（DP0，59 轮 forward，1121 次/算子调用；41 项 DSA 算子代表窗口 = 该 CSV 中第 6 个 `PoolKeyIndexer` 前后 41 行，逐行求和 **517.73 µs**，与 PPT 的 516.56 µs 一致）。
  - `report/dsa/dsa_operators_analysis.md` §3（41 项/25 个算子名）、`requirement/SWA_nostack_profiling_report.md` §6。
  - CANN 9.2.1 本机安装源码：`/usr/local/Ascend/cann-9.2.1/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/{pool_key_indexer,key_pool,mhc_pre,mhc_post}` 与 `ops_nn/ascendc/*`；vllm-ascend 源码 `/vllm-workspace/vllm-ascend`。
- 口径：除特别说明外，耗时为 **EP16 单层（decode，32 token/4 req）单 rank** 值；"每 forward"= ×19 个 DSA 层；端到端 45.402 ms（PPT §6）。

---

## 1. 结论速览

DSA 层 516.56 µs 中，**已经优化/正在优化**的只有 `KvQuantSparseFlashAttentionVllm`（82.97 µs，已降到约 59.9 µs）。剩余可动的空间按优先级：

| 优先级 | 目标 | 现状 (µs/层) | 主要手段 | 估计每层可省 | 证据强度 |
|---|---|---|---:|---|---|
| **P0** | `PoolKeyIndexer` | 135.20 (26.2%) | ①上游 `3437a42c` 的 u16 两阶段 radix TopK + group weight cache；②把 Q 量化/Equal/MaskedFill/pack_indices 折进算子；③K cache 复用（结构性） | **37–53**（①②）；③另 30–60（待实测） | 源码 + pipe 指标 |
| **P1** | `KeyPool` + 尾部重投影链 | 35.00 + 27.78 = 62.8 (12.2%) | ①KeyPool 直接输出 per-token key/gate，删掉 Gather+2×MatMul+LN+2×Cast；②KeyPool 小 M 下的同步/流水特化（已有 FULL_LOAD 模板） | **31–39** | 源码 + 调用链 |
| **P1** | Indexer 前的 norm/quant/slice 碎皮 | 16.1+6.2 = 22.3 | ①`RmsNormDynamicMxQuant` 融合（CANN 已有，dense 路径已在用）；②`RmsNorm+DynamicBlockQuant` 自定义融合；③Slice 折进 norm | **16–18** | CANN 算子清单 |
| **P2** | `PoolKeyIndexer` 的 head-weight 投影 | 16.5 | Cast+MatMul(32×6144)+Cast+Muls 折进 PoolKeyIndexer（它已经拿 head weights） | **10–12** | 调用链 + pipe |
| **P2** | KV cache 写入链 | 16.3 | DynamicBlockQuant + ConcatD + ScatterPaCache 三合一 | **8–9** | 源码 + shape |
| **P2** | KQSFAV 前的 TensorMove + Slice | 9.2 | 消除冗余 Q 拷贝 / 索引切片 | **7–8** | 调用链 |
| **P2** | Epilog：TbMM + DynamicMxQuant | 17.3 | quant 融进 TbMM epilogue；TbMM tiling | **7–9** | pipe |
| **P3** | 3 个 BF16 权重 GEMM（indexer q_proj、2×TbMM） | 42.4 | 都只跑到 ~1.5 TB/s 有效带宽（峰值约 2.8–2.9 TB/s），布局/分块有空间 | **7–13**（不确定） | pipe 推算 |
| **P3** | `HcPre`/`HcPost`（全模型共享） | DSA 内 19.70；全模型 3.20 ms/forward | 小 M 下同步/流水特化；DSA 占约 0.78 ms/forward | DSA 内 8–10；全模型 1–1.5 ms | 全模型计数 |
| — | `o_proj` / `q_b` GEMM | 37.30 + 18.05 | **不建议**：权重带宽已接近 roofline（2.7/2.1 TB/s） | ≤5 | 带宽推算 |
| 进行中 | `KvQuantSparseFlashAttentionVllm` | 82.97 → 59.89 | AIV scalar/gather 继续优化 | 5–15 | 已有报告 |

**量级判断**：
- Phase 1（P0-① + P1 两项）≈ **65–90 µs/层** → DSA 层 516 → 430–450 µs（−13%～−17%），端到端 −2.8%～−3.7%。
- 再加 Phase 2（P2 全部）≈ **另 30–40 µs/层** → DSA 层 −20%～−25%，端到端 −4.5%～−5.5%。
- 若 P0-③ 的 K cache 复用成立（实测确认 L2 行为后），DSA 层还有再降 30–60 µs 的空间；这是唯一可能把 DSA 层拉到 −30% 以上的单项。

---

## 2. 41 项算子的瓶颈画像

数据取自代表 41 行窗口（`dp0_20261114`，与 PPT 逐项误差 <1%）。`MTE2` = AIC/AIV 访存 busy 比例，`scalar` = 标量 pipe busy 比例。

### 2.1 大算子（>10 µs）

| 算子 | µs | 关键 pipe 指标 | 判断 |
|---|---:|---|---|
| PoolKeyIndexer | 135.20 | AIC MTE2 **0.82**、AIV scalar 0.44、cube 51% | **访存主导**：K cache 按 s1 组重复读；TopK 为 4 遍 u8 直方图 |
| KvQuantSparseFlashAttentionVllm | 82.97 | AIV scalar 0.84、AIV MTE2 0.79、AIC MAC 0.28 | 已优化到 59.9；剩余仍是 AIV scalar/gather |
| QuantBatchMatmulV3（o_proj） | 37.30 | AIC MTE2 **0.93**、MAC 0.46、cube 71% | 读 100.7 MB FP8 权重 → 2.7 TB/s，**接近 roofline** |
| KeyPool | 35.00 | cube 97% 但 MAC **0.01**、所有 pipe <0.2 | **同步/调度主导**，不是算力也不是带宽 |
| QuantBatchMatmulV3（q_b） | 18.05 | AIC MTE2 0.73、MAC 0.26 | 读 33.5 MB → 2.1 TB/s，接近 roofline |
| TransposeBatchMatMul（kv_b 吸收） | 15.24 | AIC MTE2 0.72、cube 89% | 读 16.8 MB BF16 → 1.1 TB/s；有效带宽约 1.5 TB/s，**有空间** |
| MatMulV3（indexer q 投影） | 14.35 | AIC MTE2 0.82、cube 90% | 读 16.8 MB BF16 → 1.2 TB/s；有效约 1.5 TB/s，**有空间** |
| HcPre | 13.82 | AIC scalar 0.38、AIV scalar 0.32、MAC 0.05 | 小 M 同步/搬运主导；全模型 2.23 ms/forward |
| TransposeBatchMatMul（输出反变换） | 12.51 | AIC MTE2 0.72、cube 89% | 与 kv_b 同型，有效约 1.8 TB/s |
| QuantBatchMatmulV3（q_a+kv_a） | 12.42 | AIC MTE2 0.43、cube 92%、MAC 0.15 | MTE2 只忙 43%，被 cube/scalar 卡住，**有 2x 空间** |

### 2.2 小算子（<10 µs，共 29 项 122.87 µs，占 23.8%）

绝大多数是 **32×128 / 32×32 / 33×32 级别的数据，耗时 2–7 µs**，属于 launch + 标量 + 同步地板价，靠"算子内优化"基本无解，只能**融合或删除**：

- RmsNorm ×3：5.64 / 5.40 / 5.14（AIV scalar 0.29–0.33，无 pipe 饱和）
- DynamicMxQuant ×3：4.76 / 4.49 / 4.82（AIV scalar 0.46）
- Cast ×4：4.08 / 2.23 / 1.67 / 1.57（1–4 µs 量级）
- Slice ×3：3.49 / 2.75 / 4.55
- DynamicBlockQuant 6.67（[32,1,512]，AIV scalar 0.36）
- LayerNormV4 6.48（[32,128]！8 KB 数据 6.5 µs，纯 overhead）
- DynamicQuantV2 5.02、TensorMove 4.68、ConcatD 4.70、ScatterPaCache 4.96
- Equal 2.91、MaskedFill 2.77、Muls 1.59、GatherV2 ×2（3.98 / 3.25）
- Triton：`_write_keypool_caches` 4.54、`_prepare_nonempty` 4.18、`_pack_indices` 4.08

> 一个可量化的"融合收益下限"：A5 上这类 kernel 的 launch+dispatch 地板约 1.5–2 µs，删掉一个 kernel 至少省 1.5–2 µs。DSA 层 41 个 kernel 中，如果把 10 个碎皮折成 3–4 个，即使新 kernel 本身不变快，也能省 12–18 µs。

---

## 3. 候选优化项详解

### P0：PoolKeyIndexer（135.20 µs，26.2%）

**现状证据**
- 135.20 µs/token-group；AIC MTE2 0.82、AIV scalar 0.44、cube 51%。说明主瓶颈是 K cache 访问 + TopK 的标量/向量处理，不是 cube MAC。
- CANN 9.2.1 安装源码在 `.../impl/ops_transformer/ascendc/pool_key_indexer/op_kernel/`（arch35）。已确认：
  - TopK 为 **4 遍 u8 直方图 radix**（`pool_key_indexer_vf_topk_gather.h` 中的 `idx0..idx3` + `LiTopKVF/LiTopKGatherVF`）。
  - `ProcessVec1` 在**每个 S2 基本块**都重新从 GM 搬 weights（`DataCopyPad(... weightsGm[weightGmOffset] ...)`），没有跨 S2 块的 group weight cache。
  - 文件名为 `pool_key_indexer_vf_topk_gather.h`，**不存在**上游优化提交里的 `pool_key_indexer_vf_topk16_gather.h` → 与 `SWA_nostack_profiling_report.md` §4 的结论一致：当前环境缺少 `3437a42c`。
- 调用侧 `Glm5NextKPoolIndexerBackend._forward_cann`（`vllm_ascend/attention/indexer_kpool.py`）显示，Q 先做 `DynamicQuantV2`（5.02 µs）、再加 dummy query 做 `_prepare_nonempty`（4.18）、再 `Equal/MaskedFill`（2.91+2.77）、最后 `_pack_indices`（4.08）。这 5 个 kernel 共 **18.96 µs**，全部只服务于 PoolKeyIndexer 的输入/输出适配。

**建议**
1. **P0-①（先做）**：合入/移植上游 `3437a42c` 的 perf 部分：
   - 两阶段 u16 radix TopK（4 遍 u8 → 2 遍 u16），减少对 score 数组的重复遍历；
   - group weight cache（同一 s1 组跨 S2 块复用 weights）；
   - int8 部分与本环境（indexer cache 为 FP8）无关，可只取 perf。
   - 预期 **20–30% → 27–40 µs/层**。这是当前确定性最高、收益最大的单点。
2. **P0-②**：把 Q 量化、dummy/非空适配、Equal/MaskedFill、pack_indices 折进 `pool_key_indexer`：
   - 让算子直接吃 BF16 Q（内部量化）或把量化融进 q_proj epilogue；
   - mask_mode 已有，Equal/MaskedFill 可内置；
   - 输出直接按 `[T,1,topk+pool-1]` 布局，删掉 pack kernel；
   - `_prepare_nonempty` 的 dummy query 是为规避 A3 的 zero-work bug；先在 A5 上确认 zero-work 路径是否已修复，修复则直接删除。
   - 预期再省 **10–13 µs/层**。
3. **P0-③（结构性，先做可行性测量）**：K cache 复用。
   - 当前 `ProcessMain` 的循环顺序是 **gS1 外层、s2 内层**；`ComputeMm1` 每次只装一个 128-key 的 K tile，服务 `mBaseSize = s1BaseSize(4) × gSize(32) = 128` 行 Q。decode 有 32 个 token → 8 个 s1 组，同一份 K cache 被读 **8 次**。
   - 本 case 的 actual_seq_kv=262144、pool=4 → 单请求 2048 个 pool block、每 block 32 keys ×128 B → 单请求 pooled K 约 **8.4 MB**；4 请求 × 8 个 s1 组 → 每次调用约 **268 MB** 的 K 读（上界；假设每次 pass 都走 HBM）。135 µs 对应约 2.0 TB/s，与同卡大 GEMM 的有效带宽同量级。若 L2 能缓存 8.4 MB 唯一数据，重复读的实际成本会低一些，因此**必须先实测 L2 行为**；但"同一份 K 被 8 个 s1 组重复读"本身是源码可证的结构性冗余。
   - 方向：s2-outer 循环 + K tile 在 L1 复用于多个 s1 组（例如一次处理 2–4 个 s1 组，K 读降 2–4x）；topk 改为"局部 topk + 跨核 merge"或"两阶段 score→topk"。理论上限 8x，工程上先争取 2–3x。
   - 预估 **30–60 µs/层**，但需要改分核/同步和跨核合并，风险高；建议先用 2–4 个 s1 组的折中方案验证 L2/带宽行为。

### P1：KeyPool + 尾部重投影链（62.8 µs，12.2%）

**现状证据**
- `KeyPool` 35.00 µs：cube_util 97% 但 **AIC MAC 0.01**、AIC MTE2 0.05、AIV scalar 0.15；所有 pipe 都没饱和 → **同步/流水主导**。源码 `key_pool_kernel.h` 每个 loop 有 7 个 cross-core flag（`SYNC_C1_V1`/`SYNC_V1_C1`/…），且 cube→GM workspace→vector 的往返；对 32 token 的小 M，固定开销占比极高。
- **尾部重投影重复计算**：`_forward_cann` 里
  - `pooled_key = self._key_pool(hidden_states, key_weight, gate_weight, ...)` —— KeyPool 内部已经对 hidden 做了 key/gate 两个投影；
  - 紧接着 `tail_key = F.linear(tail_hidden, self._key_weight)`、`tail_gate = F.linear(tail_hidden, self._gate_weight)`，`tail_hidden = gather(hidden_states, retained_indices)` —— **对同一批 hidden 再做一遍同样的两个投影**，只为填 MTP rollback 的 tail cache。
  - trace 对应：GatherV2 3.25 + MatMulV3 8.23 + Cast 1.67 + LayerNormV4 6.48 + MatMulV3 6.59 + Cast 1.57 = **27.78 µs/层**。
  - `key_pool` 源码（`key_pool_block_vec*.h` / `key_pool_layer_norm.h`）显示它内部本来就计算 per-token key/gate 并做 LayerNorm，只是不输出。

**建议**
1. **扩展 KeyPool 输出 per-token key/gate（或直接按 retained_indices 输出 tail 两项）**，让 `_write_keypool_caches` 直接消费：
   - 删除 `_gather_retained_hidden`、两个 MatMulV3、LayerNormV4、两个 Cast；
   - 新增输出带宽很小（2×T×128×4B = 32 KB），KeyPool 本身只多一次 UB→GM 写。
   - 预期净省 **24–26 µs/层**。
2. **KeyPool 自身的 decode 特化**：
   - 现有 arch35 已有 `key_pool_kernel_full_load.h` + `key_pool_block_cube_full_load.h` + `key_pool_block_vec_full_load.h`；先确认当前 tiling 是否选了 FULL_LOAD（trace 的 Block Num 32 / Mix 64 不能区分）。
   - 对 32 token 场景，减少 db workspace 往返、把 cube→vector 的 GM 中转改成 L1/UB 直传、合并 cross-core flag；目标 35 → 22–28 µs。
   - 若 FULL_LOAD 未覆盖该 shape，补一条 decode 专用 tiling。
3. 可选：`prepare_keypool_state` 的 `GatherV2`（3.98 µs，[102386,256] 取 16 行）也可以并进 KeyPool 的 state 加载，省一次 launch。

### P1：Indexer 前 norm/quant/slice 碎皮（22.3 µs）

**现状与机会**
| 链 | 现状 | 方案 | 估计省 |
|---|---|---|---:|
| #2 RmsNorm[32,6144] + #3 DynamicMxQuant | 5.64+4.76=10.40 | CANN 已有 `RmsNormDynamicMxQuant`（`ops_nn/rms_norm_dynamic_mx_quant`，dense 路径在 trace 中已用 177 次）；vllm-ascend 也有 `RMSNormDynamicMXQuantPattern`（`compilation/passes/norm_quant_fusion_pass.py`） | 4.0 |
| #6 RmsNorm[32,2048] + #10 DynamicMxQuant | 5.40+4.49=9.89 | 同上 | 3.7 |
| #8 RmsNorm[32,512] + #9 DynamicBlockQuant | 5.14+6.67=11.81 | CANN **没有** fused block-quant，需要自定义（norm 后接 1×128 block quant），或用 Triton 写一个 | 4.3 |
| #5/#7 Slice[32,2560] | 3.49+2.75=6.24 | Slice 只是取 q_a/kv_a 两段；把 RmsNorm 的输入改成带 offset 的视图/让 custom norm 直接吃 [32,2560] 并分段归一化 | 4.7 |

**关键问题**：trace 里 RmsNorm 和 DynamicMxQuant 是分开的，但 CANN 有融合算子、vllm-ascend 有现成 fusion pass，dense 路径也用了融合算子。**先查清 DSA 路径为什么没命中**（是 `fuse_norm_quant` 配置、`DYNAMIC_MX_QUANT_FUSION` capability、还是 attention 段不在 Inductor 编译区/走了 `_C_ascend` 变体）。如果是纯配置/pattern 未覆盖，这一项几乎是"白捡"。

### P2：head-weight 投影折进 PoolKeyIndexer（16.5 µs）

- 现状：#16 Cast(hidden→FP32) 4.08 + #17 MatMulV3[32,6144]×[32,6144] 8.61 + #18 Cast 2.23 + #19 Muls 1.59 = 16.51 µs。`F.linear(hidden.float(), self._head_weight_f32)` 就是为了得到 32 个 head 的权重，随后 PoolKeyIndexer 又把这些 weights 从 GM 读进去。
- 方案：在 PoolKeyIndexer 内部完成 `hidden @ W_head^T * softmax_scale * n_head^-0.5`（M=32, K=6144, N=32，cube 很小），算子直接吃 hidden + FP32 W_head；或至少把 Cast/Muls 融进 MatMul epilogue。
- 收益 **10–12 µs/层**；风险是算子签名变更，但数值路径可保持 FP32。

### P2：KV cache 写入链三合一（16.3 µs）

- #9 DynamicBlockQuant[32,1,512] 6.67 + #13 ConcatD[32,512]+[32,16]→[32,528] 4.70 + #14 ScatterPaCache 4.96。
- 三个 kernel 的数据量只有 32×528 B（约 16 KB）+ 32×512 scale，6.67/4.7/5.0 µs 全部是地板价。合成一个 "quant→pack(528)→scatter" 的 vector kernel，预计 **8–9 µs/层**。
- 顺带把 `_write_keypool_caches`（4.54）里的 pooled key/tail 写入也合并到 KeyPool 的 epilogue（若做 P1-1），可再省一次 launch。

### P2：KQSFAV 前的 TensorMove + Slice（9.2 µs）

- TensorMove[32,64,512] 4.68：把 absorbed Q（2 MB）再拷一遍。源码上 `wq_b(q_c)[0].view(...)` 之后有 layout/contiguity 要求；检查 KQSFAV 是否能直接吃 TbMM 的输出布局，或让 TbMM 直接写成目标布局。
- Slice[512,2176] 4.55：索引/block table 的对齐切片。把最终布局前移到 `_pack_indices` 输出，KQSFAV 直接读，可删。
- 收益 **7–8 µs/层**。

### P2/P3：Epilog（TbMM + DynamicMxQuant，17.3 µs）

- #38 TbMM[32,64,512]×[64,512,256] 12.51 + #39 DynamicMxQuant[32,16384] 4.82。
- DynamicMxQuant 的输入就是 TbMM 的输出，完全可以在 TbMM 的 fixpipe/vector epilogue 里做量化，省一次 2 MB 的 GM 往返 + launch：**4–5 µs**。
- TbMM 本身有效带宽约 1.8 TB/s（16.8 MB / ~9.3 µs MTE2 busy），若 tiling 能到 2.8 TB/s，可再省 **3–4 µs**，但属于 builtin `transpose_batch_mat_mul`，改动风险中等。

### P3：3 个 BF16 权重 GEMM 的带宽效率（42.4 µs）

| 算子 | 权重 | 现状 | 有效 MTE2 带宽 | 潜在 |
|---|---:|---:|---:|---:|
| MatMulV3 indexer q_proj | 4096×2048 BF16 = 16.8 MB | 14.35 µs | ~1.5 TB/s | 2x |
| TbMM kv_b 吸收 | 64×256×512 BF16 = 16.8 MB | 15.24 µs | ~1.5 TB/s | 1.5–2x |
| TbMM 输出反变换 | 64×512×256 BF16 = 16.8 MB | 12.51 µs | ~1.8 TB/s | 1.5x |

这三项都低于同卡上 `o_proj`（2.7 TB/s）/`q_b`（2.1 TB/s）的有效带宽，说明不是 HBM 峰值限制，而是 **ND→NZ 转换、batch/head 维分块或 M=32 的 tiling** 没吃满。属于 builtin 算子，建议先做一次 tiling/pipe 对比再决定是否投入；潜在 **7–13 µs/层**。

### P3：HcPre / HcPost（全模型共享，DSA 内 19.7 µs）

- Trace 全模型：HcPre 9204 次 × 14.18 = **2.23 ms/forward**；HcPost 9558 次 × 5.94 = **0.97 ms/forward**，合计 **3.20 ms/forward（7.0% 端到端）**。DSA 19 层按比例占约 **0.78 ms/forward**。
- 每层 HcPre/HcPost 各 2 次（attention 子层前后 + MLP 子层前后），41 行清单里只包含 attention 那一对（13.82+5.88）。
- HcPre pipe：AIC MAC 0.05、AIC scalar 0.38、AIV scalar 0.32、AIV MTE2 0.27、cube 64% —— 小 M + 大量小算子/同步。源码在 `.../ascendc/mhc_pre`、`.../mhc_post`。
- 这是**全模型收益**（KDA 层同样受益），不只 DSA。若 1.5–2x，可省 **1.0–1.6 ms/forward（2.2–3.5% 端到端）**，值得单独开任务，但优先级取决于 DSA 专项 vs 端到端目标。

### 不建议优先：o_proj / q_b

- o_proj：读 6144×16384 FP8 = 100.7 MB / 37.3 µs = **2.70 TB/s**，AIC MTE2 0.93；q_b：33.5 MB / 18.05 µs = **1.86 TB/s**（trace 该窗口 16.39 µs 时约 2.05 TB/s），MTE2 0.73。都在 HBM roofline 附近（有效 2.8–2.9 TB/s）。
- 除非改精度（FP4）或改并行/权重常驻策略，否则单算子优化空间 ≤15%。PPT §7 也把这类大 GEMM 归为"matmul 增量"不确定项，等 EP256 拓扑确定后再复核。

---

## 4. 建议路线

### Phase 0（0.5–1 天，先做）
1. 在目标分支/设备上复测 41 行基线（确认 11-14 trace 与当前 CANN/驱动一致）。
2. 为 PoolKeyIndexer 和 KeyPool 各冻结一个性能 case（trace shape + CPU reference），沿用 KQSFAV 的 `cases/CASE_MANIFEST.json` 模式。
3. 查清 DSA 路径为什么没命中 `RmsNormDynamicMxQuant` fusion（配置 / capability / 编译区）。

### Phase 1（确定性最高，建议下一个任务）
1. **PoolKeyIndexer**：移植 u16 两阶段 TopK + group weight cache（P0-①）。这是单项最大、且有上游参考实现。
2. **KeyPool + tail 融合**（P1-①）：扩展 KeyPool 输出 per-token key/gate，删 5 个 kernel。
3. **norm/quant 融合**（P1-③）：两个 MX 对先走现成 `RmsNormDynamicMxQuant`；block quant 对用自定义 kernel。
- 目标：**65–90 µs/层** → DSA 层 −13%～−17%，端到端 **−2.8%～−3.7%**。

### Phase 2
4. PoolKeyIndexer 输入/输出适配折进算子（P0-②）。
5. KV 写入链三合一（P2）。
6. head-weight 投影折进 PoolKeyIndexer（P2）。
7. TensorMove/Slice 消除（P2）。
- 目标：再 **30–40 µs/层** → 累计 DSA **−20%～−25%**，端到端 **−4.5%～−5.5%**。

### Phase 3（结构性/跨层）
8. PoolKeyIndexer K cache 复用（P0-③）——先做 2–4 个 s1 组的折中验证。
9. HcPre/HcPost（全模型 3.2 ms）。
10. 3 个 BF16 GEMM 的 tiling 优化。

---

## 5. 风险与待确认

1. **trace 版本**：`dp0_20261114` 是 1121 次调用窗口（59 forward），PPT 是 11-11 的 42/46 轮窗口；两者逐项耗时一致（<1%），但重测时仍需用同一采集方法。
2. **vllm-ascend 版本漂移**：本机 main `009bdfdb4` 比采集分支 `80eef2f` 新，部分融合/`_mla_prolog_multistream` 已存在；改图级融合前先核对实际部署分支，避免"优化了一个已存在的路径"。
3. **PoolKeyIndexer 结构性改动**：topk 语义（mask_mode=3、pool_size=4、tail 保留、33 行 dummy）必须逐项保持；跨核 topk merge 的等价性需要 CPU reference + 全量回归。
4. **精度**：indexer 权重从 FP32 降到 BF16/FP8、KV cache 从 FP8 降到 INT8、pooled key 精度变化，都必须走独立 verifier，不能只看 topk 重合率。
5. **mHC 是 78 层共享**：优化收益要按全模型算，不能只记在 DSA 账上；但 DSA 层确实包含两对 HcPre/HcPost（attention 一对 + MLP 一对），改 kernel 对 DSA 也有直接收益。
6. **所有"估计省"是工程估算**，不是实测；Phase 1 每项落地后都要按 KQSFAV 的流程记录 kernel median / pipe / precision。

---

## 6. 附：41 行明细（代表窗口）

| # | 算子 | µs | 主要 pipe | 归属 |
|---:|---|---:|---|---|
| 1 | HcPre | 13.82 | AIC scalar 0.38 / AIV scalar 0.32 / MAC 0.05 | mHC |
| 2 | RmsNorm | 5.64 | AIV scalar 0.29 / MTE3 0.33 | MLA prolog |
| 3 | DynamicMxQuant | 4.76 | AIV scalar 0.46 | MLA prolog |
| 4 | QuantBatchMatmulV3 q_a+kv_a | 12.42 | AIC MTE2 0.43 / cube 92% | MLA prolog |
| 5 | Slice | 3.49 | AIV scalar 0.27 | MLA prolog |
| 6 | RmsNorm | 5.40 | AIV scalar 0.33 | MLA prolog |
| 7 | Slice | 2.75 | AIV scalar 0.53 | MLA prolog |
| 8 | RmsNorm | 5.14 | AIV scalar 0.31 | MLA prolog |
| 9 | DynamicBlockQuant | 6.67 | AIV scalar 0.36 | MLA prolog |
| 10 | DynamicMxQuant | 4.49 | AIV scalar 0.46 | MLA prolog |
| 11 | QuantBatchMatmulV3 q_b | 18.05 | AIC MTE2 0.73 / cube 91% | MLA prolog |
| 12 | TransposeBatchMatMul kv_b | 15.24 | AIC MTE2 0.72 / cube 89% | MLA prolog |
| 13 | ConcatD | 4.70 | AIV scalar 0.35 | MLA prolog |
| 14 | ScatterPaCache | 4.96 | AIV scalar 0.37 | MLA prolog |
| 15 | MatMulV3 indexer q | 14.35 | AIC MTE2 0.82 / cube 90% | Indexer |
| 16 | Cast | 4.08 | AIV scalar 0.21 | Indexer |
| 17 | MatMulV3 head weights | 8.61 | cube 55% / MTE2 0.19 | Indexer |
| 18 | Cast | 2.23 | AIV scalar 0.35 | Indexer |
| 19 | Muls | 1.59 | AIV scalar 0.28 | Indexer |
| 20 | GatherV2 state | 3.98 | AIV scalar 0.18 / vec 0.58 | Indexer |
| 21 | KeyPool | 35.00 | cube 97% / MAC 0.01 | Indexer |
| 22 | GatherV2 tail hidden | 3.25 | AIV scalar 0.41 | Indexer |
| 23 | MatMulV3 key tail | 8.23 | cube 48% | Indexer |
| 24 | Cast | 1.67 | AIV scalar 0.51 | Indexer |
| 25 | LayerNormV4 | 6.48 | AIV scalar 0.32 / MTE3 0.44 | Indexer |
| 26 | MatMulV3 gate tail | 6.59 | cube 51% | Indexer |
| 27 | Cast | 1.57 | AIV scalar 0.50 | Indexer |
| 28 | _write_keypool_caches | 4.54 | AIV scalar 0.36 | Triton |
| 29 | _prepare_nonempty | 4.18 | AIV scalar 0.32 | Triton |
| 30 | DynamicQuantV2 | 5.02 | AIV scalar 0.37 | Indexer |
| 31 | Equal | 2.91 | AIV scalar 0.24 / vec 0.21 | Indexer |
| 32 | MaskedFill | 2.77 | AIV scalar 0.27 / vec 0.21 | Indexer |
| 33 | **PoolKeyIndexer** | **135.20** | **AIC MTE2 0.82 / AIV scalar 0.44 / cube 51%** | Indexer |
| 34 | _pack_indices | 4.08 | AIV scalar 0.31 | Triton |
| 35 | TensorMove | 4.68 | AIV scalar 0.30 / MTE2 0.54 | SFA |
| 36 | Slice | 4.55 | AIV scalar 0.39 | SFA |
| 37 | **KvQuantSparseFlashAttentionVllm** | **82.97** | AIV scalar 0.84 / MTE2 0.79 / MAC 0.28 | SFA |
| 38 | TransposeBatchMatMul out | 12.51 | AIC MTE2 0.72 / cube 89% | Epilog |
| 39 | DynamicMxQuant | 4.82 | AIV scalar 0.38 | Epilog |
| 40 | QuantBatchMatmulV3 o_proj | 37.30 | AIC MTE2 0.93 / MAC 0.46 | Epilog |
| 41 | HcPost | 5.88 | AIV scalar 0.24 / MTE2 0.29 | mHC |
| | **合计** | **516.56** | | |

> 注：表中耗时取 `dsa_operators_analysis.md` §3（PPT Slide 4），pipe 指标取 `dp0_20261114` 同 shape 组的中位数；两者口径一致，逐项差异 <1%。

---

## 7. 参考源码位置

```
/usr/local/Ascend/cann-9.2.1/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/
  pool_key_indexer/op_kernel/arch35/{pool_key_indexer_kernel_arch35.h,
                                      pool_key_indexer_service_cube_arch35.h,
                                      pool_key_indexer_service_vector_arch35.h,
                                      vf/pool_key_indexer_vf_topk_gather.h,
                                      vf/pool_key_indexer_topk.h}
  key_pool/op_kernel/arch35/{key_pool_kernel.h, key_pool_kernel_full_load.h,
                             key_pool_block_cube*.h, key_pool_block_vec*.h,
                             key_pool_layer_norm.h}
  mhc_pre/, mhc_post/
/usr/local/Ascend/cann-9.2.1/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/
  {rms_norm, rms_norm_dynamic_mx_quant, dynamic_mx_quant, dynamic_block_quant,
   quant_batch_matmul_v3, mat_mul_v3, transpose_batch_mat_mul, layer_norm_v4}
/vllm-workspace/vllm-ascend/vllm_ascend/
  attention/indexer_kpool.py                 # KPool/PoolKeyIndexer 调用链、tail 重投影
  ops/cann_keypool.py                        # nonempty 适配、state gather
  ops/triton/glm5_next_cann_keypool.py       # 3 个 Triton 辅助核
  compilation/passes/norm_quant_fusion_pass.py  # RmsNorm+MX 量化融合 pass
```
