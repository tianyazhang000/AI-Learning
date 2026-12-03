# DSA 算子最优版本与优化点（维护页）

- 最后更新：2026-11-19
- 维护范围：`/mnt/share/dsa_ops/10t_inference/optimize/` 下的每个算子目录
- “最优版本”发布区：`optimize/final_ops/<operator>/`（一个算子一个目录，找到更好的实现就**原地替换**；旧证据留在任务目录，不删除）
- 计时口径：除特别注明，耗时为 kernel `Duration(us)`（`torch_npu.profiler` Level1 + `AiCMetrics.PipeUtilization`，3 次 warmup 后 5 次采样取中位）。加速比只使用**同 device / 同 session 的配对数据**；不同 device、不同 session 的绝对值不混算成同一个比值。
- 本页只回答两件事：**每个算子当前最优是哪个版本**、**它是靠哪些优化点做出来的**。被否决的方向也保留，避免重复踩坑。

---

## 0. 总表

| 算子 | 最优版本 | 版本位置 | 基线 → 最优 | 加速 | 状态 |
|---|---|---|---|---:|---|
| `KvQuantSparseFlashAttentionVllm` | `fp8-fullchunk-fastpath-v1` | `final_ops/kv_quant_sparse_flash_attention_vllm/` | 第一步 84.960 µs（device 6 原始）→ 59.885 µs；第二步同 device 配对 60.532 → 56.557 µs（device 7） | 1.419x（第一步）× 1.070x（第二步）≈ **1.51x**（跨 device 估计） | 已发布 final_ops；精度 PASS（输出 bit-identical）；回归 44 passed；独立验证 `verified` |
| `KeyPool` | `small-decode-core6-v1` | `final_ops/key_pool/` | 安装版 32 核 30.794 µs → 6 核 16.368 µs（device 4） | **1.881x**（独立同 session 2.03–2.04x） | 已发布 final_ops；输出 bit-exact；独立验证 `verified`；cases 仍跑 32 核 builtin，部署后可得收益 |
| `PoolKeyIndexer` | `3437a42c-u16` | `final_ops/pool_key_indexer/` | 父提交 `7c856cf6a` 8-token 270.19 µs → `3437a42c` 111.11 µs | 父→子 **2.43x**（1-token 探测 3.41x） | **cases 已部署这一版**，不是剩余收益；作者检查 PASS，独立验证 `NOT_RUN` |
| `SparseFlashAttention`（独立） | 无（未开始） | `optimize/sparse_flash_attention/` | — | — | 提供的 16 rank trace 中调用次数为 0，无性能 workload |
| `quant_mla_prolog` 融合（`fusion_mla_prolog/`） | 融合候选 benchmark | `optimize/fusion_mla_prolog/` | 同 device 分解链 66.51 µs → 融合 kernel ≈31.5 µs | **2.06–2.11x** | 仅 benchmark，未进 final_ops、未合入 vllm-ascend；精度 PASS |

> `optimize/_analysis/`、`optimize/_prof_extract/` 是 profiling 数据与统计脚本，不是算子本身。
> `optimize/sparse_flash_attention/` 只有 README/状态说明，没有源码生命周期。

---

## 1. `KvQuantSparseFlashAttentionVllm`

### 1.1 最优版本

| 项 | 值 |
|---|---|
| 版本 | `fp8-fullchunk-fastpath-v1`（2026-11-19） |
| 源码基线 | vllm-ascend `009bdfdb4` 的 `csrc/attention/kv_quant_sparse_flash_attention_vllm` |
| 主 kernel | `KvQuantSparseFlashAttentionVllm_864730273c710e2b0c30576585c0e682.o` |
| kernel SHA-256 | `f7ae79475a2a509bffd877bcd4d7279014a26005eeae0906549edc9f149df763` |
| 任务目录 | `optimize/kv_quant_sparse_flash_attention_vllm/`（trial 4 为保留版本） |
| 发布目录 | `optimize/final_ops/kv_quant_sparse_flash_attention_vllm/` |

冻结 case（来自 DP0 trace 的 1121 次同 shape 调用）：

```
Q        [32,64,512] BF16
KV       [22820,128,1,528] FP8_E4M3FN
indices  [32,1,2051] INT32
block_table [4,2100] INT32
TND / PA_BSND，sparse_mode=3，block_size=128，tile_size=128，rope_head_dim=0
```

### 1.2 基线瓶颈诊断

- 本地基线 kernel 中位 **84.960 µs**，与历史 trace 中位 83.705 µs 只差 +1.5%，合成 case 可代表线上。
- pipe：**AIV scalar 0.916**、AIV MTE2 0.651、AIV vec 0.329、**AIC MAC 0.264**、AIC MTE2 0.010。
- 结论：不是 cube MAC 瓶颈，是 **AIV scalar + gather/MTE2 瓶颈**。代码侧对应：FP8 KV 在 dispatch 中落到 `IS_VEC_S2PHYADDR=false`，走标量 gather；同一份代码的 INT8 路径已支持向量化物理地址预计算，但 FP8 被 dtype gate 挡住，tiling 也没分配地址预计算 workspace。

### 1.3 使用的优化点（两个，均已保留）

**优化点 1：把向量化物理地址预计算从 INT8 扩到 FP8**（lifecycle 1，`fp8-precompute-v1`）

- 改动只有两个 dtype gate：
  1. `op_kernel/kv_quant_sparse_flash_attention_vllm.cpp`：`IS_VEC_S2PHYADDR=true` 的 dispatch 条件从 `DT_INT8` 扩为 `DT_INT8 || DT_FLOAT8_E4M3FN`；
  2. `op_host/..._tiling.cpp`：地址预计算 workspace 的分配条件同步加入 `DT_FLOAT8_E4M3FN`。
- 复用现有的 `GetKVPhyAddrVFImpl` 路径；dequant、softmax、PV 数学完全不动。
- 效果：kernel **84.960 → 59.885 µs（1.419x，−29.5%）**；AIV scalar 0.916 → 0.799，AIC MAC 0.264 → 0.386。
- 佐证：同 shape 把 KV 换成 INT8 的诊断 kernel 为 59.602 µs，与 FP8 改后基本重合，说明收益来自“地址预计算路径”而不是 dtype 本身。
- 精度：PASS，误差指标与基线逐项一致；完整 KQSFAV 测试 44 passed / 34 skipped / 0 failed；独立 verifier `verified`。

**优化点 2：满 chunk 快路径，删掉逐 pair 边界检查并外提常量 DMA 参数**（lifecycle 2，`fp8-fullchunk-fastpath-v1`）

- 机制：一个 s2 chunk 是**满的**（`s2RealSize == s2BaseSize`，且 `qsfaSparseCalSize` 为偶数）时，稀疏索引的有效项一定在 `-1` padding 之前，因此：
  - 直接读预计算好的 int64 物理地址填 16-row group；
  - 删除每对的 `topkKIdx` / `sparseS2End` / `-1` 哨兵检查，以及 `keyOffset < 0` 检查；
  - `combineBytes` / `rightPadding` 每个 chunk 只算一次（hoist），不再逐对构造。
- 传输粒度和所有算术不变，非满 chunk 与非 precompute dtype 仍走原路径。
- 效果（device 7，同 device 配对）：**60.532 → 56.557 µs（1.070x，−6.6%）**；AIV scalar **45.813 → 37.702 µs（−8.1 µs）**，aiv_time −3.42 µs，aicore_time −4.03 µs。
- 精度：候选输出与上一版 **bit-identical**（`7241f2a7...`），回归 44 passed / 34 skipped。
- 结论：scalar pipe 是**指令数受限**，不是 DMA 队列背压受限；删分支 + 外提 DMA setup 是有效的。
- 累计：相对原始 84.960 µs（device 6）约 **1.51x**（跨 device 估计，保守口径；同 device 配对可信值是第二步的 1.070x）。

### 1.4 试过但否决的方向（不要原样重复）

| 方向 | 结果 | 否决原因 |
|---|---|---|
| `fp8-hoisted-v1`：gather 两行合并成一次 `DataCopyPad` | 63.473 µs，比 59.885 **慢 6.0%** | 随机 topk 的 `srcStride` 很大，合并 DMA 没有摊销，反而打乱流水 |
| `fp8-v0-pipeline-v1`：`ProcessSparseKv` 预取下一组 DMA | 62.928 vs 60.532，**慢 4.0%** | V0 DMA 与 VF 在不同 task 间已重叠，组内串行不是限制；额外控制反而增加 scalar |
| `fp8-fastpath-batched-addr-v1`：一次加载 8 个地址再发 8 次 copy | 57.195 vs 56.557，**慢 1.1%** | 8-copy burst 打乱 V0/cube 流水，局部 scalar 降了 0.95 µs 但总时长反升 |
| `fp8-dequant-fixed16-v1`：VF 行循环固定 16 行展开 | 56.926 vs 56.557，+0.65%（分布重叠） | VF 行循环控制不是剩余 scalar 的主要部分 |
| `fp8-precompute-split-v1`：地址预计算 prologue 在两个 AIV subcore 间切分 | 57.001 vs 56.557，**慢 0.8%** | 本 shape 的 prologue 很小；还要每个 AIC 重复拷 8.4 KB block table + 额外同步 |
| BMM2 双缓冲 | 编译通过，首次调用 **aicore exception 341**（UB 越界） | BMM2 输出 64 KB，原 UB 已用 ≈229.5/248 KB，只剩 ≈18.5 KB；加第二份需 +64 KB，容量不可行 |

### 1.5 剩余空间（需要新生命周期）

- 当前 AIV scalar 仍有 37.7 µs，但增量方向已被实验关闭；剩下的是结构性方向：
  1. **FP8 cube matmul + per-128-tile scale 累加**（潜在 ~1.4x，受 ~35 µs gather 下限约束）；
  2. kernel 之外的 host/launch 开销（device_event 与 kernel Duration 之间有 ~26 µs 差）。
- 证据：`optimize/kv_quant_sparse_flash_attention_vllm/kernels_update.md`、`trial/fp8_fullchunk_fastpath_v1/`、`report/dsa/kv_quant_sparse_flash_attention_vllm/2026-11-18_fp8-precompute-v1/REPORT.md`。

---

## 2. `KeyPool`

### 2.1 最优版本

| 项 | 值 |
|---|---|
| 版本 | `small-decode-core6-v1`（2026-11-19） |
| 源码基线 | hicann/ops-transformer `7c856cf6a` 的 `attention/key_pool` |
| 唯一源码改动 | `op_host/arch35/key_pool_tiling.cpp`：`SMALL_INPUT_CORE_LIMIT` **8U → 6U**（条件 `headDim==128 && tokenSize<=256`） |
| kernel `.o` | `KeyPool_80ae2cfedadefdedfe458db08ed43597.o`，SHA-256 `befecf9b...`（**与基线相同**，只换 host tiling） |
| host tiling | `liboptiling.so` SHA-256 `8c48bb19...` |
| 任务目录 | `optimize/key_pool/` |
| 发布目录 | `optimize/final_ops/key_pool/` |

冻结 case（GLM-10T decode）：hidden `[32,6144]` BF16、wk/gate `[128,6144]` BF16、apex `[4,128]`、state_cache `[9,4,256]` FP32、block_table `[4,3]`、4 requests × 8 tokens、cmp_ratio=4、norm on、输出 `[12,128]` BF16。

### 2.2 基线瓶颈诊断

- 安装版 builtin：32 核，kernel 中位 **30.794 µs**（Block 32 / Mix 64）；trace 35.055 µs，同为 32 核。
- pipe 画像：cube util **97.3%**，但 **AIC MAC 仅 0.011**，所有 pipe 都不饱和 → **同步/固定开销主导**，不是算力或带宽。
- 具体：32 核时每核只算 K=192，MAC 只有 0.35 µs，wall 30.5 µs 主要花在 32 核 launch 和 32/64 参与者的全局 barrier 上。

### 2.3 使用的优化点（同一机制的两级下调）

**优化点 1：启用源码里已有的小 shape 核数上限（32 → 8 核）**

- 用户提供的 `7c856cf6a` 源码已包含 `SMALL_INPUT_CORE_LIMIT=8`（`headDim==128 && tokenSize<=256`）；安装版 builtin 仍是 32 核 tiling。
- kernel `.o` 两版完全相同，差异只在 host tiling 的 `usedCoreNum`。
- 效果：**30.794 → 16.970 µs（1.81x）**；Block 32/Mix 64 → 8/16；每核 K 192 → 768；barrier 参与者 32/64 → 8/16。

**优化点 2：把核数上限 8 → 6（本任务唯一改动）**

- 效果：**16.970 → 16.368 µs（1.037x；相对安装版 1.881x）**；Block 6 / Mix 12；每核 K 768 → 1024；barrier 8/16 → 6/12。
- 核数曲线实测：**32 核 30.79、8 核 16.97、6 核 16.37、4 核 31.45 µs**，6 是这一 shape 的最优点。
- 机制：继续减少每核固定开销和 barrier 参与者，同时每核 K 增大后 cube 仍能覆盖；再降到 4 核就进入 cube 流水 stall 区。

### 2.4 试过但否决的方向

| 方向 | 结果 | 否决原因 |
|---|---|---|
| 4 核 + 小 shape 强制 4 路 K split | 31.448 µs（Block 4/Mix 8） | 每核 K=1536、权重加载 884 KB，AIC MTE2 5.45 / MAC 3.17 / MTE1 3.57 µs，但 wall 31.1 µs —— cube 流水 stall 放大，比 8 核还差 |
| 6 核 + 末轮跳过 all-AIV 屏障 | 16.553 µs | 比纯 6 核 16.368 无收益（噪声内略差）；各 AIV 完成时间接近，末轮 barrier 不是成本 |

### 2.5 精度 / 验证

- 对齐主 case：输出与 CPU golden **bit-exact**（output 和 state max_abs 均为 0.0）。
- 非对齐次 case（`start_pos=2`，覆盖历史 state 读 + 尾部分组写入）：输出 bit-exact；state 100% 在 `rtol=2^-7, atol=1e-4` 判据内，max_abs 4.77e-7（FP32 舍入）。
- 独立复核：fresh non-author、自行解压 vendor + 全新 JIT cache，结构/精度/包哈希全部 PASS；同 session 对照 **core6/安装版 = 2.03–2.04x**，绝对耗时 15.23–15.34 µs（session 间漂移 6–7%，报告采用保守的 1.881x）。

### 2.6 收益折算与剩余

- 按 trace 35.055 µs/层折算，新 kernel 约 **18.6 µs/层**；19 个 DSA 层约省 **0.31 ms/forward（≈0.69% 端到端）**。
- 本优化只作用于 `headDim==128 && tokenSize<=256` 的小 decode；prefill / 大 batch 仍走原 32 核路径。
- 剩余的大项在调用方而不是算子内：KeyPool 后的 tail 重投影链（Gather + 2×MatMul + LayerNorm + 2×Cast，**27.8 µs/层**）重复计算了 KeyPool 已有的 per-token key/gate，需要改算子签名/调用方，建议单独立项。
- 证据：`optimize/key_pool/kernels_update.md`、`report/dsa/key_pool/2026-11-19_keypool_core_sweep/REPORT.md`、`final_ops/key_pool/evidence/`。

---

## 3. `PoolKeyIndexer`

### 3.1 最优版本与最重要的口径

| 项 | 值 |
|---|---|
| 最优 / cases 版本 | `3437a42c-u16`（上游 `feat:pool_key_indexer support int8 and perf`） |
| 保存位置 | `optimize/final_ops/pool_key_indexer/`（状态 `cases_deployed_baseline`） |
| cases kernel | `PoolKeyIndexer_5f3cfd469fd0ccae448ace5798e11b09_73568289282` |
| 精确备选 | `3437a42c-u32-exact`（`PKI_SCORE16=false`，bit-exact 但更慢） |
| 任务目录 | `optimize/pool_key_indexer/` |

**必须说清楚的口径**：更新后的 `ops/cann921_ascend950_ops_transformer/attention/pool_key_indexer` 与本目录 `source/candidate` **逐字节一致**，cases 的 kernel 名正是这份源码编出来的。所以：

- **cases/profiling 已经在跑 `3437a42c`**；
- 报告里的 3.41x（1-token）/ 2.43x（8-token）是**父提交 `7c856cf6a` → `3437a42c` 的历史收益，已经部署**，不是相对 cases 的剩余收益；
- 实际 cases workload 是 **8 tokens/request**（不是 1 token）：3437a42c 8-token 本地 min 111.11 µs / profile 112.9 µs，cube_util 49.1%，trace 133.97 µs / 51%；父提交 8-token 270.19 µs。

冻结 case：Q `[33,32,128]` FP8、pool_key `[22820,32,1,128]` FP8、weights `[33,32]` BF16、block_table `[5,2100]`、TND/PA_BBND、topk=2048、pool=4、mask_mode=3、quant_mode=0、return_value=False。

### 3.2 使用的优化点（全部来自上游 `3437a42c`）

**优化点 1：uint16 两阶段 radix TopK（`PKI_SCORE16`）**

- 量化模板（含 FP8）的 score key 从 4 遍 u8 直方图改为 **2 遍 u16**；新增 `pool_key_indexer_vf_topk16_gather.h` 与 `LITopk<uint16_t>` 特化。
- score key 是 bf16-sortable 的 uint16，TopK 的直方图轮数减半，这是 8-token 下最大的单项收益。

**优化点 2：组级权重缓存**

- `weights` / `q_descale` / `w⊙dq` 预乘结果在同一个 gS1 段内恒定，原来每个 S2 basic block 都重新加载/预乘，改为**段首刷新一次**。
- 消除重复的向量/标量工作，是把 kernel 从“向量/标量受限”推向 MTE2 受限的关键之一。

**优化点 3：LD 跨核尾段归并修复**

- `SaveLdTail` / `CopyScoreSegFromCore` / `ldTailGm` 的跨核尾段 score 归并修复，附带上游 `test_ld_defect_probe.py`。

**优化点 4：compact 索引布局（`sparse_indices_mode=1`）**

- V2 aclnn / 图属性暴露，可替代模型侧 `_pack_indices` Triton kernel（**4.08 µs/层**）；未用于主 A/B，属于模型侧收益。

**优化点 5（与本 FP8 case 无关）**：int8 支持、0 池模式等，改变 tiling key 数量。

**总体效果**（同一 host 配对，机器受其他作业干扰，取 min/p05/p10）：

| 口径 | 父提交 7c856cf6a | 3437a42c | 加速 |
|---|---:|---:|---:|
| 1-token min | 170.914 µs | 50.085 µs | **3.41x** |
| 8-token min（cases 口径） | 270.19 µs | 111.11 µs | **2.43x** |

pipe 变化：父提交 8-token 是 `aic_mac 0.475 / aiv_vec 0.729`（较均衡）；3437a42c 变为 `aic_mte2 0.921 / aiv_scalar 0.248 / aiv_vec 0.085` —— **向量/标量开销大幅下降，kernel 转为 MTE2（K cache 读）受限**，与 u16 TopK + 组级缓存的作用一致。

### 3.3 精度特性

- u16（部署版）：row 3 有 3 个 pool 在 topk 边界翻转（509/512），token 级重合 2045/2048（99.85%），整体 8189/8192（**99.96%**）。根因是 bf16 score key 在边界处的量化翻转，不是逻辑错误；上游 `compare.py` 本身就按 pool 集合 + 边界分数容忍比较。
- u32 精确备选：先关闭 `PKI_SCORE16` / `PKI_SCORE16_HOST`（保留组级缓存），行 0–4 的 pool 集合与 baseline 和 CPU golden **完全一致**；但 1-token min 70.984 µs，比部署的 u16（50.085 µs）慢，只作为 bit-exact 回退。
- 独立验证：**NOT_RUN**（作者检查 PASS；`final_ops` 状态也如实标注）。

### 3.4 试过但否决 / 中性的方向

| 方向 | 结果 | 结论 |
|---|---|---|
| c24：小 decode FP8 把 `usedCoreNum` 上限降到 24 | 127.66 vs 111.11 µs（**慢 14.8%**） | 拒绝；set-exact，但变慢。32 核才是该 shape 的当前最优 |
| tl32：`sparseCount<=2048` 的 `GetTrunkLen` 16384 → 32768（topk 归并轮数 4→2） | 110.92 vs 111.11 µs（噪声 0.2–0.3%） | 中性，无实质收益；trunkLen 16384 保持不变 |

### 3.5 真正剩余的空间

1. **K cache 跨 s1 组复用**（结构级，最大项）：8-token 下 8 个 s1 组重复读同一份 K；当前已是 MTE2 受限。设计是“一个 K tile 服务一个 request 的两个 4-token 组”，理论上把 K 读量降到约 1/4，需要 s2-outer 循环 + 跨核 topk 归并，工作量大，预计 1.1–1.3x。
2. **compact 模式删 `_pack_indices`**（4.08 µs/层），属于模型侧，需独立验证后合入。
3. 机器空闲时补一次干净的 profiler（现有 pipe 数据受同机其他作业干扰）。
- 证据：`optimize/pool_key_indexer/kernels_update.md`、`report/dsa/pool_key_indexer/2026-11-19_3437a42c/REPORT.md`、`final_ops/pool_key_indexer/`。

---

## 4. `SparseFlashAttention`（独立算子）— 未开始，无最优版本

- 提供的 16 rank profiling trace 是 GLM-10T：包含 **1121 次 `KvQuantSparseFlashAttentionVllm`**、**0 次独立 `SparseFlashAttention`**。
- 独立 SFA 是另一个 kernel（BF16/FP16 KV，无 FP8 量化），trace 中没有它的 shape/耗时，**无法建立 baseline**，因此没有候选、没有优化点、没有性能声明。
- 现有材料只有 correctness 测试（`test_sparse_flash_attention.py` 6 个 A5 边界 case、`test_sfa_v1_precision.py` 11 个 batch spec、ops-transformer 的 5 个参数集 + CPU golden），不能当 performance case。
- 启动前需要：① 真实 SFA trace/workload；或 ② 明确授权用 KQSFAV 的 profile shape 但 KV 换成 BF16（Q `[32,64,512]`、KV `[22820,128,1,512]` BF16、indices `[32,1,2051]`、block_table `[4,2100]`、TND/PA_BSND）。
- 状态文件：`optimize/sparse_flash_attention/README.md`、`report/dsa/sparse_flash_attention/2026-11-18_not-started/REPORT.md`。

---

## 5. `fusion_mla_prolog` — MLA prolog 融合候选（benchmark，未发布）

这不是一次“算子内优化”生命周期，而是把 CANNBot-DSL 已有的融合算子 `quant_mla_prolog` 拿来，在 trace 同 shape 上评估融合收益。

| 项 | 值 |
|---|---|
| 来源 | 官方 `gitcode.com/cann/cannbot-dsl` HEAD `34cc00f`，DSL 0.8.0（含 `reinterpret`） |
| 实现 | `optimize/fusion_mla_prolog/source/quant_mla_prolog/quant_mla_prolog.py` |
| shape | T=32，dim=6144，q_lora=2048，kv_lora=512，N=64，(Dn,Dr)=(256,0) NoPE；MXFP8 E4M3 + E8M0；qkv_quant_mode=1；cache_mode=PA_BSND，block_size=128，return_qr=True |
| 融合 kernel | **≈31.5 µs**（64-block cache；verify 运行中位 31.86）；**32.33 µs**（trace 的 22820-block cache） |
| 同 device 分解基线 | **66.51 µs**（11 个 kernel 之和） |
| 加速 | **2.06–2.11x**（同 session）；对 trace 分解链 83.27 µs 折算 2.57–2.64x（跨环境） |
| 精度 | PASS（对 sample 自带 CPU golden，q/descale/qr/descale_qr/cache 全部判据通过） |
| 状态 | **仅 benchmark；未进 final_ops，未合入 vllm-ascend** |

**融合了哪些算子**：一个 MIX kernel 完成 q_a+kv_a、RMSNorm、MX 量化、q_b、W_KB 吸收、KV 归一化/block quant、528B 打包和 cache 原地写。

**分解基线明细（66.51 µs/次）**：QuantBatchMatmulV3 ×2（13.60）、RmsNorm ×2（5.17）、TransposeBatchMatMul W_KB 吸收（7.11）、Slice ×2（2.56）、DynamicBlockQuant（5.87）、DynamicMxQuant（4.15）、ConcatD（3.20）、ScatterPaCache（3.17）。

**收益折算**：同 session 66.5 → 32.3 µs，每层约省 34 µs；按 trace 环境折算 83.3 → ~40.5 µs，每层约省 43 µs；19 层约 0.65–0.82 ms/forward（端到端 1.4–1.8%）。若再用现成 `rms_norm_dynamic_mx_quant` 融合输入 RmsNorm+MxQuant（trace 中 10.46 µs），还可再省 3–4 µs/层。

**为什么还没有成为“最优版本”**：它目前是 DSL sample 级别的独立 kernel，尚未替换 vllm-ascend 的模型侧 prolog 调用链，也没有跑完整回归；要进 `final_ops`，需要模型侧接入 + 全量精度/回归 + 同 device 配对测量 + 独立验证。

- 证据：`optimize/fusion_mla_prolog/results/`、`report/dsa/mla_prolog_fusion_benchmark_20261119.md`；融合机会的全局分析见 `report/dsa/dsa_fusion_analysis_20261119.md`。

---

## 6. 维护规则

1. **候选晋升门槛**（与 `optimize/final_ops/README.md` 一致）：候选必须有自己的完整精度、**同 device 配对**性能、完整回归、fresh 独立验证；四项齐全才允许替换 `final_ops/<operator>/` 的 payload。
2. **原地替换**：更新 `source/`、`artifact/`、`vendor/`、`evidence/`，同步 `VERSION.json`、`README.md`、`artifact/KERNEL_SHA256`，并重新生成 `SHA256SUMS`；旧证据留在任务目录（`trial/`、`results/`、`kernels_update.md`）。
3. **本页同步**：`final_ops` 有变更时，更新本页总表和对应算子小节（版本、kernel 哈希、配对基线、加速比、优化点、否决项）。
4. **不混算**：不同 device、不同 session、不同 run 的测量值不能拼成一个加速比；跨环境折算只能作为“估计”并明确标注。
5. **真源优先级**：`final_ops/<operator>/VERSION.json` > 任务 `kernels_update.md` > 本页摘要；出现不一致时以 `VERSION.json` 和实测证据为准，并回来修正本页。

---

## 7. 相关文档

- `report/dsa/dsa_operators_analysis.md` — DSA 层 41 项算子清单、热点占比、模块对账
- `report/dsa/dsa_optimization_candidates_20261118.md` — 剩余优化候选（按收益/可行性排序）
- `report/dsa/dsa_fusion_analysis_20261119.md` — 跨算子融合机会分析
- `report/dsa/mla_prolog_fusion_benchmark_20261119.md` — MLA prolog 融合实测
- `report/dsa/kv_quant_sparse_flash_attention_vllm/2026-11-18_fp8-precompute-v1/REPORT.md`
- `report/dsa/pool_key_indexer/2026-11-19_3437a42c/REPORT.md`
- `report/dsa/key_pool/2026-11-19_keypool_core_sweep/REPORT.md`
- `optimize/final_ops/README.md` — 最优版本发布区与替换流程
