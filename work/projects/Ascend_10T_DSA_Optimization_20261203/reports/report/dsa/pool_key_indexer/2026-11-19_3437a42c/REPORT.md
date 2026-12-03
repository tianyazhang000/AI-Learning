# PoolKeyIndexer 优化报告（3437a42c）

> **2026-11-19 状态更新**：本报告的 `3437a42c` 候选已从 `final_ops` **归档**
> 到 `optimize/pool_key_indexer/final_ops_archive_3437a42c/`，不再作为优化
> 条目。相对 cases 部署基线（`8011a1cd`/`bf50abe3`）配对实测 **1.00×**，
> 输出逐 bit 一致（见 §0.6）。后续优化以 `8011a1cd` 为基线重新开始，见
> `optimize/pool_key_indexer/kernels_update.md` 的 baseline reset 段。

| 项目 | 内容 |
|---|---|
| 日期 | 2026-11-19 |
| 算子 | `PoolKeyIndexer`（hicann/ops-transformer） |
| 基线 | `3437a42c^`（`7c856cf6a`），用户提供源码；**这是父提交，不是 cases 基线** |
| 候选 | `3437a42c`（`feat:pool_key_indexer support int8 and perf`）；**2026-11-19 更新后的 `ops/` 表明 cases 已经在用这一版** |
| 目标平台 | Ascend950DT_9582，CANN 9.2.1，torch_npu 2.10.0，device 4 |
| 任务目录 | `optimize/pool_key_indexer/` |
| 状态 | **完成（历史结果已被版本更正）**：父提交→3437a42c 的 3.4× 是已部署版本带来的，不是相对 cases 的剩余收益 |

## 0. 版本更正（2026-11-19，来自 cases `loading_proof.json`）

1. `ops/cann921_ascend950_ops_transformer/attention/pool_key_indexer` 源码与本文
   `source/candidate` **逐字节一致**（manifest `fc0a2c25…`），但 **cases vendor
   是另一个 build**：vendor 源码 `8011a1cd`，加载 kernel
   `PoolKeyIndexer_5f3cfd…o` SHA `bf50abe3…`。本文 `3437a42c` build 的 kernel
   同名但字节不同（`99527e39…`）。**不能假设 cases 已跑 3437a42c。**
2. 本文的 **3.41×（1-token）/ ~2.4×（8-token）是父提交 `7c856cf6a` → 3437a42c
   candidate build** 的历史结果，不是相对 cases vendor 的实测增量。
   **同设备 A/B 已补做（见 §0.6）：相对 cases vendor 为 1.00×，输出逐 bit
   一致**；该历史收益已经在 cases 里，不是剩余 E2E 收益。
3. 实际 cases workload 是 **8 tokens/request**：3437a42c candidate 8-token
   cube_util 49.1%，trace 51%；本地 candidate 111.1 µs（min）/111.7（p10），
   父提交 270.19 µs，trace 133.97 µs（环境差异）。
4. `PKI_SCORE16=false`（u32）比 candidate 的 u16 **更慢**（1-token 71.0 vs
   50.1 µs），不是优化候选，只作为完全 bit-exact 的备选。
5. 在 candidate 上试过的 tiling/grouping lever 均判负：24 核 127.66 µs（慢
   14.8%，set-exact）、trunkLen 32768 110.92 µs（噪声内，set-exact）、
   K-reuse group-8 151.36 µs（慢 36%，33 行里 16 行 pool 集合不一致）。
   剩余方向：与 cases vendor 的 A/B、compact 模式删 `_pack_indices`
   （4.08 µs/层）、以及另一种 pair-of-4 + 自定义 split 的 K 复用（高工作量）。

### 0.6 相对最新基线（cases vendor 8011a1cd）的实测加速比：**1.00×**

2026-11-19 补做，证据 `optimize/final_ops/pool_key_indexer/evidence/ab_cases/`：

- 基线 = 部署到 cases 的
  `network/stack/custom_ops/poolkey/20261113_114646_cann921/runtime/ljt_poolkey_transformer`
  （源码 `8011a1cd`，kernel `PoolKeyIndexer_5f3cfd…o` SHA `bf50abe3…`），
  复制到 `optimize/pool_key_indexer/build/vendors_cases_8011a1cd/` 后哈希复核。
- 候选 = `final_ops/pool_key_indexer/vendor/pki_opt_transformer`
  （`3437a42c`，同名 kernel SHA `99527e39…`）。
- 协议：每侧独立进程、`ASCEND_CUSTOM_OPP_PATH` 只放一个 vendor；冻结
  case（8 tokens/request），device 4，5 warmup + 30 repeat，3 轮交替
  （cases→opt、opt→cases、cases→opt），每侧 90 样本。

| 侧 | min | p05 | p10 | median |
|---|---:|---:|---:|---:|
| cases `8011a1cd` / `bf50abe3` | **110.556** | 111.056 | 111.327 | 112.294 |
| candidate `3437a42c` / `99527e39` | **110.774** | 111.138 | 111.275 | 112.049 |
| cases/candidate | 0.998 | 0.9993 | 1.0005 | 1.0022 |

逐轮 min 比（cases/candidate）：0.994 / 0.997 / 1.006，全部落在 ±0.6% 的
轮间噪声内。即 **相对最新 cases 基线 1.00×，没有可测收益，也没有变慢**。

- 精度：两版用同一份保存输入（seed 20261119，8 token；所有输入张量逐 bit
  相同）→ 输出 `[33,2051]` int32 **逐 bit 一致**（0 mismatch，两个
  `output.pt` SHA-256 均为 `aa6fe73b…`）。
- 结论：cases 的 `8011a1cd` 在本 case 的行为与 3437a42c 等价，u16 TopK /
  group weight cache 收益已经在线上；trace 133.97 µs 与本机 110.6 µs 的差别
  是环境，不是版本。

## 1. 候选改动（源码级）

`diff -ru source/baseline source/candidate`（6,783 行）中与本次 FP8 decode 性能相关的部分：

1. **uint16 两阶段 radix TopK**
   - 新增 `op_kernel/arch35/vf/pool_key_indexer_vf_topk16_gather.h`
   - `pool_key_indexer_topk.h` 增加 `LITopk<uint16_t>` 特化
   - `pool_key_indexer_common.h`：`scoreType = conditional<PKI_SCORE16 && isQuant, uint16_t, uint32_t>`
   - 量化模板（含 FP8）的 score key 从 4 遍 u8 直方图降为 2 遍 u16。
2. **组级权重缓存**
   - `service_vector_arch35.h`：weights/q_descale 及 `w⊙dq` 预乘结果在同一 gS1 段内恒定，
     从“每个 S2 块加载/预乘”改为“段首刷新”。
3. **compact 索引布局**
   - 新增 `sparse_indices_mode` 属性（0=legacy / 1=compact），V2 aclnn 或图属性暴露；
     compact 可替代模型侧 `_pack_indices` Triton kernel（4.08 µs/层）。
4. **LD 跨核尾段归并修复**（`SaveLdTail` / `CopyScoreSegFromCore` / `ldTailGm`）
   - 同时带有 S2 多核切分的归并缺陷修复和 `test_ld_defect_probe.py`。
5. int8 支持、0 池模式等（与本 FP8 case 无关，但改变 tiling key 数量）。

## 2. 冻结 case

来源：`optimize/_prof_extract/dp0_20261114/kernel_details.csv`，PoolKeyIndexer 行：

```
query      [33,32,128] FP8_E4M3FN
pool_key   [22820,32,1,128] FP8_E4M3FN
weights    [33,32] BF16
pool_tail_k [5] INT64
actual_seq_q [5] INT64
actual_seq_k [5] INT64
block_table [5,2100] INT32
q_descale  [33,32] FLOAT
k_descale  [22820,32,1] FLOAT
out        [33,2051] INT32
TND / PA_BBND, topk=2048, pool_size=4, mask_mode=3, quant_mode=0, return_value=False
```

> **口径更新（2026-11-19，本节结论已被取代）**：trace 的 `actual_seq_q`
> 数值并不在 CSV 里；这里的 1-token/request 只是早期按父 build 的 pipe 做的
> 推断。后续按部署 build（`8011a1cd`/`bf50abe3`）实测：8 tokens/request 下
> 110.556 µs（trace 133.97，环境差 1.21×），1 token 下约 51 µs（差 2.6×）；
> 且 4 请求 × 8 draft token + 1 dummy = 33 行，与 Q 形状一致。cases 口径
> 取 **8 tokens/request**（见 §0.3/§5.1/§0.6），下表仅作历史探测保留。

早期推断证据（父 build）：

| 口径 | kernel 中位 (µs) | aic_mac | aiv_vec | 结论 |
|---|---:|---:|---:|---|
| 8 token/request | 270.19 | 0.475 | 0.729 | 与 trace 不符 |
| 1 token/request | 175.66 | 0.396 | 0.289 | 与 trace 的 0.40 / 0.34 吻合 |
| trace | 133.97 | 0.40 | 0.34 | — |

block table 随机/顺序、distinct/shared 都已测，差异 <0.5 µs，排除。

## 3. 构建

- 构建宿主：`/home/y00899261/ops-transformer`（HEAD `84830a26a`）复制到
  `optimize/pool_key_indexer/build/ops-{base,opt}`，替换 op 目录。
- 依赖：本地 `third_party/cann-cmake`（tag `master-046`）+ `GIT_SSL_NO_VERIFY=1`
  + `CMAKE_TLS_VERIFY=0`。
- 基线包：`build/ops-base/build/cann-ops-transformer-pki_base_linux-aarch64.run`
  （SHA256 `a9fc5afa…`），vendor `pki_base_transformer`。
- 候选包：`build/ops-opt/…`（进行中）。

## 4. 基线复现（device 4，1 token/request）

| 来源 | kernel 中位 (µs) | aic_mac | aic_mte2 | aiv_scalar | aiv_vec |
|---|---:|---:|---:|---:|---:|
| 安装版内置 op | 175.66 | 0.396 | 0.697 | 0.618 | 0.289 |
| 自编译基线 vendor | 175.34 | 0.391 | 0.690 | 0.619 | 0.288 |

自编译基线复现安装版（−0.2%），A/B 基准有效。trace 的 133.97 µs 与两者相差
约 31%，说明 trace 环境的 binary/时钟/实际 workload 仍有未解释差异；本次 A/B
只比较同一 host 上的 baseline vs candidate，不受该差异影响。

## 5. Candidate A/B

### 5.1 性能（device 4，3 轮交替，5 warmup + 30 repeat，各 90 样本）

**注意**：测量期间机器上每张卡都有另一个 `python3.12` 作业（~41 GB，NPU util
77–98%），median/mean 被污染；min/p05/p10 是抗干扰的估计。

| 指标 | baseline (µs) | u16 candidate (µs) | u32 variant (µs) | u16 加速比 | u32 加速比 |
|---|---:|---:|---:|---:|---:|
| min | 170.914 | 50.085 | 70.984 | **3.41x** | **2.41x** |
| p05 | 171.092 | 50.450 | 75.636 | 3.39x | 2.26x |
| p10 | 172.028 | 50.886 | 79.394 | 3.38x | 2.17x |
| median（受污染） | 217.551 | 100.720 | 89.575 | 2.16x | 2.43x |

u16 = 官方 `3437a42c`（`PKI_SCORE16=true`）；u32 = 同一提交上把
`PKI_SCORE16`/`PKI_SCORE16_HOST` 置 false 的变体（保留 group weight cache，
FP32 score key）。u32 包 SHA256 `17f810b8…`，源码 manifest `d7dbc518…`。

逐轮 min：baseline 170.93 / 170.96 / 170.91；u16 50.89 / 53.26 / 50.09；
u32 70.98 / 73.96 / 73.49。候选 kernel 已降到 ~50 µs（u16）/ ~71 µs（u32），
远低于 trace 的 133.97 µs；trace 绝对值属于另一个环境，不作为 A/B 基准。

候选 pipe（受污染 profiler，方向性）：`aic_mac 0.203, aic_mte2 0.921,
aiv_scalar 0.248, aiv_vec 0.085` —— 向量/标量开销大幅下降，kernel 转为
**MTE2（K cache 读）受限**，与 u16 TopK + group weight cache 的机制一致。

**版本更正后的关键补充（8-token，cases 实际口径）**：3437a42c 在
8 tokens/request 下 kernel profile 中位 **112.91 µs**（device-event
min 111.11 / p10 111.68），cube_util **49.1%**；trace 是 133.97 µs / 51%；
父提交 8-token 270.19 µs。父→子 8-token 约 **2.43×**，已部署。上表的
1-token 3.41× 是历史探测，不是 cases 口径。

### 5.2 精度（pool-set，有效行 0..4）

| 行 | baseline/golden 有效 token | candidate 有效 token | pool 集合 | 说明 |
|---:|---:|---:|---|---|
| 0 | 2048 | 2048 | 相等 | — |
| 1 | 2048 | 2048 | 相等 | — |
| 2 | 2048 | 2048 | 相等 | — |
| 3 | 2048 | 2048 | **509/512** | 3 个 pool 在 topk 边界翻转 |
| 4（dummy） | 4 | 4 | 相等 | — |

行 3 的差异边界证据：第 512 名分数 0.055211358；base-only pool 分数相对边界
+7.0e-4 / +2.1e-4 / 0；opt-only 分数相对边界 −4.2e-4 / −2.8e-3 / −5.4e-4。
token 级重叠 **2045/2048（99.85%）**，整体 8189/8192（99.96%）。这是 u16/bf16
score key 在 topk 边界处的量化翻转，不是逻辑错误；上游 `compare.py` 本身按
pool 集合 + 边界分数容忍比较。

u32 变体（`PKI_SCORE16=false`）：行 0–4 的 pool 集合与 baseline **和** CPU
golden **全部完全一致**（无边界翻转）。代价是 min 从 50.1 升到 71.0 µs。

## 6. 结论与后续

### 6.1 结论（版本更正后，以此为准）

- **cases 用 `8011a1cd`/`bf50abe3`，实测与 `3437a42c` 等价**：更新后的
  `ops/.../pool_key_indexer` 与本文 `source/candidate` 逐字节一致，但 cases
  vendor 是另一个 build。同设备 paired A/B（§0.6）为 **1.00×**（min
  110.556 vs 110.774 µs；p10 111.327 vs 111.275 µs），同一输入下输出逐 bit
  一致。因此本文的父→子 3.41×（1-token）/ ~2.43×（8-token）是**已部署**的
  历史收益，相对最新 cases 基线没有剩余收益。
- **实际 workload 是 8 tokens/request**：3437a42c 本地 111.1 µs（min）/
  112.9 µs（profile），cube_util 49.1%；trace 133.97 µs / 51%；父提交
  8-token 270.19 µs。1-token 数据只作为历史探测保留。
- **u32 变体（`PKI_SCORE16=false`）比已部署的 u16 慢**（1-token 71.0 vs
  50.1 µs），不是优化候选；它只作为“完全 bit-exact”的备选保留。
- 本文的 1-token 精度结论（u16 边界 3/512 pool 翻转，token 重合 99.96%；
  u32 完全一致）仍是有效的版本特性描述，但不再作为“相对 cases 的收益”。

### 6.2 后续

1. **K cache 跨组复用：已尝试，判负。** group-8 变体（s1BaseSize 4→8，
   一次覆盖 8-token 组）实测 **151.36 µs**，比 3437a42c 慢 **36%**，且 33
   行中 16 行 pool 集合不一致（~493–504/512）——两 chunk/AIV 组路径的真实
   布局缺陷，不是边界噪声。收益被更大的 per-block 工作、更少的块数和 UB
   压力抵消。修正版需要 pair-of-4 + 自定义 split，工作量高、预期 ROI 低，
   暂不投入。
2. compact 模式（`sparse_indices_mode=1`）删模型侧 `_pack_indices`
   （4.08 µs/层），是同一提交的模型侧收益，独立验证后合入。
3. 机器空闲时补一次干净的 profiler（当前 pipe 数据受其他作业干扰）。
4. 下一个 DSA 算子目标：**KeyPool + 尾部重复投影**（35.0 + 27.8 µs/层，
   占层耗时 12.2%）；注意 `ops/` 更新后 HcPre/HcPost 的 cases 源码是
   `vllm_ascend_csrc/moe/hc_pre|hc_post`，不是 CANN 的 `mhc_pre/post`。
