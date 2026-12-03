# KvQuantSparseFlashAttentionVllm 优化报告

| 项目 | 内容 |
|---|---|
| 日期 | 2026-11-18 |
| 优化版本 | `fp8-precompute-v1` |
| 算子 | `KvQuantSparseFlashAttentionVllm`（vllm-ascend custom vendor，不是 built-in `KvQuantSparseFlashAttention`） |
| 目标平台 | Ascend950DT_9582，CANN 9.2.1，torch_npu 2.10.0，device 6 |
| 状态 | **独立验证通过，保留为当前最佳**；trial 2 负结果已回退 |
| 结论 | kernel 中位 **84.960 → 59.885 µs（1.419x，−29.5%）**；device_event 中位 **110.886 → 94.020 µs（−15.2%）** |
| 预算 | build/correctness 1/12；performance 2/8 |

> 本报告只覆盖 `KvQuantSparseFlashAttentionVllm`。独立 `SparseFlashAttention`
> 未优化：你给的 16 rank profiling 里没有它的任何调用，当前没有性能 workload；
> 状态见 `../../sparse_flash_attention/`。

---

## 1. 优化点

### 1.1 基线诊断

从 `/home/dsa_ops/10t_inference/ops/cases` 的 11-14 profiler 中冻结出唯一热点 shape：

- Q `[32,64,512]` BF16；KV `[22820,128,1,528]` FP8_E4M3FN；
- indices `[32,1,2051]` INT32；block_table `[4,2100]` INT32；
- TND / PA_BSND，sparse_mode=3，block_size=128，tile_size=128，rope_head_dim=0；
- Block Num 32，Mix Block Num 64；DP0 trace 共 1121 次调用，全部同 shape。

本地基线（device 6）：

- kernel 中位 **84.960 µs**（历史 trace 中位 83.705 µs，差 +1.5%，说明合成 case 可代表）；
- device_event 中位 110.886 µs；
- pipe 中位：AIV scalar **0.916**、AIV MTE2 0.651、AIV vec 0.329、AIC MAC **0.264**、AIC MTE2 0.010。

结论：瓶颈不是 cube MAC，而是 **AIV scalar + gather/MTE2**。代码侧对应：

- FP8 KV 在 `DispatchKernelDtype310` 中落到 `IS_VEC_S2PHYADDR=false`，走 scalar gather fallback；
- 同一份代码的 INT8 路径在 `CanPrecomputeAddresses` 成立时走 `IS_VEC_S2PHYADDR=true`，复用向量化物理地址预计算；
- FP8 的 tiling workspace 也没有分配 precompute 所需的地址缓存。

### 1.2 改动（trial 1，保留）

只改两个 dtype gate，不改数值逻辑：

1. `op_kernel/kv_quant_sparse_flash_attention_vllm.cpp`
   - `IS_VEC_S2PHYADDR=true` 的 dispatch 条件从 `DT_INT8` 扩到
     `DT_INT8 || DT_FLOAT8_E4M3FN`。
2. `op_host/kv_quant_sparse_flash_attention_vllm_tiling.cpp`
   - 地址预计算 workspace 的分配条件同样加入 `DT_FLOAT8_E4M3FN`。

复用现有的 `GetKVPhyAddrVFImpl` 路径；INT8 行为不变；FP8 的 dequant、softmax、PV 数学不变。

- 源码 diff：`artifacts/trial1_CHANGES.diff`
- 新 kernel `.o`：`e9b144f8891af9a23b9d78a307c7d8d5a09e5689f67e21b20dea6291b905cf41`
- 基线 kernel `.o`：`69eea9a6925dd87d8434107c678959bd8f54e28237a827358eb032779ec73401`
- 源码树 manifest：`trial/fp8_precompute/TREE_SHA256`（`d15eda...`）

### 1.3 被否决的尝试（trial 2）

把 gather 的两行合并成一次 `DataCopyPad`（hoisted pair merge）后：

- kernel 中位 **63.473 µs**，比最佳 **慢 6.0%**；
- AIV MTE2 降到 0.601，但 AIV scalar 0.809、AIC MAC 0.359、AIV vec 0.443，整体重叠变差；
- 原因：随机 topk 的 `srcStride` 很大，合并 DMA 没有摊销，反而打乱流水。

结论：**rejected**；最佳 `fp8-precompute-v1` 已恢复。负结果保留在
`optimize/.../kernels_update.md` 和 search history，后续不要原样重复。

---

## 2. 性能收益总表

| 版本 | kernel 中位 (µs) | vs baseline kernel | device_event 中位 (µs) | 精度 | 状态 |
|---|---:|---:|---:|---|---|
| baseline（原始 prebuilt） | 84.960 | 1.000x | 110.886 | PASS | 基线 |
| **`fp8-precompute-v1`** | **59.885** | **1.419x（−29.5%）** | **94.020** | **PASS（独立验证）** | **保留** |
| `fp8-hoisted-v1` | 63.473 | 1.338x vs baseline；+6.0% vs best | 94.499 | PASS | rejected（更慢） |
| INT8 诊断（同 shape） | 59.602 | 1.425x | 90.807 | NOT_RUN（仅性能诊断） | diagnostic |
| 历史 trace DP0（1121 次） | 83.705（中位） | — | — | — | 历史上下文 |

口径：kernel 中位来自 `torch_npu.profiler` Level1 + `AiCMetrics.PipeUtilization`，5 次 profiled call，3 次 warmup；device_event 来自 `torch.npu.Event`，warmup 10 / repeat 50；两者不混算。

---

## 3. 每个 case 的明细

### 3.1 性能 case

#### Case P1 — `profile_shape_v1`（FP8，主 case）

- Shape/dtype：Q `[32,64,512]` BF16；KV `[22820,128,1,528]` FP8_E4M3FN；
  indices `[32,1,2051]` INT32；block_table `[4,2100]` INT32；
  actual_seq_q `[8,16,24,32]`；actual_seq_kv `[262144]*4`；TND/PA_BSND；
  sparse_mode=3；rope_head_dim=0；tile_size=128。
- baseline：kernel 84.960 µs；event 110.886 µs；precision PASS。
- `fp8-precompute-v1`：kernel 59.885 µs；event 94.020 µs；precision PASS；
  max_abs 2.3000407963991165e-05；max signal-relative 4.665e-03；
  mean signal-relative 2.655e-03；独立 verifier 0 violations / 1,048,576 元素。
- `fp8-hoisted-v1`（rejected）：kernel 63.473 µs；event 94.499 µs；precision PASS；
  +6.0% vs best，已回退。
- Pipe 对比（中位）：
  - baseline：AIV scalar 0.916 / MTE2 0.651 / vec 0.329 / AIC MAC 0.264；
  - trial 1：AIV scalar 0.799 / MTE2 0.637 / vec 0.472 / AIC MAC 0.386；
  - trial 2：AIV scalar 0.809 / MTE2 0.601 / vec 0.443 / AIC MAC 0.359。

#### Case P2 — `profile_shape_v1_int8_diag`（INT8，诊断）

- 同 shape，KV 换成 INT8；用于判断“地址预计算路径”是否值得移植到 FP8。
- kernel 中位 59.602 µs；event 中位 90.807 µs；AIV scalar 0.799、MTE2 0.633、
  AIC MAC 0.385。
- 精度 NOT_RUN（只做性能诊断，不作为候选）。
- 价值：INT8 与 trial 1 的 59.885 µs 基本重合，说明 trial 1 的收益主要来自
  地址预计算，而不是 dtype 本身。

#### Case P3 — `trace_dp0_1121calls`（历史 trace）

- 1121 次 `KvQuantSparseFlashAttentionVllm` 调用，全部同一 shape；
- Duration：min 80.885 / median 83.705 / mean 83.812 / max 88.589 µs；
- Block Num 32 / Mix Block Num 64；
- 用途：冻结原始 shape、验证本地合成 case 的 kernel 时间（84.960 vs 83.705，+1.5%）。
- 注意：trace 只有 shape/dtype/耗时/pipe 指标，没有输入张量数值；1121 次调用
  不能数值回放，本地用同构合成 case。

#### Case P4 — `fp8-hoisted-v1`（trial 2，负结果）

- 同 shape；在 trial 1 基础上把两行 gather 合并成一次 `DataCopyPad`；
- kernel 63.473 µs；event 94.499 µs；precision PASS；
- 比 best 慢 6.0%，**rejected**；最佳已恢复。

### 3.2 精度/回归 case（完整 78 条见 `cases.md`）

完整现有 KQSFAV 测试文件在 device 6、最佳版本 `fp8-precompute-v1` 上：

- **44 PASSED，34 SKIPPED，0 FAILED/ERROR**；
- 跳过原因：A2/A3-only（graph capture、python quant pipeline），以及 A5 要求
  `sparse_block_size=1` 但 TND 用例使用 2/16；
- 覆盖：FP8/int8、rope=0/64、TND/PA_BSND、heads 16/32/64/128、
  selected counts 0/32/127/128/129/257/512/2048、地址预计算边界、非 2 幂
  page fallback、split-G、非法 shape；
- 逐条状态（每一条 case 都列出）见本文附录 `cases.md`。

### 3.3 精度验证细节（主 case）

| 项目 | 值 |
|---|---|
| 元素数 | 1,048,576 |
| 准则 | `atol=1e-3, rtol=1e-2`（现有 FP8 A5 测试 `test_a5_c8_lse` 的准则） |
| violations | **0** |
| max_abs | 2.3000407963991165e-05 |
| max signal-relative | 4.665076097324256e-03 |
| mean signal-relative | 2.654858578313545e-03 |
| candidate SHA-256 | `7241f2a79f1c3beac1de7d8aebb812bc7e3245b2ac883510b3e71769d9a56bf7` |
| reference SHA-256 | `f38e1eff8fcbbf295f81f1a11b2c5e4ea5d63ac1a12e2d7d548e24d78109689d` |
| 独立 verifier | `verified`，`artifacts/independent_verification.json` |

独立 verifier 的 caveat（不改变数值结论）：

1. 主 population 是单个同构合成实例，不是 1121 次原始执行（原始 trace 无张量）；
2. 只解析了 DP0 CSV；其他 15 rank 未解析（跨 rank 一致性 UNKNOWN）；
3. saved `.pt` 不能证明 loaded DSO 身份；kernel `e9b144f8...` 依赖 build/install/event 记录；
4. `atol=1e-3` 约为 reference peak 的 20%，判别力偏弱；但这是现有 FP8 测试的原始准则，未放宽；
5. verifier 的 native session ID 与父 session 相同（环境限制）。

---

## 4. 复现与证据

- 原始 case：`/home/dsa_ops/10t_inference/ops/cases/*.rar`（16 rank profiler；SHA-256 见 `optimize/.../cases/RAR_SHA256SUMS`）
- 冻结 case：`optimize/.../cases/CASE_MANIFEST.json`
- 基线源码：`optimize/.../source/kv_quant_sparse_flash_attention_vllm/`
- trial 源/diff：`optimize/.../trial/fp8_precompute/`
- 构建命令：
  `bash build.sh --pkg --ops=kv_quant_sparse_flash_attention_vllm,quant_lightning_indexer_v2_metadata,kv_quant_sparse_attn_sharedkv_metadata --soc=ascend950`
- 计时/精度：
  `ASCEND_RT_VISIBLE_DEVICES=6 python3 -I -B harness/baseline_precision.py`
  `ASCEND_RT_VISIBLE_DEVICES=6 python3 -I -B harness/baseline_timing.py`
  `ASCEND_RT_VISIBLE_DEVICES=6 python3 -I -B harness/profile_kqsfa.py`
- 回归：
  `python3 -m pytest -v tests/e2e/nightly/single_node/ops/singlecard_ops/test_kv_quant_sparse_flash_attention_vllm.py`
- 结果目录：`optimize/.../results/`；A5Ops 状态/事件：`optimize/.../state/`、`events.jsonl`、`.a5ops-log.json`。

---

## 5. 结论与下一步

- 当前最佳 **1.419x kernel / −15.2% device_event**，独立验证通过，测试全过；
- 下一步候选（按 ROI）：
  1. `s2BaseSize` 128→256，减少 17 次外层迭代/同步；
  2. 2051 中最后 3 个 tail token 的专用尾块，减少最后一个 128-tile 的固定开销；
  3. AIV/AIC 重平衡或结构级改动；hoisted merge 已证伪，不要原样重复；
- 100x 不是本 shape 的可达目标；按 roofline 同 shape 上限约 4–8x，当前完成了第一阶梯；
- 独立 `SparseFlashAttention` 仍缺 workload：需要真实 trace/shape，或授权用
  KQSFAV 同 shape 的 BF16 KV 版本作为性能 case。

---

## 附录：完整回归 case 明细

逐条状态如下（同目录 `cases.md` 亦可单独查看）：

| # | case | 状态 | 说明 |
|---:|---|---|---|
| 1 | `test_kv_quant_sparse_flash_attention_vllm` | PASSED | A5 通过 |
| 2 | `test_a5_c8_lse[16-4096-2048]` | PASSED | A5 通过 |
| 3 | `test_a5_c8_lse[16-1024-512]` | PASSED | A5 通过 |
| 4 | `test_a5_c8_lse[16-128-32]` | PASSED | A5 通过 |
| 5 | `test_a5_c8_lse[16-128-0]` | PASSED | A5 通过 |
| 6 | `test_a5_c8_lse[32-4096-2048]` | PASSED | A5 通过 |
| 7 | `test_a5_c8_lse[32-1024-512]` | PASSED | A5 通过 |
| 8 | `test_a5_c8_lse[32-128-32]` | PASSED | A5 通过 |
| 9 | `test_a5_c8_lse[32-128-0]` | PASSED | A5 通过 |
| 10 | `test_a5_c8_lse[64-4096-2048]` | PASSED | A5 通过 |
| 11 | `test_a5_c8_lse[64-1024-512]` | PASSED | A5 通过 |
| 12 | `test_a5_c8_lse[64-128-32]` | PASSED | A5 通过 |
| 13 | `test_a5_c8_lse[64-128-0]` | PASSED | A5 通过 |
| 14 | `test_rope0_compact_matches_padded_bitwise[False-dtype0-bsnd_page_tail]` | PASSED | A5 通过 |
| 15 | `test_rope0_compact_matches_padded_bitwise[False-dtype0-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 16 | `test_rope0_compact_matches_padded_bitwise[False-dtype0-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 17 | `test_rope0_compact_matches_padded_bitwise[False-dtype1-bsnd_page_tail]` | PASSED | A5 通过 |
| 18 | `test_rope0_compact_matches_padded_bitwise[False-dtype1-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 19 | `test_rope0_compact_matches_padded_bitwise[False-dtype1-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 20 | `test_rope0_compact_matches_padded_bitwise[True-dtype0-bsnd_page_tail]` | PASSED | A5 通过 |
| 21 | `test_rope0_compact_matches_padded_bitwise[True-dtype0-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 22 | `test_rope0_compact_matches_padded_bitwise[True-dtype0-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 23 | `test_rope0_compact_matches_padded_bitwise[True-dtype1-bsnd_page_tail]` | PASSED | A5 通过 |
| 24 | `test_rope0_compact_matches_padded_bitwise[True-dtype1-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 25 | `test_rope0_compact_matches_padded_bitwise[True-dtype1-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 26 | `test_rope_uniform_attention_and_lse[False-0-dtype0-bsnd_page_tail]` | PASSED | A5 通过 |
| 27 | `test_rope_uniform_attention_and_lse[False-0-dtype0-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 28 | `test_rope_uniform_attention_and_lse[False-0-dtype0-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 29 | `test_rope_uniform_attention_and_lse[False-0-dtype1-bsnd_page_tail]` | PASSED | A5 通过 |
| 30 | `test_rope_uniform_attention_and_lse[False-0-dtype1-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 31 | `test_rope_uniform_attention_and_lse[False-0-dtype1-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 32 | `test_rope_uniform_attention_and_lse[False-64-dtype0-bsnd_page_tail]` | PASSED | A5 通过 |
| 33 | `test_rope_uniform_attention_and_lse[False-64-dtype0-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 34 | `test_rope_uniform_attention_and_lse[False-64-dtype0-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 35 | `test_rope_uniform_attention_and_lse[False-64-dtype1-bsnd_page_tail]` | PASSED | A5 通过 |
| 36 | `test_rope_uniform_attention_and_lse[False-64-dtype1-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 37 | `test_rope_uniform_attention_and_lse[False-64-dtype1-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 38 | `test_rope_uniform_attention_and_lse[True-0-dtype0-bsnd_page_tail]` | PASSED | A5 通过 |
| 39 | `test_rope_uniform_attention_and_lse[True-0-dtype0-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 40 | `test_rope_uniform_attention_and_lse[True-0-dtype0-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 41 | `test_rope_uniform_attention_and_lse[True-0-dtype1-bsnd_page_tail]` | PASSED | A5 通过 |
| 42 | `test_rope_uniform_attention_and_lse[True-0-dtype1-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 43 | `test_rope_uniform_attention_and_lse[True-0-dtype1-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 44 | `test_rope_uniform_attention_and_lse[True-64-dtype0-bsnd_page_tail]` | PASSED | A5 通过 |
| 45 | `test_rope_uniform_attention_and_lse[True-64-dtype0-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 46 | `test_rope_uniform_attention_and_lse[True-64-dtype0-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 47 | `test_rope_uniform_attention_and_lse[True-64-dtype1-bsnd_page_tail]` | PASSED | A5 通过 |
| 48 | `test_rope_uniform_attention_and_lse[True-64-dtype1-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 49 | `test_rope_uniform_attention_and_lse[True-64-dtype1-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 50 | `test_a5_address_precompute_sparse_count_boundaries[0-127]` | PASSED | A5 通过 |
| 51 | `test_a5_address_precompute_sparse_count_boundaries[0-128]` | PASSED | A5 通过 |
| 52 | `test_a5_address_precompute_sparse_count_boundaries[0-129]` | PASSED | A5 通过 |
| 53 | `test_a5_address_precompute_sparse_count_boundaries[0-257]` | PASSED | A5 通过 |
| 54 | `test_a5_address_precompute_sparse_count_boundaries[64-127]` | PASSED | A5 通过 |
| 55 | `test_a5_address_precompute_sparse_count_boundaries[64-128]` | PASSED | A5 通过 |
| 56 | `test_a5_address_precompute_sparse_count_boundaries[64-129]` | PASSED | A5 通过 |
| 57 | `test_a5_address_precompute_sparse_count_boundaries[64-257]` | PASSED | A5 通过 |
| 58 | `test_a5_split_g_address_paths[0]` | PASSED | A5 通过 |
| 59 | `test_a5_split_g_address_paths[64]` | PASSED | A5 通过 |
| 60 | `test_a5_address_precompute_non_power_of_two_page_fallback[0]` | PASSED | A5 通过 |
| 61 | `test_a5_address_precompute_non_power_of_two_page_fallback[64]` | PASSED | A5 通过 |
| 62 | `test_rope_graph_capture_replay[False-0-dtype0]` | SKIPPED | A2/A3-only；A5 跳过 |
| 63 | `test_rope_graph_capture_replay[False-0-dtype1]` | SKIPPED | A2/A3-only；A5 跳过 |
| 64 | `test_rope_graph_capture_replay[False-64-dtype0]` | SKIPPED | A2/A3-only；A5 跳过 |
| 65 | `test_rope_graph_capture_replay[False-64-dtype1]` | SKIPPED | A2/A3-only；A5 跳过 |
| 66 | `test_rope_graph_capture_replay[True-0-dtype0]` | SKIPPED | A2/A3-only；A5 跳过 |
| 67 | `test_rope_graph_capture_replay[True-0-dtype1]` | SKIPPED | A2/A3-only；A5 跳过 |
| 68 | `test_rope_graph_capture_replay[True-64-dtype0]` | SKIPPED | A2/A3-only；A5 跳过 |
| 69 | `test_rope_graph_capture_replay[True-64-dtype1]` | SKIPPED | A2/A3-only；A5 跳过 |
| 70 | `test_rope_invalid_shape_or_dimension[-1-512-528]` | PASSED | A5 通过 |
| 71 | `test_rope_invalid_shape_or_dimension[32-544-592]` | PASSED | A5 通过 |
| 72 | `test_rope_invalid_shape_or_dimension[128-640-784]` | PASSED | A5 通过 |
| 73 | `test_rope_invalid_shape_or_dimension[0-576-528]` | PASSED | A5 通过 |
| 74 | `test_rope_invalid_shape_or_dimension[0-512-656]` | PASSED | A5 通过 |
| 75 | `test_rope_invalid_shape_or_dimension[64-512-656]` | PASSED | A5 通过 |
| 76 | `test_rope_invalid_shape_or_dimension[64-576-528]` | PASSED | A5 通过 |
| 77 | `test_rope0_python_quant_cache_attention_pipeline[dtype0]` | SKIPPED | A2/A3-only；A5 跳过 |
| 78 | `test_rope0_python_quant_cache_attention_pipeline[dtype1]` | SKIPPED | A2/A3-only；A5 跳过 |

合计：44 PASSED，34 SKIPPED，0 FAILED/ERROR。

说明：本表是 2026-11-18 在 device 6 上用 `fp8-precompute-v1` 最佳版本跑完整现有 KQSFAV 测试文件的结果；
A2/A3-only 与 sparse_block_size>1 的 TND 用例在 A5 上按测试自身 marker 跳过，不是失败。

