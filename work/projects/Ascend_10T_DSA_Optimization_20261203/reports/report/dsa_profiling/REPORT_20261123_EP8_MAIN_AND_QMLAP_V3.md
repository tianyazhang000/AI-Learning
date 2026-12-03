# 2026-11-23 实验报告：两个算子主模型指标 + QMLAP v3 转正 + EP16 阻塞

> 路径：`/mnt/share/t00893162/10t_inference/report/dsa_profiling/`
> 日期：2026-11-23
> 范围：
> 1. 两个已收益算子（**KQSFAV pair-merge（成对合并）**、**KeyPool token_kv + tail fusion**）的 EP8 主模型指标；
> 2. **QMLAP（quant_mla_prolog）融合算子**接入修复，直到 profile 口径为正收益；
> 3. EP16（16 卡）主模型指标尝试与阻塞原因。
>
> 全部为 `--load-format dummy` + `force_eplb`，**只是性能口径，不是精度验收**；
> spec acceptance 为 0 也是 dummy draft 的预期结果。
> 相关既有报告：`VALIDATED_GAINS_OPERATOR_VS_NETWORK_20261123.md`（算子级/整网口径、
> KQSFAV pair-merge 与 KeyPool token_kv 的已验证收益、QMLAP 旧负结果 §7.1）。

---

## 0. 命名对照（先说明报告里的名字）

为了避免实验臂缩写造成歧义，本报告统一使用下表的名称。
脚本参数和结果目录名里保留原有 token，只作为路径/命令标识，不是算子名。

| 本报告用名 | 完整名称 / 含义 | 脚本/目录 token |
|---|---|---|
| **基线1（KQSFAV reference，第一轮）** | KQSFAV reference 内核，不启用 pair-merge 或 KeyPool 优化 | `B1` |
| **KQSFAV pair-merge（成对合并）算子** | 把 KQSFAV 的成对头合并计算的内核优化 | `PM` |
| **KeyPool token_kv + tail fusion 算子** | KeyPool 的 token 级 KV 缓存 + 尾部融合优化 | `KP` |
| **基线2（KQSFAV reference，第二轮）** | 同基线1，用于夹住 pair-merge/KeyPool 的漂移 | `B2` |
| **QMLAP v3（quant_mla_prolog 融合算子第三版）** | QuantMlaProlog 融合 + indexer 原生 MXFP8 的第三版接入 | `Q1`（tag `v3`/`v3d`） |
| **reference 基线第一轮 / 第二轮** | QMLAP 实验的 reference 基线第一/二轮 | `R1` / `R2` |

---

## 0.1 一句话结论

1. **QMLAP v3（quant_mla_prolog 融合算子第三版）已转正**：DSA decode 窗口
   **504.98 µs vs 基线 537.22 µs，−32.24 µs/层（−6.00%）**，19 层约
   **−0.613 ms/token**；v2 的 11-op 反量化 glue 完全消失，indexer 投影变为原生
   MXFP8 matmul（9.18 µs，原 BF16 matmul 15.95 µs）。这是 QMLAP 第一次取得明确正收益，
   取代 `VALIDATED_GAINS...` §7.1 的负结果。
2. **EP8 主模型指标**（基线1 → KQSFAV pair-merge → KeyPool token_kv → 基线2，
   input 32768/output 256/64 条/并发 32）：KQSFAV pair-merge 算子的 ITL/TPOT
   相对基线1/基线2 均值为 **+0.38~0.40%**（在基线1→基线2 的 3.1% 漂移内）；
   KeyPool token_kv + tail fusion 算子为 **+3.45%**（偏负）。EP8 eager + dummy 下
   主模型指标分辨不出这个量级的算子收益，TTFT/吞吐差异主要由基线1 测量起点的
   首波排队/缓存状态造成（13.1 s vs 7.5–7.6 s，详见 §3.3），不能归因于算子。
3. **EP16 在 .192+.180 上阻塞**：2×8 rank HCCL 探针 `init_process_group` 全成功，但单元素
   `all_reduce` 挂死（240 s 超时）。AOT/经典编译路径都卡在同一个首次跨节点 forward。
   不是代码/AOT 问题，是这对节点的 collective 数据面问题；当时无其他「完全空闲且带镜像」的节点对。
   EP8 主模型指标与 QMLAP 因此改在单节点 .180 完成。

---

## 1. 环境与配置

### 1.1 硬件/软件

| 项 | 值 |
|---|---|
| 节点 | `.180` = C04-B03-OS8，8× Ascend950DT |
| 驱动/固件 | 25.1.rc3.1 / 9.2.0.102.200（旧集群） |
| 镜像 | `dsa_ops:e2e`（b6d694b7c62c） |
| Python 栈 | torch_npu 2.10.0.post7；vLLM 0.33.0（dev）；vllm-ascend（t00893162 framework） |
| 数据面 | data0.3001 / 172.27.17.180，MTU 5500 |

### 1.2 模型与服务

GLM5.3-Flash-10T dummy（78L = 59 KDA + 19 DSA），EP8 配置：56 routed experts（7/rank），
hidden 6144，q_lora 2048，kv_lora 512，index_n_heads 32，index_head_dim 128，
index_topk 2048，index_kpool 4 / compress，spec7，MBT512。

EP8 服务：`DP8 × TP1 × EP8`，`MAX_NUM_SEQS=32`，`--enforce-eager`，`--no-profile`，
dummy target/draft，force EPLB，fp8 KV cache，prefix caching。

### 1.3 两个负载口径

| 口径 | 负载 | 用途 |
|---|---|---|
| 主模型 | input 32768，output 256，data 64，concurrency 32，DP8，prefix_cache + prefix_test，repeat 1，seed 1024 | 基线1 / KQSFAV pair-merge / KeyPool token_kv / 基线2 四臂主模型指标 |
| profile | EP8 slot 负载（input 262132，output 1，data 8），profiler 3 s，DP0 | DSA HcPre→HcPost decode 窗口 |

主模型负载使用 32768/256/64 的原因：EP8 eager 下 262132/1024/256 会在小时级
（历史 slot 里 8 条 262k prefill 的 TTFT 已约 160 s）；四个实验臂使用同一快速配置，
指标口径一致。QMLAP 的收益判定使用 **profile 窗口**，与既有实验 A/B 的 41-op 窗口口径一致。

---

## 2. EP16（16 卡）主模型指标尝试：阻塞

### 2.1 目标与配置

`.192`(node0) + `.180`(node1)，`DP16 × TP1 × EP16`，112 experts（7/rank），
`MAX_NUM_SEQS=64`，spec7，MBT512，`FULL_DECODE_ONLY`，`--no-profile`，
随后按 基线1 → KQSFAV pair-merge → KeyPool token_kv → 基线2 的顺序采集。

### 2.2 时间线与现象

| 尝试 | 配置 | 结果 |
|---|---|---|
| A1（21:13） | cold Triton cache，AOT 默认开 | `[backbone] torch.compile` 31 s，`saved AOT compiled function` 后 16 个 worker 全部 idle；engine core 每 60 s 报 `No available shared memory broadcast block found`；>15 min 无 `Initializing model took`（历史 .122+.118 为 88 s） |
| A2（21:36） | 挂载 `.122` 停止容器的热 Triton cache（25 npubins，`layer_norm_gated` hash 完全一致） | `Model loading took 49.19 GiB / 10 s`，`Initializing model took 6.3 s`，AOT 编译 31.6 s；**仍在 AOT 保存后的首次执行卡死** |
| A3（21:47） | `VLLM_USE_AOT_COMPILE=0`（经典 `TorchCompileWithNoGuardsWrapper`） | Dynamo 7 s，图编译 14.5 s/rank 全部完成；**首次 profiling forward 仍卡死**，8 卡 NPU util=0 |

热 Triton cache 已把初始化从 88 s 降到 6.3 s，说明冷编译不是根因；A3 排除 AOT；
两次都停在“首次真正的跨节点 forward/collective”。

### 2.3 最小 16-rank HCCL 探针（决定性证据）

在 `.192+.180` 上跑 2 node × 8 rank 的 `torch.distributed` + HCCL：

- 16 个 rank 全部打印 `[device ok]`、`[pg ok]`（`init_process_group('hccl')` 成功）；
- **没有任何 rank 打印 `[allreduce]`**；
- 一个 1 元素的 `all_reduce` 挂死，240 s 后被 SIGKILL。

说明这不是模型/框架问题：这对节点之间的 HCCL **collective 数据面不可用**。
`hccn_tool` 的 UB link 分布、data0.3001 MTU=5500 与历史成功的 `.122` 一致；
`.192` NPU3 有一个 PMC 遥测告警（80E3A207），但 EP8 单节点用该卡正常，非本次 collective 根因。

### 2.4 结论与后续

- `.192+.180` 不能用于 EP16；当时也没有其他「完全空闲且有 `dsa_ops:e2e`」的节点对
  （`.110/.118` 有他人容器且 `.118` 空闲 NPU 数在变化，`.114` 忙，`.188` 2/8 占用）。
- 历史 EP16 成功 pair 是 **`.122 + .184`（2026-11-20，driver 25.1.rc3.1）**；本次它们被占用。
  等这对（或另一对 healthy 节点）空闲，再补 EP16 的
  基线1 → KQSFAV pair-merge → KeyPool token_kv → 基线2；
  QMLAP v3 的 EP16 主模型确认也应在那时做（见 §4.6 的估算）。

---

## 3. 两个算子的 EP8 主模型指标

采集顺序：**基线1（reference）→ KQSFAV pair-merge → KeyPool token_kv + tail fusion → 基线2（reference）**。

### 3.1 四臂结果

`.180`，EP8，快速主模型负载（input 32768 / output 256 / data 64 / concurrency 32）。
`ITL` 为 vLLM `/metrics` 的 `vllm:inter_token_latency_seconds` 平均值；
`TPOT` 为 ais_bench 的 `TPOT avg`；TTFT/E2EL 也在 ais_bench。

| 实验臂 | TTFT avg / P90 (ms) | ITL (ms) | TPOT (ms) | E2EL avg (ms) | output tok/s | input tok/s | QPS | prefix hit | spec 接受 | preempt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 基线1（reference） | 13106.5 / 29151.0 | 310.37 | 310.1 | 92194.3 | 86.17 | 11033.5 | 0.3366 | 72.9% | 0 | 0 |
| KQSFAV pair-merge | 7541.8 / 16151.7 | 306.78 | 306.5 | 85702.4 | 92.45 | 11838.1 | 0.3611 | 72.9% | 0 | 0 |
| KeyPool token_kv + tail fusion | 7618.7 / 16309.0 | 316.11 | 315.9 | 88185.6 | 89.83 | 11502.6 | 0.3509 | 72.9% | 0 | 0 |
| 基线2（reference） | 7615.8 / 16284.2 | 300.77 | 300.6 | 84264.4 | 94.04 | 12041.4 | 0.3673 | 72.9% | 0 | 0 |

KQSFAV pair-merge 的 kernel SHA 为 `39139077…`（pairmerge），
KeyPool token_kv + tail fusion 的 `ASCEND_CUSTOM_OPP_PATH` 中包含
`kp_tokenkv_transformer`；两个基线为 ref `325a0bec…`。

### 3.2 相对同 pair 基线的 delta

以 mean(基线1, 基线2) 为基线：

| 实验臂 | TTFT | ITL | TPOT | E2EL | output tok/s | QPS |
|---|---:|---:|---:|---:|---:|---:|
| KQSFAV pair-merge | −27.2% | **+0.397%** | **+0.377%** | −2.86% | +2.61% | +2.60% |
| KeyPool token_kv + tail fusion | −26.5% | **+3.451%** | **+3.455%** | −0.05% | −0.30% | −0.30% |

### 3.3 解释（重要）

1. **基线1 与基线2 的 TTFT 大差异是“测量起点的首波排队/缓存状态”造成的，不是配置或算子差异**：
   - 四臂 TTFT：基线1 13.1 s，KQSFAV pair-merge 7.54 s，KeyPool token_kv 7.62 s，
     基线2 7.62 s；P90 分别是 29.2 s 和 16.2–16.3 s，差异主要在长尾。
   - 预热阶段（`--prefix_test` 的 8 条 32k 请求）反而是：基线1 **18.8 s**、
     pair-merge 18.0 s、KeyPool **51.5 s**、基线2 **51.1 s**。如果只是“首臂冷启动”，
     预热应更慢，但实际是反的——所以不是冷启动或前缀缓存未预热。
   - 四臂累计 prefix cache 命中完全相同：hits/queries = 1,720,320 / 2,360,160 = **72.9%**，
     排除“前缀缓存命中率不同”这个原因。
   - 测量期 engine 稳态统计基本一致：prompt throughput 约 590/1180 tokens 档、
     generation 13.2–13.6 tok/s/engine、KV 54.7%、prefix 65.6% 的平台一致。
   - 但测量起点的第一个统计快照里，基线1 是 `Running=2, Waiting=2`（KV 30.9%），
     基线2 是 `Running=3, Waiting=1`（KV 44.4%）；基线1 的首波有更多请求在排队，
     与它 29.2 s 的 P90 长尾一致。基线1 的测量在预热 summary 后仅 7 s 开始，
     基线2 是 12 s；预热后的缓存/块状态与客户端首波调度在基线1 更紧。
   - TPOT 只差 3.2%（310.1 vs 300.6），而 TTFT 差 72%；TTFT 对起点排队远敏感于稳态 decode。
   因此 **TTFT/E2EL/吞吐的差异不能用于判断 KQSFAV pair-merge / KeyPool token_kv 的收益**；
   需要固定“预热→测量”的间隔、丢弃首波或多次重复后再比。
2. **TPOT/ITL 的 run-to-run 漂移**：基线1→基线2 已漂移 3.06%（310.1→300.6），
   KQSFAV pair-merge 相对均值 +0.38%、KeyPool token_kv +3.45%。
   pair-merge 在噪声内；KeyPool token_kv 偏负（EP8 eager 下 tokenkv overlay
   的额外写/调度开销可能被放大，但也不能排除漂移）。
3. **spec 接受率为 0**：dummy draft 与 target 不匹配，spec7 只产生近似纯 target decode 的
   TPOT/ITL，因此 ITL≈TPOT 是自洽的；这也让主模型 TPOT 的绝对值被 eager 放大（300+ ms），
   0.6 ms/token 量级的算子收益会被淹没。
4. 因此，**两个算子的收益判定应继续以 DSA 窗口/算子级为准**（既有实验 A/B）：
   - KQSFAV pair-merge：41-op 窗口 −1.54%（−7.9 µs/层，19 层 −0.15 ms），
     算子 83.89→68.22 µs（1.23x）；
   - KeyPool token_kv + tail fusion：EP16 41-op 窗口 −4.45%，KeyPool −32.9%，
     19 层约 −0.31 ms/forward（预期 e2e −0.69%）。
   EP8 eager 的快速主模型负载只作为“接入后没有灾难性回归”的 sanity check。

---

## 4. QMLAP（quant_mla_prolog）v3：接入修复与正收益

### 4.1 历史

| 版本 | 机器/口径 | 结果 |
|---|---|---|
| QMLAP v1（旧接入） | A5-124，EP8，41-op | QMLAP 臂 554.671 vs baseline 514.322 µs：**+40.349 µs（+7.845%）**；glue 61.4 µs/层 |
| QMLAP v2（E8M0 解码） | `.192`，EP8，41-op | QMLAP 臂 543.27 vs reference 基线第一轮 538.74 µs：**+4.53 µs（+0.84%）**；glue 36.1 µs/层 |
| QMLAP v3（native MXFP8） | `.180`，EP8，HcPre→HcPost decode 窗口 | QMLAP 臂 **504.98** vs reference 基线均值 537.22 µs：**−32.24 µs（−6.00%）** |

### 4.2 v2 为什么还是负的

QMLAP 返回的 qr 是 FP8 + E8M0 per-32 scale；checkpoint 的 `indexer.wq_b.weight = FLOAT`，
于是 v2 在 preprocess 里把 qr **反量化到 BF16**，每层 11 个 elementwise op：

```
Cast(uint8->int32), BitwiseAnd(0xFF), Cast(int32->float), Sub(127),
Exp2, Eq(255), Fill(NaN), SWhere, Cast(fp8->float), Mul(scale), Cast(float->bf16)
```

v2 的 42-op 窗口里这串 glue 约 36.1 µs/层，抵消了 QMLAP kernel 的收益。

### 4.3 v3 的修复（三处，缺一不可）

1. **preprocess 没有把 pair 传下去**：`_sfa_preprocess_prolog_v3_qmlap` 仍按
   `hasattr(wq_b, "weight_scale")` 判断；QMLAP 的 MXFP8 权重是挂在 indexer 上的，
   `wq_b` 仍是 FLOAT。改为在该分支同时接受 `self.indexer._qmlap_wq_b_fp8`。
2. **GLM 的 KPool 后端才消费 q_c**：`vllm_ascend/attention/indexer_kpool.py` 的
   `Glm5NextKPoolIndexerBackend.forward` 原来 `isinstance(q_c, tuple)` 直接抛
   `GLM KPool backend requires an unquantized q_c tensor.`。改为在 tuple 时按
   `indexer_row_shard` 切 qr/scale，调用
   `torch_npu.npu_quant_matmul(q_ml, _qmlap_wq_b_fp8, _qmlap_wq_b_scale,
   pertoken_scale=s_ml, group_sizes=[1,1,32], scale/pertoken dtype=e8m0,
   output_dtype=bf16)`，再 view 成 `[rows, n_head, head_dim]`。
3. **wrapper vs impl**：sfa_v1 的 `self.indexer` 是 `IndexerWrapper`，实际 forward 在
   `wrapper.impl`（KPool 或 SFA backend）。MXFP8 权重现在同时挂到 wrapper 和 impl。

初始化端（`_process_weights_for_fused_prolog_v3`）在 load 阶段把 FLOAT 的
`wq_b.weight` 用 `npu_dynamic_mx_quant` 量化一次：weight `[2048,4096]` FP8、
scale `[32,4096,2]` E8M0；19 层共约 160 MB/rank。

### 4.4 验证数据（.180，reference 基线第一轮 → QMLAP v3 → reference 基线第二轮）

窗口定义：`HcPre` → 下一个 `HcPost`，且窗口内含 `PoolKeyIndexer` 的 DSA 层 decode 窗口；
QMLAP v3 的窗口是 31 op（不是固定 41 op，因为去掉了 glue、QMLAP 吸收了 3 个 op）。

| 项 | 窗口 op 数 | 窗口数 | median (µs) | mean | p10 / p90 |
|---|---:|---:|---:|---:|---:|
| reference 基线第一轮 | 41 | 190 | 537.56 | 537.96 | 533.59 / 542.70 |
| reference 基线第二轮 | 41 | 190 | 536.87 | 536.89 | 532.38 / 541.33 |
| reference 基线均值 | | | **537.215** | | |
| QMLAP v3 | 31 | 180 | **504.98** | 505.07 | 501.13 / 508.82 |

**Delta：−32.235 µs/窗口，−6.00%；19 层 −0.6125 ms/token。**
与 QMLAP v2 的 545.56 µs 相比，v3 快 **40.58 µs**；
相对 v2 的 36.1 µs glue + 6.0 µs matmul 改善吻合。

### 4.5 每层窗口的替换关系（reference 基线第一轮 → QMLAP v3，median µs）

| 段 | reference 基线第一轮 | QMLAP v3 | 说明 |
|---|---:|---:|---|
| projection+norm+quant 8-op 链 | 59.97 | **QuantMlaProlog 59.60** | kernel 替换 8 op，净 −0.37 |
| TransposeBatchMatMul + Cat + ScatterPaCache | 26.79 | 0 | 被 QMLAP 吸收 |
| indexer query 投影 | BF16 Matmul 15.95 | **MXFP8 QuantMatmulV5 9.18** | 原生量化 matmul，−6.77 |
| 11-op E8M0 反量化 glue | 0（QMLAP v2 为 36.1） | 0 | v3 不再反量化 |
| 其余 27 op（HcPre/KeyPool/KQSFAV/…） | 434.9 | 436.2 | 逐 op median 之和，基本持平 |

QMLAP v3 的 31-op 序列（median µs）：
`HcPre 13.17, RmsNorm 5.73, DynamicMxQuant 4.39, QuantMlaProlog 59.60,
QuantMatmulV5 9.18, Cast 4.72, Matmul 9.33, Cast 1.80, Muls 1.81, IndexSelect 3.83,
KeyPool 34.74, IndexSelect 3.23, Matmul 8.37, Cast 1.70, LayerNorm 6.18, Matmul 7.17,
Cast 1.47, write_keypool_caches 4.34, prepare_nonempty 4.48, DynamicQuantV2 5.30,
EqScalar 3.14, MaskedFill 2.98, PoolKeyIndexer 137.22, pack_indices 3.99,
Cat TensorMove 4.74, Contiguous 4.89, KQSFAV 86.64, Transpose 14.83,
DynamicMxQuant 5.33, QuantMatmulWeightNz 42.97, HcPost 6.23`。

### 4.6 主模型层面的估算

- EP8 eager 口径 TPOT ≈ 300–316 ms：−0.613 ms/token ≈ **−0.2%**，
  远小于基线1→基线2 的 3.1% 漂移，在当前 EP8/dummy/eager 主模型负载上不可分辨。
- 历史 EP16 `FULL_DECODE_ONLY` TPOT 为 25.4 ms（`benchmark_poolkey_shared_off`）：
  −0.613 ms/token ≈ **−2.4%**。这是 QMLAP v3 在 EP16 图上应有的主模型收益；
  等 healthy 16 卡 pair 空闲时应补一次 QMLAP v3 vs reference 基线第一/二轮 的 EP16 主模型确认。
- profile 窗口口径与既有实验 A/B 相同，是当前最可靠的算子收益口径。

### 4.7 改动文件

- `network/framework/vllm-ascend/vllm_ascend/attention/sfa_v1.py`
- `network/framework/vllm-ascend/vllm_ascend/attention/indexer_kpool.py`
- `network/framework/vllm-ascend/vllm_ascend/attention/indexer.py`
- 备份：同目录 `*.bak_qmlap_v3_20261123`

所有 QMLAP 路径只在 `DSA_USE_QMLAP=1` 时生效；
reference 基线第一/二轮、基线1/基线2、KQSFAV pair-merge、KeyPool token_kv
与普通 serving 不受影响。

---

## 5. 结论与建议

1. **QMLAP v3（quant_mla_prolog 融合算子第三版）达到正收益**
   （profile：−32.24 µs/层窗口，−6.00%；19 层 −0.613 ms/token）。
   旧报告 §7.1 的“负收益”是 v1/v2 接入问题，已被本报告取代。
2. **EP8 主模型指标**：KQSFAV pair-merge 在漂移内（+0.38% TPOT），
   KeyPool token_kv + tail fusion 偏负（+3.45%）；主模型负载
   （eager + dummy + spec 接受率 0）无法分辨 0.6 ms 量级的算子收益，
   算子收益继续以 41-op 窗口/算子级报告为准。
3. **EP16**：`.192+.180` 的跨节点 HCCL collective 不可用（最小 all_reduce 挂死）；
   历史成功 pair `.122+.184` 空闲后应补 EP16 的
   基线1 → KQSFAV pair-merge → KeyPool token_kv → 基线2，
   以及 QMLAP v3 的 EP16 主模型确认。
4. **精度**：仍全部是 dummy；真实 checkpoint 的精度验收（topk 集合/顺序、
   attention/logits、业务 eval）尚未做。
5. 建议的下一步（按优先级）：
   - 等 `.122+.184` 空闲 → EP16 主模型四臂 + QMLAP v3 的 EP16 主模型确认；
   - 真实权重下的 QMLAP v3 精度验收；
   - EP8 eager 下 KeyPool token_kv 的 +3.45% 需要更长窗口/多次重复排除漂移（当前只有单臂）。

---

## 6. 产物与复现

### 6.1 数据与脚本位置

本目录只保留本报告 `REPORT_20261123_EP8_MAIN_AND_QMLAP_V3.md`。
原始数据仍在 results 目录；分析脚本仍在它们原来的位置：

| 脚本/数据 | 位置 |
|---|---|
| `parse_metrics.py` / `compare_arms.py` | `network/stack/results/ep16_old_20261123/` |
| `analyze_window.py` | `network/stack/results/ep8_qmlap_v3/` |
| 16-rank 探针日志 | `network/stack/results/ep16_old_20261123/probe16/1123_215237/` |
| EP8 主模型四臂（脚本参数见 §6.2） | `network/stack/results/ep8_main_20261123/` |
| QMLAP（目录 token：R1/Q1/R2；v3d 为 v3 修复版） | `network/stack/results/ep8_qmlap_v3/` |
| EP16 阻塞证据 | `network/stack/results/ep16_old_20261123/` |

原始结果目录：

- EP8 主模型：`network/stack/results/ep8_main_20261123/1123_220802_B1`（基线1）、
  `1123_221628_PM`（KQSFAV pair-merge）、`1123_222445_KP`（KeyPool token_kv）、
  `1123_223506_B2`（基线2）
  （每臂 `bench/benchmark.log`、`metrics_watch.txt`、`n0.log`、`use_vendor.log`）。
- QMLAP：`network/stack/results/ep8_qmlap_v3/v3_R1/R1`（reference 基线第一轮）、
  `v3_R2/R2`（reference 基线第二轮）、`v3d_Q1/Q1`（QMLAP v3）
  （`analyze.json`、`service.log`、`watch_profile.jsonl`）。
- EP16 阻塞：`network/stack/results/ep16_old_20261123/`（`EXPERIMENT_EP16_20261123.md`、
  `1123_211357_B1/n0_hang_aot.log`、`1123_214431_B1/n0_hang_classic.log`、
  `probe16/1123_215237/`）。

### 6.2 复现命令

EP8 主模型四臂（`.180`）：

```bash
H=/mnt/share/t00893162/10t_inference/network/stack/results/ep8_main_20261123
# 脚本参数 B1/PM/KP/B2 依次为：
#   基线1（reference）/ KQSFAV pair-merge / KeyPool token_kv / 基线2（reference）
BENCH_SCRIPT=$H/benchmark_ep8_fast.sh NODE_IP=141.62.17.180 \
  bash $H/run_ep8_main_sequence.sh B1 PM KP B2
```

QMLAP v3 的 reference 基线第一轮 → QMLAP 臂 → reference 基线第二轮：

```bash
H=/mnt/share/t00893162/10t_inference/network/stack/results/ep8_qmlap_v3
# 脚本参数 R1/R2 为 reference 基线，Q1 为 QMLAP 臂
NODE_IP=141.62.17.180 bash $H/run_sequence_v3.sh
# 三处接入修复后再跑 Q1（tag v3d 即 QMLAP v3 修复版）：
bash $H/remote_run_your_node.sh Q1 v3d 141.62.17.180
```

分析：

```bash
R=/mnt/share/t00893162/10t_inference/network/stack/results
python3 -I $R/ep16_old_20261123/parse_metrics.py <arm_dir>
python3 -I $R/ep16_old_20261123/compare_arms.py <ep8_main_dir>
python3 -I $R/ep8_qmlap_v3/analyze_window.py <r1_csv> <r2_csv> <q1_csv>
```

---

## 7. 变更记录

- 2026-11-23：首次输出；包含 EP8 主模型四臂、QMLAP v3 正收益、EP16 `.192+.180`
  跨节点 collective 阻塞证据。
- 2026-11-23：按反馈改为算子/实验臂全称（不再使用实验臂缩写），
  并在文末补充主模型指标含义说明。

---

## 8. 主模型指标含义（补充说明）

本报告的主模型指标来自两类来源：

1. **ais_bench 压测客户端**：流式请求的 TTFT、TPOT、E2EL、output/input tokens/s、QPS；
2. **vLLM `/metrics`（Prometheus）**：ITL 直方图、prefix cache hits/queries、
   spec decode drafts/accepted、preemptions、running/waiting 等运行时计数。

两者都是**端到端 serving 口径**，包含排队、tokenizer、prefill、decode、
调度、通信、框架开销；而本报告 §4 的 DSA HcPre→HcPost 窗口是**层内 kernel 时间**，
两者不是同一层级的量，不能直接互相替代。下面逐项说明。

### 8.1 逐项定义

| 指标 | 全称 | 含义 | 本报告的口径/备注 |
|---|---|---|---|
| **TTFT** | Time To First Token（首 token 时延） | 从请求发出到收到第一个输出 token 的时间；包含排队、tokenizer、prefill、首 token 采样/传输 | avg 与 P90。本报告 input 32768，TTFT 主要由 prefill 决定；基线1 首臂异常（13.1 s vs 7.5–7.6 s） |
| **TPOT** | Time Per Output Token（每输出 token 平均时延） | 每个输出 token 的平均耗时，通常为 `(E2E − TTFT) / (输出 token 数 − 1)`；反映 decode 速度 | ais_bench 的 `TPOT avg`。本报告 spec 接受率为 0，TPOT≈ITL，约 300–316 ms（eager 放大） |
| **ITL** | Inter-Token Latency（token 间隔时延） | 相邻两个流式输出 token 之间的时间间隔；衡量流式体验 | vLLM `/metrics` 的 `vllm:inter_token_latency_seconds` 平均值。spec 接受多个 draft token 时，一个 step 可产出多个 token，ITL 可能明显小于 TPOT；本报告 dummy draft 接受 0，故 ITL≈TPOT |
| **E2EL** | End-to-End Latency（端到端时延） | 从请求发出到最后一个输出 token 的时间 | ais_bench 的 `E2EL avg/P90`；包含 TTFT + 全部 decode |
| **output tokens/s** | 输出 token 吞吐 | 基准窗口内所有请求生成的 token 总数 / 时间；反映整体生成吞吐 | 单节点 8 卡（DP8）聚合；ais_bench 汇总 |
| **input tokens/s** | 输入/prompt token 吞吐 | 所有请求的 prompt token 总数 / 时间；反映 prefill/读取吞吐 | 与 input 长度、prefix cache 命中、并发有关 |
| **QPS** | Queries Per Second（每秒完成请求数） | 完成的请求数 / 基准时间 | 本报告 64 条请求、并发 32；QPS 与 output tokens/s 一起看 |
| **prefix cache hit rate** | 前缀缓存命中率 | prefix cache 命中的 token 数 / 查询的 token 数 | 本报告使用 `--prefix_test` 的公共前缀，四臂均为 72.9%；命中率影响 TTFT/input 吞吐 |
| **spec 接受率** | 投机解码接受率 | 被 target 接受的 draft token 数 / draft token 总数 | 本报告为 **0**：dummy draft 与 target 随机权重不匹配，spec7 只带来开销、不带来加速；真实 checkpoint 会显著不同，不能拿本值评估真实 spec 收益 |
| **preemptions** | 抢占次数 | 因 KV cache 不足被抢占/重算的请求数 | 本报告四臂均为 0（KV 充足，无 preemption 干扰） |
| **concurrency / total_req** | 并发/请求数 | 目标并发与实际达成并发、总请求数 | 目标 32，实际 `cc≈30.95`；总请求 64，约 4 req/DP rank |
| **KV cache usage** | KV 缓存使用率 | vLLM `/metrics` 的 `kv_cache_usage_perc` | 本报告压测结束时服务空闲，快照为 0；运行中由 vLLM 调度 |
| **spec drafts / draft tokens / accepted tokens** | 投机解码计数 | draft 次数、draft token 数、被接受 token 数 | 四臂累计 draft tokens 114240、accepted 0；用于计算接受率 |

### 8.2 怎么读这些数（本报告的具体结论）

- **TTFT / E2EL / output tokens/s / QPS** 都包含 prefill 与并发排队，且对“测量起点的首波排队、
  预热到测量的缓存状态、运行漂移”非常敏感。本报告的基线1 测量起点 TTFT=13.1 s，而其余三臂
  7.5–7.6 s（预热阶段反而相反，见 §3.3）；因此这几项**不能用来判断 KQSFAV pair-merge /
  KeyPool token_kv 的算子收益**。
- **TPOT / ITL** 是 decode 的主指标。但本报告是 EP8 eager + dummy + spec 接受率 0，
  TPOT 被放大到 300–316 ms；0.6 ms/token 量级的算子收益只占 ~0.2%，
  低于基线1→基线2 的 3.1% run-to-run 漂移，所以主模型表只能说明
  “接入后没有灾难性回归”，不能证明或否定算子收益。
- **prefix cache / preemptions / spec 接受率** 是解释变量：四臂 prefix 命中率相同（72.9%）、
  preemption 均为 0、spec 接受率均为 0，说明四臂的缓存/调度/投机条件一致，
  TPOT/ITL 的差异不是这些因素造成的；剩下的差异主要来自算子与漂移。
- **算子收益的正确口径**：DSA 41-op / HcPre→HcPost 窗口（层内 kernel 时间），
  以及算子级 kernel 回放。QMLAP v3 的 −32.24 µs/层窗口 → 19 层 −0.613 ms/token，
  在 EP8 eager TPOT ~310 ms 上约 −0.2%，在历史 EP16 graph TPOT 25.4 ms 上约 −2.4%。
  主模型 TPOT 还包含 KDA 层、MoE、通信、采样、eager/图开销，
  所以不能把窗口收益直接等同于 TPOT 的相对百分比，除非知道 TPOT 的构成。
- **精度**：以上全部是 dummy/force_eplb 的性能口径，模型输出与精度无效；
  真实 checkpoint 的精度验收（topk 集合/顺序、attention/logits、业务 eval）尚未做。
