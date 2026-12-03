# QMLAP 主模型验证报告（A5-124，2026-11-30）

> 结论先行：**QMLAP graph + indexer graph、关闭 input quant graph 是唯一可重复的
> 主模型正向配置**。A5-124 上 TPOT 330.3–330.7 ms，对比同机基线 335.8–337.5 ms，
> 提升 **1.5%–2.1%**，measured 无 >5 s 长尾。
> 再叠加 quadmerge/KeyPool 会因 measured 形状重编译复发 9 秒尾调用；
> 单独 quadmerge+KeyPool 也不正向。未通过的结果全部保留，不写成收益。

## 1. 机器 / 预约

- A5-124（8× Ascend950DT，UB 模式），两个连续预约均为 t00893162：
  - `d4f1acae...`：18:44:01 active，19:44 延长 30 分钟到 20:24:05；
  - `496c6798...`：用户手动结束后切换，20:16:49 active，21:16:49 延长 30 分钟到 21:46:53；
- 21:46:53 实验停止，预约释放，`npu-smi` 8/8 空闲，无残留进程；
- 全程未使用 8 机集群，未杀其他用户进程。

## 2. 各臂结果

基线口径：同一 A5-124、同 session、`benchmark_ep8_fast.sh`
（input 32768 / output 256 / 64 req / concurrency 32 / DP8）。

### 2.1 A1（QMLAP + indexer + quant graph，T=32）

| 指标 | R1 | Q1 | R2 |
|---|---:|---:|---:|
| TPOT avg | 337.5 | **350.4** | 335.8 |
| TPOT P90 | 342.7 | **373.4** | 337.4 |
| output | 84.72 | **81.43** | 85.10 |
| QPS | 0.3309 | 0.3181 | 0.3324 |
| TTFT | 7297.9 | 7795.5 | 7439.6 |
| E2EL | 93362.7 | 97139.1 | 93066.4 |

判定：**不通过**。Q 比 R1/R2 慢 3.8%–4.3%。
原因：quant graph 在 measured 里触发 8 次约 9 秒的 QMLAP 慢调用
（6×T=32、2×T=128），把 TPOT/P90 拉高。
capture 本身正常：QMLAP 152、indexer 152、quant 152，fail=0。

### 2.2 A1pw（A1 + prewarm T=32）

| 指标 | 值 |
|---|---:|
| TPOT avg | 347.8 |
| TPOT P90 | 369.8 |
| output | 82.00 |
| QPS | 0.3203 |

判定：**不通过**。prewarm 日志 T=32 成功（~1.2 s/worker，无失败），但 prewarm
使用的是 scratch KV cache 形状，和实际 forward 的 KV cache 形状不同，measured
仍重编译。实测 measured 8 次慢调用：6×T=32、2×T=128。

### 2.3 A1nq / A1nq2（QMLAP + indexer graph，quant graph 关闭）

| 指标 | R1 | Q（A1nq） | Q（A1nq2） | R2 |
|---|---:|---:|---:|---:|
| TPOT avg | 337.5 | **330.7** | **330.3** | 335.8 |
| TPOT P90 | 342.7 | **333.4** | **334.3** | 337.4 |
| output | 84.72 | **86.03** | **86.04** | 85.10 |
| QPS | 0.3309 | **0.3361** | **0.3361** | 0.3324 |
| TTFT | 7297.9 | 7498.6 | 7518.6 | 7439.6 |
| E2EL | 93362.7 | **91822.5** | **91749.4** | 93066.4 |

判定：**主模型筛查通过（可重复）**。

- TPOT：Q 比 R1 快 2.0%–2.1%，比 R2 快 1.5%–1.6%；
- R1/R2 漂移 1.7 ms；Q-R2 差 5.1–5.5 ms（约 3×漂移），Q-R1 差 6.8–7.2 ms；
- output/QPS 提升 1.1%–1.6%；
- measured `slow=0`，ITL 最大 519 ms，无 >5 s；
- capture：QMLAP 152、indexer 152、quant 0，fail=0；
- 注意：TTFT 相对 R1 高约 200 ms（2.7%），相对 R2 高 59–79 ms（1% 内），
  E2EL 反而更低；TTFT 仍需在确认轮中继续观察。

### 2.4 B4NQ（A1nq + quadmerge + KeyPool）

| 指标 | R1 | Q | R2 |
|---|---:|---:|---:|
| TPOT avg | 333.6 | **379.9** | 338.4 |
| TPOT P90 | 336.2 | **425.7** | 342.3 |
| output | 85.66 | **74.91** | 84.49 |
| QPS | 0.3346 | 0.2926 | 0.3300 |
| TTFT | 7359.4 | 8891.1 | 7368.5 |

判定：**不通过**。Q 比基线慢 12%–14%。
capture：QMLAP 152、indexer 152、quant 0，fail=0；
但 measured 20:51:39/20:51:48 又出现 T=32/T=128 的 ~9 秒慢调用。
加入 quadmerge+KeyPool 后执行形状变化，QMLAP 遇到未预编译形状，measured 重编译。

### 2.5 B3（quadmerge + KeyPool，无 QMLAP）

| 指标 | B4NQ R1 | B3 Q | B4NQ R2 |
|---|---:|---:|---:|
| TPOT avg | 333.6 | **344.8** | 338.4 |
| TPOT P90 | 336.2 | **347.8** | 342.3 |
| output | 85.66 | **83.15** | 84.49 |
| QPS | 0.3346 | 0.3248 | 0.3300 |

判定：**不通过**。没有 KeyPool/quadmerge 错误，但主模型慢 1.9%–3.4%。
说明这两项 device 融合单独叠加到当前主模型路径没有收益（至少这轮如此）。

## 3. 根因

1. **input quant ACLGraph 是 measured 尾部的直接原因**：
   - 开启时 measured 出现 8 次 ~9 秒 QMLAP 慢调用；
   - 关闭后 A1nq/A1nq2 measured slow=0，TPOT 稳定 330.3–330.7 ms。
2. **QMLAP prewarm 当前实现无效**：
   - `_qmlap_prewarm` 用 scratch `[T,128,1,528]` cache 调 `layer._qmlap_op`；
   - 实际 forward 的 KV cache 形状/地址不同，编译缓存不命中；
   - 因此 prewarm T=32 成功，measured 仍重编译。
3. **B4NQ/B3 的尾部/回退来自形状变化**：
   - quadmerge/KeyPool 改变 batch/T 组合；
   - QMLAP 在 measured 首次遇到 T=32/T=128 新形状，重新编译 9 秒。
4. QMLAP 本身 capture/replay 正常，152+152 全成功，无 pointer/failure 日志。

## 4. 结论

- **可保留候选：A1nq 配置**
  - `DSA_USE_QMLAP=1`
  - `DSA_QMLAP_GRAPH=1` / `DSA_QMLAP_GRAPH_T=32`
  - `DSA_QMLAP_GRAPH_INDEXER=1` / `DSA_QMLAP_GRAPH_INDEXER_T=32`
  - `DSA_QMLAP_GRAPH_QUANT=0`（必须关闭）
  - 不启用 quadmerge/KeyPool 叠加（当前 B4NQ/B3 负向）
- 单机可重复收益 **TPOT +1.5%–2.1%**，不是之前 0.2% 的量级；
- 但仍不是“大收益”；要更高需要 QMLAP 扩融合 C2/C1/C3，见下。

## 5. 下一步

1. **修 QMLAP measured 形状覆盖**（优先级最高）：
   - 用真实 forward 的 KV cache 形状/布局做 prewarm，而不是 scratch；
   - 或按 `attn_metadata` 区分 prefill/decode，只对 decode T=32 使用 QMLAP graph；
   - 修好后重跑 B4NQ，确认 quadmerge/KeyPool 能否叠加。
2. **QMLAP 扩融合**：
   - C2：indexer KPool cache 写入并进 QMLAP，目标 40–46 µs/layer；
   - C1：indexer qproj/head/quant 并进 QMLAP，目标 20–40 µs/layer；
   - C3：HcPre/HcPost + RMSNorm + quant，目标 15–25 µs/layer。
3. 每一步先 DSA 单层 ≥30–50 µs，再同 session R1/Q/R2；
   不把方向性结果写成收益。

## 6. 证据路径

- A1：`A1_R1_R1` / `A1_Q_Q1` / `A1_R2_R2`
- A1pw：`A1pw_Q_Q1`、`trace_A1pw_Q`
- A1nq：`A1nq_Q_Q1`、`trace_A1nq_Q`
- A1nq2：`A1nq2_Q_Q1`、`trace_A1nq2_Q`
- B4NQ：`B4NQ_R1_R1` / `B4NQ_Q_Q1` / `B4NQ_R2_R2`、`trace_B4NQ_Q`
- B3：`B3_Q_R1`
- 计划：`EXPERIMENT_PLAN_A5_20261130.md`
- .110 早期：`A1_R1_R1` 等（8 机，Q 在漂移内；B4 KeyPool segfault 已定位为
  CANN site-packages 压掉 overlay，后来用 `KEYPOOL_OVERLAY` 修复）
