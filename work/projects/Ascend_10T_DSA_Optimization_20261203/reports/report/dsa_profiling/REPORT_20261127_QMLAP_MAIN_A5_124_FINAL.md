# QMLAP 主模型指标最终汇总（A5-124 EP8，2026-11-27）

> 目的：验证 `quant_mla_prolog`（QMLAP）接入后，EP8 eager 主模型指标能否超过基线。
> 口径：`--load-format dummy` + `--enforce-eager` 的性能口径，不是精度验收；spec 接受率 0
> 是 dummy draft 的预期结果。

## 0. 一句话结论

**没有达到“主模型指标超过基线”的验收要求，因此不启用 QMLAP。**

同机、同预约窗口、同负载下：

- 基线 R1/R2：TPOT **376.2 / 372.2 ms**，output **76.60 / 77.41 tok/s**，ITL >5 s **0%**；
- Q1 native（`DSA_QMLAP_NATIVE=1` + prewarm）：TPOT **381.4 ms**，output **73.94 tok/s**，
  ITL >5 s **47 / 32640 = 0.144%**；
- Q1 相对 R1/R2：TPOT **+1.38% / +2.47%**，output **−3.47% / −4.48%**，
  TTFT **+36.3% / +36.6%**，E2EL **+3.87% / +4.93%**，QPS **−3.48% / −4.50%**。

**但长尾归因是明确的**：Q1 measured 窗口内有 **16 次约 9 s 的 QMLAP 重编译**，产生 47 个
>5 s 的 ITL token；这些 token 把 TPOT 均值拉高约 13 ms。剔除长尾后，Q1 主体 ITL
（367.88 ms）实际上略低于基线（375.89 / 372.03 ms）；Q1 的 warmup 也达到 TPOT 353.8 ms、
output 80.86 tok/s。**问题是编译长尾没有清干净，不是 kernel 主体变慢。**

## 1. 配置与口径

| 项 | 值 |
|---|---|
| 机器 | A5-124，8× Ascend950DT |
| 模型 | GLM-5.3-Flash 10T dummy（78L = 59 KDA + 19 DSA） |
| 并行 | TP1 × DP8 × EP8，MAX_NUM_SEQS=32，spec7，MBT512 |
| 启动 | 参考 KQSFAV vendor；`--enforce-eager`；`--no-profile`；prefix caching；force EPLB |
| 负载 | input 32768 / output 256 / 64 条 / 并发 32 / DP8 / seed 1024 / prefix_test |
| 基线臂 | `DSA_USE_QMLAP=0`，R1 `1127_1131_R1`、R2 `1127_1131_R2` |
| QMLAP 臂 | `DSA_USE_QMLAP=1`、`DSA_QMLAP_NATIVE=1`、`DSA_QMLAP_PREWARM=1`，`1127_1253_Q1` |
| prewarm T | `1,8,16,24,32,44,48,64,80,92,96,112,128,192,256,268,384,512` |
| 预约 | job `22e926697b6c1dd0c27a4e471cd901cc`，A5-124 8 卡；2026-11-27 13:12 已 finish 释放 |

每臂：全新服务 → warmup benchmark（丢弃）→ settle 30 s → measured benchmark + `/metrics` 5 s 采样。
R1/R2 与 Q1 是三次独立服务启动，不是同一个常驻服务；同机同负载，但跨服务绝对值有约 1% 漂移，
结论以“方向 + 长尾”判定。

## 2. 主模型结果

| 臂 | TPOT avg (ms) | TPOT P90 (ms) | ITL avg (ms) | ITL >5 s | TTFT avg (ms) | E2EL avg (ms) | out tok/s | QPS | E2E_time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 基线 | 376.2 | 382.6 | 375.89 | 0 / 32640 | 7325.0 | 103249.3 | 76.60 | 0.2992 | 213.9 |
| R2 基线 | 372.2 | 376.8 | 372.03 | 0 / 32640 | 7307.8 | 102210.9 | 77.41 | 0.3024 | 211.6 |
| **Q1 native** | **381.4** | **427.8** | 367.88 | **47 / 32640 (0.144%)** | **9984.9** | **107246.9** | **73.94** | **0.2888** | **221.6** |
| Q1 warmup（仅诊断，不算正式臂） | 353.8 | 359.7 | — | — | 7561.6 | 97792.6 | 80.86 | 0.3159 | 202.6 |

相对基线：

| Q1 vs | TPOT | TPOT P90 | TTFT | E2EL | out tok/s | QPS |
|---|---:|---:|---:|---:|---:|---:|
| R1 | +1.38% | +11.81% | +36.31% | +3.87% | −3.47% | −3.48% |
| R2 | +2.47% | +13.54% | +36.63% | +4.93% | −4.48% | −4.50% |

## 3. 长尾与归因

### 3.1 长尾在哪里

- Q1 measured：`vllm:inter_token_latency_seconds` 每 engine 4080 token，`le=5.0` 为 4073–4075，
  合计 **47 个 token >5 s（0.144%）**；基线 R1/R2 为 **0**。
- 47 个慢 token × 约 9 s ≈ 423 s；摊到 32640 个 token 约 **+13 ms**，正好解释
  Q1 主体 ITL 367.9 ms 与 benchmark TPOT 381.4 ms 的差。
- 因此 Q1 的 TPOT 回退主要是长尾，不是 19 层 DSA 主体路径整体变慢。

### 3.2 16 次 QMLAP 重编译

`qmlap_trace` 在 measured 窗口 13:08:15 / 13:08:28 记录到 16 次 `dt≈9.1–9.4 s`：

| T | 次数 | 是否在 prewarm T 集合 |
|---|---:|---|
| 512 | 7 | 是 |
| 32 | 6 | 是 |
| 128 | 1 | 是 |
| 84 | 1 | **否** |
| 68 | 1 | **否** |

- prewarm 本身成功：8 个 worker 都完成 18 个 T，单 T 约 9.3–10.3 s，
  总耗时约 173 s/worker，日志 `qmlap_prewarm_*.log` 完整。
- **T=84/68 是 prewarm 集合缺失**，属于直接可修项。
- **T=512/32/128 明明在 prewarm 集合里，measured 仍重编译**，说明 prewarm 的程序缓存键与
  实际 serving 调用没有完全对齐（或实际调用命中了不同 layer/资源参数）；这是当前最关键的
  未解问题，也是“native 路径仍不够”的核心证据。
- Q1 warmup 没有慢调用，TPOT 353.8 ms / out 80.86 tok/s，进一步说明只要把 measured 窗口的
  重编译消掉，QMLAP 主体有机会达到或超过基线；但**当前实测没有兑现，不能按“潜在收益”验收**。

### 3.3 其它已排除项

- hybrid NoPE 回退不可行：CANN `mla_prolog` 不支持 GLM 的 Dn=256
  （`qk dim D ... must be one of 128/192, actual 256`）；代码保留但默认关闭。
- 不是 A5 NPU 降频：温度/功耗正常；不是服务未启动或 health 误判；Q1 service health OK。
- 不是 indexer 的 Python 侧慢调用：`indexer_trace` 的 qproj/head 均 <1 ms。
- 不是 prewarm 没执行：8 个 worker 的 prewarm 日志均完整。

## 4. 结论

1. **验收结论：不启用 QMLAP。** 主模型 TPOT、TPOT P90、TTFT、E2EL、output throughput、QPS
   全部没有超过基线；measured Q1 还引入了 0.144% 的 >5 s ITL 长尾。
2. **收益方向仍然存在，但被编译长尾吃掉**：Q1 主体 ITL 367.88 ms 比基线低 1.1%–2.1%；
   warmup TPOT 353.8 ms 比基线低 4.9%–6.0%。这说明 kernel 主体不是回归源。
3. **生产化阻断项**：prewarm 没有覆盖实际 serving 的 T 集合，且已覆盖的 T 仍可能重编译；
   在解决前，QMLAP 在真实负载下会周期性地出现 ~9 s stall，不能上线。

## 5. 下一步建议（按优先级）

1. **补齐 prewarm T 集合**：至少加入 68、84，并按实际 serving 的 prefill chunk 分布重新采样；
   最好从 trace 的 T 直方图生成精确集合，而不是固定列表。
2. **定位 T=512/32/128 仍重编译的原因**：在 `_program` / `_program_parameters` 的缓存键上打点，
   对比 prewarm 调用与 serving 调用的 `(T, N, selected_core_num, cache_mode, rope_mode,
   weight_is_nz, compact_head_handoff)` 是否完全一致；重点检查 layer 维度是否被遗漏
   （`_QMLAP_PREWARM_DONE` 全局只预热第一层，若 `_program` 缓存并非全层共享，需要逐层预热）。
3. **持久化编译缓存 / AOT native**：产出 `_native` 并用
   `CANNBOTDSL_NATIVE_BINARY_MODE=require` 验证“直接调用 native”不等于“native 二进制已安装”；
   把首次编译成本移到镜像构建或启动阶段。
4. **重新做同服务 R1→Q1→R2 配对**：本次 Q1 与 R1/R2 是三次独立服务，跨服务漂移约 1%；
   修复 prewarm 后应在同一服务内做 A/B（或至少同一预约窗口内连续三次启动），
   并以 ITL >5 s = 0、TPOT 和 output tok/s 同时超过基线为验收门槛。
5. 若上述修复后仍无法消掉重编译，则保留 `DSA_USE_QMLAP=0`，QMLAP 仅作为后续 graph/AOT
   路线的候选，不进入当前生产配置。

## 6. 证据路径

- 结果目录：`network/stack/results/ep8_qmlap_main_20261125/1127_1253_Q1/`
- 基线：`1127_1131_R1/`、`1127_1131_R2/`
- prewarm/trace：`network/stack/results/ep8_qmlap_night_20261127/trace_native_1127_1253/`
- 代码：`network/framework/vllm-ascend/vllm_ascend/attention/sfa_v1.py`（QMLAP 接入与 prewarm）
- 预约：job `22e926697b6c1dd0c27a4e471cd901cc`（已 finish）
