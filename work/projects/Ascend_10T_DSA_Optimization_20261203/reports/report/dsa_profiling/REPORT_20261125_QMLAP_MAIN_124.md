# QMLAP v3 主模型指标 A/B（A5-124 EP8，2026-11-25）

> 目的：在 A5-124 8 卡 EP8 上，对比 **QMLAP（quant_mla_prolog）v3 接入前/后**的主模型指标，
> 并检查同一版本的重复性。所有结果为 `--load-format dummy` + `--enforce-eager` 的**性能口径**，
> 不是精度验收；spec 接受率为 0 是 dummy draft 的预期结果。

## 0. 一句话结论

**QMLAP v3 在 EP8 eager 主模型口径下是明确回归，不是收益**：两次基线 TPOT 均值 327.6 ms，
三次 QMLAP 臂 TPOT 均值 **360.1 ms（+9.9%，单臂 +6.6% ~ +13.0%）**，output tok/s −5.9% ~ −12.6%。
回归的主因是一个**可复现的 ~1% token 落在 5–10 s 的 decode 长尾**（基线为 0），
把 TPOT/ITL 均值拉高；ITL 的 p50/p90 桶与基线相同。此前 31-op 窗口的 −6.63% 是设备 kernel
口径，不能直接兑现到 eager 主模型。

## 1. 配置与口径

| 项 | 值 |
|---|---|
| 机器 | A5-124，8× Ascend950DT，driver 25.6.0 |
| 模型 | GLM-5.3-Flash 10T dummy（78L = 59 KDA + 19 DSA），56 experts / 7 per rank |
| 并行 | TP1 × DP8 × EP8，MAX_NUM_SEQS=32，spec7，MBT512 |
| 启动 | 参考 KQSFAV vendor；`--enforce-eager`；`--no-profile`；prefix caching；force EPLB |
| 负载 | input 32768 / output 256 / 64 条 / 并发 32 / DP8 / seed 1024 / prefix_test |
| QMLAP 臂 | `DSA_USE_QMLAP=1`，`quant_mla_prolog/source` + DSL080；基线臂同一代码树设为 0 |
| 代码 | vllm-ascend HEAD `80eef2fc…`；`sfa_v1.py` `31b617b4…`、`indexer.py` `4934a0f2…`、`indexer_kpool.py` `62031511…` |
| 预约 | job `1639b37a2287004ad1066dee581d71e7`，A5-124 8 卡，已 finish 释放 |

每臂流程：全新服务 → warmup benchmark（丢弃）→ settle 30 s → measured benchmark + `/metrics` 5 s 采样。
工作负载与 11-23/11-24 的 EP8 主模型四臂一致，便于横向比较。

## 2. 结果

### 2.1 四/五臂主模型指标

| 臂 | TPOT avg (ms) | TPOT P90 (ms) | ITL avg (ms) | ITL p50/p90/p99 (ms) | TTFT avg (ms) | E2EL avg (ms) | out tok/s | QPS | >5 s ITL 占比 |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| R1 基线 | 325.5 | 328.0 | 325.5 | 400 / 400 / 400 | 7320.7 | 90312.5 | 87.66 | 0.3424 | **0%** |
| Q1 QMLAP | 361.0 | 385.5 | 451.4 | 400 / 400 / 10000 | 8470.3 | 100519.6 | 78.90 | 0.3082 | **1.13%** |
| R2 基线 | 329.7 | 332.1 | 329.5 | 400 / 400 / 400 | 7316.3 | 91382.1 | 86.60 | 0.3383 | **0%** |
| Q2 QMLAP | 349.3 | 352.5 | 443.6 | 400 / 400 / 10000 | 7500.1 | 96570.3 | 81.96 | 0.3202 | **1.00%** |
| Q3 QMLAP | 370.1 | 415.1 | 451.0 | 400 / 400 / 10000 | 9881.4 | 104244.2 | 76.16 | 0.2975 | **1.15%** |

所有臂：prefix cache hit 72.9%，spec 接受 0，preemptions 0，`cc` 30.9–31.0。

### 2.2 相对基线

基线均值 = mean(R1,R2)：TPOT 327.6 ms、ITL 327.5 ms、out 87.13 tok/s。

| Q 臂 | TPOT | ITL | out tok/s | 5–10 s 长尾 |
|---|---:|---:|---:|---:|
| Q1 | **+10.2%** | +37.8% | −9.5% | 1.13% |
| Q2 | **+6.6%** | +35.5% | −5.9% | 1.00% |
| Q3 | **+13.0%** | +37.7% | −12.6% | 1.15% |
| 三次均值 | **+9.9%** | +37.0% | −9.3% | ~1.1% |

### 2.3 重复性

| 对比 | TPOT 漂移 | ITL 漂移 | 结论 |
|---|---:|---:|---|
| R1 vs R2 | +1.29% | +1.22% | 略高于 0.5% 门限，但两次都无长尾、p50/p90 一致 |
| Q1 vs Q2 | −3.24% | −1.73% | 超过门限 |
| Q1/Q2/Q3 峰峰值 | 6.0% | — | 三次均显著慢于基线，方向一致 |

**判定**：Q 的三次差异来自长尾大小波动；但三次 Q 臂的 TPOT 都 +6.6% 以上，且都带 1% 的
5–10 s 长尾，**回归结论对重复性稳健**。基线 R1/R2 差 1.29%，小于 Q 的效应，不影响方向。

## 3. 归因与解释

1. **长尾是 QMLAP 特有的、可复现的**：Q1/Q2/Q3 分别有 1.13%/1.00%/1.15% 的 token 落在
   ITL 5–10 s 桶，基线 R1/R2 为 0。均值差（TPOT +7~13%、ITL +35~38%）主要由这部分贡献。
2. **主体 decode 未见明显变慢**：ITL p50/p90 都在 400 ms 桶，与基线相同；说明不是 DSA
   kernel 本体变慢。此前 124 的 31-op 窗口（QMLAP 481.87 vs reference 516.11 µs，−6.63%）
   是设备 kernel 口径，与主模型 eager 的 Python/调度/同步开销不是一回事。
3. **可能根因**（待进一步定位）：
   - QMLAP 按 shape 的 AOT/首次调用编译落在 measured run 的部分请求上（warmup TPOT 531–541 ms，
     明显是冷态；measured 仍有 1% 长尾）；
   - QMLAP 在 indexer KPool backend 增加了 tuple 切片、`npu_quant_matmul`、view 等
     Python/eager 调用，CPU 侧开销在 19 个 DSA 层放大；
   - DP coordinator 的 out-of-order/同步抖动（Q1 日志在 13:01 出现多引擎 out-of-order 告警），
     一个引擎慢会拖住整个 DP step。
4. **不是**“融合算子本身变慢”：窗口口径下 QMLAP kernel 与 indexer 原生 MXFP8 都是更快的；
   问题在接入后的主模型执行路径/长尾。

## 4. 结论与建议

1. **不要在 EP8 eager serving 中启用 QMLAP v3**：本次主模型口径 TPOT +6.6%~+13.0%，
   output tok/s −6%~−13%，是明确回归。
2. 若还要继续推进 QMLAP，下一步应做**graph 模式主模型测试**（`FULL_DECODE_ONLY`，
   去掉 `--enforce-eager`，`VLLM_USE_AOT_COMPILE=0`），把 Python/调度开销收进图，
   再看 DSA 窗口的 −6.63% 能否兑现；本次 1 小时窗口未做 graph。
3. 或先修长尾：预编译/覆盖所有 decode shape、把 QMLAP 的 Python 侧逻辑移进 kernel、
   检查 DP coordinator 同步；长尾不除，主模型均值无法体现窗口收益。
4. 基线 R1/R2 的 1.29% 漂移未补 R3（Q3 已占满续期窗口）；后续如需更严的基线，
   可再跑一次 R3，但预计不影响“QMLAP 回归”的方向。

## 5. 证据路径

| 内容 | 路径 |
|---|---|
| R1/R2/Q1/Q2/Q3 原始结果 | `network/stack/results/ep8_qmlap_main_20261125/1125_123310_<ARM>/` |
| 每臂 `bench` / `bench_warm` | `.../bench/benchmark.log`、`.../bench_warm/benchmark.log` |
| `/metrics` 采样 | `.../metrics_watch.txt` |
| 服务日志 | `.../service.log`、`.../service_node0.log` |
| 汇总 | `summary_q2_1125_123310.json`、`compare_main.py` |
| provenance | `provenance_1125_123310.txt` |
| 续期记录 | `extension_user.log`（`outcome=extended`） |
| 本报告 | `REPORT_20261125_QMLAP_MAIN_124.md` |

## 6. 引用边界

- 可写：A5-124 EP8、dummy 权重、`--enforce-eager`、4 req/DP 稳态下，QMLAP v3 主模型
  TPOT 均值 360.1 ms vs 基线 327.6 ms（**+9.9%**），output tok/s −9.3%；三次 Q 臂均带
  ~1% 的 5–10 s 长尾。
- 不可写：真实权重/精度结论；graph 模式结论；serving e2e 百分比。
- QMLAP 的 31-op 窗口 −6.63% 仍是设备 kernel 口径，与本报告的主模型结论不矛盾。
