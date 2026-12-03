# QMLAP 最优版本 / 正式基线（2026-12-01）

> 口径：正式基线是 **vLLM FULL_DECODE_ONLY（`EP8_GRAPH=1`）**，不是 eager。
> 最优版本只把 QMLAP 用在纯 decode；prefill / 混合 batch 回退 baseline native。
> 全 QMLAP 的 TPOT 57.9 ms / ITL 9.2 s 回退已修复；E2E 收益仍在漂移内，未证明。

## 1. 正式基线

```bash
EP8_GRAPH=1
VLLM_USE_AOT_COMPILE=0
KQSFA_VENDOR=ref
# 不启用 QMLAP / KeyPool token-kv / quadmerge
```

- `--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'`
- DP8，T=32 decode，benchmark_ep8_fast.sh，warmup 丢弃，measured 64 req
- 对应 env：`arm_env/graph_baseline.env`、`arm_env_a5/graph_baseline.env`

基线 R1（.180，2026-12-01 15:11）：

| 指标 | 值 |
|---|---:|
| TPOT avg | 33.4 ms |
| TPOT P90 | 111.6 ms |
| ITL avg | 141.8 ms |
| ITL max | 430.8 ms |
| TTFT avg | 5981.6 ms |
| E2EL avg | 14487.7 ms |
| Output tok/s | 479.96 |
| QPS | 1.8748 |
| >5 s ITL | 0 |

## 2. 最优版本（FULL_DECODE_ONLY + QMLAP decode-only）

```bash
EP8_GRAPH=1
VLLM_USE_AOT_COMPILE=0
KQSFA_VENDOR=ref
DSA_USE_QMLAP=1
DSA_QMLAP_GRAPH=0
DSA_QMLAP_GRAPH_INDEXER=0
DSA_QMLAP_GRAPH_QUANT=0
DSA_QMLAP_DECODE_ONLY=1
# 不启用 quadmerge / KeyPool token-kv
```

关键实现（详见 `REPORT_20261130_QMLAP_FUSION.md`）：

1. 纯 decode（`num_prefills == 0 && num_decode_tokens > 0`）走 QMLAP，
   由外层 FULL decode graph 捕获；
2. prefill / 混合 batch 走 baseline native，避免 QMLAP eager 的 ~32 ms/token
   host launch 开销；
3. NoPE prefill 不能用 `mla_prolog`（`weight_uk` D=256 不支持），必须 native；
4. native 回退的 `fused_qkv_a_proj` / `q_proj` 权重显式转 NZ，否则 QMM 变慢。

对应 env：`arm_env/graph_qmlap.env`、`arm_env_a5/graph_qmlap.env`

实测（.180，基线 R1 vs 干净的 Q2）：

| 指标 | R1 | Q2 (FINAL) | 变化（Q2 vs R1） |
|---|---:|---:|---:|
| TPOT avg | 33.4 | 33.1 | −0.3 ms（−0.90%） |
| TPOT P90 | 111.6 | 109.6 | −2.0 ms（−1.79%） |
| ITL avg | 141.8 | 141.7 | −0.1 ms（−0.07%） |
| ITL max | 430.8 | 441.5 | +10.7 ms（+2.48%） |
| TTFT avg | 5981.6 | 5950.6 | −31.0 ms（−0.52%） |
| E2EL avg | 14487.7 | 14395.4 | −92.3 ms（−0.64%） |
| Output tok/s | 479.96 | 483.71 | +3.76（+0.78%） |
| QPS | 1.8748 | 1.8895 | +0.0147（+0.78%） |
| >5 s ITL | 0 | 0 | 0 |

Q1（FIXDQ4）带诊断计数和 trace，只用于确认 capture 只包含 decode T=8..256、
measured 没有 QMLAP eager 调用增长；其 TPOT 32.6 ms 与 Q2 33.1 ms 一致。

结论：**回退已修复，结果可重复；TPOT 差异 −0.3 ms 在漂移量级内，
不能宣称已验证的整网正向收益。** 算子级 2.06–2.11×、DSA 单层 −6.63%
仍是真实的；整网收益受 prefill-heavy 负载稀释。

按 xlsx 口径（4 req/DP 标准 serving 稳态）：

| 指标 | 基线 | 接入 QMLAP | 变化 |
|---|---:|---:|---:|
| 主模型 ms/step | 49.04 | 48.79 | −0.25（−0.51%） |
| 草稿模型 ms/step | 1.83 | 1.83 | 0.00 |
| Decode 衔接开销 ms/step | 1.14 | 1.15 | +0.01 |
| 完整 decode ms/step | 52.01 | 51.77 | −0.24（−0.46%） |

4 req/DP serving 稳态下 QMLAP 有 ~0.46% 的真实收益；与算子理论上限
0.65 ms/step 同向，但被 batch/衔接开销摊薄。

## 3. 启动

8 机（Q-only；不跑基线）：

```bash
cd /mnt/share/dsa_ops/qmlap_work_20261130/network/stack/results/ep8_qmlap_main_20261125
STAMP=FINAL_Q1 EP8_GRAPH=1 VLLM_USE_AOT_COMPILE=0 DSA_QMLAP_DECODE_ONLY=1 \
  LOCAL_IP=141.62.17.180 CT=dsa_ops_ep8_180 \
  bash run_main_arm_any.sh Q1
```

## 4. 证据

- 报告：`REPORT_20261130_QMLAP_FUSION.md`
- 结果目录：
  - 基线：`FULLGRAPH_R1_R1`
  - 最优：`FIXDQ4_Q1_Q1`、`FINAL_Q1_Q1`
  - 失败诊断：`FIXDQ_Q1_Q1`、`FIXDQ2_Q1_Q1`、`FIXDQ3_Q1_Q1`

---

# 2026-12-02 更新：QMLAP 纯 decode 收益的同场复验 + C1/C2 结论

## QMLAP（当前最优融合算子）的实测收益

A5-124 两组独立同场 A/B（FULL_DECODE_ONLY、1 req/DP、8 tokens、
step-timing 纯 decode floor，ms）：

| 组 | R1 基线 min/p10 | QMLAP-only min/p10 | 差值 |
|---|---:|---:|---:|
| 12:00–12:30 | 36.99 / 37.23 | 36.36 / 36.49 | **−0.63 / −0.74** |
| 13:22–13:34 | 36.75 / 36.97 | 36.06 / 36.23 | **−0.69 / −0.74** |

旧集群 .192 同场（图模式、同口径）：

| 臂 | TPOT | 输出 tok/s | floor min/p10/tail |
|---|---:|---:|---:|
| R1b 基线 | 35.2 | 459.3 | 39.79 / 39.96 / 44.07 |
| QMLAP-only | 33.7 | 473.9 | 39.34 / 39.60 / 42.98 |
| 变化 | **−1.5 ms** | **+3.2%** | −0.45 / −0.36 / −1.09 |

结论：QMLAP 的收益在纯 decode 口径上**可重复**（A5-124 两组 −0.6～0.75
ms/step ≈ 1.7–2.0%）；TPOT 口径受 prefill/混合步和节点漂移影响，单组可能
落在漂移内。xlsx 4 req/DP 口径仍为 −0.24 ms/step（−0.46%）。

## 其他融合算子（2026-12-02 结论）

- **C1**（indexer qproj+head+quant 单 kernel）：算子级 9.5 µs vs native
  18.3–22.0 µs（约 2×），但整网为负（+2.5～3.1 ms/step）。二分实验
  （NOOP / NOOP2 / NOOP3）定位：e4 模块 import 无成本（NOOP3 = QA），
  回退来自**权重准备的额外 ~313 MB 常驻内存**——KV cache 983,195 →
  979,851 tokens，benchmark 的 prefix-cache 驱逐变多（TPOT +22 ms，
  纯 decode floor +3 ms）；权重已准备时融合分支本身比 native NOOP
  快 ~1–1.5 ms。修复方向：让融合 op 复用模型已有的 `_qmlap_wq_b_fp8`
  （[K,N] fp8，8 MB/层）而不再新建 [N,K] fp8 + NZ 两份拷贝。
- **KeyPool tokenkv / quadmerge**：在 QMLAP 之上无可测叠加收益。
- 环境经验：旧集群 env（B5/B6）缺 `EP8_GRAPH=1` 会退化为 eager；停臂后
  VLLMWorker 会残留占 HBM（70–90 GB），下一臂 engine init 会报
  `Free memory < 0.93`，需按 host PID 清理并 settle ~120 s。

## 证据目录

- A5-124：`.../ep8_qmlap_main_20261125/C1C2_1202_120024_*`、
  `A5AUTO_ff28a38e_1202_132238_*`（第二组 QA/R1）
- .192：`.../ep8_qmlap_main_20261125/STACK192C_1202_162850_*`
  （QA/QA2b/R1b/NOOP/NOOP2/NOOP3）
- 文档：`.../ep8_qmlap_main_20261125/{PLAN_C1C2_20261202.md,
  NEXT_FUSIONS_20261202.md, STACK192_NOTES.md}`；
  C1 快照：`.../c1_indexer_prologue_20261201/STATUS.md`
