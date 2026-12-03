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

## 2026-12-03 更新：C1 根因收口 + .180 同节点复验

### QMLAP 仍是唯一净正向的 DSA 融合（干净节点 .180，同会话 A/B）

| .180 同节点（1 req/DP floor + 4 req/DP benchmark） | R1 基线 | QMLAP | 变化 |
|---|---:|---:|---:|
| 主模型 forward 中位 (ms/步) | 40.08 | 39.61 | −0.47 |
| 草稿模型 (ms/步) | 1.67 | 1.67 | 0 |
| Decode 衔接 (ms/步) | 1.03 | 1.03 | 0 |
| 完整 decode 中位 (ms/步) | 42.79 | 42.27 | −0.52 (−1.2%) |
| 纯 decode floor min/p10 | 39.68 / 39.78 | 38.95 / 39.04 | −0.73 / −0.74 (−1.8%) |
| TPOT (ms) / 吞吐 (tok/s) | 33.3 / 471.4 | 30.9 / 479.5 | −7.2% / +1.7% |
| acceptance median / p90 | 5.4 / 5.85 | 4.3 / 7.57 | 双峰，QMLAP 稳态更高 |

### C1（indexer query prologue 融合）— 不可用，已收口

数值层面全部验证通过：
- 修复 BF16 舍入后，真实 QMLAP 数据上 q 码差中位 0.06%、descale 差 1e-11、
  weights 差 ≤9/2048（`parity_indexer.py` / 运行时 `QDIFF` 探针，T=8…64
  全部 bucket）；
- 图内执行确认：decode 窗口 profiler 中 `IndexerPrologueQwKernel` 恰好
  1976 次 = decode `PoolKeyIndexer` 调用数（1596+380），15 µs/次，位于
  FULL decode graph 内；native 的 DynamicQuant/Equal/MaskedFill 只在
  prefill(T=513) 出现；
- NPUGraph capture/replay 跟踪新输入 0 差异（`parity_graph.py`）。

但 E2E 全部为负（.114 与 .180 两个节点、多种配置一致）：

| 臂（同会话） | acceptance median | floor min (ms) |
|---|---:|---:|
| R1 / QMLAP 基线 | 5.4 / 4.3 | 39.68 / 38.95 |
| C1 融合（fused 值） | 2.29–2.39 | 42.0–42.7 |
| C1 kernel + native 值（NOUT） | 2.37 | 42.74 |
| C1 kernel 只跑 1 行（DUMMY_T） | 2.30 | 43.30 |
| C1 + 内存中性（free QMM weight） | 1.0 | 45.51 |

结论：acceptance 崩塌与数值无关，而是**该 benchmark 的 spec-decode
acceptance 对 indexer 路径执行组成（kernel 集合/时序）极端敏感**——只要
含 e4 kernel 的臂一律落到 ~2.3，QMLAP-only 不受影响。C1 需要 bit-exact
且不改变任何 kernel 节点，当前实现不可行；DSA 层融合的下一步只能走
vendor op 内部（PKI/KVQ）或纯数据搬运类零数值改动。

证据：`.../ep8_qmlap_main_20261125/STACK180_{R1B_R1,QA3_Q1,C1R_Q1,QD_Q1}`
（.180）、`STACK114_{QA_Q1,QA2_Q1,PAR_Q1,NOUT_Q1,DT1_Q1,C1P30_Q1}`
（.114）、`c1_indexer_prologue_20261201/STATUS.md`、memory
`c1-indexer-prologue-fusion`。

## 2026-12-03 下午：quadmerge E2E 实测 + 带宽结论（.114 同窗口 A/B）

| 臂 | 内容 | acceptance med (p90) | TPOT | 吞吐 | floor min/p10 |
|---|---|---:|---:|---:|---:|
| QA7/QA8 | QMLAP | 4.54 (5.73) | 33.5–34.0 | 471–473 | 39.41–39.42 / 39.45–39.53 |
| QM | QMLAP + quadmerge | 5.14 (5.70) | 34.0 | 472.2 | **39.27 / 39.32** |
| QMP | QMLAP + quadmerge + profiler | 3.91 (5.70) | 33.3 | 477.7 | **39.12 / 39.30** |
| KT8U/KT32 | QMLAP + KeyPool token_kv（8/32 核） | 5.06 / 3.30 | 34.4 / 34.0 | 461.9 / 468.1 | 39.53/39.36 |

- **quadmerge**（KVQ KV 布局融合，kernel 内容哈希 e02f712d…，输出 bit-exact）：
  算子级 83.15→60.75 µs（1.369×），E2E 兑现 **−0.13~−0.30 ms/步（−0.35~−0.75%）**；
  模型内 KVQ 不似实验 case 那样 gather-bound。
- **① KeyPool token_kv 输出扩展判负**：tail 两个重复 MatMulV3（16.4 µs/层）确实消除，
  但 token_kv 使 KeyPool op +7 µs/层、`_write_keypool_caches` +4 µs/层，相抵后中性偏负，
  且 1-ulp 差异扰动 acceptance。不采用。
- **带宽定量（C1P30 decode 窗口 pipe）**：KVQ aiv_mte2=0.747（KV cache 读受限）、
  o_proj aic_mte2=0.941（w4a4 权重 50 MB/层受限）；v_up 的 W_UV 16 MB/层 ≈1.1 TB/s。
  融合只能省中间张量，DSA 层剩余融合上限 ≈0.2–0.4 ms/步（0.5–1%）。
- **vendor 构建链已打通**：离线 pip 修复（pip cmdoptions.py `no_build_isolation`
  default→False）+ `build.sh --pkg --soc=ascend950 --ops=key_pool --vendor_name=…`
  + `install-path` 部署；kp_tk8/kp_tk32 包与全部实验脚本已同步到
  `t008.../optimize/dsa_c2_fusion/vendor_fusion_20261203/`。
