# QMLAP 融合算子：最新 main 验证与复现说明

日期：2026-12-03
工作树：`/mnt/share/t00893162/10t_inference/git_commit/qmlap_decode_only`
路径约定：本文中的 `git_commit/...`、`report/...` 均相对 `/mnt/share/t00893162/10t_inference/`。
结论一句话：**接入正确、算子级 2.06–2.11×，但整网收益是亚毫秒级小收益；给别人的复现包必须 pin 版本、补 vLLM shape guard，并用“每请求 ITL 中位数/step timing”而不是 `ITL avg`/TPOT 来验收。**

---

## 0. 总结

### 0.1 已验证的收益（多组实验，方向一致）

| 口径 | 基线 | QMLAP | 收益 |
|---|---:|---:|---:|
| 算子级 T=32（旧栈） | 66.51 µs | 31.5–31.9 µs | **2.06–2.11×** |
| DSA 单层（旧栈） | 516.1 µs | 481.9 µs | −34.2 µs/layer（−6.63%） |
| 旧栈 4 req/DP 完整 step | 52.01 ms | 51.77 ms | **−0.24 ms/step（−0.46%）** |
| 旧栈 4 req/DP 主模型 | 49.04 ms | 48.79 ms | −0.25 ms |
| A5-124 纯 decode floor（两组） | 36.99 / 36.75 | 36.36 / 36.06 | −0.63 / −0.69 ms/step |
| .192 TPOT | 35.2 ms | 33.7 ms | −1.5 ms，输出 +3.2% |
| .180 干净节点复验（xlsx K 备注） | floor 39.68 | floor 38.95 | −0.73 ms（−1.8%） |
| latest main 4 req/DP，本次实测 | 50.067 / 49.848 | **49.558** | **−0.400 ms（−0.80%），Welch t=−8.6** |

### 0.2 本次 latest-main 实验的边界

- 栈：vllm-ascend `6b4d41666` + vLLM `c410543d9` + CANN 9.3.0 nightly + torch_npu 2.10.0.post7 + cannbotdsl 0.8.4 + 最新 QMLAP sample。
- 功能：QMLAP 初始化 152 处（19 层 × 8 worker）、FULL decode 图 32/32 捕获、无形状/精度报错。
- 性能：**每请求 ITL 中位数** QMLAP 49.558 ms，R1/R2 基线 50.067/49.848 ms，合并基线 −0.400 ms（−0.80%），t=−8.6；**1 req/DP 8-token floor 中性**（45.39 vs 45.44/45.36）；`ITL avg`/TPOT 不可用（见 1.2）。
- 未完成：native `cann_ops_transformer.mla_prolog` 的 kernel 时间（profiled run 按用户要求停止）；因此不能把 latest-main 的 0.4 ms 完全归因于“QMLAP 比 native 快”，但功能与收益方向已验证。

---

## 1. 测量结果与正确口径

### 1.1 latest-main 三臂（同 session，R1 → Q1 → R2）

Benchmark：`benchmark_ep8_fast.sh` 口径，32k input / 256 output，64 请求，concurrency 32，DP8（4 req/DP），`FULL_DECODE_ONLY` + spec7 dummy DSpark draft。

| 指标 | R1 基线 | Q1 QMLAP | R2 基线 |
|---|---:|---:|---:|
| TPOT avg (ms) | 104.40 | 103.90 | 110.00 |
| ITL avg (ms) | 103.50 | 103.00 | 109.20 |
| TTFT avg (ms) | 58590.9 | 58235.9 | 58406.6 |
| E2EL avg (ms) | 85201.6 | 84718.0 | 86457.1 |
| Output tok/s | 85.46 | 85.87 | 75.62 |
| QPS | 0.3338 | 0.3354 | 0.2954 |
| prefix-cache hit | 0% | 0% | 0% |
| 1 req/DP floor 中位数 (ms/token) | 45.44 | 45.39 | 45.36 |
| floor min / p10 | 45.23 / 45.26 | 44.95 / 45.13 | 45.17 / 45.18 |

`ITL avg` 和 TPOT 被 prefill/mixed step 主导：本栈 prefix-cache 命中率 **0%**（旧栈 72.9%），TTFT ≈ 58 s，ITL 分布双峰（纯 decode ~50 ms，混合步 ~280 ms）。R2 又比 R1 漂 +5.6 ms。因此这两个指标不能作为 QMLAP 判据。

### 1.2 每请求 ITL 中位数（关键指标）

从 benchmark 的 `gsm8k_details.jsonl` + `db_data/*.db` 里还原每个请求的 `time_points`，对每个请求取 ITL 中位数（纯 decode 模式），再做 64 请求统计：

| 统计量 | R1 基线 | Q1 QMLAP | R2 基线 |
|---|---:|---:|---:|
| 每请求 ITL 中位数均值 (ms) | 50.067 | **49.558** | 49.848 |
| 64 请求标准差 (ms) | 0.246 | 0.160 | 0.604 |
| SEM (ms) | 0.031 | 0.020 | 0.075 |

| 对比 | 差值 | Welch t | p（正态近似） |
|---|---:|---:|---:|
| Q1 vs R1 | **−0.510 ms（−1.02%）** | −13.88 | 8.8e−44 |
| Q1 vs R2 | **−0.290 ms（−0.58%）** | −3.72 | 2.0e−04 |
| Q1 vs 合并基线 | **−0.400 ms（−0.80%）** | −8.64 | 5.7e−18 |

结论：**latest main 上 ITL 中位数有约 0.4 ms（0.8%）的稳定收益，Q1 同时低于两条基线。** 这是本次实验里最干净的整网正信号。

复算命令：

```bash
python3 run/parse_itl_db.py \
  R1=<outputs/ep8/时间戳1> \
  Q1=<outputs/ep8/时间戳2> \
  R2=<outputs/ep8/时间戳3>
```

`<outputs/ep8/时间戳>` 是 benchmark 日志里 `aisbench.log copied to: ...` 打印的目录。

### 1.3 1 req/DP floor 为什么是中性

- 本次 floor 是 1 req/DP、8-token decode（T=8），client wall；QMLAP 在该 shape 下 ND kernel 35.1 µs，和 native 拉不开。
- benchmark 的 ITL 是 4 req/DP（T=32），QMLAP NZ kernel 31.5 µs，收益才显现。
- 因此 **不要用 1 req/DP floor 否定 QMLAP**；它只说明小 batch 下没有优势。

### 1.4 算子微基准（latest sample，CANN 9.3.0，T=8）

`torch_npu.profiler` Level1，kernel duration，5 次调用：

| 权重布局 | kernel µs/call |
|---|---:|
| ND `(O,K)`（当前接入） | 35.1 |
| FRACTAL_NZ `(K,O)`（最新 NZ 契约） | 31.5 |
| 旧验证 sample（旧栈，T=32） | 31.7 |
| 旧栈 decomposed native（T=32） | 66.51 |

注意：microbench 里的 `device_event_us`（~1 ms）是 host launch 间隙，不是 kernel 时间；以 profiler 的 `kernel_details.csv` 为准。ND→NZ 只能找回约 4 µs/layer（~0.08 ms/step），不是整网差异的主因。

---

## 2. 给别人复现需要什么

### 2.1 精确版本矩阵

| 组件 | 本次验证值 |
|---|---|
| vllm-ascend | `6b4d41666331194e442dc12344cdc7f335a4b4dd`（origin/main）+ QMLAP patch（3 文件） |
| vLLM | `c410543d9`（v0.34.0 lane）；需本地 DSpark shape guard |
| CANN | 9.3.0 nightly A5 |
| torch / torch_npu | torch 2.10.0+cpu / torch_npu 2.10.0.post7 |
| cannbot-dsl | master `a0a22dc`；sample 文件 SHA-256 `730791cb5d534c38d1267c7ee5e4b229028a5b363d619b8166ec43899b6fc5e3` |
| cannbotdsl 运行时 | 0.8.4 |
| transformers | 5.19.0（9.3.0 镜像自带版本不满足 c410） |
| 模型 | GLM-5.3 10T，EP8（TP1×DP8×EP8），78L，19 DSA + 59 KDA，FP8 KV |
| 草稿 | DSpark spec7 dummy（`--load-format dummy` + `draft_load_config.load_format=dummy`） |
| 图 | `EP8_GRAPH=1`，`cudagraph_mode=FULL_DECODE_ONLY`，`VLLM_USE_AOT_COMPILE=0` |

### 2.2 vLLM 侧必须的 shape guard

vLLM c410 的 `maybe_share_target_embed` / `share_target_lm_head` 在 draft 未声明 `has_own_embed_tokens` / `has_own_lm_head` 时，会把 target 的 6144 宽 embedding/lm_head 直接别名给 4096 宽的 DSpark draft，导致：

- `aclnnRmsNorm 561002`：gamma `[4096]` vs x `[224, 6144]`
- `aclnnMatmul 161002`：`[224, 4096]` × `[6144, 154880]`

本地补丁：`run/vllm_c410_dspark_shape_guard.patch`（逻辑：形状不一致时保留 draft 自己的 embedding/lm_head）。这是 **vLLM 兼容补丁**，不在 vllm-ascend QMLAP PR 里；别人用同版本 c410 时必须一起打，否则引擎在 `profile_run` 就挂。

### 2.3 启动 env

```bash
EP8_GRAPH=1
VLLM_USE_AOT_COMPILE=0
# Q1 臂：
DSA_USE_QMLAP=1
DSA_QMLAP_DECODE_ONLY=1
# 可选（最新接入已不需要）：DSA_QMLAP_GRAPH=0 ...
```

要求：

- prefilling / mixed batch 必须回退 native（QMLAP 只用于纯 decode）；
- native fallback 的 `fused_qkv_a_proj` / `q_proj` 权重必须显式转 NZ，否则 native 变慢；
- 权重/scale 必须按最新 ABI：ND `(O,K)` + `(O,K/64,2)`，或统一 NZ `(K,O)` + `(K/64,O,2)`；三路权重格式必须一致。

### 2.4 benchmark 与验收口径

- 4 req/DP 稳态（benchmark_ep8_fast.sh：32k/256、64 请求、concurrency 32、DP8）；
- **主判据：每请求 ITL 中位数**（或 step-timing 的 `forward_ms`），不是 `ITL avg`，也不是 TPOT；
- 同 session 跑 R1（基线）→ Q1（QMLAP）→ R2（基线），至少两条基线；
- 建议判据：Q1 的每请求 ITL 中位数比合并基线低 **0.3–0.5 ms**，Welch t ≤ −2；
- 算子级：NZ 31.5 µs（或 ND 35.1 µs），旧 sample 31.7 µs，decomposed native 66.5 µs。

### 2.5 “只给两个链接”会发生什么

| 给法 | 结果 |
|---|---|
| 只给 vllm-ascend PR + cannbot-dsl master 链接 | 可能 ABI 不匹配（枚举/ND-NZ/cannbotdsl 版本）；c410 上还可能因 shape guard 缺失在引擎初始化挂掉 |
| 给了完整 bundle + vLLM shape guard + 版本矩阵，但只看 `ITL avg`/TPOT | 会看到“没有收益”或被 prefill 稀释，误判 |
| 给了 bundle + 正确版本 + 4 req/DP + 每请求 ITL 中位数 | 可以复现 latest main 的 **−0.40 ms（−0.80%）** ITL 收益 |
| 想复现 xlsx 的旧栈 −0.24 ms/step | 必须用旧栈（vLLM 0.32/0.33、vllm-ascend 80eef2f、CANN 9.2.1、旧 sample NZ）+ 4 req/DP step-timing |

---

## 3. 为什么收益天然小

1. **prolog 占整步比例小**：旧栈 prolog 66.5 µs/layer × 19 层 ≈ 1.26 ms；QMLAP 每层省 ~34 µs，理论上限 ~0.65 ms/step；完整 step ~52 ms，最多 1.2%。
2. **QMLAP 只作用于纯 decode**：prefill 和混合 batch 必须回退 native；serving 中 prefill/mixed 步越多，收益被稀释得越厉害。
3. **完整 step 还有草稿、衔接、MoE、attention 等固定开销**，0.65 ms 上限被摊到 0.24 ms（旧栈）。
4. **latest main 的 native prolog 可能已经变快**：NoPE 路径改为 `cann_ops_transformer.mla_prolog` 融合算子，QMLAP 相对优势缩小；本次 latest-main 只测到 ITL 中位数 0.4 ms。
5. **ND vs NZ**：最新 ABI 的 ND 比 NZ 慢约 4 µs/layer（0.08 ms/step），不是主因，但能省则省。

---

## 4. PR 表述建议

### 4.1 可以写

- QMLAP 融合 prolog 的 **kernel 级 2.06–2.11×**（31.5–31.9 vs 66.51 µs）；
- DSA 单层 −34.2 µs（−6.63%）；
- 接入在 latest main 上功能正确（QMLAP init、FULL decode graph 32/32、无回退）；
- 旧栈 4 req/DP：完整 step 52.01→51.77（−0.24 ms，−0.46%），主模型 49.04→48.79（−0.25 ms）；
- latest main 4 req/DP：每请求 ITL 中位数 49.558 vs 49.848/50.067（−0.400 ms，−0.80%，t=−8.6）；
- 纯 decode 口径旧栈 floor −0.6~0.75 ms/step。

### 4.2 不要写

- “大幅提升整网吞吐/TPOT”；
- 用 `ITL avg` 或 TPOT 作为 QMLAP 收益证据；
- 在 latest main 上宣称旧栈的 −0.6~0.75 ms/step 或 −0.24 ms/step，除非附上对应栈的 step-timing 实测；
- 只凭算子级 2× 推导整网 2×。

### 4.3 建议的 PR 结构

1. vllm-ascend PR：3 文件接入（`sfa_v1.py`、`indexer_kpool.py`、`indexer.py`）+ 版本/依赖说明；
2. 算子 PR（cannbot-dsl）：sample + test + ABI/版本说明；
3. 复现附录：版本矩阵、vLLM shape guard、启动 env、benchmark/ITL 分析脚本、期望值；
4. 明确“收益小、decode-only、stack-dependent”的限制。

---

## 5. 产物与证据路径

- 本次验证报告：`git_commit/qmlap_decode_only/VERIFY_LATEST_MAIN.md`
- 三臂原始数据：`git_commit/qmlap_decode_only/results_newstack93e/{R1,Q1,R2}/`
  - `service.log`、`bench/benchmark.log`、`decode_client.log`
- 算子微基准：`git_commit/qmlap_decode_only/results_op_93e/{op_nd8,op_nz8}/`
- 复现脚本：
  - `run/run_newstack_192_93e.sh`（R1→Q1→R2）
  - `run/benchmark_ep8_fast_93e.sh`（3.12.13 兼容 benchmark）
  - `run/parse_bench.py`（TPOT/floor）
  - `run/parse_itl_db.py`（每请求 ITL 中位数，本次关键指标）
  - `run/patch_embed_guard.py` / `run/vllm_c410_dspark_shape_guard.patch`
  - `run/profile_baseline_93e.sh`（native prolog profiler，未完成）
- 旧栈数据：`report/csv/glm5.3-flash演化记录.xlsx` 行 J/K；`best_version_20261201/BEST_VERSION.md`、`EXPECTED_RESULTS.md`
- PR 打包：`git_commit/qmlap_decode_only/`（README、patch/0002、files-main-6b4d41666、op/、run/、SHA256SUMS）

---

## 6. 待办/未闭环

1. **native `cann_ops_transformer.mla_prolog` kernel 时间**：profiled run 已停止，未拿到；这决定 latest-main 的 0.4 ms 是“QMLAP 比 native 快”还是“native 本来就这么快、0.4 ms 来自其他差异”。
2. **NZ 权重接入**：可再找回约 0.08 ms/step；当前接入是 ND。
3. **prefix-cache 0%**：latest-main 栈上 benchmark prefix 命中率为 0（旧栈 72.9%），原因未查；它不影响 ITL 中位数结论，但让 `ITL avg`/TPOT 不可用。
4. **重复实验**：本次每臂 1 次；ITL 中位数的 64 请求统计很强（t=−8.6），但跨 session 复验仍建议再做 1–2 组 R1/Q1/R2。
