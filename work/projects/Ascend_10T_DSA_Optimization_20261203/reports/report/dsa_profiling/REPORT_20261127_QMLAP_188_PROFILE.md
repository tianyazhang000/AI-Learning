# QMLAP .188 第二轮：profiler 证据（2026-11-27）

> 目的：解释 1127_0936 Q1(prewarm) 为什么在 .188 仍比 R1 慢 4.5%，并据此选下一候选。
> 口径：eager、EP8、dummy、同负载；这是 host 归因，不是主模型验收。

## 1. 上一候选结果（.188）

| 臂 | TPOT avg | TPOT P90 | TTFT avg | output tok/s | ITL >5 s |
|---|---:|---:|---:|---:|---:|
| R1 1127_0946 | 304.3 ms | 308.7 | 7624.4 | 92.99 | 0 |
| Q1 1127_0936（prewarm） | 318.1 ms | 321.9 | 7720.8 | 89.18 | 0 |
| Q1 vs R1 | **+4.5%** | +4.3% | +1.3% | **−4.1%** | 0 |

长尾已修好，但 bulk 仍在；因此进入 profiler 归因。

## 2. Focused profiler（1127_1330_Q1_focusprof）

3 秒 steady decode，8 DP；dp0 共 10 个 decode step，190 次 `quant_mla_prolog`
（19 DSA 层 × 10 step）。

### 2.1 顶层 host 时间

`operator_details.csv`（dp0，3 s）：

| 算子 | 调用数 | Host total | 每次 host |
|---|---:|---:|---:|
| `vllm::mla_forward` | 190 | 665.0 ms | **3500 µs** |
| `cannbotdsl_quant_mla_prolog::quant_mla_prolog` | 190 | 324.9 ms | **1710 µs**（self 1541 µs） |
| `npu::npu_dynamic_mx_quant` | 5050 | 211.1 ms | 41.8 µs |
| `empty_tensor` | 85590 | 206.8 ms | 2.4 µs |
| `npu::npu_quant_matmul` | 4300 | 104.6 ms | 24.3 µs |

基线 R1 的同一 profiler 全量 trace（同机、同负载）中：

| 算子 | 调用数 | Host total | 每次 host |
|---|---:|---:|---:|
| `vllm::mla_forward` | 12464 | 25.93 s | **2081 µs** |

**Q1 的 `vllm::mla_forward` 比基线每次多约 1.42 ms**；19 层放大后约
**+27 ms/step** 的 host 时间，和 Q1 相对 R1 的 TPOT +13.8 ms 同向且量级一致
（部分被 device/通信重叠吸收）。

### 2.2 QMLAP 是 launch-bound

`api_statistic.csv`（dp0，3 s）：

- `aclrtLaunchKernelWithHostArgs`：57,070 次，125.6 ms；
- `launch` node：64,010 次，319.5 ms；
- 57,070 / 190 ≈ **300 次 kernel launch / 每次 QMLAP 调用**。

QMLAP 融合 kernel 在 device 侧很快，但 host 侧每次要发约 300 个 sub-kernel；
`quant_mla_prolog` 的 host self 1541 µs 主要就是这些 launch。基线 prolog 的
host 成本明显更低，所以 QMLAP 在 decode T=32 下被 host launch 反超。

### 2.3 次要项

- `empty_tensor` 85,590 次/3 s，206.8 ms；QMLAP 每次调用会分配多个
  workspace，但它不是主因（约 <1 ms/step 量级）。
- `npu_dynamic_mx_quant` 41.8 µs/次，QMLAP 路径每层一次，19 层约 0.8 ms/step。
- 长尾为 0；本次不是重编译问题。

## 3. 候选选择

按证据，下一候选应优先消除 **QMLAP 的 host launch 开销**，而不是继续改
Python 小算子或 workspace：

1. **首选：AOT native T=32**。用 `cannbotdsl.aot.build` 为实际 T=32、NZ 权重
   生成 5 个 native variant，运行时 `CANNBOTDSL_NATIVE_BINARY_MODE=prefer`，
   由 native provider 替代逐 sub-kernel 的 DSL host 路径。已构建到
   `source/_native`（manifest target=dav-3510，5 variants），待 Qfix 实测。
2. 若 native 只降低单次 launch 成本、不降低 launch 数，仍不够：下一步考虑
   `torch.compile(..., backend="npugraph_ex")` 或 decode graph，把 ~300 次
   launch 捕获成图；这也解释了为什么 eager 下 QMLAP 主体收益无法兑现。
3. workspace 缓存/`_program_parameters` 缓存只能争取 <1–2 ms/step，优先级低。

## 4. 证据路径

- Q1 focus：`network/stack/results/ep8_188_20261126/1127_1330_Q1_focusprof/`
  - `operator_details.csv`、`api_statistic.csv`、`kernel_details.csv`
- Q1 上一候选：`1127_0936_Q1_eager/`
- R1 基线：`1127_0946_R1_eager/`；R1 profiler trace：
  `1126_2135_R1_profile/.../trace_view.json`
- 代码：`network/framework/vllm-ascend/vllm_ascend/attention/sfa_v1.py`
- 算子：`optimize/final_ops/quant_mla_prolog/source/quant_mla_prolog.py`
