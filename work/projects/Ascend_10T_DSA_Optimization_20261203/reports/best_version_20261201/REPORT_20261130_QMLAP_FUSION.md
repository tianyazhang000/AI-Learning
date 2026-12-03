# QMLAP / DSA 融合方案与收益报告

日期：2026-12-01  
机器：8 机旧集群节点 `141.62.17.180`（8× Ascend950DT）  
模型：GLM-5.3-Flash 10T dummy，EP8（TP1 × DP8 × EP8），78 层 = 59 KDA + 19 DSA，
spec7，MBT512，fp8 KV，prefix caching，force EPLB

> 正式基线是 **vLLM `FULL_DECODE_ONLY`（`EP8_GRAPH=1`）**，不是 eager。  
> 最优版本只把 QMLAP 用在**纯 decode**；prefill 和混合 batch 回退 baseline 原生路径。  
> 全 QMLAP 导致的 TPOT 57.9 ms、ITL 9.2 s 回退已经修复；但整网 E2E 仍在漂移内，
> 不能据此宣称正向收益。

## 1. 基线与最优版本

### 1.1 正式基线

```bash
EP8_GRAPH=1
VLLM_USE_AOT_COMPILE=0
KQSFA_VENDOR=ref
# 不启用 QMLAP / KeyPool token-kv / quadmerge
```

- `--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'`；
- DP8，T=32 decode，warmup 丢弃，measured 64 requests；
- 对应 env：`network/stack/results/ep8_qmlap_main_20261125/arm_env/graph_baseline.env`
  （A5 副本：`arm_env_a5/graph_baseline.env`）。

### 1.2 最优版本（FULL_DECODE_ONLY + QMLAP decode-only）

```bash
EP8_GRAPH=1
VLLM_USE_AOT_COMPILE=0
KQSFA_VENDOR=ref
DSA_USE_QMLAP=1
DSA_QMLAP_GRAPH=0          # 外层 FULL decode graph 已 capture，局部 graph 关闭
DSA_QMLAP_GRAPH_INDEXER=0
DSA_QMLAP_GRAPH_QUANT=0
DSA_QMLAP_DECODE_ONLY=1    # 只有纯 decode 用 QMLAP；prefill/mixed 走 native
# 不启用 quadmerge / KeyPool token-kv
```

- 对应 env：`arm_env/graph_qmlap.env`（A5 副本：`arm_env_a5/graph_qmlap.env`）；
- 结果目录：`FIXDQ4_Q1_Q1`（第一轮）、`FINAL_Q1_Q1`（干净复测）。

## 2. 融合方案具体怎么做

### 2.1 QMLAP 融合 MLA prolog

入口在 `vllm_ascend/attention/sfa_v1.py` 的
`_sfa_preprocess_prolog_v3_qmlap()`。

原来 MLA prolog 是 10+ 个碎片 op：

```
HcPre
→ RmsNorm
→ DynamicMxQuant
→ QuantBatchMatmul(q_a/q_b)
→ Slice/Contiguous
→ RmsNorm
→ DynamicBlockQuant
→ QuantBatchMatmul(kv_a)
→ Cat/Scatter/写 KV cache
→ q、qr 输出
```

QMLAP 把它们合成一个 CANNBot-DSL 算子 `quant_mla_prolog`：

1. **输入量化**  
   `torch_npu.npu_dynamic_mx_quant(hidden_states, dst_type=float8_e4m3fn)`  
   得到 `token_x`（FP8 E4M3）和 per-token MX scale `ds`；  
   `descale_x = ds.reshape(T, -1).view(torch.float8_e8m0fnu)`。

2. **QMLAP op 调用**  
   `self._qmlap_op(...)` 一次完成：
   - q_a/q_b 投影（`wq`）
   - kv_a 投影（`wd`/`wkv`）
   - q_a RMSNorm、kv_a RMSNorm（`norm_qa`/`norm_kva`）
   - RoPE（本模型 `rope_mode=0`，NoPE 路径）
   - MLA KV cache 原地写入（`kv_cache[0]` + `cache_index`）
   - q、qr（indexer query）输出  
   参数还包括权重 scale、`cache_mode=0`、`w_qr_quant_mode=1`、
   `qkv_quant_mode=1`、`return_qr=True`。

3. **输出**  
   `q, _descale_q, qr, descale_qr`；后续 indexer/attention 直接使用，
   不再做 Q/QR 的 BF16 反量化拼接。

op 级效果：

- fused prolog **31.5–31.9 µs** vs 同设备拆解 **66.51 µs**，约 **2.06–2.11×**；
- DSA 单层 41 op → 31 op，**516.106 → 481.871 µs/layer（−6.63%）**；
- 19 层约 **−0.650 ms/step**（每 forward step；本 benchmark 约 4.27 个
  emitted tokens/step，摊到每 token 约 −0.15 ms/token，即 TPOT 理论上限
  约 −0.46%）。

### 2.2 为什么 QMLAP 只在纯 decode 使用

`FULL_DECODE_ONLY` 只捕获纯 decode 的整网 graph；prefill 和
prefill+decode 混合 batch 仍以 eager/分段方式执行。QMLAP 单次调用约
300 个 host launch，19 层约 1.7 ms/layer；在 eager 的 prefill/mixed 中
会变成约 32 ms/token 的额外开销，实测表现为 TPOT 57.9 ms、ITL max 9.2 s。

因此最终版本加了 `DSA_QMLAP_DECODE_ONLY=1` 门控：

```python
# sfa_v1.py, _forward_impl
if (
    self.preprocess_type == PreprocessType.PROLOG_V3
    and getattr(self, "_qmlap_op", None) is not None
    and os.environ.get("DSA_QMLAP_DECODE_ONLY") == "1"
    and not (
        int(getattr(attn_metadata, "num_prefills", 1)) == 0
        and int(getattr(attn_metadata, "num_decode_tokens", 0)) > 0
    )
):
    fused_type = PreprocessType.NATIVE
```

- **纯 decode**（`num_prefills == 0 && num_decode_tokens > 0`）：
  走 QMLAP，被外层 FULL decode graph 捕获；
- **prefill / 混合 batch**：走 baseline 原生 prefill 路径；
- capture 阶段只会看到 decode 尺寸（T=8..256），不会出现 T=512 的
  prefill QMLAP 调用；
- 外层 graph capture 时，QMLAP 内部的局部 ACLGraph 会因
  `torch.npu.is_current_stream_capturing()` 为真而禁用，避免嵌套。

在本机 capture 日志中，32 个 decode size 全部 capture 成功；
每个新 T 的首次 QMLAP JIT 约 8 s，总 capture 约 **4m41s**，无报错。

### 2.3 NoPE 回退：native 路径 + NZ 权重

本模型 DSA 层是 NoPE（`qk_rope_head_dim == 0`）。prefill 回退不能使用
reference PROLOG_V3 的 `mla_prolog`：

- `mla_prolog` 要求 `weight_uk.size(1)` 为 128/192；
- 10T 模型这里是 **256**，会报
  `qk dim D (weight_uk.size(1)) must be one of 128/192, but the actual value is 256`。

最终回退到 baseline 的 **native prefill 路径**（`fused_qkv_a_proj` +
`exec_kv` + `_q_proj_and_k_up_proj`），与基线行为一致。

另一个必要修复：QMLAP 初始化会把 `fused_qkv_a_proj` / `q_proj` 标记为
`_fused_preprocess_managed`，量化方法因此跳过 FRACTAL_NZ 转换；native
回退若直接用 ND 权重，QMM 会比 baseline 的 NZ 布局慢（实测 TPOT 39.8 ms）。
最终在 QMLAP 自己的 NZ 权重拷贝完成后，对原始投影权重显式执行
`maybe_trans_nz()`，保证 native 回退与 baseline 同布局。

### 2.4 最终方案不包含的项

- `DSA_QMLAP_GRAPH=0`：不使用局部 QMLAP ACLGraph；
- `DSA_QMLAP_GRAPH_INDEXER=0`、`DSA_QMLAP_GRAPH_QUANT=0`；
- 不使用 quadmerge / KeyPool token-kv；
- 不把 QMLAP 用于 prefill / 混合 batch。

## 3. 性能数据

同一 benchmark：input 32768、output 256、64 requests、concurrency 32、DP8；
warmup 丢弃，measured 取 64 请求。基线 R1 与 Q2 均在同一节点 `.180`。
按用户要求，修复后只跑优化版本，没有重跑基线 R2，因此本轮基线漂移未单独量化。

| 指标 | 基线 R1 | Q2（FINAL，干净） | 变化（Q2 vs R1） |
|---|---:|---:|---:|
| TPOT avg (ms) | 33.4 | **33.1** | −0.3（−0.90%） |
| TPOT P90 (ms) | 111.6 | **109.6** | −2.0（−1.79%） |
| ITL avg (ms) | 141.8 | 141.7 | −0.1（−0.07%） |
| ITL max (ms) | 430.8 | 441.5 | +10.7（+2.48%） |
| TTFT avg (ms) | 5981.6 | **5950.6** | −31.0（−0.52%） |
| E2EL avg (ms) | 14487.7 | **14395.4** | −92.3（−0.64%） |
| Output tok/s | 479.96 | **483.71** | +3.76（+0.78%） |
| QPS | 1.8748 | **1.8895** | +0.0147（+0.78%） |
| >5 s ITL 次数 | 0 | 0 | 0 |

Q1（FIXDQ4）带诊断计数和 trace，只用于确认 capture 只包含 decode T=8..256、
measured 没有 QMLAP eager 调用增长；其 TPOT 32.6 ms 与 Q2 33.1 ms 一致，
说明结果可重复。主表只列基线 R1 和干净的 Q2。

**收益结论（不要过度解读）：**

- 全 QMLAP 的断图/回退已修复：TPOT 从 57.9 ms 回到 33.1 ms，
  ITL max 从 9166 ms 回到 441.5 ms，无 >5 s；
- Q2 的 TPOT/吞吐/E2EL 方向略好，但幅度只有 **0.5–0.9%**，
  远低于漂移量级；且 ITL max 反而高 +10.7 ms（+2.48%），
  本次也没有修复后的基线 R2，**不能判定为已验证的 E2E 正向收益**。

### 3.1 按 xlsx 口径（4 req/DP serving 稳态）

在同一节点 `.180` 上补测：标准 serving 稳态 **4 req/DP**
（`num_tokens=32`、`num_reqs=4`、`full_cudagraph=True`），
取稳态 decode step 的 target forward / drafter NPU event 计时，
得到 xlsx 同结构的四列：

| 指标 | 基线 R1 | 接入 QMLAP | 变化 |
|---|---:|---:|---:|
| 主模型 (ms/step) | 49.04 | **48.79** | −0.25（−0.51%） |
| 草稿模型 (ms/step) | 1.83 | 1.83 | 0.00 |
| Decode 衔接开销 (ms/step) | 1.14 | 1.15 | +0.01 |
| 完整 decode (ms/step) | **52.01** | **51.77** | **−0.24（−0.46%）** |

结论：**在 4 req/DP 的 serving 稳态口径下，QMLAP 完整 decode 省
0.24 ms/step（−0.46%）**，方向为正但幅度小于 1 req/DP 的 1.17%，
因为固定的 ~0.65 ms/step 算子收益被更大的 batch/衔接开销摊薄。
该收益在 32k prefill-heavy 的端到端 benchmark 中还会被进一步稀释，
所以 §3 的 E2E TPOT 差异仍在漂移内。

作为参考，xlsx 的 stage I 是 44.59 / 1.85 / 0.99 / 47.43 ms/step：
草稿模型基本一致（1.83 vs 1.85），衔接开销接近（1.14 vs 0.99），
主模型我们慢约 10%（49.04 vs 44.59），主要来自官方 stage I 的
CANN 9.3.0 + KeyPool/QSFA V2/MoE 等栈差异，而不是我们的版本更好。

## 4. 收益判断

- **算子/单层**：符合预期，QMLAP prolog 2.06–2.11×，DSA 单层 −6.63%
  （−34.2 µs/layer，19 层约 −0.65 ms/step）；
- **4 req/DP serving 稳态（xlsx 口径）**：实测主模型 49.04→48.79
  （−0.25 ms/step，−0.51%），完整 decode 52.01→51.77
  （−0.24 ms/step，−0.46%）；方向与 QMLAP 19 层 −0.65 ms/step
  的算子理论上限一致，但被 batch/衔接开销摊薄；
- **端到端 benchmark**：该 benchmark 是 32k 输入、256 输出的
  prefill-heavy 负载，纯 decode 占比很小；QMLAP 只在纯 decode 生效，
  §3 的 E2E TPOT 差异（−0.3 ms，−0.9%）仍在漂移内，不能算已验证；
- 结论：**回退已修复；4 req/DP serving 稳态有 ~0.46% 的真实收益；
  端到端收益被 prefill 稀释，需成对 R1/Q/R2 或 decode 占比更高的负载确认。**

## 5. 复现

- 8 机 runner：`network/stack/results/ep8_qmlap_main_20261125/run_main_arm_any.sh`
- 8 机 stage（R1→Q→R2）：`run_stage_any.sh`
- 正式基线 env：`arm_env/graph_baseline.env`
- 最优版本 env：`arm_env/graph_qmlap.env`
- 结果：
  - 基线：`FULLGRAPH_R1_R1`
  - 最优：`FIXDQ4_Q1_Q1`（带诊断计数）、`FINAL_Q1_Q1`（干净复测）
  - xlsx 口径：`ST_R1d_R1_steptime`（1 req/DP）、`ST_Q1_Q1_steptime`（1 req/DP）、
    `ST4_R1_R1_steptime`（4 req/DP 基线）、`ST4_Q1_Q1_steptime`（4 req/DP QMLAP）
  - 诊断失败臂：`FIXDQ_Q1_Q1`（NoPE `cos=None`）、`FIXDQ2_Q1_Q1`
    （`mla_prolog` D=256 不支持）、`FIXDQ3_Q1_Q1`（native ND 权重偏慢）
- xlsx 口径脚本：`run_step_timing_180.sh`、`send_decode_8.py`；
  计时埋点在 `vllm/v1/worker/gpu/async_utils.py` 和
  `vllm/v1/worker/gpu/model_runner.py`（`VLLM_STEP_TIMING=1`）。
