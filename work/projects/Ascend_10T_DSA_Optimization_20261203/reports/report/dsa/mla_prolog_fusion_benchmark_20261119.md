# `quant_mla_prolog` 融合算子实测（2026-11-19）

- 目的：把 CANNBot-DSL 里已有的融合 MLA prolog 拿过来，在 trace 同 shape 上
  测性能收益。
- 实现：`/mnt/share/y00882530/cannbotdsl-pr-20261103/cannbot-dsl/samples/quant_mla_prolog/quant_mla_prolog.py`
  （官方 `gitcode.com/cann/cannbot-dsl`，HEAD `34cc00f`），配套 dev DSL
  `/mnt/share/y00882530/pr-maintainer-20261114/dsl080`（0.8.0，含 `reinterpret`）。
- 任务目录：`optimize/fusion_mla_prolog/`（harness/results/logs）。

## 1. 测试 shape（与 trace #-29..-19 一致）

```
T=32, dim=6144, q_lora=2048, kv_lora=512, N=64, (Dn,Dr)=(256,0) NoPE
输入/权重 MXFP8 E4M3 + E8M0；qkv_quant_mode=1（KV nope FP8 group128，528 B slot）
cache_mode=PA_BSND, block_size=128, return_qr=True（Indexer q_c）
```

## 2. 结果

| 项 | 实测 |
|---|---:|
| 融合算子 kernel（64-block cache） | **31.51 µs**（min 31.39，Block 32 / Mix 64） |
| 融合算子 kernel（trace 的 22820-block cache） | **32.33 µs**（min 32.10） |
| 同 device 分解基线（11 个 kernel 之和） | **66.51 µs** |
| **同 session 加速比** | **2.06–2.11x** |
| trace 分解链（#-29..-19） | 83.27 µs |
| 对 trace 的跨环境比值 | 2.57–2.64x |
| 精度 | **PASS**（对 sample 自带 CPU golden；q/descale/qr/descale_qr/cache 全部判据通过） |

融合算子的 pipe（64-block）：`aic_mac 0.25, aic_mte2 0.58, aiv_scalar 0.11, aiv_vec 0.057`；
kernel 名 `QuantMlaPrologKernel`，一个 MIX kernel 完成 q_a+kv_a、RMSNorm、
MX 量化、q_b、W_KB 吸收、KV 归一化/block quant、528B 打包和 cache 原地写。

### 同 device 分解基线明细（66.51 µs/次）

| 算子 | 次数 | 每次中位 (µs) |
|---|---:|---:|
| QuantBatchMatmulV3（q_a+kv_a、q_b） | 2 | 13.60 |
| RmsNorm（q_c、kv） | 2 | 5.17 |
| TransposeBatchMatMul（W_KB 吸收） | 1 | 7.11 |
| Slice/contiguous（q_c、kv） | 2 | 2.56 |
| DynamicBlockQuant（KV） | 1 | 5.87 |
| DynamicMxQuant（q_c） | 1 | 4.15 |
| ConcatD（528B payload） | 1 | 3.20 |
| ScatterPaCache | 1 | 3.17 |

基线用 vllm-ascend 的 MXFP8 `npu_quant_matmul`（E8M0 scale、`group_sizes=[1,1,32]`）
和 `torch_npu.npu_transpose_batchmatmul` 重建，形状/量化模式与 trace 一致。
trace 的 83.27 µs 与本地 66.51 µs 的差是已知的采集/本地环境差（约 1.25x）。

## 3. 收益折算

- 同 session：66.5 → 32.3 µs，**每层省 ~34 µs**。
- 按 trace 环境折算：83.3 → ~40.5 µs，**每层省 ~43 µs**。
- DSA 19 层：**0.65–0.82 ms/forward**，端到端约 **1.4–1.8%**。
- 这只是 prolog 链；若再用现成 `rms_norm_dynamic_mx_quant` 融合输入
  RmsNorm+MxQuant（trace #-31/#-30，10.46 µs），还可再省 ~3–4 µs/层。

## 4. 结论与边界

- **融合实现已经存在且可用**：cannbot-dsl 的 `quant_mla_prolog` 在 trace 的
  精确配置（MXFP8 + C8 528B + (256,0) NoPE + q_lora 2048 + return_qr）下
  精度 PASS，同 device **2.06–2.11x**，无需新写 kernel。
- 边界：融合算子覆盖 #-29..-19（q_a/kv_a、norm、quant、q_b、W_KB 吸收、
  C8 cache），不含输入 RmsNorm+MxQuant、Indexer q 投影/head weights、KeyPool。
- 接入 vllm-ascend 需要：模型侧权重按 WQA/WQB/WKVA/WKB + descales 组织、
  替换调用点、图/stream 适配，以及 GLM-5.3 全量精度回归。本次是独立
  operator 级性能/精度验证，不等于端到端模型验证。
- 版本：官方 HEAD `34cc00f` 的 sample 与本机 dev DSL `dsl080`（0.8.0）匹配；
  `mla_prolog_v4`/`mega_mla` 在更新的 fork 克隆里，需对应更新的 DSL。
