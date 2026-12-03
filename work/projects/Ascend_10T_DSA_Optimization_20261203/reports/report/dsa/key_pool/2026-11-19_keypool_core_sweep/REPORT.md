# KeyPool 优化报告（Ascend950 小 shape decode）

| 项目 | 内容 |
|---|---|
| 日期 | 2026-11-19 |
| 算子 | `KeyPool`（hicann/ops-transformer，attention/key_pool） |
| 基线 | 用户提供的源码 `7c856cf6a`（`source/baseline`）；线上安装版 builtin |
| 目标平台 | Ascend950DT_9582，CANN 9.2.1，torch_npu 2.10.0，device 4 |
| 任务目录 | `optimize/key_pool/` |
| 状态 | 完成：6 核候选已验证（1.88x，bit-exact）；4 核与末轮屏障候选实测后拒绝 |

## 0. 结论

- **线上 KeyPool 的主要问题是 host tiling 仍按 32 核启动**：在
  32 核下每核只做 K=192，固定开销/全核 barrier 主导，kernel 中位 30.79 µs。
- 用户提供的源码 `7c856cf6a` 已带小 shape 核数上限（8 核），仅换用该源码
  即可到 **16.97 µs（1.81x）**；把上限调成 **6 核**后到 **16.37 µs
  （1.88x vs 安装版）**，输出与 CPU golden **bit-exact**，非对齐 state 路径
  也 PASS。
- 4 核（31.45 µs）和“末轮跳过 all-AIV 屏障”（16.55 µs）实测后均拒绝。
- 按 trace 35.055 µs/层折算，新 kernel 约 18.6 µs/层，19 层约省
  **0.31 ms/forward（~0.69% 端到端）**。
- 独立复核（fresh vendor/JIT，同 session 对照）实测 core6/安装版 =
  **2.03–2.04x**；绝对耗时随 session 有 6–7% 漂移，本报告采用保守的
  1.88x，且 8→6 核的增益在两个 session 内一致。

## 1. 选型与不重复说明

已完成的两个算子（`KvQuantSparseFlashAttentionVllm`、`PoolKeyIndexer`）不再触碰。
本报告优化 **KeyPool**：DP0 trace 中 35.06 µs/层、占 DSA 层 6.8%，pipe 画像为
cube util 96.9% 但 AIC MAC 0.01 —— 同步/固定开销主导，不是算力或带宽饱和；
ops 源码包与上游 pytest/golden 齐全，因此是下一项确定性最高的目标。

## 2. 冻结 case（与 trace 同形）

来源 `optimize/_prof_extract/dp0_20261114/kernel_details.csv` 的 KeyPool 行：

```
hidden_states  [32,6144] BF16      # 4 requests x 8 draft tokens, TH
wk / gate      [128,6144] BF16 / [128,6144] BF16
ape            [4,128] FLOAT
state_cache    [9,4,256] FLOAT     # in-place
cache_block_table [4,3] INT32      # [[1,5,5],[2,6,6],[3,7,7],[4,8,8]]
start_pos      [4] INT32           # 模型传 start % cmp_ratio：主 case 全 0，
                                   # 次 case 全 2（覆盖历史读 + 尾写入）
norm_weight/bias [128] FLOAT
cu_seqlens     [5] INT32 [0,8,16,24,32]
attrs          cmp_ratio=4, norm_eps=1e-6, rotary_mode=1
output         pooled_key [12,128] BF16（8 有效行）
```

参考实现直接用算子自带 `tests/pytest/key_pool_golden.py`（`enforce_model_dims=False`）；
判据与其 pytest 一致：`isclose(rtol=2^-7, atol=1e-4)` 且 ≥99.5% 有效元素。

## 3. 基线复核

| 来源 | kernel 中位 (µs) | Block/Mix | 精度 |
|---|---:|---|---|
| 安装版 builtin | 30.794 | 32 / 64 | bit-exact |
| 用户源码 `7c856cf6a`（自编译） | 16.970 | 8 / 16 | bit-exact |
| trace（线上环境） | 35.055 | 32 / 64 | — |

- 安装版在冻结 case 上复现了 trace 的形状、32 核和 pipe 画像（cube util 97.3%
  vs 96.9%，AIC MAC 0.011 vs 0.010），说明 case 有效；绝对差 30.79 vs 35.06
  是已知的 trace 环境差异。
- 用户源码自带 `SMALL_INPUT_CORE_LIMIT=8`（headDim=128 且 tokenSize<=256），
  仅此一项把 launch 从 32 核降到 8 核，**30.794 → 16.970 µs（1.81x）**。
  两个 vendor 的 kernel `.o` 相同（sha256 `befecf9b…`），差异只在 host tiling。

## 4. 候选与结果

统一在 device 4、同一冻结 case、profiler Level1 + PipeUtilization 下测量
（5 次采样中位；精度均为对齐主 case，4 核/6 核另做了非对齐次 case）。

| 版本 | 源码改动 | 核数 | kernel 中位 (µs) | vs 安装版 | 精度 |
|---|---|---:|---:|---:|---|
| 安装版 builtin | — | 32 | 30.794 | 1.00x | bit-exact |
| 源码基线 | 无 | 8 | 16.970 | 1.81x | bit-exact |
| **6 核** | `SMALL_INPUT_CORE_LIMIT=6` | 6 | **16.368** | **1.88x** | bit-exact |
| 4 核 | 上限 4 + 小 shape 强制 K split | 4 | 31.448 | 0.98x | bit-exact |
| 6 核 + 末轮屏障跳过 | 6 核 + `isLastLoop` 去掉 V1 all-AIV barrier | 6 | 16.553 | 1.86x | bit-exact |

### 4.1 机制

- 32 核时每核只算 K=192，固定开销和全核 barrier 占主导（AIC scalar 6.08 µs，
  AIV scalar 4.81 µs，wall 30.5 µs，而 MAC 仅 0.35 µs）。
- 8/6 核把 K 切成 8/6 份，每核 K=768/1024：加载量 442/589 KB，MAC 1.5/2.0 µs；
  barrier 参与者从 32/64 降到 8/16 或 6/12，wall 降到 ~16.4 µs。
- 4 核时每核 K=1536、权重加载 884 KB；AIC 的 MTE2 5.45 µs、MAC 3.17 µs、
  MTE1 3.57 µs，但 wall 31.1 µs —— cube 流水 stall 反而放大，因此拒绝。
- core 数曲线：32→30.79，8→16.97，6→16.37，4→31.45 µs；6 是实测最优。
- 末轮 V1 all-AIV 屏障跳过：6 核 16.553 vs 16.368 µs，**无收益**（噪声内
  略差）。说明各 AIV 完成时间接近、all-AIV 屏障不是主成本；拒绝该改动，
  保留更简单的 6 核版本。

**最终建议版本**：`source/candidate_core6`（仅把
`SMALL_INPUT_CORE_LIMIT` 从 8 改为 6），vendor `kp_core6`
（包 SHA-256 `fe8618ea…`，源码树 SHA-256 `2bac9159…`）。

## 5. 精度

- 对齐主 case：所有候选输出与 CPU golden **bit-exact**（valid max_abs 0.0）。
- 非对齐次 case（`start_pos=2`，触发历史 state 读 + 尾部分组写入）：输出
  bit-exact，state_cache 100% 在判据内，max_abs 4.77e-7（FP32 舍入）。
  说明 K split/核数变化不影响 state 语义。

## 5.1 独立复核（fresh non-author）

一个全新上下文的独立 verifier 用自行解压的 vendor + 全新 JIT 缓存重跑了全部检查：

| 检查 | 结果 |
|---|---|
| 源码 diff 仅 `SMALL_INPUT_CORE_LIMIT 8U→6U` | PASS |
| 包 SHA-256 `fe8618ea…` | PASS |
| BF16 kernel `.o` `befecf9b…`（与基线相同，tiling `.so` 不同） | PASS |
| 对齐精度 bit-exact、Block 6 / Mix 12 | PASS |
| 非对齐精度（state max_abs 4.768e-7，100% 在判据内） | PASS |
| 绝对 kernel 中位 | **未复现 16.368**：独立 session 为 15.23/15.30/15.34 µs（3 次） |

绝对耗时存在 6–7% 的 session 间漂移：同一独立 session 的 8 核对照为
15.750 µs（作者 16.970），安装版为 31.111/31.239 µs（作者 30.794）。
因此**同一 session 内的比值**才是有效口径：独立复核的 core6/安装版 =
**2.03–2.04x**，作者 session = 1.88x。两个 session 的 8→6 核增益一致
（1.037x vs 1.03x）。报告的 1.88x 是保守口径。

## 6. 收益折算

- 线上 trace 35.055 µs/层；按实测 1.88x 折算 → 约 18.6 µs/层，
  每层省 **~16.4 µs**；DSA 19 层约 **0.31 ms/forward**
  （按 45.402 ms 端到端约 **0.69%**）。
- 调用方还有一条更大的后续项：KeyPool 后的 tail 重投影链（Gather + 2×MatMul +
  LayerNorm + 2×Cast，27.8 µs/层），KeyPool 内部已经算过同样的 per-token
  K/Gate，扩展输出即可删掉；这属于签名/调用方改动，建议单独立项。

## 7. 部署方式

候选以自定义算子 vendor 交付（不改模型代码）：

```bash
# 直接安装到 CANN 自定义算子目录（需要写权限）
build/ops-base/build_out/cann-ops-transformer-kp_core6_linux-aarch64.run \
    --quiet --install-path=<目标目录>
# 或临时使用：source <vendor>/bin/set_env.bash 后启动 vLLM
source build/install_pkgs/kp_core6/vendors/kp_core6_transformer/bin/set_env.bash
```

注意 `ASCEND_CUSTOM_OPP_PATH` 需要把该 vendor 放在默认 builtin 之前；
vendor 内的 `op_tiling` 是本优化的 host tiling（6 核），kernel `.o` 与
基线相同。

## 8. 风险与适用边界

- 6 核上限只作用于 `headDim==128 && tokenSize<=256` 的小 decode；prefill 和
  大 batch 走原有 32 核路径，行为不变。
- K split 的 FP32 求和顺序与安装版不同，已在本 case 上验证 bit-exact；
  其他 shape 建议按同一判据回归。
- 末轮屏障跳过只影响最后一次循环（无 buffer 复用），多轮循环路径保持原样；
  数值不变。
- trace 与本机安装版的绝对差（35.06 vs 30.79）仍存在，收益折算按同一
  binary/环境的比值计算，部署后建议用真实 trace 复测。

## 9. 证据位置

```
optimize/key_pool/
  TASK.md                        frozen contract, bindings, build commands
  kernels_update.md              full trial journal
  optimization_search.jsonl      search DAG (5+ nodes)
  results/run_installed/         installed precision + device events
  results/profile_installed/     installed kernel profile
  results/run_base/              source-baseline precision
  results/profile_base/          source-baseline kernel profile
  results/run_core6/             core6 precision
  results/profile_core6/         core6 kernel profile
  results/run_core4/             core4 precision (rejected)
  results/profile_core4/         core4 kernel profile
  results/run_core6_barrier/     barrier candidate precision (rejected)
  results/profile_core6_barrier/ barrier candidate kernel profile
  results/run_core6_unaligned/   unaligned state-path precision
  source/baseline/               7c856cf6a source snapshot + manifest
  source/candidate_core6/        best candidate source
  build/install_pkgs/kp_core6/   built vendor package
  deliverable/                   package + source manifests + diff + README
```
