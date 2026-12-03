# KeyPool 尾部融合：从 triton-tail-v1 到 token_kv-v1（2026-11-21 更新）

| 项目 | 内容 |
|---|---|
| 初版 | 2026-11-19，`triton-tail-v1`（模块级融合） |
| 本次更新 | 2026-11-21，补充最终 `token_kv-v1` 实现与整网同 pair E2E 结果 |
| 目标 | 消除 `indexer_kpool.py::_forward_cann` tail 路径的重复投影（Gather + 2×MatMulV3 + LayerNormV4 + 2×Cast） |
| 最终方案 | KeyPool 算子扩展 `token_kv` 双输出 + core6 tiling + 模型 patch；不再依赖 Triton 融合 kernel |
| 算子状态 | 精度 PASS；独立复核 PASS（`final_ops/key_pool`，`token-kv-v1`） |
| 整网状态 | 同 pair E2E 已完成（41 项 **−4.45%**，19 层 **−0.449 ms**）；真实权重精度、serving A/B 未做 |

> 一句话：这个优化的本质不是“把 tail 的 6 个 op 融成一个 kernel”，而是
> **KeyPool 已经算过每个 token 的 K/G 投影，tail 却又用两个 GEMM 重算了一遍**；
> 让 KeyPool 直接把 raw K/G 作为 `token_kv` 输出，才能删掉重复计算。
> Triton v1 只融合了调度、没有删掉重复 GEMM，所以只省 3.14 µs；`token_kv-v1`
> 删掉两个 GEMM 后，算子维度和整网维度才拿到数量级更大的收益。

---

## 1. 优化点是什么

### 1.1 原路径：tail 在重复计算 KeyPool 已经算过的东西

KeyPool 算子的定义（`final_ops/key_pool/source/README.md`）是：对每个输入 token

```text
K = hiddenStates @ wk.T
G = hiddenStates @ gateWeight.T
K_norm = LayerNorm(K)              # 提供 normWeight/normBias 时
```

再按 `cmp_ratio` 分组，用 Gate + APE 权重把组内 K 池化成一个 pooled key，
并把未完成组的中间状态写入 `stateCache`。

但在 GLM 的 MTP rollback 场景，`_forward_cann` 的 tail 分支
（`retained_indices is not None`）为了拿回被回滚窗口的 key/gate，又做了一次：

```text
tail_hidden = Gather(hidden_states, retained_indices)
tail_key    = F.linear(tail_hidden, Wk).float()
tail_key    = LayerNorm(tail_key)          # 可选
tail_gate   = F.linear(tail_hidden, Wg).float()
# 再 Cast 到目标 dtype
```

即 trace 里的 6-op 链：

| op | trace µs/层 | 占比 |
|---|---:|---:|
| GatherV2 | 3.25 | 11.7% |
| MatMulV3 (key) | 8.23 | 29.6% |
| MatMulV3 (gate) | 6.59 | 23.7% |
| LayerNormV4 | 6.48 | 23.3% |
| 2× Cast | 3.24 | 11.7% |
| **合计（trace）** | **≈27.8** | 100% |
| harness kernel-only | **25.73** | — |

> 占比以 trace 27.8 为分母；harness 25.73 口径下两个 MatMul 约占 58%。

**两个 MatMul 占 14.8 µs（trace 的 ≈53%，harness 口径 ≈58%）**，而它们算的 K/G 投影在 KeyPool 内部
已经算过；tail 只是需要 `retained_indices` 对应的那几行。这就是优化的核心：
**重复计算**，不是 kernel 调度。

### 1.2 最终方案：KeyPool 直接输出 `token_kv`

`final_ops/key_pool` 的 `token-kv-v1` 做了三件事：

1. **KeyPool 新增输出 `token_kv`**，形状 `[T, 2D]`（TH）或 `[B,S,2D]`（BSH）：
   - `[0:D]` = raw（pre-LayerNorm）K 投影；
   - `[D:2D]` = raw（pre-APE）Gate 投影；
   - 都 round 到 hidden dtype，和模型侧 `F.linear` 的 BF16 输出对齐。
2. **模型 patch 替换 tail**（`integration/indexer_kpool_tokenkv.patch`）：
   - 用 `token_kv.index_select(0, retained_indices)` 取行；
   - **保留原有 FP32 LayerNorm**，数值路径与基线一致；
   - 不再做 `Gather + 2×F.linear`；
   - 如果算子返回单 tensor（旧版），patch 自动回退到原路径。
3. **core6 tiling**（`small-decode-core6-v1`，保留）：
   - `headDim==128 && tokenSize<=256` 时 `SMALL_INPUT_CORE_LIMIT 8→6`；
   - decode case 只有 32 行，32 核明显过配，6 核减少核间同步/launch 开销；
   - core6 kernel 16.368 µs；paired device-4 基线 30.79 µs → 16.37 µs（1.88x）；
     cases 32-core trace 35.055 µs 是跨环境参考（约 2.14x），两种口径不要混用。

### 1.3 为什么不是 Triton v1

`triton-tail-v1` 把 Gather + 2 个 MatMul + LayerNorm + Cast 融成 **1 个
Triton kernel**，但**仍然做同样的两个投影 GEMM**。所以：

- kernel-only 25.73 → 22.59 µs（1.14x，只省 3.14）；
- 省下的是 Gather/LN/Cast/6→1 的 launch 间隙；
- 2 个 MatMulV3（14.8 µs）原封不动，收益上限被锁死。

Triton v1 是“把 6 个 op 调度合成 1 个”，token_kv-v1 是“**删掉其中 2 个
最贵的 op 的计算**”。前者是量变，后者是结构性质变。

---

## 2. 算子维度为什么有收益

### 2.1 成本拆解：删掉的是最贵的部分

tail 的 trace 分项（合计 ≈27.8 µs；harness kernel-only 25.73）中：

| 组成 | µs/call | 最终 token_kv-v1 是否保留 |
|---|---:|---|
| Gather | 3.25 | 删除（改为 `index_select`，低成本） |
| MatMulV3 key | 8.23 | **删除**（KeyPool 内部已算） |
| MatMulV3 gate | 6.59 | **删除**（KeyPool 内部已算） |
| LayerNormV4 | 6.48 | **保留**（FP32，保证数值一致） |
| 2× Cast | 3.24 | **保留**（`.float()`/dtype 对齐） |
| **删除项合计** | **18.05** | Gather + 2×MatMul |
| `token_kv` 额外 store | **+1.58~1.75** | KeyPool 多写一份 raw K/G |
| **净节省/层** | **≈16.5** | 18.05 − 1.58 |

- **收益来源 1：删掉两个重复 GEMM**（14.8 µs，trace 的 ≈53%；harness 口径 ≈58%）。这是算子维度
  收益的大头；只要 KeyPool 不输出 per-token K/G，任何“融合”都绕不开这两次
  投影。
- **收益来源 2：core6 tiling**。小 decode shape 下 32 核过配；paired
  device-4 基线 30.79 µs → core6 16.37 µs（1.88x）；cases 32-core trace
  35.055 µs 是跨环境参考（约 2.14x），两种口径不要混用。
  它与 tail 融合正交，可以叠加。
- **收益来源 3：launch/同步减少**。tail 从 6 个 op 变成 `index_select` +
  LayerNorm + cast，KeyPool 的输出直接复用，host/launch 间隙下降。
- **代价**：KeyPool 多写 `token_kv`，+1.58~1.75 µs；相对 18.05 µs 的删除量
  仍然净正。

### 2.2 数值为什么能保持一致

- `token_kv` 写的是 **raw**（pre-LN）K/G，与模型侧 `F.linear` 的输出语义一致；
- tail 继续用原来的 FP32 LayerNorm，所以 key 的数值路径不变；
- 实测（aligned/unaligned 两个 case）：
  - `pooled_key` 和 `state_cache` **bit-exact** vs core6；
  - Gate **bit-exact** vs `F.linear`；
  - K 最多差 **1 个 BF16 ulp**（max_abs 3.9e-3，mean 9.5e-7）；
  - 独立非作者复核 PASS（`final_ops/key_pool/evidence/independent/`）。
- K 的 1 ulp 差异来自 KeyPool 内部 GEMM 的累加顺序；这也是唯一需要在模型级
  关注 topk 边界的地方。

### 2.3 算子级数字（注意口径不要混用）

| 口径 | baseline | token_kv-v1 | Δ |
|---|---:|---:|---:|
| KeyPool kernel（paired device-4） | 30.79 µs | 16.37 µs（core6）/ 17.95–18.114 µs（含 store） | **1.88x** / ≈1.70–1.72x |
| KeyPool cases trace（跨环境参考） | 35.055 µs（32-core） | 16.368 µs（core6）/ 17.95–18.114 µs | ≈2.14x / ≈1.94–1.95x |
| KeyPool 窗口（同 pair E2E，`.122/.184`） | 34.79 µs | **23.36 µs** | **−11.43（−32.9%）** |
| tail 的 Gather + 2×MatMul | 18.05 µs | 0（改为 `index_select`） | −18.05（trace 口径） |
| `token_kv` store | 0 | +1.58~1.75 µs | + |
| tail 净节省/层 | 25.73（harness）/ 27.8（trace） | ≈9.3 / ≈11.3（推算；LN/Cast/index_select 保留） | **≈−16.5** |

> kernel-only（17.95/18.114）和 E2E KeyPool 窗口（23.36）不是同一口径：
> 前者是纯 kernel profile，后者包含 torch extension/launch/模型调用上下文。
> 报告收益时以**同 pair E2E 的 −11.43** 为准；kernel-only 只用于说明
> core6/store 的物理来源。
>
> tail 残差 ≈9.3 按 `25.73 − 18.05 + 1.58` 推算（trace 口径 ≈11.3），
> 净节省 ≈16.5 按 `18.05 − 1.58` 推算；都不是直接测到的最终 tail 时间，
> 最终收益以 E2E 41 项的 −23.95 µs/层为准。

---

## 3. 整网维度为什么有收益

### 3.1 每层都有 tail，19 层累加

GLM-5.3-Flash 有 **19 层 DSA**，每层的 `indexer_kpool` 都有同一个 tail 分支。
tail 的 2 个 MatMul + Gather 是**每层固定成本**，不是偶发路径：

- 单层删除 2 个 MatMul（E2E 残差约 12.5 µs）+ KeyPool core6 窗口 −11.43 µs；
- 19 层累加 → 41 项窗口总量下降。

### 3.2 同 pair E2E 实测（`.122` + `.184`，同 session，R1→R2→ALLON）

| arm | 41 项 median µs | 41 项 mean µs | KeyPool µs | PKI µs | KQSFAV µs | MatMul/窗口 | windows |
|---|---:|---:|---:|---:|---:|---:|---:|
| R1 reference | 538.096 | 537.156 | 34.869 | 136.681 | 85.781 | 4.0 | 1026 |
| R2 reference | 538.653 | 538.656 | 34.712 | 137.980 | 86.128 | 4.0 | 969 |
| **ALLON**（pki_opt + tokenkv） | **514.420** | **514.277** | **23.357** | 137.536 | 85.692 | **2.0** | 969 |

- 41 项 median：538.37 → **514.42 µs（−23.95，−4.45%）**；
- 41 项 mean：537.91 → 514.28 µs（−4.39%）；
- 19 层合计：10.220 → **9.771 ms（−0.449 ms）**；
- **每层 MatMul 数：4 → 2**（正是 tail 的两个投影 GEMM 被删除）；
- KeyPool：34.79 → 23.36（−11.43）；PKI +0.21、KQSFAV −0.26，
  邻居算子没有反向变化。

### 3.3 收益为什么能落到整网

1. **删除的是每层必经路径**：tail 在 MTP rollback 场景每层都会走；不是
   prefill-only 或某个特殊分支。19 层 × 每层固定成本，直接进入 41 项窗口。
2. **收益可归因**：
   - KeyPool 窗口 −11.43 µs 是直接测到的；
   - MatMul/窗口 4→2 是直接数到的；
   - 41 项总 delta −23.95 在扣掉 KeyPool、PKI、KQSFAV 后，剩余约
     **−12.5 µs/层**，与两个 MatMul 的量级一致；
   - 其余算子没有系统性变慢（PKI/KQSFAV 都在噪声内）。
3. **不是跨 pair 假收益**：R1/R2 同 pair 参考 538.096/538.653（差 0.10%），
   重复性很好；ALLON 514.420；窗口数一致（969）。这是同 session 配对结果，
   不是“另一对节点 515.80 减本 pair 514.42”这种无效比较。

### 3.4 为什么整网收益不是“算子级收益 × 19”的简单相加

- E2E 的 KeyPool 窗口 −11.43 小于 paired kernel-only 的 core6 差
  （30.79→16.37，约 −14.4；cases trace 35.055→16.368 约 −18.7 是跨环境
  参考），因为 E2E 窗口含 extension/launch/上下文；不能拿 kernel-only
  直接乘 19。
- E2E 的 MatMul 删除约 −12.5/层，小于 trace 的 14.8，因为 trace 是旧环境/
  旧 shape，E2E 的实际 MatMul 时间不同；同样不能混算。
- 但两个**同 pair 实测**的量（KeyPool −11.43、MatMul 4→2）加起来正好解释
  41 项 −23.95；这是本文采用的归因方式。
- 全模型 e2e（45.402 ms）还包含 MoE/其他层，DSA 的 −0.449 ms 只对应
  **上限约 −0.99%**（0.449/45.402），且可能被 overlap 掩盖；没有 ALLON 的
  serving A/B，不能把它写成 e2e 百分比。

### 3.5 严格性说明

最终 ALLON 臂是 `pki_opt + KeyPool tokenkv`；没有做同 pair 的
`cases ↔ tokenkv-only` 四臂 A/B。因此：

- KeyPool 窗口 −11.43 和 MatMul 4→2 是直接证据；
- 41 项 −4.45% 是**组合收益**；
- 若要把“KeyPool tokenkv 单独贡献”写进正式对照表，建议补一臂同 pair 的
  `tokenkv-only`（PKI 在这套组合里中性，去掉它不影响方向）。

---

## 4. 最终交付与验证

| 项 | 内容 |
|---|---|
| 交付目录 | `optimize/final_ops/key_pool`（`token-kv-v1`） |
| vendor | `kp_tokenkv_transformer` |
| kernel | BF16 `KeyPool_a7ca8982…o` sha256 `b9314685…`；FP16 `KeyPool_dcb155be…o` sha256 `18e69803…` |
| tiling | `liboptiling.so` sha256 `8c48bb19…`（与 core6 相同） |
| token_kv 布局 | `[T,2D]`（TH）或 `[B,S,2D]`（BSH）；`[0:D]` raw K，`[D:2D]` raw Gate |
| 模型 patch | `integration/indexer_kpool_tokenkv.patch`；单 tensor 时回退旧路径 |
| E2E bundle | `optimize/key_pool/tokenkv_bundle/`（vendor + overlay + patch + installer） |
| 精度 | aligned/unaligned：pooled/state bit-exact；Gate bit-exact；K 1 BF16 ulp |
| 独立复核 | 算子级 PASS（fresh non-author，`evidence/independent/`）；**整网 E2E 未独立复核** |
| 整网性能 | 同 pair E2E：41 项 −4.45%，19 层 −0.449 ms |
| 未做 | 真实权重模型级精度/eval；ALLON serving A/B；完整回归；full-load 模板不写 token_kv |

---

## 5. 历史：triton-tail-v1（2026-11-19）

初版方案与数据保留如下，作为“为什么最终没有走 Triton”的记录：

| 口径 | baseline | Triton 融合 | 比值 |
|---|---:|---:|---:|
| kernel-only（profiler，5 次/call） | **25.73 µs** | **22.59 µs** | **1.139x**（省 3.14 µs/层） |
| device-event p10（run4，含 host/launch） | 86.39 µs | 57.49 µs | 1.50x |
| device-event min（run4） | 42.83 | 26.27 | 1.63x |
| device-event p10（run5 通用化后） | 82.11 | 67.58 | 1.215x |

- 精度（kernel vs PyTorch，`atol=1e-3, rtol=1e-2`）：key PASS（max_abs
  0.00876，max_sig_rel 0.22%）；gate PASS（max_abs 0.01523，0.28%）；
- 集成：`vllm_ascend/ops/triton/tail_key_gate.py` + `indexer_kpool.py` patch，
  fallback 到原路径；模块级 32 行验证 PASS；
- **为什么只快 1.14x**：两个 MatMulV3 占 14.8 µs（trace ≈53%；harness 口径 ≈58%），Triton 仍然要做；
  省下的只是 Gather/LN/Cast 和 6→1 的调度；
- 结论：Triton v1 是中间态；完整收益必须由 KeyPool 直接输出 per-token
  K/G（token_kv-v1）实现。Triton 版本保留为 fallback。

---

## 6. 证据路径

> 本报告位于 `report/dsa/key_pool_tail_fusion/2026-11-19_triton_v1/`，
> 下面的 `../../../../` 指向 `10t_inference/`。

| 内容 | 路径 |
|---|---|
| 最终算子交付 | `../../../../optimize/final_ops/key_pool/README.md`、`VERSION.json` |
| 精度/独立复核 | `../../../../optimize/final_ops/key_pool/evidence/` |
| 模型 patch | `../../../../optimize/final_ops/key_pool/integration/indexer_kpool_tokenkv.patch` |
| 同 pair ALLON | `../../../../network/stack/results/phase3_allon_samepair/{41op.md,summary.json}` |
| KeyPool tokenkv 单独 | `../../../../network/stack/results/phase3_keypool_tokenkv/{41op.md,summary.json}` |
| Triton v1 harness | `../../../../optimize/key_pool_tail_fusion/harness/`、`logs/` |
| Triton v1 patch | `../../../../optimize/key_pool_tail_fusion/integration/` |
| 原始 profile | `../../../../network/stack/prof/kqsfa_ab/{R1,R2,ALLON}/node0/dp0_*/ASCEND_PROFILER_OUTPUT/kernel_details.csv` |

---

## 7. 结论

- **优化点**：tail 为了 MTP rollback 重新计算 KeyPool 已经算过的 K/G 投影
  （2×MatMulV3 + Gather），本质是重复计算；不是“6 个 op 需要融合”。
- **算子维度收益**：
  - 删除 2 个 MatMul + Gather → 净省 ≈16.5 µs/层（扣除 token_kv store
    1.58–1.75）；
  - 叠加 core6 tiling（paired device-4 30.79 → 16.37 µs，1.88x；
    cases trace 35.055 → 16.368 µs 是跨环境参考）；
  - 同 pair E2E KeyPool 窗口 34.79 → 23.36 µs（−11.43）。
- **整网维度收益**：
  - 19 层 DSA 每层都有 tail；同 pair ALLON 41 项 **−4.45%**、
    19 层 **−0.449 ms**；MatMul/层 **4 → 2**；
  - 收益可归因到 KeyPool + 两个 tail MatMul；PKI/KQSFAV 在噪声内；
  - 全模型 e2e 上限约 **−1.0%**（0.449/45.402），未做 serving A/B，
    不能直接写成 e2e 百分比；
  - 严格归因仍缺同 pair 的 `tokenkv-only` 四臂 A/B。
