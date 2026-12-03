# EP16 整网验证：证据索引与复现（2026-11-21）

> 配套主报告：`EP16_E2E_BEST_GAIN_20261121.md`
> 未完成实验与 8 卡方案：`EP16_E2E_PENDING_8CARD_20261121.md`
>
> 本文只做两件事：把每个 phase 的结论/证据路径对齐；把复现所需的命令、
> 版本/哈希和已知数据质量问题列清楚。不包含新测量。

---

## 1. Phase 结果总览

> 路径均相对 `../../network/stack/results/`；原始 profile 在
> `../../network/stack/prof/`。`/mnt/share/t00893162/...` 与
> `/mnt/share/dsa_ops/...` 是两份镜像，内容一致。

| phase | 节点对 | 栈 / arm | 关键结果 | 结论 | 证据 |
|---|---|---|---|---|---|
| `phase1_baseline` | 未在 summary 记录 | A0 baseline（无 PKI/tokenkv） | 只有 profile，无 41 项汇总 | 仅作现场记录，未进入最终对照 | `phase1_baseline/watch_profile.jsonl` |
| `phase1_cases` | 据 `phase2_pki` 记录为 `.118/.192` | cases 参考栈 | 41 项 mean **515.80 µs**，median 516.02，19 层 **9.800 ms**；与 PPT 516.56/9.81 差 −0.15% | 参考栈基线；**不能与同 pair 538.37 相减** | `phase1_cases/summary.json`、`benchmark_summary.json` |
| `phase2_pure` | 未在 summary 记录 | KQSFAV fullchunk（早期 overlay） | KQSFAV fastpath E2E 回退；整包 overlay 破坏 KeyPool；PKI 首次尝试 OOM | 早期探索；以 `phase2_kqsfa_full` 为准 | `phase2_pure/CONCLUSION.md` |
| `phase2_kqsfa_full` | cases 栈同节点对（未记录） | 27-op full vendor，KQSFAV `f7ae7947…` | 41 项 515.80 → **532.41（+3.22%）**；KQSFAV 84.63 → **101.96（+20.5%）**；19 层 +0.316 ms | **回退，排除** | `phase2_kqsfa_full/CONCLUSION.md`、`41op_kqsfa_full.md` |
| `phase_kqsfa_ab` | `.122` + `.184` | R1 reference → O1 full vendor → R2 reference | KQSFAV 85.862 → **108.186** → 86.156；41 项 538.096 → 561.122 → 538.653；R1/R2 重复性 0.34% | O1 **+26.0%**，不是 session 漂移；**回退确认** | `phase_kqsfa_ab/README.md`、`summary.json` |
| `phase2_pki` | `.118` + `.188`（cases 基线 `.118` + `.192`） | cases + `pki_opt`（`99527e39…`） | 41 项 mean 515.80 → **509.26（−1.27%）**；PKI 134.07 → **129.12（−3.7%）**；19 层 9.800 → 9.676 ms；窗口 988 vs 703 | 跨 pair，HcPre/RmsNorm 也同向变快；**不能纯归因**，只记“小幅/中性” | `phase2_pki/CONCLUSION.md`、`41op_pki.md` |
| `phase3_keypool_tokenkv` | `.122` + `.118` | cases + `kp_tokenkv_transformer` + overlay + patch | 41 项 mean 515.80 → **511.31（−0.87%）**，median 516.02 → 516.86（+0.84）；KeyPool 33.99 → **23.92（−29.6%）**；KQSFAV 84.63 → 86.62；PKI 134.08 → 133.75；窗口 741 | KeyPool 单项真实；层中位数未改善；**无同 pair 基线**，不能单独作为层收益 | `phase3_keypool_tokenkv/41op.md`、`summary.json` |
| `phase3_allon` | `.122` + `.188` | `pki_opt` + KeyPool tokenkv | 41 项 515.80 → **516.83（+0.20%）**；KeyPool 33.99 → 23.73；PKI 134.08 → 138.26；KQSFAV 84.63 → 86.23 | **跨 pair，作废**；tokenkv overlay 可能遮蔽 pki_opt | `phase3_allon/41op.md`、`summary.json` |
| **`phase3_allon_samepair`** | **`.122` + `.184`** | **`pki_opt` + KeyPool tokenkv；reference KQSFAV** | **41 项 median 538.37 → 514.42（−4.45%）**；mean −4.39%；19 层 **10.220 → 9.771 ms（−0.449）**；KeyPool 34.79 → 23.36；MatMul 4 → 2；PKI 137.33 → 137.54；KQSFAV 85.96 → 85.69 | **当前唯一可信的整网最优收益** | `phase3_allon_samepair/41op.md`、`summary.json` |

---

## 2. 版本 / 哈希 / 身份核对

| 对象 | 版本 / 哈希 | 用途 |
|---|---|---|
| KQSFAV reference | `325a0becf72646ca14c9bb253f4978c35cdc000d61248afb2e857ea568f70d0e` | ALLON 的参考 KQSFAV |
| KQSFAV fullchunk | `f7ae7947…`（27-op full vendor） | 已被否的回退候选 |
| KQSFAV pair-merge | `39139077162bf04e41d670ae3ff09a2e2525e170105f49218f2a784b06beee81`；tiling `cfd8add6…` | 未做 E2E 的新候选 |
| PKI cases vendor | source `8011a1cd`；kernel `PoolKeyIndexer_5f3cfd…o`，SHA `bf50abe3…` | cases 参考栈 |
| PKI `final_ops` | `3437a42c`（与 cases 是不同构建） | 独立 A/B 1.00x，未再有增量 |
| PKI `pki_opt` | kernel `99527e39…` | ALLON 中的 PKI 臂（中性） |
| KeyPool tokenkv | `kp_tokenkv_transformer`；Block Num 6 / Mix 12；输出 `pooled_key[12,128]` + `token_kv[32,256]` | ALLON 的收益主体 |
| KeyPool core6（仅 tiling） | `SMALL_INPUT_CORE_LIMIT 8→6` | 不能 drop-in；最终用 tokenkv bundle |
| custom_transformer reference | HcPre `05addc75…`、HcPost `4508230c…`、KQSFAV `325a0bec…` | 参考 vendor 组成 |
| 容器镜像 | `quay.io/ascend/vllm-ascend:nightly-main-a5`，ID `b6d694b7c62c` | CANN 9.2.1 / Python 3.12.16 / torch 2.10.0+cpu / torch_npu 2.10.0.post7 |
| 框架 | vLLM `4ba787ec`（v0.33.0）；vllm-ascend `80eef2f` | venv-e2e 通过 `.pth` 指向 `framework/` |
| 旧集群驱动 | `25.1.rc3.1` | 16 卡结果采集环境；清单要求 25.6.rc3 |

---

## 3. 复现步骤

### 3.1 环境

```bash
# 容器内（旧集群 / 新 8 卡节点均适用）
source /mnt/share/dsa_ops/10t_inference/network/venv-e2e/bin/activate
python3 -c "import vllm; print(vllm.__version__, vllm.__file__)"
# 期望：0.33.0 .../network/framework/vllm/vllm/__init__.py

# 确认 KQSFAV 参考 vendor
sha256sum /mnt/share/dsa_ops/10t_inference/network/framework/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend950/kv_quant_sparse_flash_attention_vllm/KvQuantSparseFlashAttentionVllm_864730273c710e2b0c30576585c0e682.o
# 期望：325a0bec...
```

KQSFAV vendor 切换（reference / fullchunk）：

```bash
cd /mnt/share/dsa_ops/10t_inference/network/stack/launch/kqsfa_ab_20261120
./use_vendor.sh ref    # 恢复 325a0bec
./use_vendor.sh opt    # fullchunk f7ae7947（不要用于 ALLON）
```

> 当前 `use_vendor.sh` 只有 `ref|opt`，没有 pair-merge 分支；跑 pair-merge
> E2E 前需要补一个 `pairmerge` 分支指向
> `network/stack/pure_ops/kqsfa_pairmerge/vendors/custom_transformer`。

### 3.2 启动 ALLON

```bash
cd /mnt/share/dsa_ops/10t_inference/network/stack/launch/poolkey_optimized_swa_20261113_114646

# node0 = .122（API + DP0-7）
export POOLKEY_VENDOR=/mnt/share/dsa_ops/10t_inference/optimize/pool_key_indexer/build/install_pkgs/pki_opt/packages/vendors/pki_opt_transformer
export KEYPOOL_OPP_VENDOR=/mnt/share/dsa_ops/10t_inference/optimize/final_ops/key_pool/vendor/kp_tokenkv_transformer
export KEYPOOL_OVERLAY=/mnt/share/dsa_ops/10t_inference/network/stack/pure_ops/keypool_tokenkv/overlay/cann_ops_transformer_tokenkv
./launch.sh 0 --no-profile

# node1 = .184（headless DP8-15）
./launch.sh 1 --no-profile
```

> `.184` 作为 node1 是 `phase3_allon_samepair` 的实际用法；早期文档中的
> `.118` 是另一对节点。跑之前确认两台 8 卡都空闲，并复核 `npu-smi`。

### 3.3 压测 / profile

```bash
# serving 口径（concurrency 64, data_num 256, dp16）
cd /mnt/share/dsa_ops/10t_inference/network/stack/launch/poolkey_optimized_swa_20261113_114646
./shared_off/benchmark.sh

# profile 口径：去掉 --no-profile，采集 4 req/DP 稳态 decode
# watcher 脚本在 launch 目录（如 keypool_tokenkv_20261120/watch_profile.py）
```

### 3.4 结果分析

```bash
cd /mnt/share/dsa_ops/10t_inference/network/stack/results/phase_cases
# 41 项解析 / 对比
python3 parse41.py ...
python3 compare41.py ...
# KQSFAV 分列指标（务必取 AIV 列，见 §4.1）
python3 kqsfa_metrics.py ...
```

---

## 4. 已知数据质量问题 / 勘误

### 4.1 KQSFAV 的 MTE2 要读 AIV 列

- `kqsfa_metrics.py` 之前取 `aic_mte2_time(us)`（0.530 → 0.515），
  看起来“MTE2 略低”；
- gather 在 `aiv_mte2_time(us)`：R1 62.01 → O1 80.92（**+30.5%**），
  scalar 68.77 → 39.91；回退 85% 由 AIV MTE2 解释；
- 结论：full vendor 回退是 MTE2-bound，不是“MTE2 没涨”；脚本需修正。

### 4.2 跨 pair 不能相减

- 另一对节点的 cases 参考是 **515.80 µs**；`.122/.184` 同 pair 参考是
  **538.37 µs**，差约 4%；
- `phase3_allon` 的 `+0.20%` 是跨 pair 比较，**作废**；
- 只有 `phase3_allon_samepair` 的 `−4.45%` 有效。

### 4.3 窗口数与 session

- R1 1026 个窗口，R2/ALLON 969；多出的窗口来自预热段；
- 本机观测过 6–7% 的 session 漂移，所以必须同 session 交替；
- 首次 AOT/JIT/graph capture 不计入；profile 前等 4 req/DP 稳态。

### 4.4 精度不在本文范围

- 所有整网运行 `--load-format dummy`；
- 只验证性能/kernel 生效，不验证 topk、attention、logits、业务 eval；
- 精度验收需真实权重并去掉 dummy。

### 4.5 当前 framework vendor

- 截至 2026-11-21，framework 里的 KQSFAV 是 pair-merge `39139077…`；
- 复现本文 ALLON 前先 `use_vendor.sh ref` 恢复 `325a0bec`。

---

## 5. 附：已有 serving 压测（非 ALLON，不可配对）

| 运行 | 栈 | output tok/s | TTFT avg ms | TPOT avg ms | E2E s | qps |
|---|---|---:|---:|---:|---:|---:|
| `benchmark_baseline` | A0 baseline | 1250.1 | 9050.0 | 39.7 | 209.70 | 1.2208 |
| `phase1_cases/benchmark_run` | cases | 1441.5 | 12658.4 | 29.6 | 181.86 | 1.4077 |
| `benchmark_poolkey_shared_off` | cases（另一 session） | 1459.8 | 16396.9 | 25.4 | 179.57 | 1.4256 |

> 这三组来自不同 session/栈，**不能**当作 baseline↔cases 或 ALLON 的
> serving A/B；ALLON 没有 serving 级数据。仅作现场记录。

---

## 6. 证据目录结构速查

```
network/stack/results/
├── phase1_baseline/          # A0 baseline profile（无 41 项汇总）
├── phase1_cases/             # cases 参考栈 41 项 + serving
├── phase2_pure/              # 早期 KQSFAV overlay / PKI 探索
├── phase2_kqsfa_full/        # 27-op full vendor 复测（回退）
├── phase_kqsfa_ab/           # R1/O1/R2 paired A/B（回退确认）
├── phase2_pki/               # pki_opt 单独（跨 pair）
├── phase3_keypool_tokenkv/   # KeyPool tokenkv 单独（无同 pair 基线）
├── phase3_allon/             # 跨 pair all-on（作废）
└── phase3_allon_samepair/    # 最终同 pair all-on（−4.45%）
```
