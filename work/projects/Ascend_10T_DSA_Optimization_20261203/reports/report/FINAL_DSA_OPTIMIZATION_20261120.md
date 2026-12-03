# GLM-5.3-Flash 10T DSA 算子接入最终对照（2026-11-20）

## 1. 基线（cases 参考栈）

- 口径：EP16/DP16、TP1、spec7、MBT512、input 262132/output 1024、
  concurrency 64、prefix_cache、dummy 权重；
- DSA 41 项窗口：988 个；**515.80 µs/层**（中位数 516.02，
  p10/p90 511.84/519.47）；19 层均值 **9.800 ms**；
- 与 PPT 516.56 µs / 9.81 ms 基本一致（−0.15%）。

## 2. 纯算子

| 版本 | 41 项均值 | 中位数 | 目标算子 | 结论 |
|---|---:|---:|---:|---|
| KQSFAV full vendor（27 op，`f7ae7947…`） | 532.41（+3.22%） | — | KQSFAV 101.96（+20.5%） | **回退，排除** |
| PKI `pki_opt`（`99527e39…`） | 509.26（−1.27%） | 514.70 | PKI 129.12（−3.7%） | 小幅/中性；不同节点对，不能纯归因 |
| KeyPool token_kv（`kp_tokenkv_transformer`） | 511.31（−0.87%） | 516.86（+0.84） | KeyPool 23.92（−29.6%，block 6/12） | 单算子真实收益；层中位数未改善 |

- PKI 结果来自 `.118/.188`，基线来自 `.118/.192`；HcPre/RmsNorm 也同向
  变快约 0.5%，所以 −1.27% 不是纯 PKI。
- KeyPool tokenkv 双输出 `pooled_key + token_kv` 已生效；但 41 项窗口
  仍为 41，尾部 re-projection 在这段 trace 中没有被消掉，层收益被
  KQSFAV/session 漂移抵消。

## 3. All-on（pki_opt + KeyPool tokenkv）— 同 pair 最终结果

早期跨 pair 的 `516.83 vs 515.80（+0.20%）` **作废**：同 pair reference
实际是 538 µs，跨 pair 有约 4% 漂移。

同 `.122/.184`、连续 R1/R2/ALLON：

| arm | 41 项 median | 41 项 mean | KeyPool | PKI | KQSFAV |
|---|---:|---:|---:|---:|---:|
| R1 reference | 538.096 | 537.156 | 34.87 | 136.68 | 85.78 |
| R2 reference | 538.653 | 538.656 | 34.71 | 137.98 | 86.13 |
| **ALLON** | **514.420** | **514.277** | **23.36** | 137.54 | 85.69 |

- **ALLON 相对参考中位数 −23.95 µs（−4.45%）**，均值 −4.39%；
- 19 层：10.220 → **9.771 ms（−0.449 ms）**；
- 收益来源：KeyPool 34.79→23.36（−11.43），并且每层 MatMul
  4.0→2.0（tokenkv 消掉 2 个 tail re-projection MatMul）；
- PKI 在这套组合里中性（+0.21），没有单独收益；KQSFAV 用 reference；
- 结论：**all-on 是真实正收益**；最终保留 KeyPool tokenkv，KQSFAV
  reference，PKI 可保留但不计收益。
- 证据：`stack/results/phase3_allon_samepair/`。

## 4. quant_mla_prolog（融合算子）

- 状态：算子级已验证，**未进 E2E**；
- 算子级：31.86 µs（64-block）/32.33 µs（22820-block） vs 同 device
  11-kernel 基线 66.51 µs，2.06–2.11x；
- 配置：GLM NoPE（dim 6144/q_lora 2048/kv_lora 512/N64/Dn256/Dr0）
  完全匹配；
- 唯一缺口：QR 输出是 E4M3+E8M0，索引器侧是否直接接受该量化 QR
  还需模型侧验证；适配代码已加（env `DSA_USE_QMLAP=1`），但
  weight/scale 映射未在 E2E 验证，未纳入最终数。

## 5. 算子 case

- `ops/cases/kv_quant_sparse_flash_attention_vllm/dp0_call0.pt`：
  q[8,64,512]、KV[22890,128,1,528]、indices[8,1,2051]；prefix warmup；
- `ops/cases/kv_quant_sparse_flash_attention_vllm_4req/dp0_call0.pt`：
  **q[32,64,512]、KV[22890,128,1,528]、block_table[4,2100]、
  indices[32,1,2051]、seq[4]**；steady 4 req/DP，参考 KQSFAV；
- `ops/cases/key_pool/dp0_call0.pt`、`pool_key_indexer/dp0_call0.pt`；
- 均带 `meta.json`（shape/dtype/scale_value/sparse/tile/quant modes/layout）。

## 6. KQSFAV paired E2E A/B（已完成）

同一 `.122/.184`，4-req decode，R1 → O1 → R2：

| arm | KQSFAV median | scalar | MTE2 | 41 项 median |
|---|---:|---:|---:|---:|
| R1 reference | 85.862 µs | 14.46 | 0.530 | 538.096 |
| O1 full vendor `f7ae7947` | **108.186 µs（+26.0%）** | 14.807 | 0.515 | 561.122 |
| R2 reference | 86.156 µs | 14.36 | 0.527 | 538.653 |

- R1/R2 重复性 0.34%，O1 回退 22.3 µs 是真实的，不是节点/session 漂移；
- O1 的 MTE2 反而略低、scalar 略高，回退不在 MTE2；
- peer 的 23-op/tiling `cfd8add6` 本地 replay（52.15/51.05 µs）是另一个
  构建，不能和本 A/B 的 27-op `f7ae7947` 混算；若要在 E2E 复现，需要把
  23-op 包作为单独 arm 再测。
- 证据：`stack/results/phase_kqsfa_ab/README.md`。

## 7. 后续

1. KQSFAV 已钉死：`f7ae7947` full vendor 不进 all-on。
2. PKI+KeyPool 若要合并，先做单 vendor/单 overlay，移除 overlay 对
   PoolKeyIndexer 的遮蔽，再做同 pair 四臂 A/B；不要继续两个包叠路径。
3. quant_mla_prolog 先做真实 prolog 输入的离线精度/scale 映射，再考虑 E2E。

## 7. 节点

- 本轮结束已清理 `.122`/`.188`，8 卡均空；
- 当前 `.118`/`.114`/`.192` 被外部作业占用，`.184` 有外部 1 卡占用；
- 所有启动脚本/结果：
  `network/stack/results/phase2_pki/`、
  `phase3_keypool_tokenkv/`、`phase3_allon/`、`ops/cases/`。
