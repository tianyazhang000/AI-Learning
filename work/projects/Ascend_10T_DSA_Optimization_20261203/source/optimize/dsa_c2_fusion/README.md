# DSA C2 单层融合原型（QMLAP + indexer KPool cache 写入）

范围：只做 19 个 DSA 层，不做 C3/KDA，不改整网调度。

## 目标

- C2：把 indexer `key_pool` + `_write_keypool_caches` 的 K 路径并进 QMLAP。
- 单层验收：DSA 层窗口 ≥30–40 µs/layer；
- 19 层折算：0.76–0.87 ms/step（4 req/DP serving 稳态）。

## 当前接口缺口

QMLAP 当前只接收 MX 量化后的 `token_x` / `descale_x`：

```
quant_mla_prolog(x, wqa, wqb, wkva, wkb, descale_x, ..., kv_cache, cache_index)
```

indexer KPool 写 cache 需要 BF16 原始 `hidden_states`、`key_weight`、`gate_weight`、
KPool `state`、`pooled_slot` / `start_pos` / `cu_seqlens`、APE/norm 参数。
因此 C2 不能只是把 `key_pool` 调用搬进 QMLAP 的 Python wrapper；QMLAP 的
schema/实现需要增加可选输入输出：

- 输入：`hidden_states`（BF16）、`indexer_key_weight`、`indexer_gate_weight`、
  `keypool_state`、`keypool_state_table`、`keypool_start_offsets`、
  `pooled_slot_mapping`、`compress_ape`、`norm_weight/bias`、`cu_seqlens`；
- 原地：`indexer_pooled_cache`、`indexer_tail_cache`、`indexer_scale_cache`；
- 输出：保持现有 q/descale_q/qr/descale_qr 不变，避免影响 attention/indexer 后续路径。

## 第一步（当前）

1. 用冻结的 DSA decode case（`hidden [32,6144] BF16`，T=32）搭单层 harness；
2. 先测现有路径：QMLAP + `key_pool` + `_write_keypool_caches` 的 DSA 窗口；
3. 再把 KPool 写入路径以 **同一个自定义 op 边界** 组合，确认接口与 buffer 生命周期；
4. 先不写新 kernel，验证接口可行、cache 内容与 reference 一致；
5. 接口通过后，再把 key/gate 投影 + norm + cache 写入合并进 QMLAP kernel。

## 验收

- 单层输出与 reference：pooled cache / tail cache / main kv cache 全部 PASS；
- 单层窗口 ≥30–40 µs/layer，才进入整网；
- 整网只比较 4 req/DP serving 稳态与 E2E，不把方向性结果写成收益。
