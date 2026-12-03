# SparseFlashAttention（独立算子）— 尚未开始优化

| 项目 | 内容 |
|---|---|
| 日期 | 2026-11-18 |
| 算子 | `SparseFlashAttention`（独立 BF16/FP16 KV 稀疏 attention，不是 `KvQuantSparseFlashAttentionVllm`） |
| 状态 | **未开始优化**；无性能 baseline |
| 原因 | 用户提供的 16 rank profiling trace 中 `SparseFlashAttention` 调用次数为 **0**；只有 1121 次 `KvQuantSparseFlashAttentionVllm` |

## 为什么没有性能收益

- 没有原始 trace 的耗时、shape、topk、KV 布局，无法建立 baseline；
- 没有 baseline 就无法判断“优化后是否更快”，也无法做 A5Ops 的
  precision → performance → independent verification 闭环；
- 现有材料只有功能测试：
  - `vllm-ascend/tests/e2e/nightly/single_node/ops/singlecard_ops/test_sparse_flash_attention.py`
    （6 个 A5 边界 case，BF16，rope=64，KV=512，capacity=2048，CPU reference）；
  - `vllm-ascend/tests/e2e/pull_request/one_card/test_sfa_v1_precision.py`
    （caller 级 dense reference；11 个 batch spec，MTP 2/4/8 token，seq≤2048，heads=8）；
  - `ops-transformer` pytest assets（5 个 SFA 参数集 + CPU golden）；
- 这些是 correctness 证据，不是 performance case。

## 启动前需要用户提供

1. 真实 SFA trace/workload（模型/层、Q/KV shape、topk、KV 长度、layout、dtype、rope）；或
2. 明确授权用 KQSFAV 的 profile shape 但 KV 换成 BF16：
   Q `[32,64,512]` BF16，KV `[22820,128,1,512]` BF16，
   indices `[32,1,2051]`，block_table `[4,2100]`，TND/PA_BSND；
   这样可给出一个同构 performance baseline。

在拿到上述之一前，本节不声明任何优化点或性能收益。
