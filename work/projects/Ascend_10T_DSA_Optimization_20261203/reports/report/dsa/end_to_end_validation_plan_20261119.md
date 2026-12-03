# 优化/融合算子如何加入整网验证收益（2026-11-19）

目标：把已经做过的算子级优化（KQSFAV、KeyPool、PoolKeyIndexer）和融合算子
（quant_mla_prolog）放进完整 GLM-10T 运行路径，回答两个问题：
1. 功能/精度是否与 baseline 等价；
2. 端到端性能收益是多少，且收益能否归因到目标算子。

原则：**算子级收益 ≠ 整网收益**。整网必须用同一模型、同一 workload、
同一并行配置、同一 session 做配对 A/B，并用 profiler 把收益拆回 DSA 层和
具体算子。

---

## 1. 先固定"整网"口径

| 维度 | 要求 |
|---|---|
| 模型 | 与 DP0 trace 相同的 GLM-10T 配置（EP16、19 层 DSA、MTP、KPool/Indexer 路径） |
| 并行 | 相同 EP/TP/DP、相同 rank 数、相同 device 拓扑 |
| workload | 相同 prompt/输入集、相同 decode 步数、相同 batch/seq（trace 是 4 请求 × 8 token/rank，32 token/rank） |
| 环境 | 同一 CANN/vllm-ascend/DSL 版本；同一驱动/时钟；机器空闲（之前出现过每卡都有另一个作业） |
| 测量 | 同一 session 内 baseline/candidate 交替；至少 3 轮；报告 min/p10/median |
| 图模式 | 生产用 ACL graph 就必须在 graph 模式下测；首次 AOT/JIT 编译不计入 |

指标分三层：

| 层 | 指标 | 用途 |
|---|---|---|
| 整网 | forward 时延（ms）、tokens/s、TTFT/TPOT（serving） | 最终收益 |
| DSA 层 | 41 项窗口之和（µs/层）、19 层合计 | 归因到 DSA |
| 算子 | 各 kernel Duration、launch 数、pipe | 验证目标算子确实生效 |

本项目的基线参考：DP0 trace 41 项 **516.56 µs/层**、19 层约 9.81 ms、
端到端 **45.402 ms**（PPT 口径）。注意 trace 采集环境与本机有差异
（同算子可能有 1.25x 左右差别），**整网 A/B 必须同 session 配对**。

---

## 2. 不同类型的算子怎么"加入整网"

### 2.1 CANN custom OPP vendor（KeyPool、PoolKeyIndexer）

1. 用 `final_ops/key_pool` / `final_ops/pool_key_indexer` 的 `install.sh`
   把 vendor 装到目标路径（或 `ASCEND_CUSTOM_OPP_PATH`）。
2. 确认运行时确实选中该 vendor（不是 CANN 内置版）：
   - profiler 里 kernel 名/哈希、Block Num 符合预期；
   - KeyPool 6 核：Block Num 6 / Mix 12；
   - PoolKeyIndexer：`PoolKeyIndexer_5f3cfd…`（3437a42c），u32 变体对应
     另一个 kernel 哈希。
3. **PKI 版本核对（2026-11-19 修正 + 实测）**：cases 的 vendor 源码是
   `8011a1cd`，加载的 kernel 是 `PoolKeyIndexer_5f3cfd…o`，SHA
   `bf50abe3…`（见 cases 的 `loading_proof.json`）；`final_ops` 的
   `3437a42c` 是另一个 build，kernel 名相同但字节不同。**已做 paired
   A/B（8 tokens，device 4）：cases 110.556 µs vs candidate 110.774 µs
   min（p10 111.327 vs 111.275），1.00×，同一输入下输出逐 bit 一致**
   （`final_ops/pool_key_indexer/evidence/ab_cases/`）。所以 3437a42c 不是
   剩余 E2E 收益；只有 compact 模式和不同精度/布局变体另计。

### 2.2 vllm-ascend csrc 算子（KvQuantSparseFlashAttentionVllm）

1. 用 `final_ops/kv_quant_sparse_flash_attention_vllm/build.sh` 在
   vllm-ascend 树里重编 custom OPP 包。
2. 用 `install.sh` 覆盖到 vllm-ascend 的 `_cann_ops_custom`。
3. 确认 SFA 路径实际调用优化版：profiler kernel 名 `864730…`、sha256
   与 final_ops artifact 一致；对比优化前后 AIV scalar 时间。
4. 注意 `_cann_ops_custom` 的 vendor 优先级/其他算子依赖（custom_transformer
   vendor 里还有别的算子）。

### 2.3 CANNBot-DSL 融合算子（quant_mla_prolog）

这是最重的一类，**不是装个 vendor 就完事**，需要模型侧接入：

1. **权重组织**：把 checkpoint 的 fused q_a/kv_a 拆成 WQA/WKVA + WQB
   + descale；WKB 保持 ND BF16；按 fused op 的 ND/NZ 布局加载。
2. **调用点**：替换 GLM-5.3 的 `_mla_prolog_single_stream`/
   `_mla_prolog_multistream`（或分支上的等价链），把 q/qr/cache 输出接到
   Indexer/KeyPool/SFA。
3. **QR 路径**：fused op 输出量化 QR；Indexer q 投影要么改量化输入
   （`indexer_prologue_qw` 或量化 matmul），要么用 BF16 权重版
   `mla_prolog_v4`。
4. **运行环境**：匹配的 CANNBot-DSL 0.8.0 dev；AOT 编译放在 graph capture
   之前；确认 ACL graph/stream 兼容。
5. **低风险替代**：先把 main 的 `npu_mla_prolog_v3`（C8 已支持）接到
   GLM-5.3 路径，验证 E2E；如果收益不够，再换 DSL 版。

### 2.4 模型侧融合（KeyPool tail、PKI 适配层、Indexer prolog）

这些不是"装 vendor"，而是改 vllm-ascend/python 调用方：
- KeyPool tail：扩展 KeyPool 输出 + 删除 Gather/2×MatMul/LN/2×Cast；
- PKI 适配层：Q quant/mask/pack/dummy/state gather 融合；
- Indexer prolog：`indexer_prologue_qw` 或量化 matmul。

每一类都要单独做"算子级精度 → layer 级 A/B → 模型级 A/B"。

---

## 3. 验证流程（每个算子/融合一次）

### Step 0：冻结 baseline
- 在目标环境跑当前版本，保存：
  - 整网 forward 时延、tokens/s；
  - profiler 41 项窗口（kernel 名、shape、Duration、pipe）；
  - 模型输出（topk indices/values、attention 输出、最终 logits）。
- 同一 session 内至少 3 轮 baseline，确认基线稳定。

### Step 1：算子在环（operator-level）
- 用冻结 case 做精度（CPU golden）和同 device 配对性能；
- 记录 kernel 名/hash、Block Num、pipe，确认是新算子；
- 门槛：精度 PASS + 目标 kernel 确实被调用。

### Step 2：layer-level A/B
- 在整网 profiler 里找 41 项窗口，逐项对比：
  - 目标算子 Duration 是否下降；
  - 相邻算子是否被拖慢（布局/融合可能转移成本）；
  - launch 数是否减少；
- 计算 DSA 层合计变化；至少 3 轮交替。

### Step 3：整网 A/B
- baseline/candidate 交替跑，同 session、同 device、空闲机器；
- 报告 min/p10/median（不要只报一次 mean）；
- 同时看 tokens/s、TTFT/TPOT（如果做 serving）；
- 如果整网收益小于 DSA 层收益，检查 stream overlap / 其他层是否掩盖。

### Step 4：精度与回归
- 模型级输出对比：topk 集合/顺序、attention、logits；
- 业务精度：跑团队已有的 eval（如 GSM8K/自建集）；
- 回归：目标算子之外的其他 op 不应变慢；无额外显存/编译问题。

### Step 5：独立复核
- 用 fresh verifier 重新解包/重跑精度和配对性能；
- 记录环境、命令、原始样本和产物 hash。

---

## 4. 本项目的推荐执行顺序

1. **P0：KeyPool（已完成）** —— 装 vendor，验证 Block 6，整网 A/B
   预计 ~16.4 µs/层 × 19 ≈ 0.31 ms。
2. **P0：KQSFAV（已完成）** —— 装 custom OPP，验证 kernel
   `864730…`，整网预计 ~23–26 µs/层 × 19 ≈ 0.44–0.49 ms。
3. **P0：PoolKeyIndexer** —— **已实测 cases vendor（8011a1cd/bf50abe3）vs
   `3437a42c`：1.00×（8-token，device 4，输出逐 bit 一致），u16/group-cache
   收益已在线上，不再有剩余增量**；只有 compact 模式（`sparse_indices_mode=1`，
   约 4 µs/层）和 u32 exact 变体需要单独评估。
4. **P1：quant_mla_prolog 融合** —— 先接 `npu_mla_prolog_v3` 做低风险
   E2E；再评估 DSL 版。算子级 2.06–2.11x，DSA 层预计 34–43 µs/层，
   19 层 0.65–0.82 ms，端到端 1.4–1.8%（若不被 overlap 掩盖）。
5. **P1：KeyPool tail / PKI 适配层 / Indexer prolog** —— 模型侧融合，
   按 Step 1–5 逐个做。

---

## 5. 容易踩的坑

- **不要把不同 session/device 的绝对耗时混进一个加速比**。本机已经观察到
  6–7% 的 session 漂移；trace 与本机也有环境差。
- **机器必须空闲**。之前每张卡都有另一个 python 作业，median/mean 被污染。
- **首次编译不算**。DSL/AOT、JIT、graph capture 的首次开销要排除。
- **graph 模式**。生产用 ACL graph 就必须在 graph 下测；eager 收益不代表
  graph 收益。
- **overlap 会掩盖收益**。多流/多核 overlap 下，单个算子变快不一定等比例
  反映到整网；要同时看 DSA 层和整网。
- **精度不是只看 tensor 误差**。topk 边界翻转、indexer 权重 BF16 化等
  可能改变模型输出；要按模型验收口径。
- **不要重复优化已部署版本**。PKI 的 3437a42c 已在 cases 里；先确认
  kernel 哈希再决定是否值得做。
- **融合不是越大越好**。mega-kernel 会带来 graph/stream/workspace 风险；
  先做可独立验证的单算子融合。

---

## 6. 目标集群执行入口（2026-11-19 更新）

新集群（用户提供的 `141.62.17.x` 节点）的完整准备与启动步骤见
`../../network/RUNBOOK_E2E.md`，要点：

- 管理网 `141.62.17.x`（`enp35s0f2`）走 DP RPC/API；数据网
  `172.27.17.x`（`data0.3001`）走 HCCL/GLOO；启动器已把
  `LOCAL_IP/NODE0_IP` 与 `HCCL_IF_IP/NIC_NAME` 分开。
- `network/venv-e2e` 已验证（vllm 0.33.0 + vllm-ascend `80eef2f` +
  torch/torch_npu/triton + `ais_bench`），`benchmark.sh` preflight 通过。
- cases 启动器固定 `ASCEND_CUSTOM_OPP_PATH = FLA : PKI`；
  KeyPool 6 核通过 `KEYPOOL_OPP_VENDOR` 叠加；KQSFAV 覆盖
  `framework/vllm-ascend/.../_cann_ops_custom` 前先备份、跑完恢复。
- 当前容器没有 ssh 客户端/密钥，node0/node1 需在两台节点各自启动；
  当前主机 `.184` 的 8 卡有其他容器进程，不要用于最终计时。

## 7. 一页检查表

```
[ ] baseline：同 session 3 轮 + 41 项 profiler + 模型输出
[ ] 算子产物：版本/哈希/杀 kernel 名/Block Num 确认
[ ] 算子精度：CPU golden PASS
[ ] layer A/B：目标 op 降、邻居 op 不升、launch 数降
[ ] 整网 A/B：交替 3 轮，min/p10/median，tokens/s
[ ] 模型精度：输出对比 + 业务 eval
[ ] 回归：无其他退化、无额外显存/编译
[ ] 独立复核：fresh verifier 重跑
[ ] 记录：环境、命令、原始样本、产物 hash、报告
```
