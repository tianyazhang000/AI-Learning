# EP16 未完成实验与 8 卡执行方案（2026-11-21，未执行）

> 状态：**仅文档，未在任何节点上启动服务、压测或修改环境。**
> 主报告：`EP16_E2E_BEST_GAIN_20261121.md`
> 证据索引：`EP16_E2E_EVIDENCE_20261121.md`
>
> 2026-11-21 探测 `141.61.45.124` 时，发现 8 张卡处于驱动升级后的
> hot reset abort 状态（`npu-smi -8007`），因此没有做任何动作。
> 本文只记录 8 卡方案，等维护/升级结束后再确认是否执行。

---

## 1. 两个未完成实验

| # | 实验 | 11-20 晚状态 | 缺什么 |
|---|---|---|---|
| A | **KQSFAV pair-merge v1 的 E2E A/B**（PM1） | 服务起来但 0 个 POST，profile 目录为空 | 一次同 pair 的 R→O→R；41 项 + AIV scalar/MTE2 |
| B | **quant_mla_prolog 的 E2E**（QMLAP） | 被 guard 挡住；`P1` 也因缺 `AddRmsNormBias_*.o` 启动失败 | 接入验证 + 一次 R→Q→R；QR 路径/scale 映射 |

这两个都是 DSA-local 的算子/融合，**不依赖 MoE/通信/EP 规模**，因此 8 卡
（TP1×DP8×EP8）可以回答“接入是否成功、41 项 delta 方向、是否被 overlap
吃掉”；不能回答 EP16 的 e2e 绝对值和 PPT 百分比。

---

## 2. 为什么 8 卡够

前提配置：

| 维度 | EP16（PPT 口径） | EP8（8 卡） |
|---|---|---|
| 卡数 / 副本 | 16 | 8 |
| TP | 1 | 1 |
| EP / experts | 16 / 112 | 8 / 56 |
| experts/rank | 7 | 7 |
| req/rank | 4（并发 64） | 4（并发 32） |
| DSA Q shape | `[32,64,512]` | `[32,64,512]` |
| topk | 2048 | 2048 |

因此每 rank 的 DSA shape、KV cache 预算、MoE 每 rank 的 token 数都与 EP16
同构；同机 R→C→R 的 **delta** 可以外推方向。8 卡的 41 项绝对值不能和
516.56/538.37 比，也不能套 45.402 ms 的百分比。

---

## 3. EP8 配置与脚本改动

### 3.1 模型配置

- 以 `network/stack/model/configs/glm5.3-flash-10T-ep16-l78-w4a4c8-kda8`
  为基（该目录含 4.5 MB `quant_model_description.json` 和 tokenizer 链接）；
- 复制为 `glm5.3-flash-10T-ep8-l78-w4a4c8-kda8`；
- 只改 `text_config.n_routed_experts: 112 → 56`。
  **已逐字段对比**：EP16-l78-w4a4c8-kda8 与原生 EP8 的结构字段差异只有这一项；
  `mhc=True`、78 层、NoPE、q_lora 2048、kv_lora 512、N64 等都不变；
- `quant_model_description.json` 不变，experts 0–55 是 0–111 的子集。

### 3.2 启动脚本

基于 `network/stack/launch/poolkey_optimized_swa_20261113_114646/shared_off/node0.sh`：

- `--data-parallel-size 8`（原 16）
- `--data-parallel-size-local 8`（不变）
- 只起 node0，**不要 node1**；`NODE0_IP = 本机管理 IP`
- `MAX_NUM_SEQS=32`（4 req/rank × 8）
- `--max-num-batched-tokens 512`、spec7、prefix_cache、`FULL_DECODE_ONLY` 不变
- `VLLM_ENGINE_READY_TIMEOUT_S` 可保留，但不再等 node1

### 3.3 benchmark / watcher

- `benchmark.sh` 里 `stage=tp1_kda8` 的 `dp=16` → **8**；
- `--concurrency 64` → **32**；`--data_num 256` 可保留（请求总数）；
- profile watcher 仍等 **4 req/DP** 稳态 decode；只解析 DP0。

### 3.4 vendor / 环境

- **A 实验**：reference KQSFAV `325a0bec` vs pair-merge `39139077`；
  pair-merge vendor 在 `network/stack/pure_ops/kqsfa_pairmerge/vendors/custom_transformer`；
  `use_vendor.sh` 目前只有 `ref|opt`，需加 `pairmerge` 分支。
  注意：framework 当前 vendor 就是 pair-merge，跑 R 臂前先 `use_vendor.sh ref`。
- **B 实验**：`DSA_USE_QMLAP=1`；
  `PYTHONPATH=optimize/final_ops/quant_mla_prolog/source:/mnt/share/y00882530/pr-maintainer-20261114/dsl080`；
  DSL 0.8.0 dev 树已在 NFS；首次调用 AOT 约 8.7 s，不计入测量。
- 容器：k3 风格的 `--privileged --net host --shm-size 500g -v /mnt:/mnt`
  + `-v /usr/local/dcmi` / `driver` / `sbin` / `npu-smi`；
  **不要设 `ASCEND_VISIBLE_DEVICES`**（.124 的 ascend runtime hook 会失败）；
  容器内用 `ASCEND_RT_VISIBLE_DEVICES=0-7`。

---

## 4. 实验 A：KQSFAV pair-merge E2E

### 4.1 要证明什么

pair-merge v1 在真实 4req dump 冷缓存上：

| arm | Duration µs | AIV scalar | AIV MTE2 |
|---|---:|---:|---:|
| reference | 83.89 | 70.93 | 57.15 |
| pair-merge `39139077` | **68.22** | 45.97 | **44.03** |
| pair-merge 完整 vendor 冷回放 | 67.94 | 46.27 | 44.48 |

- 对 reference：MTE2 −13.1 µs（−23%）、kernel 1.23x；
- 输出与 reference/precompute **逐比特相同**；
- 但**没有 E2E 数据**；这是 11-20 晚 `PM1` 没跑完的部分。

### 4.2 执行

1. 8 卡空闲确认；起 EP8 cases 参考栈；
2. `use_vendor.sh ref`，R1：profile 4 req/DP 稳态；
3. `use_vendor.sh pairmerge`，O1：同一 workload；
4. 回到 ref，R2；
5. 采集：41 项 median/mean、KQSFAV Duration、AIV scalar/MTE2、
   kernel SHA、launch 数。

### 4.3 预期与判据

- 若整网 MTE2 从 ~81 回到 ~48–53 µs：KQSFAV 约 70–73 µs，
  相对 reference 86 µs 约 **1.18–1.23x**；41 项约 −2.8%~−3.3%；
- 若 E2E 的 MTE2 没有按冷缓存预期下降：说明整网还有额外 MTE2 放大，
  下一步应做“8 个 draft token 共享 anchor topk 的 K/V 复用”；
- 8 卡 delta 为正且稳定 → 才考虑 16 卡定稿；delta 小于同机噪声
  （约 0.3–0.5%）→ 不下结论；负收益 → 先查接入/成本转移。

---

## 5. 实验 B：quant_mla_prolog E2E

### 5.1 当前代码状态

- 11-20 18:27 的 probe 日志显示：
  `qt=AscendW8A8MXFP8DynamicLinearMethod`、`rope=0`、`has_indexer=True`、
  `wq_b_scale=False`，唯一原因是
  `PROLOG_V3 requires a quantized indexer query projection.`
- 19:26 的 `sfa_v1.py` 补丁已把这条 guard 对 `DSA_USE_QMLAP=1` 放开；
  当前代码还包含 BF16 indexer 的 QR 反量化 fallback；
- 因此启动时先看 probe：`reasons=[]` + `DSA_USE_QMLAP enabled: ...`
  才说明接上了。若仍报 `DSA_USE_QMLAP requires MXFP8 weights and NoPE`，
  先确认运行的是 `framework/vllm-ascend` 这份代码（venv 的 `.pth`），
  再查是否还有别的 guard。

### 5.2 执行

1. 起 EP8 cases 参考栈（reference KQSFAV、reference KeyPool）作为 R；
2. `DSA_USE_QMLAP=1` + DSL080 + `quant_mla_prolog` source 起 Q 臂；
3. 确认 profiler 里出现 `QuantMlaPrologKernel`（MIX），原 11-kernel
   MLA prolog 链消失；并确认 indexer 的 QR 路径没有报错；
4. 同 workload R→Q→R，采集 41 项和 DSA 层合计。

### 5.3 预期与风险

- 算子级：31.86/32.33 µs vs 66.51 µs 基线，2.06–2.11x；
- DSA 层预期 −34~−43 µs/层，19 层约 −0.65~−0.82 ms（EP16 口径外推）；
- 风险：QR 是 E4M3+E8M0，indexer `wq_b` 是 BF16 → 需要反量化；
  weight/scale 映射未在 E2E 验证；AOT/JIT 首次编译；graph capture 兼容性；
  dummy 权重只能做性能，不能做精度验收；
- 如果 QMLAP 路径仍被 guard/QR 卡住，低风险替代是先把 main 的
  `npu_mla_prolog_v3` 接到 GLM-5.3 路径。

---

## 6. 节点现场（2026-11-21 只读探测，未动作）

| 项 | 观察 |
|---|---|
| `141.61.45.124` | SSH 可达；hostname `motor-master`；8× **Ascend950DT**；384 CPU / 2.2TB |
| 驱动/固件 | 驱动 **25.6.0**、firmware **25.6.rc3**（比旧集群 25.1.rc3.1 更接近要求） |
| 共享盘 | `/mnt/share`、`/mnt/weight` 与旧集群同一 NFS；stack/model/vendor/harness/DSL080 全在 |
| 镜像 | `quay.io/ascend/vllm-ascend:nightly-main-a5`（`b6d694b7c62c`）本地已有 |
| venv | 容器内 `import vllm` = 0.33.0，指向 `framework/vllm`；QMLAP 补丁生效 |
| **阻塞** | 10:26 驱动升级触发 hot reset；日志 `user process exist, no hot reset` → `hot reset status: abort`；`npu-smi -8007`；device-plugin CrashLoop |
| 其他节点 | `motor-worker` 8×950DT 健康，但 8 卡被一个长期 vLLM 服务占满（93.9GB/卡，100% util） |

**结论**：8 卡方案本身可行，但当前 .124 的 NPU 处于 hotreset，不能跑；
等驱动升级/维护结束后，先 `npu-smi info` 确认 8 卡 OK 且空闲，再按 §4/§5 执行。
在此期间只做文档/脚本准备，不动机器。

---

## 7. 时间估算

| 阶段 | 预计 |
|---|---|
| 环境/容器/8 卡健康确认 | 0.5–1 h |
| EP8 配置 + 启动 + benchmark 脚本 | 1–2 h |
| 实验 A（pair-merge R→O→R） | 2–3 h |
| 实验 B（QMLAP 接入 + R→Q→R） | 4–8 h（含调试） |
| 若 QMLAP 需要改代码/QR 路径 | +0.5–1 天 |

> 以上是执行时间估算，不含等待节点维护的时间。
