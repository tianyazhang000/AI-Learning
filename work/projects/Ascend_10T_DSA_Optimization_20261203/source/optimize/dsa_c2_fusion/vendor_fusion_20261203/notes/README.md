# DSA 层融合实验 — 2026-12-03（vendor 侧 + E2E 汇总）

本目录同步自 dsa_ops 工作树（`/mnt/share/dsa_ops/qmlap_work_20261130/`），
记录 2026-12-03 在 .114/.180 上完成的 DSA 层融合实验、构建配方与结论。

## 1. E2E 结果（全部同节点、同会话 A/B，1 req/DP floor + 4 req/DP benchmark）

### .180（2026-12-03 上午）

| 臂 | 内容 | acceptance median (p90) | TPOT | 吞吐 | floor min/p10 |
|---|---|---:|---:|---:|---:|
| R1B | 基线（FULL_DECODE_ONLY，无 QMLAP） | 5.4 (5.85) | 33.3 | 471.4 | 39.68 / 39.78 |
| QA6 | QMLAP | 4.34 (5.70) | 33.5 | 476.8 | 39.39 / 39.58 |
| KPTK | QMLAP + KeyPool token_kv（6 核版） | 5.06 (5.72) | 33.3 | 476.0 | 39.34 / 39.40 |

### .114（2026-12-03 下午，同窗口相邻）

| 臂 | 内容 | acceptance median (p90) | TPOT | 吞吐 | floor min/p10 |
|---|---|---:|---:|---:|---:|
| QA7 | QMLAP（参考 1） | 4.535 (5.73) | 33.5 | 473.1 | 39.41 / 39.53 |
| QA8 | QMLAP（参考 2） | 4.55 (5.73) | 34.0 | 471.3 | 39.42 / 39.45 |
| QM | QMLAP + **quadmerge** | 5.14 (5.70) | 34.0 | 472.2 | **39.27 / 39.32** |
| QMP | QMLAP + quadmerge + profiler（warmup 段） | 3.91 (5.70) | 33.3 | 477.7 | **39.12 / 39.30** |
| KT8U | QMLAP + tokenkv 8 核 | 5.06 (5.67) | 34.4 | 461.9 | 39.53 / 39.63 |
| KT32 | QMLAP + tokenkv 32 核 | 3.295 (5.70) | 34.0 | 468.1 | 39.36 / 39.55 |

**结论**
- QMLAP 仍是最优单点（约 −0.5~−0.7 ms/步，1.2–1.8%；TPOT 较基线约 −5~−7%）。
- quadmerge（KVQ 内部 KV 布局融合，输出 bit-exact）E2E 兑现 −0.13~−0.30 ms/步
  （−0.35~−0.75%），远小于算子级 83.15→60.75 µs（1.369×）——模型内 KVQ 没有
  实验 case 那么 gather-bound。
- ① KeyPool token_kv 输出扩展：**中性偏负**（op 开销 +7 µs/层吃掉 tail 省下的
  ~16 µs/层；token_kv 的 1-ulp 差异还扰动 acceptance）。不采用。

## 2. 关键分析：DSA 层是带宽受限的（C1P30 decode 窗口 pipe 指标）

| 算子（decode，每层） | 时长 | 瓶颈 | 含义 |
|---|---:|---|---|
| KvQuantSparseFlashAttentionVllm | 77.6 µs | aiv_mte2 = 0.747 | KV cache 读带宽受限；融合省不了主成本 |
| o_proj（w4a4c8 QuantBatchMatmulV3） | 43.3 µs | aic_mte2 = 0.941 | 权重加载带宽受限（50 MB/层 4-bit） |
| KeyPool | 35.2 µs | cube 97% | 小规模固定开销 |
| PoolKeyIndexer | 31.3 µs | aic_mte2 0.354 / cube 50% | 混合 |
| tail 两个 MatMulV3（wk/wgate 重复投影） | 16.4 µs | — | ① 证实暴露输出≈重算 |
| v_up（TransposeBatchMatMul） | 13.9 µs | W_UV 16 MB/层 → 1.1 TB/s | 融合只能省中间张量 ≈3 µs/层，不值得 |

推论：融合只能省"中间张量写回/重读"，无法减少 KV/权重流量；DSA 层剩余融合上限
≈0.2–0.4 ms/步（0.5–1%）。5% 量级需减少数据流量（KV 格式/选取数、权重精度/驻留）
或 vendor 深度定制，不属于"融合"。

## 3. vendor 侧构建配方（本次打通，可复用）

环境：.114 容器 `dsa_ops_ep8_114`，CANN 9.2.1、torch_npu 2.10、Ascend950。

1. 源码树：`/mnt/share/t00893162/10t_inference/optimize/key_pool/build/ops-base`
   （含 `attention/key_pool` 源码 + `build.sh`）。
2. 离线 pip 修复（2026-11-24 venv 依赖被清后，build 的 `generate_es_math_whl`
   会卡在 pip build isolation 装 setuptools）：
   - 修改 `/usr/local/python3.12.16/lib/python3.12/site-packages/pip/_internal/cli/cmdoptions.py`
     中 `no_build_isolation` 的 `default=True` → `default=False`（备份 .bak）；
   - 手工预建 wheel（可选）：
     `python3 -m pip wheel --no-build-isolation --no-deps --wheel-dir=<pkg>/dist <pkg>`。
3. 构建：`GIT_SSL_NO_VERIFY=1 CMAKE_TLS_VERIFY=0 bash build.sh --pkg --soc=ascend950
   --ops=key_pool --vendor_name=<name> -j16`
   → `build_out/cann-ops-transformer-<name>_linux-aarch64.run`。
4. 部署：`bash <run> --quiet --install-path=<workdir>`
   → `<workdir>/vendors/<name>_transformer`；运行时
   `KEYPOOL_OPP_VENDOR=<vendor> KEYPOOL_OVERLAY=<overlay>`（见 `with_fla_first.sh`）。
5. tiling 实验：`attention/key_pool/op_host/arch35/key_pool_tiling.cpp` 的
   `SMALL_INPUT_CORE_LIMIT`（6/8/32 核）只影响 host 库（`libcust_opmaster_rt2.0.so`、
   `liboptiling.so`），kernel `.o` 内容哈希不变。
6. 算子级 harness：`optimize/key_pool/harness/profile_kp_tokenkv.py`
   （case 与模型 decode 形状一致：32 tokens / 4 req / 9 blocks）：
   - 8 核 = 19.18 µs，32 核 = 42.52 µs（核少反而快；模型内置版 35.2 µs）。

## 4. 文件清单

- `scripts/`：本次所有实验驱动（`run_114_*/run_180_*`，含 QA/QM/KT8U/KT32/
  QMP 以及 C1 阶段的 r1g/c1g/c1fix/natout/dummy_t1/parity 等），`parse_prof.py`。
- `vendor_packages/`：`cann-ops-transformer-kp_tk8_*.run`、`kp_tk32_*.run`
  （token_kv 输出扩展的 8 核 / 32 核构建，安装方式见上）。
- `results/`：各臂的关键指标提取（acceptance/floor/TPOT）。
- 完整原始日志与 profiler 数据在
  `/mnt/share/dsa_ops/qmlap_work_20261130/network/stack/results/ep8_qmlap_main_20261125/`。

## 5. 节点备注（2026-12-03）

- .114：实验主节点（容器 `dsa_ops_ep8_114`），NPU 0–3 曾被他人在 11:10 前占用，
  现已释放；HBM 91.0/91.8 GiB。
- .180：容器 `dsa_ops_ep8_180`；上午有他人 Ray+vLLM 作业，现已释放。
- .110：8×python 大作业占用；.118：DeepSeek4-Flash 预训练；.184：8×VLLMWorker_DP；
  .122：轻量占用。.188：NPU 空闲但无 dsa 容器。
