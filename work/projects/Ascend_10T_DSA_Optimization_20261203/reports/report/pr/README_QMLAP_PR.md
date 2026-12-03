# QMLAP（quant_mla_prolog）decode-only 融合 — PR 变更说明与复现指南

- 文档日期：2026-12-02
- 最优版本：`full_decode_only_qmlap_decode_only`
- 结论：当前唯一可重复、且已经进入最优版本配置的融合算子是 **QMLAP
  （`quant_mla_prolog`）decode-only**。KQSFAV quad-merge、KeyPool token-kv、
  C1 indexer prologue 都只有算子级收益，整网叠加为负或落在漂移内，**不要放进这个 PR**。
- 相关证据：
  - `best_version_20261201/BEST_VERSION.md`
  - `report/REPORT_20261130_QMLAP_FUSION.md`
  - `optimize/final_ops/quant_mla_prolog/`（算子级精度、性能、源码快照）

---

## 1. 结论先行：这个 PR 能带来什么

### 1.1 算子级（同设备、同 session）

| 项 | 基线（拆解 11 个 kernel） | QMLAP（1 个 MIX kernel） | 变化 |
|---|---:|---:|---:|
| MLA prolog / layer | 66.51 µs | **31.5–31.9 µs** | **2.06–2.11×** |
| DSA 单层 41 op | 516.1 µs | **481.9 µs** | **−34.2 µs/layer（−6.63%）** |
| 19 个 DSA 层 / step | — | — | **≈ −0.65 ms/step** |

### 1.2 整网（必须按口径看，不要过度解读）

| 口径 | 基线 | 最优版本 | 变化 |
|---|---:|---:|---:|
| 8 机 `.180`，32k/256，64 req，cc32，DP8 | TPOT 33.4 ms，480.0 tok/s | **33.1 ms，483.7 tok/s** | −0.3 ms（−0.90%），**在 R1/R2 漂移内** |
| 8 机 `.180`，4 req/DP serving 稳态 | 完整 decode 52.01 ms/step | **51.77 ms/step** | **−0.24 ms/step（−0.46%）** |
| A5-124，12-02 第一组（同 session；TPOT 4 req/DP，floor 1 req/DP、8 tokens） | TPOT 35.6 / R2 33.1 ms | **32.2 ms** | floor −0.63/−0.74 ms；方向一致 |
| A5-124，12-02 第二组（13:22 同 session） | TPOT 32.1 ms，491.0 tok/s | **31.1 ms，482.8 tok/s** | floor 36.75/36.77→36.07/36.10（−0.69/−0.68 ms）；TPOT 正向，output 波动 |
| `.192`，12-02 同 session 对 | TPOT 35.2 ms，459.3 tok/s | **33.7 ms，473.9 tok/s** | −1.5 ms，+3.2% 吞吐（节点较吵） |

> A5-124 的两组独立同场 A/B 都给出 **−0.63~−0.74 ms/step** 的纯 decode
> floor 收益（约 1.7–2.0%），这是 QMLAP 收益可重复的直接证据。TPOT/output
> 受 prefill/混合步和 prefix-cache 影响更大；`.192` 的 QA2b 复测 TPOT 33.0、
> out 475.3、floor 39.33，与 QA 一致。

**PR 的正式性能声明应该用算子级 2.06–2.11× 和 4 req/DP 的 −0.46%**；
8 机 32k/256 的 TPOT −0.9% 只能写成“方向一致、在漂移内”。`BEST_VERSION.env` 里
`BEST_E2E_GAIN_VERIFIED=0`，不要写成已证明的大幅整网收益。

---

## 2. 目标仓库与基线版本

| 仓库 | 角色 | 基线 |
|---|---|---|
| `vllm-project/vllm-ascend` | 主 PR（集成代码） | `80eef2fc3700cdff6c9f12a11f9288101cd556e8`（fork branch `ljt/glm53-dspark-kda8`；如果官方 main 没有这个 commit，用包含 GLM5.3/MXFP8 支持的最近 commit 并 rebase） |
| `cann/cannbot-dsl`（gitcode） | QMLAP 算子源码依赖 | `34cc00f3e40bf6d16419f445f6bb8a80b6670082` |
| `vllm-project/vllm` | 可选：`VLLM_STEP_TIMING` 计时插桩 | `4ba787ec9959e566d3b587a796dff07673324da5`（v0.33.0） |
| CANN / torch_npu | 运行时 | CANN 9.2.1、torch 2.10.0+cpu、torch_npu 2.10.0.post7、Ascend950DT |

### 2.1 实际要提几个 PR

| 仓库 | 是否提 PR | 说明 |
|---|---|---|
| `vllm-project/vllm-ascend` | **必须，1 个** | **只含集成代码**（3 文件）+ 单测；不 vendor 算子 |
| 算子仓库（cannbot-dsl / 你的包） | **另一个 PR（后续）** | 融合算子本体；vllm-ascend 通过 `from quant_mla_prolog import quant_mla_prolog` 依赖它 |
| `vllm-project/vllm` | **可选，0 或 1 个** | `VLLM_STEP_TIMING` 只是复现 4 req/DP 四列 ms/step 的测量插桩，不影响优化本身；可单独提 vllm，也可不 upstream |

> 当前决定：**vllm-ascend PR 不 vendor 算子**，算子单独一个 PR。代价是
> vllm-ascend PR 合入/运行前需要算子包可用（`PYTHONPATH` 或 pip 安装）；
> CI 没有算子时可以只跑 CPU 单测（import 是懒加载，`DSA_USE_QMLAP=0` 不会
> 触发）。如果 maintainer 后来要求“一个 PR 自包含”，再改成 vendoring；
> `git_commit/qmlap_decode_only/` 里保留了可切换的说明和算子源码。

> 前提：官方 vllm-ascend main 必须已经包含 GLM5.3 / MXFP8 支持（本 PR 的
> base `80eef2f` 就在这个分支上）。如果 main 还没有，需要先等那个前置 PR
> 合入，再 rebase 本 PR；本 PR 不重复实现 GLM5.3 模型支持。

模型要求（复现整网数字的必要条件）：

- GLM-5.3-Flash 10T，EP8（TP1 × DP8 × EP8），78 层 = 59 KDA + **19 DSA**；
- DSA 层是 **NoPE**（`qk_rope_head_dim=0`）；
- `fused_qkv_a_proj` / `q_proj` 是 **MXFP8**（`AscendW8A8MXFP8DynamicLinearMethod`）；
- KV cache 为 FP8 E4M3、528 B/slot（`512 + 2*Dr + 16`, `Dr=0`）；
- DSA indexer 的 `wq_b` 在 checkpoint 里是 **BF16**（不是量化权重）；
- 几何：`dim=6144, q_lora=2048, kv_lora=512, N=64, Dn=256, Dr=0`；
- spec7、MBT512、prefix caching。

> 如果目标模型不是这套几何，算子本体仍可用，但 `quant_mla_prolog` 的
> `(Dn,Dr)` 只支持 `(128,64)/(192,64)/(256,0)`，`q_lora` 只支持
> `640/1024/1536/2048`，`dim` 为 `[1024,8192]` 且 256 对齐。整网百分比按
> DSA 层数线性缩放，不要照搬 19 层的数字。

---

## 3. 变更清单（哪些要、哪些不要）

### 3.1 必须进 PR 的改动

| # | 文件 | 改动 | 说明 |
|---|---|---|---|
| 1 | `vllm_ascend/attention/sfa_v1.py` | QMLAP 初始化、调用、adaptor、NoPE 放行、decode-only 门控 | 核心集成 |
| 2 | `vllm_ascend/attention/indexer_kpool.py` | 接受 QMLAP 的 `(fp8 qr, E8M0 scale)` 元组，用 MXFP8 `wq_b` 做 `npu_quant_matmul` | GLM-5.3 走 KPool indexer |
| 3 | 外部依赖 `quant_mla_prolog` | 由另一个算子 PR 提供；本 PR 只 `from quant_mla_prolog import quant_mla_prolog` | 需要 `PYTHONPATH`/pip 安装；不 vendor |
| 4 | `tests/ut/attention/` 等 | 路由、decode-only、tuple 消费的 CPU 单测（无算子时 skip/mock） | 见 §9 |

### 3.2 可选（建议同 PR，但不是整网数字的必要条件）

| 文件 | 改动 | 说明 |
|---|---|---|
| `vllm_ascend/attention/indexer.py` | `AscendSFAIndexerBackend` 消费 `_qmlap_wq_b_fp8` | 仅 SFA indexer 模型；GLM-5.3 用 KPool，不走这里 |
| `vllm_ascend/attention/sfa_v1.py` | `_qmlap_prewarm`（`DSA_QMLAP_PREWARM=1`） | 首调用 JIT ~8.7 s/T；capture 已能覆盖，prewarm 只是把成本前移 |
| `vllm/v1/worker/gpu/async_utils.py` + `model_runner.py` | `VLLM_STEP_TIMING` 的 forward/drafter/step 计时 | 只用于复现 4 req/DP 的四列数字；不影响优化本身 |

### 3.3 明确排除（工作树里有，但不要进这个 PR）

| 改动 | 原因 |
|---|---|
| `csrc/attention/kv_quant_sparse_flash_attention_vllm/*`、`csrc/CMakeLists.txt` | KQSFAV quad-merge，单独 PR；整网未采用 |
| `vllm_ascend/attention/indexer_kpool.py` 的 `_init_idxpro_fused` / `_idxpro` / `indexer_prologue_qw_e4` | C1 indexer prologue，整网负向（+2.5~3.1 ms/step）；根因是权重准备额外 ~313 MB 常驻内存缩小 KV cache（983,195→979,851 tokens），不是融合 kernel 本身 |
| `vllm_ascend/ops/triton/prepare_nonempty_keypool_inputs.py`、`q_descale` 补行 | C1 的哨兵适配，QMLAP-only 不需要 |
| `vllm_ascend/attention/indexer_kpool.py` 的 `token_kv` / `key_pool_out` 元组 / tail 重投影 | KeyPool token-kv，整网 B2/B3/B6 不正向 |
| `vllm_ascend/device/device_op.py` 的 `case_dump` | 调试抓取，非功能 |
| `vllm_ascend/utils.py` 的 `VLLM_ASCEND_CUSTOM_OPP_PREPEND` | 内部 A/B vendor 切换，非功能 |
| `glm53_flash_ep64/`、各种 `.bak_*`、`.before_phase2_restore` | 本地实验残留 |
| `DSA_QMLAP_GRAPH*` / `_qmlap_capture_graph` / `_qmlap_call_quant` | 局部 ACLGraph 实验；最优版本全部为 0，且外层 `FULL_DECODE_ONLY` 已捕获，不需要嵌套 |

被排除的候选，算子级虽然正向，但整网没有采用（供 PR 描述引用）：

| 候选 | 算子级 | 整网 | 结论 |
|---|---|---|---|
| KQSFAV quad-merge | 60.75 µs vs 83.15 µs（1.369×），输出 bit-exact | 叠加后整网不正向/在漂移内 | 单独 PR，另评估 |
| KeyPool token-kv | 净省 ≈16.5 µs/layer（19 层 ≈0.31 ms） | B2/B3/B6 不正向（4 req/DP 为 0） | 单独 PR，另评估 |
| C1 indexer prologue | kernel 9.4–12.4 µs vs native 18.3–22.0 µs | in-model +2.5~3.1 ms/step（A5-124 / .192） | 负向，不采用 |

---

## 4. 逐文件修改说明

### 4.1 `vllm_ascend/attention/sfa_v1.py`

#### 4.1.1 import

```python
import os
import torch
import torch_npu
```

#### 4.1.2 放行 NoPE + 允许未量化 indexer `wq_b`

在 `_get_fused_type_unsupported_reasons()` 里：

```python
    def _get_fused_type_unsupported_reasons(self, pp_type: PreprocessType) -> list[str]:
        reasons = []
        fused_qm = self._get_layer_quant_method(self.fused_qkv_a_proj)
        fused_qt = type(fused_qm) if fused_qm is not None else None
        qmlap_layer = (
            os.environ.get("DSA_USE_QMLAP") == "1"
            and self.qk_rope_head_dim == 0
            and fused_qt is AscendW8A8MXFP8DynamicLinearMethod
        )
        if self.qk_rope_head_dim == 0 and not qmlap_layer:
            reasons.append("NoPE SFA currently uses native preprocessing; fused NoPE contracts are not enabled.")
        ...
        if pp_type is PreprocessType.PROLOG_V3:
            if self.has_indexer:
                wq_b = getattr(self.indexer, "wq_b", None)
                if not hasattr(wq_b, "weight_scale") and os.environ.get("DSA_USE_QMLAP") != "1":
                    reasons.append("PROLOG_V3 requires a quantized indexer query projection.")
```

两处缺一不可：

1. 没有 `qmlap_layer`，NoPE 层会直接走 native，QMLAP 永远不会被选中；
2. 没有第二个 `and os.environ.get(...) != "1"`，BF16 `wq_b` 会被判为不支持
   PROLOG_V3（QMLAP 自己会把 `wq_b` 量化成 MXFP8）。

#### 4.1.3 QMLAP 初始化（在 `_process_weights_for_fused_prolog_v3()` 的 MXFP8 scale 设置之后）

```python
        if (
            os.environ.get("DSA_USE_QMLAP") == "1"
            and qt is AscendW8A8MXFP8DynamicLinearMethod
            and (not self.use_rope or self.qk_rope_head_dim == 0)
        ):
            from quant_mla_prolog import quant_mla_prolog
            self._qmlap_op = quant_mla_prolog

            self._qmlap_norm_qa = self.q_a_layernorm.weight.data.float().contiguous()
            self._qmlap_norm_kva = self.kv_a_layernorm.weight.data.float().contiguous()
            wkb = self.W_UK_T
            if torch_npu.get_npu_format(wkb) not in (0, 2):
                wkb = torch_npu.npu_format_cast(wkb, ACL_FORMAT_FRACTAL_ND)
            self._qmlap_wkb = wkb.detach().contiguous()

            def _qmlap_transpose_nz(weight):
                weight = torch_npu.npu_format_cast(weight.detach(), ACL_FORMAT_FRACTAL_ND)
                weight = weight.transpose(0, 1).contiguous()
                return torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ).detach()

            # vLLM stores the three projection weights as (K,O); the fused
            # operator contract is (O,K). Convert once per layer, keeping NZ.
            self._qmlap_wd = _qmlap_transpose_nz(self.weight_dq)
            self._qmlap_wq = _qmlap_transpose_nz(self.weight_uq_qr)
            self._qmlap_wkv = _qmlap_transpose_nz(self.weight_dkv_kr)

            def _qmlap_scale(scale, weight):
                scale = scale.view(torch.float8_e8m0fnu)
                width = weight.shape[0]
                if torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_NZ:
                    return scale.reshape(width // 16, -1, 16, 2)
                return scale.reshape(width, -1, 2)

            self._qmlap_weight_dq_scale = _qmlap_scale(self.weight_dq_scale, self._qmlap_wd)
            self._qmlap_weight_uq_qr_scale = _qmlap_scale(
                self.weight_uq_qr_scale, self._qmlap_wq
            )
            self._qmlap_weight_dkv_kr_scale = _qmlap_scale(
                self.weight_dkv_kr_scale, self._qmlap_wkv
            )

            # GLM's indexer wq_b is BF16. Quantize it once to MXFP8 so the
            # indexer can consume QMLAP's (fp8 qr, E8M0 scale) pair directly.
            if self.has_indexer and getattr(self.indexer, "wq_b", None) is not None:
                backend = getattr(self.indexer, "impl", self.indexer)
                wq_b = self.indexer.wq_b
                if not hasattr(wq_b, "weight_scale") and not hasattr(
                    backend, "_qmlap_wq_b_fp8"
                ):
                    w = wq_b.weight.data.detach().contiguous()
                    n_dim, k_dim = w.shape
                    w_fp8, w_scale = torch_npu.npu_dynamic_mx_quant(
                        w, dst_type=torch.float8_e4m3fn
                    )
                    ws = w_scale.reshape(n_dim, -1)
                    if ws.shape[1] % 2:
                        ws = torch.nn.functional.pad(ws, (0, 1), value=0)
                    w_fp8_t = w_fp8.transpose(0, 1).contiguous()
                    w_scale_t = ws.reshape(n_dim, -1, 2).transpose(0, 1).contiguous()
                    for target in (self.indexer, backend):
                        target._qmlap_wq_b_fp8 = w_fp8_t
                        target._qmlap_wq_b_scale = w_scale_t
                        target._qmlap_wq_b_group_size = 32
                    logger.info(
                        "DSA_USE_QMLAP indexer MXFP8: weight=%s scale=%s",
                        tuple(backend._qmlap_wq_b_fp8.shape),
                        tuple(backend._qmlap_wq_b_scale.shape),
                    )

            if os.environ.get("DSA_QMLAP_DECODE_ONLY") == "1":
                # Prefill/mixed fall back to native. The fused-preprocess
                # marker made the quant method skip its FRACTAL_NZ conversion,
                # but the baseline native path uses NZ weights; convert the
                # originals after QMLAP has copied its own NZ weights.
                from vllm_ascend.utils import maybe_trans_nz

                for _proj in (self.fused_qkv_a_proj, self.q_proj):
                    _weight = getattr(_proj, "weight", None)
                    if _weight is not None:
                        _proj.weight.data = maybe_trans_nz(
                            _weight.data, customize_dtype=torch.float8_e4m3fn
                        )
                logger.info(
                    "DSA_QMLAP_DECODE_ONLY: native fallback weights converted to NZ"
                )
```

关键点：

- 三个投影权重从 `(K,O)` 转成 `(O,K)`，且保持 NZ；scale 按 NZ 的
  `(width//16, -1, 16, 2)` 重排。`quant_mla_prolog` 只接受 `(O,K)`，否则
  形状校验直接失败。
- `wq_b` 只量化一次（`(N*D, q_lora)` → MXFP8），并把 `w_fp8_t / w_scale_t`
  挂到 `self.indexer` 和 `impl` 两处；KPool 的 `forward` 从 `impl` 上取。
- `DSA_QMLAP_DECODE_ONLY=1` 时，QMLAP 复制完自己的 NZ 权重后，必须把原始
  `fused_qkv_a_proj` / `q_proj` **显式转回 NZ**。不转的话，prefill 的 native
  回退用 ND 权重跑 QMM，实测 TPOT 39.8 ms（基线 33~37 ms）。

#### 4.1.4 QMLAP 调用封装

```python
    def _qmlap_invoke(
        self,
        token_x: torch.Tensor,
        descale_x: torch.Tensor,
        cache_index: torch.Tensor,
        kv_cache_nope: torch.Tensor,
    ):
        return self._qmlap_op(
            token_x,
            self._qmlap_wd,
            self._qmlap_wq,
            self._qmlap_wkv,
            self._qmlap_wkb,
            descale_x,
            self._qmlap_weight_dq_scale,
            self._qmlap_weight_uq_qr_scale,
            self._qmlap_weight_dkv_kr_scale,
            self._qmlap_norm_qa,
            self._qmlap_norm_kva,
            kv_cache_nope,
            cache_index,
            quant_scale_kv=None,
            rope_sin=None,
            rope_cos=None,
            norm_eps=self.q_a_layernorm.variance_epsilon,
            w_qr_quant_mode=1,   # MXFP8 QR: E4M3 + E8M0 descale
            qkv_quant_mode=1,    # Q BF16; KV nope FP8 group128; KR BF16
            cache_mode=0,        # PA_BSND
            rope_mode=0,         # NoPE
            return_qr=True,
        )
```

参数顺序即上游 `quant_mla_prolog` 的 ABI：`x, wqa, wqb, wkva, wkb,
descale_x, descale_wqa, descale_wqb, descale_wkva, norm_qa, norm_kva,
kv_cache, cache_index, ...`。这里 `wd=wqa`、`wq=wqb`、`wkv=wkva`。

#### 4.1.5 adaptor：一次调用完成 prolog + KV 写入 + QR 输出

在 `AscendSFAImpl` 里新增：

```python
    def _sfa_preprocess_prolog_v3_qmlap(
        self,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        slot_mapping: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        cache_index = slot_mapping.view(-1).to(torch.int64)
        token_x, ds = torch_npu.npu_dynamic_mx_quant(
            hidden_states, dst_type=torch.float8_e4m3fn
        )
        descale_x = ds.reshape(token_x.shape[0], -1).view(torch.float8_e8m0fnu)
        q, _descale_q, qr, descale_qr = self._qmlap_invoke(
            token_x, descale_x, cache_index, kv_cache[0]
        )

        num_h = self.local_num_heads
        ql_nope = q.view(-1, num_h, self.kv_lora_rank)
        q_pe = torch.empty(
            (q.shape[0], num_h, self.qk_rope_head_dim),
            dtype=q.dtype,
            device=q.device,
        )
        if self.has_indexer:
            q_c = qr.view(-1, self.q_lora_rank)
            if descale_qr is not None and descale_qr.numel():
                wq_b = getattr(self.indexer, "wq_b", None)
                if hasattr(wq_b, "weight_scale") or getattr(
                    self.indexer, "_qmlap_wq_b_fp8", None
                ) is not None:
                    q_c = (q_c, descale_qr.view(-1, descale_qr.shape[-1]))
                else:
                    # BF16 wq_b fallback: dequantize QR with its E8M0 scales.
                    # E8M0 value = 2^(exp-127); exp=255 is NaN.
                    d = descale_qr.reshape(q_c.shape[0], -1)
                    if d.dtype == torch.float8_e8m0fnu:
                        e = d.view(torch.uint8).to(torch.int32) & 0xFF
                        qr_scale = torch.exp2(e.float() - 127.0)
                        qr_scale = torch.where(
                            e == 255,
                            torch.full_like(qr_scale, float("nan")),
                            qr_scale,
                        )
                    else:
                        qr_scale = d.float()
                    q_c = (
                        q_c.reshape(q_c.shape[0], -1, 32).float()
                        * qr_scale.unsqueeze(-1)
                    ).reshape(q_c.shape[0], -1).to(torch.bfloat16)
        else:
            q_c = None
        return hidden_states, ql_nope, q_pe, q_c
```

返回值契约与 `_sfa_preprocess_prolog_v3()` 完全一致：`(hidden_states,
ql_nope, q_pe, q_c)`；`q_pe` 在 NoPE 下是 `(T, N, 0)`。

#### 4.1.6 调用点

在 `_sfa_preprocess_prolog_v3()` 开头：

```python
        if getattr(self, "_qmlap_op", None) is not None:
            return self._sfa_preprocess_prolog_v3_qmlap(
                hidden_states, kv_cache, slot_mapping
            )
```

#### 4.1.7 decode-only 门控（最优版本的关键）

在 `_forward_impl()` 选择 `fused_type` 的位置：

```python
        if (
            self.preprocess_type == PreprocessType.PROLOG_V3
            and getattr(self, "_qmlap_op", None) is not None
            and os.environ.get("DSA_QMLAP_DECODE_ONLY") == "1"
            and not (
                int(getattr(attn_metadata, "num_prefills", 1)) == 0
                and int(getattr(attn_metadata, "num_decode_tokens", 0)) > 0
            )
        ):
            # QMLAP's host-launch cost is only amortized inside the FULL
            # decode graph. Prefill and mixed prefill+decode batches run
            # eagerly; use the baseline native path there instead.
            fused_type = PreprocessType.NATIVE
```

**没有这个门控就会回归**：QMLAP eager 每次约 300 个 host launch，
prefill/mixed 下实测 TPOT 57.9 ms、ITL max 9.2 s（基线 33~37 ms / <0.5 s）。

#### 4.1.8 可选 prewarm

`_qmlap_prewarm(layer)`（文件开头）在 `DSA_QMLAP_PREWARM=1` 时按
`DSA_QMLAP_PREWARM_T` 扫 T 预编译。最优版本**没有启用**它；capture 阶段的
32 个 decode size 已经覆盖（总 capture ≈4m41s，每个新 T 首次 JIT ≈8s）。
如果线上会出现 capture 未覆盖的 T，建议启用，避免 measured 窗口里出现
5–10 s 的首调用停顿。

### 4.2 `vllm_ascend/attention/indexer_kpool.py`

只改 `Glm5NextKPoolIndexerBackend.forward()` 里计算 `q_values` 的这段。
把原来的 `raise TypeError("GLM KPool backend requires an unquantized q_c tensor.")`
换成接受元组：

```python
        if compute_topk:
            row_shard = indexer_metadata.indexer_row_shard
            row_start, row_stop = 0, num_tokens
            if row_shard is not None:
                row_start, row_stop = row_shard.start, row_shard.stop
            if isinstance(q_c, tuple):
                # QMLAP returns (fp8 qr, E8M0 per-32 scales). Consume the pair
                # with the MXFP8 copy of wq_b prepared at QMLAP init instead of
                # dequantizing the QR output with elementwise glue.
                q_t, q_scale = q_c
                w_fp8 = getattr(self, "_qmlap_wq_b_fp8", None)
                w_scale = getattr(self, "_qmlap_wq_b_scale", None)
                if w_fp8 is None or w_scale is None:
                    raise TypeError("QMLAP tuple q_c requires the MXFP8 wq_b.")
                q_ml = q_t[row_start:row_stop]
                s_ml = q_scale.reshape(q_t.shape[0], -1, 2)[row_start:row_stop]
                q_li = torch_npu.npu_quant_matmul(
                    q_ml,
                    w_fp8,
                    w_scale,
                    scale_dtype=torch_npu.float8_e8m0fnu,
                    pertoken_scale=s_ml,
                    pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                    group_sizes=[1, 1, getattr(self, "_qmlap_wq_b_group_size", 32)],
                    output_dtype=torch.bfloat16,
                )
                q_values = q_li.view(row_stop - row_start, self.n_head, self.head_dim)
            else:
                q_values = self.wq_b(q_c[row_start:row_stop])[0].view(
                    row_stop - row_start, self.n_head, self.head_dim
                )
            weights = F.linear(
                hidden[row_start:row_stop].float(), self._head_weight_f32
            ).to(q_values.dtype)
            weights = weights * (self.softmax_scale * self.n_head**-0.5)
```

注意：

- **不要**在这里调用 `torch.npu.is_current_stream_capturing()`。它不是
  device 侧判断，放在 `torch.compile` 图里可能造成 graph break；12-02 的
  C1 实验里曾怀疑它是每步 +2.7 ms 的原因，但后来移除 gate / 改
  `custom_op` 都没有改变，最终定位为设备侧/结构开销。无论如何，QMLAP 的
  `q_c` 元组只会在纯 decode 出现，decode-only 门控放在 `sfa_v1.py` 更干净。
- `self._qmlap_wq_b_fp8 / _qmlap_wq_b_scale / _qmlap_wq_b_group_size`
  由 §4.1.3 的初始化挂到 KPool backend 上；这里直接取。
- 这个分支只支持 **BF16 `wq_b` 被 QMLAP 初始化量化** 的情况。如果模型
  的 `wq_b` 本身已经是量化权重（有 `weight_scale`），本分支会因缺少
  `_qmlap_wq_b_fp8` 报错；需要另外适配其 `weight_scale`（当前未验证）。

### 4.3 `vllm_ascend/attention/indexer.py`（可选，SFA indexer 模型）

对 `AscendSFAIndexerBackend` 的 `wq_b` 调用做同样的判断：

```python
            # QMLAP keeps q_c in FP8 and hands over the E8M0 per-32 scales.
            # Consume that pair directly instead of dequantizing to BF16.
            qmlap_weight = getattr(self, "_qmlap_wq_b_fp8", None)
            qmlap_scale = getattr(self, "_qmlap_wq_b_scale", None)
            if q_c_tensor.dtype == torch.float8_e4m3fn:
                if q_c_scale.dim() == 2:
                    q_c_scale = q_c_scale.view(q_c_scale.shape[0], -1, 2)
                if qmlap_weight is not None and qmlap_scale is not None:
                    group_size = getattr(self, "_qmlap_wq_b_group_size", 32)
                else:
                    group_size = getattr(
                        self.wq_b.quant_method.quant_method, "group_size", 32
                    )
                quant_matmul_kwargs.update(
                    scale_dtype=torch_npu.float8_e8m0fnu,
                    pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                    group_sizes=[1, 1, group_size],
                )
            ...
            if qmlap_weight is not None and qmlap_scale is not None:
                q_li = torch_npu.npu_quant_matmul(
                    q_c_tensor,
                    qmlap_weight,
                    qmlap_scale,
                    pertoken_scale=q_c_scale,
                    **quant_matmul_kwargs,
                )
            else:
                q_li = torch_npu.npu_quant_matmul(
                    q_c_tensor,
                    self.wq_b.weight,
                    self.wq_b.weight_scale,
                    pertoken_scale=q_c_scale,
                    **quant_matmul_kwargs,
                )
```

GLM-5.3 的 KPool 路径不走这里；但如果要把 QMLAP 作为通用能力，建议一起带上。

---

## 5. 新算子：`quant_mla_prolog` 的来源与放置

### 5.1 身份

| 项 | 值 |
|---|---|
| 上游仓库 | `https://gitcode.com/cann/cannbot-dsl.git` |
| commit | `34cc00f3e40bf6d16419f445f6bb8a80b6670082` |
| 算子源码 | `samples/quant_mla_prolog/quant_mla_prolog.py`，9138 行 |
| 源码 SHA-256 | `ab0876c2fc09b7cc2b0541063dc7bab16414b2046ea9030bc1fecce4020be1bc` |
| CPU golden / 测试 | `test/quant_mla_prolog/test_quant_mla_prolog.py`，SHA-256 `3c064f03e189e19ddc853b4df6fcc0ecee9b44ed58c383ef1cffb4ae1e6962c5` |
| 样例 README | `samples/quant_mla_prolog/README.md`，SHA-256 `7559b082903a15ba39b3cbe2cc85ce39856388707c87d11530061da848b858f0` |
| License | CANN Open Software License Agreement Version 2.0 |
| 期望 DSL | CANNBot-DSL 0.8.0 dev tree（`/mnt/share/y00882530/pr-maintainer-20261114/dsl080`，含 `cannbotdsl.tensor.reinterpret`） |

本 PR 目录已经把这三份上游文件原样放在
`op/cannbot-dsl-34cc00f/`，可直接拷进新包。

> 工作树里的 `optimize/final_ops/quant_mla_prolog/source/quant_mla_prolog.py`
> 比上游多了一个 **默认关闭** 的 `QMLAP_FORCE_COMPACT` 调试开关（仅 T=32），
> SHA 为 `de742491...`。提 PR 请用上游 `ab0876c2...` 的原文件，不要带这个
> 实验开关；否则 `final_ops` 的 `SHA256SUMS` 也对不上。

### 5.2 放置方式（当前选择：外部依赖，算子单独 PR）

**当前决定：vllm-ascend PR 只放集成代码，不 vendor 算子。**
`sfa_v1.py` 保持：

```python
from quant_mla_prolog import quant_mla_prolog
```

算子由**另一个 PR/包**提供，通过 `PYTHONPATH` 或 pip 安装：

```bash
export PYTHONPATH=/path/to/quant_mla_prolog:$CANN_DSL_ROOT:$PYTHONPATH
```

注意：`quant_mla_prolog.py` 顶层 `import cannbotdsl`，所以这个 import **必须
留在 `DSA_USE_QMLAP=1` 的分支里**（不要放到模块顶部），否则没装 DSL 的
用户 `import vllm_ascend` 就会失败。vllm-ascend 的 CI 没有算子时可以只跑
CPU 单测（`DSA_USE_QMLAP=0` 不触发 import）。

**备选（仅当 maintainer 要求单 PR 自包含）**：把 `op/quant_mla_prolog.py`
原样放到 `vllm_ascend/ops/quant_mla_prolog.py`，import 改成
`from vllm_ascend.ops.quant_mla_prolog import quant_mla_prolog`；保留上游
license header 和 commit/SHA 注释。这是备选，不是当前方案。

### 5.3 依赖与构建注意

- `cannbotdsl` 是运行时依赖，不是编译期 C++ 扩展；首次调用在设备上 AOT
  编译（记录值 **8.67 s**），之后走缓存。
- 0.8.2 发布 wheel **缺** `cannbotdsl.tensor.reinterpret`，sample 无法 import；
  必须用 0.8.0 dev 源码树或包含该符号的更新版本。这是复现的第一大坑。
- 算子不产出独立 `.o` 给 OPP vendor；它是 CANNBot-DSL Python AOT kernel。
  不要把 `final_ops/.../source/_native/`（本机 AOT 二进制）拷进 PR。
- 上游 CPU golden 的精度结果：Q / Q-NoPE-KV / Q-RoPE-KR / QR / descale_qr /
  cache KV / cache KR / cache descale / Q acceptance / cache acceptance
  全部 PASS（`evidence/precision_profile_64block.json`）。**整网精度回归
  在最优版本报告里没有单独记录，PR 里需要补做。**

---

## 6. 运行时配置（最优版本）

### 6.1 环境变量

```bash
export DSA_USE_QMLAP=1
export DSA_QMLAP_DECODE_ONLY=1
export DSA_QMLAP_GRAPH=0          # 外层 FULL_DECODE_ONLY 已捕获，不要嵌套
export DSA_QMLAP_GRAPH_INDEXER=0
export DSA_QMLAP_GRAPH_QUANT=0
export VLLM_USE_AOT_COMPILE=0     # 规避 AOT 保存后启动卡死
# 可选：export DSA_QMLAP_PREWARM=1
```

这些 `DSA_*` 环境变量是当前实现的开关键；如果 upstream 要求配置化，
可以平移到 `AscendConfig` 的字段，代码路径不变。

### 6.2 启动参数

```bash
vllm serve <glm53-10t-model> \
  ... \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'
```

`FULL_DECODE_ONLY` 是必须的：它只捕获纯 decode；QMLAP 的 300 个 host
launch 被一次 graph replay 替代。prefill / 混合 batch 由 §4.1.7 的门控
回退 native。内部 EP8 的完整启动参数（TP1/DP8/EP8、spec7、MBT512、fp8 KV）
见 `network/stack/launch/poolkey_optimized_swa_20261113_114646/ep8/node0.sh`。

### 6.3 必须保持的模型/权重条件

- `fused_qkv_a_proj` / `q_proj` 的量化方法必须是
  `AscendW8A8MXFP8DynamicLinearMethod`；其它量化类型不会进入 QMLAP。
- `qk_rope_head_dim == 0`（NoPE）。带 RoPE 的模型当前没有适配。
- KV cache 必须是 `qkv_quant_mode=1` 对应的 FP8 E4M3、528 B/slot。
- indexer `wq_b` 是 BF16；QMLAP 初始化会一次性量化成 MXFP8。
- `--load-format` 可以是真实权重或 dummy；QMLAP 的算子精度与整网精度
  要分开验收。

---

## 7. 复现步骤

### 7.1 准备代码

> 最省事的方式：直接用可复现包
> `/mnt/share/t00893162/10t_inference/git_commit/qmlap_decode_only/`。
> 里面有干净 patch、完整文件、`apply.sh`、`verify.sh`、算子 microbench、
> env 和预期结果；`./apply.sh <vllm-ascend>` 会按 HEAD 自动选 patch。
>
> **已移植到 2026-12-02 main `6b4d41666`**：用
> `patch/0002-qmlap-integration-main-6b4d41666.patch`。移植只改了
> `_get_fused_type_unsupported_reasons` 的两处冲突：非 QMLAP 的 NoPE 继续走
> main 新增的 `_get_nope_prolog_unsupported_reasons`，QMLAP MXFP8 层放行。

```bash
# 1) vllm-ascend 基线
git clone https://github.com/vllm-project/vllm-ascend.git
cd vllm-ascend
git checkout 80eef2fc3700cdff6c9f12a11f9288101cd556e8
# 如果官方仓库没有这个 commit，checkout 包含 GLM5.3/MXFP8 支持的最近 main，
# 再把本 PR 的改动 rebase 上去。

# 2) 算子由另一个 PR/包提供，不放进 vllm-ascend
#    当前工作树/复现包的做法：
export PYTHONPATH=<this-pr>/op/cannbot-dsl-34cc00f:$CANN_DSL_ROOT:$PYTHONPATH
#    如果算子已经打成 pip 包，直接 pip install 即可；
#    vllm-ascend 的 import 是 `from quant_mla_prolog import quant_mla_prolog`。

# 3) 应用 §4 的代码改动（或从 patches/ 里挑 required hunk）
#    patches/sfa_v1.full.diff / indexer_kpool.full.diff / indexer.full.diff
#    是工作树相对基线的完整 diff；只取本文标为 Required 的 hunk，
#    不要整份 apply（里面含调试/实验代码）。
```

### 7.2 算子级 microbench（先验这一步）

```bash
export CANN_DSL_ROOT=/mnt/share/y00882530/pr-maintainer-20261114/dsl080
export ASCEND_RT_VISIBLE_DEVICES=4

cd optimize/final_ops/quant_mla_prolog
# 注意：当前 final_ops/source 比上游多一个默认关闭的 QMLAP_FORCE_COMPACT
# 调试开关（SHA de742491...），build.sh 会因 SHA256SUMS 不匹配而失败。
# 先用 op/cannbot-dsl-34cc00f/quant_mla_prolog.py 覆盖 source/，再跑：
cp <this-pr>/op/cannbot-dsl-34cc00f/quant_mla_prolog.py source/quant_mla_prolog.py
./build.sh --check                  # 校验 SHA + DSL reinterpret
ASCEND_RT_VISIBLE_DEVICES=4 ./build.sh   # 跑 trace shape + CPU golden

# 期望：
# precision_pass: True
# fused kernel: 31.5–31.9 us median
# first-call compile: ~8.7 s
```

等价的手工命令（harness 在 `optimize/final_ops/quant_mla_prolog/evidence/harness/`）：

```bash
python3 -I -B evidence/harness/run_qmlap.py \
  --dsl-root "$CANN_DSL_ROOT" \
  --sample <this-pr>/op/cannbot-dsl-34cc00f/quant_mla_prolog.py \
  --test <this-pr>/op/cannbot-dsl-34cc00f/test_quant_mla_prolog.py \
  --out-dir /tmp/qmlap --blocks 64 --iters 5
```

### 7.3 整网 E2E

用同一 session 跑 **R1（基线）→ Q（QMLAP）→ R2（基线）**，不要跨 session
比；输入 32768、输出 256、64 req、concurrency 32、DP8：

```bash
export DSA_USE_QMLAP=0
# 启动服务、跑 benchmark -> R1
export DSA_USE_QMLAP=1 DSA_QMLAP_DECODE_ONLY=1
export DSA_QMLAP_GRAPH=0 DSA_QMLAP_GRAPH_INDEXER=0 DSA_QMLAP_GRAPH_QUANT=0
# 重新启动服务、跑同一 benchmark -> Q
export DSA_USE_QMLAP=0
# 再跑 -> R2
```

内部等价命令：`best_version_20261201/reference_a5/run_main_arm_a5_fusion.sh`
（`ARM=Q1`）+ `arm_env_a5/graph_qmlap.env`；runner 会给 Q1 自动加
`DSA_USE_QMLAP=1` 和 QMLAP 的 `PYTHONPATH`（`quant_mla_prolog/source` +
`CANN_DSL_ROOT`）。

验收（按优先级）：

1. **算子级**：QMLAP kernel ≤32 µs；同设备拆解基线 ≈66.5 µs，比值 ≥2.0×。
2. **DSA 单层**：41-op 窗口 516→482 µs/layer（−34 µs/layer，−6.6%）。
3. **4 req/DP 稳态**：完整 decode 52.01→51.77 ms/step（−0.24 ms，−0.46%）；
   主模型 49.04→48.79；草稿 1.83 不变；衔接 1.14→1.15。
4. **32k/256 benchmark**：TPOT 方向不差于 R1/R2，output/QPS 不下降；
   `>5 s ITL = 0`。TPOT 差异小于 R1/R2 漂移时，只能判“无回退”，不能判收益。
5. **capture/replay**：日志里 QMLAP 只在 decode 被调用；measured 窗口没有
   QMLAP eager 慢调用；无 graph break / 回退。

### 7.4 需要检查的日志

| 日志 | 期望 |
|---|---|
| `DSA_USE_QMLAP preprocess probe` | `reasons=[]`，`rope=0`，`has_indexer=True` |
| `DSA_USE_QMLAP enabled: wd=...` | 三个 weight/scale 形状正确 |
| `DSA_USE_QMLAP indexer MXFP8: weight=(2048,4096) scale=(32,4096,2)` | `wq_b` 量化成功 |
| `DSA_QMLAP_DECODE_ONLY: native fallback weights converted to NZ` | 回退权重已 NZ |
| `QMLAP ... capture` / `graph replay` | 32 个 decode size 捕获，无失败 |
| `QMLAP eager call`（`DSA_QMLAP_COUNT=1`） | measured 窗口不应增长 |

---

## 8. 常见失败模式（复现时先排查这些）

| 现象 | 原因 | 处理 |
|---|---|---|
| TPOT 57.9 ms、ITL max ~9.2 s | QMLAP 用在了 prefill/mixed eager | 确认 `DSA_QMLAP_DECODE_ONLY=1` 且门控代码在 `_forward_impl` 生效 |
| prefill 阶段 TPOT 39.8 ms | native 回退用了 ND 权重 | 确认 §4.1.3 的 `maybe_trans_nz(..., customize_dtype=torch.float8_e4m3fn)` 执行 |
| QMLAP 根本没启用 | NoPE 限制或 `wq_b` 未量化被判不支持 | 确认 §4.1.2 两处放行都改了，probe `reasons=[]` |
| `quant_mla_prolog` import 失败 | `cannbotdsl` 缺失 / wheel 缺 `reinterpret` | 用 0.8.0 dev 源码树，`PYTHONPATH` 加 `$CANN_DSL_ROOT` |
| 首调用卡 8~10 s 或 measured 出现 5 s 尾 | 新 T 首次 AOT 编译 | capture 覆盖所有 serving T，或 `DSA_QMLAP_PREWARM=1` |
| indexer 报 `QMLAP tuple q_c requires the MXFP8 wq_b` | `wq_b` 初始化没挂到 KPool backend | 确认 §4.1.3 的 `for target in (self.indexer, backend)` |
| C1 方案每步 +2.7~3.1 ms | 权重准备额外 ~313 MB 常驻内存（wq_b fp8 [N,K] + NZ + head BF16）缩小 KV cache，prefix-cache 驱逐变多；kernel 本身不慢，NOOP3（只 import 不准备权重）= QA | 不要在本 PR 叠加 C1；修复方向是复用已有 `_qmlap_wq_b_fp8` [K,N]（需 kernel 支持转置 GEMM） |
| 带 RoPE 模型报 `qk dim D ... 256` | `mla_prolog` 不支持 `weight_uk` D=256 | 本 PR 只支持 NoPE；带 RoPE 用 native/其它 op |
| `mla_prolog_v3` native 回退失败 | `qk_rope_head_dim==0` 时 `mla_prolog` 需要无 RoPE 入口 | 使用 baseline native prefill 路径，不要强行走 `mla_prolog` |

---

## 9. 测试计划（PR 必须带）

### 9.1 CPU 单测

1. **路由/eligibility**（扩展 `tests/ut/attention/test_mla_prolog_v3_route.py`）：
   - `DSA_USE_QMLAP=1` + MXFP8 + NoPE + BF16 `wq_b` → `PROLOG_V3`；
   - `DSA_USE_QMLAP=0` + NoPE → native（现有行为不变）；
   - 非 MXFP8 → 不进 QMLAP；
   - 带 RoPE → 不进 QMLAP。
2. **decode-only 门控**：构造 `attn_metadata`，验证
   `num_prefills==0 && num_decode_tokens>0` 才保留 `PROLOG_V3`，其余置
   `NATIVE`。
3. **tuple 消费**（可用 fake tensor / monkeypatch）：`q_c=(q_t, q_scale)`
   时走 `npu_quant_matmul` 分支；`q_c` 是普通 tensor 时走原 `self.wq_b`。

### 9.2 算子精度

- 跑上游 `test_quant_mla_prolog.py` 的 CPU golden，要求全部 acceptance
  PASS（Q、QR、cache、descale）。
- 增加一个 GLM 几何的 case：`dim=6144, q_lora=2048, kv_lora=512, N=64,
  Dn=256, Dr=0`，`T=8/16/32/64`，验证输出 shape/dtype 与 descale 形状。

### 9.3 整网精度（PR 合并前必须补）

最优版本报告只有算子 golden，没有整网精度记录。建议：

- 同一 checkpoint、同一 prompt 集，基线 vs QMLAP 对比：
  - 输出 logits / top-k token 一致性（FP8 容差内）；
  - DSA indexer topk 索引一致率；
  - 任务精度（如 GSM8K / 业务集）不下降。
- 如果整网精度没有通过，PR 不应默认开启 QMLAP，只能作为 opt-in。

### 9.4 E2E 性能

按 §7.3 的 R1/Q/R2 同 session 流程，至少两次独立 session；报告
TPOT/output/QPS、`>5 s ITL`、4 req/DP 四列。不要用单次跨 session 的
差值当结论。

---

## 10. 建议的 PR 拆分与英文描述

### 10.1 拆分

1. **PR-A（本 PR，vllm-ascend）**：只含 `sfa_v1.py` +
   `indexer_kpool.py` 集成（+ 可选 `indexer.py`）和单测。标题：
   `[Feature][Attention] Add optional fused MLA prolog
   (quant_mla_prolog) for GLM NoPE DSA decode`。
2. **PR-B（算子仓库，单独提）**：`quant_mla_prolog` 的源码/打包/发布；
   当前上游 `34cc00f` 已有源码，具体是“加 sample”还是“加打包/版本”，
   取决于目标仓库和 maintainer 要求。
3. **PR-C（可选，vllm 仓库）**：`VLLM_STEP_TIMING` 计时插桩；不属于优化，
   可单独提或只留在内部。
4. **另开 PR**：KQSFAV quad-merge、C1 indexer prologue、KeyPool token-kv；
   这三项整网未采用，不要混进本 PR。

### 10.2 英文 PR 描述（可直接粘贴）

```markdown
### What this PR does

Adds an optional fused MLA-prolog path for GLM-5.3 NoPE DSA layers on
Ascend 950. The new path uses the CANNBot-DSL `quant_mla_prolog` operator
(cannbot-dsl commit 34cc00f) to replace the 10+ kernel MLA prolog chain
(Q/KV projections, two RMSNorms, MX quantization, W_KB absorption, KV
packing and scatter) with one MIX kernel, returning FP8 QR plus E8M0
scales for the DSA indexer.

The fused path is enabled only for pure decode batches
(`DSA_QMLAP_DECODE_ONLY=1`, captured by vLLM's `FULL_DECODE_ONLY` graph);
prefill and mixed prefill+decode batches keep the existing native
PROLOG_V3 path. This avoids the eager host-launch cost of the fused
operator outside the decode graph.

### Results

- Operator: 31.5–31.9 us vs 66.5 us for the decomposed 11-kernel chain
  (2.06–2.11x), same device/session.
- DSA layer: 516.1 -> 481.9 us/layer (-6.63%, -34.2 us/layer);
  19 DSA layers => about -0.65 ms/step.
- 4 req/DP serving steady state: full decode 52.01 -> 51.77 ms/step
  (-0.46%); target model 49.04 -> 48.79 ms/step.
- 8-node 32k/256 benchmark: TPOT 33.4 -> 33.1 ms (-0.9%), output
  480.0 -> 483.7 tok/s; this is within run-to-run drift, so we do not
  claim a verified end-to-end win there.

### Scope

Required: `vllm_ascend/attention/sfa_v1.py` and
`vllm_ascend/attention/indexer_kpool.py`.

Dependency: the fused `quant_mla_prolog` operator is provided by a separate
operator PR/package (cannbot-dsl `34cc00f`); it is imported as
`from quant_mla_prolog import quant_mla_prolog` and is not vendored here.

Optional: `vllm_ascend/attention/indexer.py` for the SFA indexer backend.

Not included: KQSFAV quad-merge, C1 indexer prologue, KeyPool token-kv.
Those are separate experiments and were not positive end-to-end.

### Testing

- Upstream CPU golden: Q / QR / KV cache / descale acceptance PASS.
- New CPU tests for PROLOG_V3 routing, decode-only gating, and tuple q_c.
- Same-session R1/Q/R2 benchmark with 32768 input / 256 output / 64 req /
  concurrency 32 / DP8; no >5 s ITL, no graph break.
```

### 10.3 commit message 建议

```
[Feature][Attention] Add optional QMLAP fused MLA prolog for GLM NoPE DSA

Fuse the GLM-5.3 NoPE DSA MLA prolog into one CANNBot-DSL
quant_mla_prolog kernel and consume its (FP8 QR, E8M0 scale) output in
the KPool indexer. Enable only for pure decode; prefill/mixed keep the
native PROLOG_V3 path and NZ weights.

Operator: 31.5-31.9 us vs 66.5 us decomposed (2.06-2.11x).
DSA layer: 516.1 -> 481.9 us (-6.63%). 4 req/DP full decode:
52.01 -> 51.77 ms/step (-0.46%).
```

---

## 11. 风险与限制（写进 PR 的 Known limitations）

1. **只支持 NoPE + MXFP8**：`qk_rope_head_dim != 0` 或非 MXFP8 的层不会
   进入 QMLAP；带 RoPE 的 `mla_prolog` D=256 也不支持，继续 native。
2. **只支持 BF16 indexer `wq_b`**：QMLAP 初始化时一次性量化成 MXFP8；
   已经是量化权重的 `wq_b` 需要额外适配（KPool 的 tuple 分支会报错）。
3. **decode-only**：prefill/mixed 必须走 native，否则 TPOT/ITL 严重回归。
   native 回退权重必须显式转 NZ。
4. **依赖 CANNBot-DSL dev 源**：0.8.2 wheel 缺 `reinterpret`；官方 CI 需要
   固定一个兼容的 DSL 版本，否则无法 import。
5. **整网收益小**：4 req/DP −0.46%，8 机 32k/256 的 −0.9% 在漂移内；
   不要把它宣传成两位数收益。收益与 DSA 层数、decode 占比成正比。
6. **首调用编译**：8.7 s/T；32 个 decode size capture ≈4m41s。线上需要
   prewarm 或 capture 覆盖所有 serving T。
7. **整网精度未在本报告验收**：只有算子 CPU golden；合并前必须补
   logits/topk/任务精度对比。
8. **平台限定**：Ascend950DT（A5）+ CANN 9.2.1 + torch_npu 2.10.0.post7；
   其它 SoC/CANN 未验证。

---

## 附录 A：本目录文件

```
report/pr/
  README_QMLAP_PR.md                       # 本文件
  op/cannbot-dsl-34cc00f/
    quant_mla_prolog.py                    # 上游源码，SHA ab0876c2...
    test_quant_mla_prolog.py               # 上游 CPU golden，SHA 3c064f03...
    README.md                              # 上游 sample README，SHA 7559b082...
  patches/
    sfa_v1.full.diff                       # 工作树 vs base 的完整 diff（含调试 hunk）
    indexer_kpool.full.diff                # 完整 diff（含 C1/tokenkv/case_dump hunk）
    indexer.full.diff                      # indexer.py 的 QMLAP 改动
    vllm_step_timing.full.diff             # 可选 VLLM_STEP_TIMING 插桩
  evidence/
    BEST_VERSION.md                        # 最优版本说明
    BEST_VERSION.env                       # 最优版本 env 断言
    REPORT_20261130_QMLAP_FUSION.md        # 融合方案与整网数据
    graph_baseline.env                     # 基线 env
    graph_qmlap.env                        # QMLAP env
```

> `patches/*.full.diff` 是**完整工作树 diff**，不是可直接提交的干净 patch。
> 只取本文 §4 标为 required 的 hunk；带 `DSA_QMLAP_GRAPH*`、`DSA_IDXPRO_*`、
> `CASE_DUMP`、`token_kv`、`_qmlap_indexer_graph_*`、trace/count 的 hunk
> 都是实验代码。base 前进后行号会偏移，用 `git apply --3way` 或按 hunk
> 手工摘；不要 `git apply` 整份文件。

### A.1 hunk 取舍速查

| diff | hunk（按出现顺序） | 取舍 |
|---|---|---|
| `sfa_v1.full.diff` | 文件头 + `_qmlap_prewarm` | `import os` 必须；prewarm 可选 |
| | `DSA_USE_QMLAP preprocess probe` + eligibility | reasons 两处必须；probe 日志可选 |
| | `qmlap_layer` NoPE 放行 | 必须 |
| | `wq_b` 未量化放行 | 必须 |
| | `DSA_QMLAP_HYBRID` | 排除 |
| | QMLAP init（权重/scale/wq_b/NZ 回退） | 必须；删掉 `DSA_QMLAP_NATIVE` 分支 |
| | `_qmlap_op` 调用 + `DSA_QMLAP_MIN_T` | 调用必须；MIN_T 可选 |
| | `_qmlap_capture_graph` / `_qmlap_call` / trace | 排除（最优版本全关） |
| | `_sfa_preprocess_prolog_v3_qmlap` | 必须（按 §4.1.5 精简） |
| | decode-only 门控 | 必须 |
| `indexer_kpool.full.diff` | trace globals / imports | 排除 |
| | `indexer_prologue_qw_e4` 注册 + `_init_idxpro_fused` | 排除（C1） |
| | `_qmlap_indexer_graph_*` | 排除 |
| | tuple `q_c` 消费 | 必须（按 §4.2 精简） |
| | `q_descale` / `CASE_DUMP` / `token_kv` | 排除（C1/tokenkv） |
| `indexer.full.diff` | `_qmlap_wq_b_fp8` 分支 | 可选（SFA indexer） |
| `vllm_step_timing.full.diff` | 全部 | 可选（仅计时） |

## 附录 B：关键数字与证据路径

- `best_version_20261201/BEST_VERSION.md`：最优 env、`.180` R1/Q2、4 req/DP 表
  （本目录 `evidence/BEST_VERSION.md` 有副本）
- `report/REPORT_20261130_QMLAP_FUSION.md`：算子 2.06–2.11×、单层 −6.63%、
  decode-only 修复过程（本目录 `evidence/` 有副本）
- `optimize/final_ops/quant_mla_prolog/VERSION.json`：算子版本、精度、性能
- `report/dsa_profiling/REPORT_20261127_QMLAP_MAIN_A5_124_FINAL.md`：A5-124
  整网过程数据
- `report/csv/glm5.3-flash演化记录.xlsx`：J/K 两行（基线 / 最优版本）
