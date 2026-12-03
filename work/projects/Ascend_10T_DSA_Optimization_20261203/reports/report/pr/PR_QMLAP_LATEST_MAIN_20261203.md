# PR 标题与描述 — QMLAP decode-only 接入（latest main）

- 目标仓库：`vllm-project/vllm-ascend`
- 分支：`main`
- 当前 commit：`11724848d93fc8dd6c0144027f3818e3b9faaa00`
- Base：`6b4d41666331194e442dc12344cdc7f335a4b4dd`
- 说明：下面 **Title / Description** 可直接复制到 GitHub；文末“内部备注”提交前删掉。

---

## Title

```text
[Feature][Attention] Integrate CANNBot-DSL quant_mla_prolog for GLM NoPE decode
```

## Description

### What this PR does / why we need it?

This PR adds an **optional** fused MLA-prolog path for GLM-5.3 **NoPE** DSA
layers, backed by CANNBot-DSL's `quant_mla_prolog` kernel. The fused operator
replaces the decomposed prolog chain (down projections, RMSNorm, MXFP8 dynamic
quantization, up projection / WKB absorption, and KV-cache write) with one MIX
kernel.

Scope of the integration:

- Only NoPE layers (`qk_rope_head_dim == 0`) with MXFP8
  `fused_qkv_a_proj` / `q_proj` (`AscendW8A8MXFP8DynamicLinearMethod`) and a
  BF16 `wq_b` indexer are eligible.
- Opt-in via `DSA_USE_QMLAP=1`.
- With `DSA_QMLAP_DECODE_ONLY=1`, QMLAP is used **only for pure-decode
  batches**; prefill and mixed prefill+decode batches stay on the native
  prolog. This avoids the eager host-launch cost of the fused op outside the
  FULL decode graph.
- The fused operator is **not vendored**. It comes from the separate
  CANNBot-DSL package (`quant_mla_prolog`) and must be importable at runtime.
  Default behavior is unchanged when the env vars are not set.
- Related operator PR: `<CANNBot-DSL quant_mla_prolog PR link>`; tested with
  CANNBotDSL runtime 0.8.4 and the enum/ND weight ABI.

Changes by file:

- `vllm_ascend/attention/sfa_v1.py`
  - QMLAP init/eligibility for NoPE + MXFP8, weight/scale preparation
    (ND `(O,K)` weights, E8M0 `(O,K/64,2)` scales), MXFP8 `wq_b` copy for the
    indexer, native-fallback weights converted to NZ, decode-only gate, and
    the QMLAP invoke adaptor.
- `vllm_ascend/attention/indexer_kpool.py`
  - Consume QMLAP's `(fp8 qr, E8M0 scale)` pair directly through
    `npu_quant_matmul` instead of dequantizing and re-quantizing.
- `vllm_ascend/attention/indexer.py`
  - Same consumption for the SFA indexer backend.

Why: the prolog is a measurable hot spot in decode. At the operator level the
fused kernel is **2.06–2.11×** faster than the decomposed chain
(66.51 µs → 31.5–31.9 µs per layer; latest sample: 35.1 µs with the ND weight
contract). End-to-end the gain is intentionally small and decode-only; see
the measurements below.

### Does this PR introduce _any_ user-facing change?

Yes, but **opt-in only**:

- New environment variables `DSA_USE_QMLAP` and `DSA_QMLAP_DECODE_ONLY`.
- When enabled, the process requires the external `quant_mla_prolog` package
  (CANNBot-DSL). When disabled, behavior is unchanged.
- No public API/CLI change.

Intended usage (decode-only; setting only `DSA_USE_QMLAP` would also route
prefill/mixed batches through the eager QMLAP path and is not recommended):

```bash
export DSA_USE_QMLAP=1
export DSA_QMLAP_DECODE_ONLY=1
vllm serve <model> ... --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'
```

A release-note fragment should be added after the PR number is assigned (the
feature is off by default).

### How was this patch tested?

**Operator level (torch_npu profiler kernel duration):**

| item | decomposed baseline | QMLAP | change |
|---|---:|---:|---:|
| MLA prolog / layer | 66.51 µs (T=32) | 31.5–31.9 µs (NZ, T=32); 35.1 µs (ND, T=8) | **2.06–2.11×** (NZ) |
| DSA layer (41 ops, older stack) | 516.1 µs | 481.9 µs | −34.2 µs/layer (−6.63%) |

The operator's CPU golden test (Q / QR / KV cache / descale) belongs to the
separate CANNBot-DSL PR. It was **not re-run** here: the latest sample's
`--no-golden` microbench was used for timing, and the E2E benchmark used
dummy weights.

**End-to-end (decode-only, GLM-5.3-Flash 10T):**

Test bed: Ascend 950DT (A5), 8 cards, EP8 (TP1 × DP8 × EP8), prefill and
decode colocated, `cudagraph_mode=FULL_DECODE_ONLY`, speculative decoding
(DSpark, 7 draft tokens), FP8 KV cache. Benchmark: input 32768, output 256,
64 requests, concurrency 32 (4 req/DP), two baseline runs around one QMLAP
run in the same session.

| metric | baseline R1 / R2 | QMLAP | change |
|---|---:|---:|---:|
| per-request ITL median, 4 req/DP | 50.067 / 49.848 ms | **49.558 ms** | **−0.400 ms (−0.80%) vs pooled baseline**, Welch t = −8.6 |
| 4 req/DP full decode step (older stack) | 52.01 ms | 51.77 ms | −0.24 ms/step (−0.46%) |
| 4 req/DP main-model step (older stack) | 49.04 ms | 48.79 ms | −0.25 ms |

Notes:

- The benchmark environment used here had a **0% prefix-cache hit rate**, so
  the summary `ITL average` and TPOT are dominated by mixed prefill+decode
  steps and are not a clean QMLAP metric. The per-request ITL median isolates
  the pure-decode mode and is the metric quoted above.
- The 1 req/DP, 8-token pure-decode floor was neutral (45.39 vs 45.44/45.36
  ms), so the gain is specific to the 4 req/DP serving shape and is small.
- Model-level accuracy with real checkpoint weights was **not** run in this
  performance setup (the benchmark used `--load-format dummy`); the operator
  CPU golden is the numerical evidence so far. The feature is off by default.

**Tested versions:**

- vllm-ascend `6b4d41666` + this patch
- vLLM `c410543d9` (v0.34.0 lane); the dummy-draft benchmark needed an
  unrelated local vLLM shape guard, not included in this PR
- CANN 9.3.0 nightly A5, torch 2.10.0+cpu, torch_npu 2.10.0.post7
- CANNBot-DSL master `a0a22dc`, CANNBotDSL runtime 0.8.4

### Checklist

#### Testing

- [ ] **Boundary / edge-case coverage**: The vllm-ascend change is an opt-in
  dispatch path; the operator's own precheck validates shapes and dtypes.
  No new vllm-ascend unit tests are added in this PR.
- [ ] **Regression test**: N/A (new opt-in feature, default path unchanged).
- [ ] **Error / failure path coverage**: QMLAP is only selected for eligible
  layers; enabling it without the external package fails at import. Not
  covered by a unit test in this PR.
- [ ] **Meaningful & reliable tests**: Operator tests live in the CANNBot-DSL
  PR; vllm-ascend E2E was run manually.
- [x] **Performance impact**: operator and E2E measurements are attached
  above; default path is unchanged.

---

## 内部备注（提交前删除）

**可宣称的收益：**

- 算子级 2.06–2.11×（66.51 → 31.5–31.9 µs，NZ；ND 35.1 µs）。
- 旧栈 4 req/DP：完整 step −0.24 ms（−0.46%），主模型 −0.25 ms。
- latest main 4 req/DP：每请求 ITL 中位数 −0.400 ms（−0.80%），Welch t=−8.6。
- 纯 decode 旧栈 floor：−0.6~0.75 ms/step。

**不要写：**

- 大幅整网吞吐/TPOT 提升；
- 用 `ITL avg`/TPOT 当 QMLAP 证据；
- 在 latest main 上宣称旧栈的 −0.6~0.75 ms/step；
- 模型级精度已验证（本次 E2E 是 dummy 权重）。

**PR 拆分：**

- 本 PR：vllm-ascend 集成（3 文件），不 vendor 算子；
- 另一个 PR：CANNBot-DSL `quant_mla_prolog` 算子 + 测试；
- vLLM 侧 DSpark dummy-draft shape guard 是本次 benchmark 的兼容补丁，
  不应混进 vllm-ascend PR，等 vLLM 修复或单独说明。

**内部证据：**

- `report/qmlap/QMLAP_REPRODUCTION_20261203.md`
- `git_commit/qmlap_decode_only/VERIFY_LATEST_MAIN.md`
- `report/csv/glm5.3-flash演化记录.xlsx` 行 J/K
