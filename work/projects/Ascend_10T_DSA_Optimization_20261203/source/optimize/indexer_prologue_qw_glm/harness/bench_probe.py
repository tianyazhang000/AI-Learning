#!/usr/bin/env python3
"""Probe: fused indexer prologue qproj+head+quant vs the native three-op path.

Runs only with an NPU.  The fused side is the upstream ``indexer_prologue_qw``
sample with its geometry frozen to the GLM-5.3 axis set (dim=6144,
q_lora=2048, N=32, D=128, Dr=64) and Dr=64 identity RoPE, so its number is an
upper bound for a NoPE variant.  The native side mirrors
``Glm5NextKPoolIndexerBackend.forward``:

    npu_quant_matmul(qr, wq_b_fp8, w_scale, ...)   # qproj
    F.linear(hidden.float(), head_weight_f32)      # head
    npu_dynamic_quant(q, e4m3)                     # per-(token,head) quant

Usage:
  ASCEND_RT_VISIBLE_DEVICES=4 PYTHONPATH=source:/mnt/share/y00882530/pr-maintainer-20261114/dsl080 \
    python3 -I bench_probe.py [--iters 20] [--t 32]
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "source"))

import indexer_prologue_qw as ipqw  # noqa: E402
from indexer_prologue_qw_format import to_nz  # noqa: E402


def time_event(fn, warmup: int, iters: int) -> float:
    # torch.npu.Event.elapsed_time returns 2**64 on this CANN/torch_npu build,
    # so time a pipelined loop instead: launches stay async and the divide by
    # iters gives per-call cost (host launch or device, whichever is slower).
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def build_inputs(t: int, dim: int, q_lora: int, n_heads: int, d: int, dr: int):
    dev = torch.device("npu:0")
    torch.manual_seed(0)
    x = torch.randn(t, dim, dtype=torch.bfloat16, device=dev)
    qr = (torch.randn(t, q_lora, device=dev) / 8.0).to(torch.float8_e4m3fn)
    wq = (torch.randn(n_heads * d, q_lora, device=dev) / 16.0).to(torch.float8_e4m3fn)
    head_w = (torch.randn(n_heads, dim, device=dev) * 0.02).to(torch.float16).float()
    # paired E8M0 bytes, 127 == 2**0.  Values are irrelevant to timing.
    dqr = torch.full((t, q_lora // 64, 2), 127, dtype=torch.uint8, device=dev)
    dwq = torch.full((n_heads * d, q_lora // 64, 2), 127, dtype=torch.uint8, device=dev)
    rope_sin = torch.zeros(t, dr, dtype=torch.float32, device=dev)
    rope_cos = torch.ones(t, dr, dtype=torch.float32, device=dev)
    return x, qr, wq, head_w, dqr, dwq, rope_sin, rope_cos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=int, default=32)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()
    torch.npu.set_device(0)
    t = args.t
    dim, q_lora, n_heads, d, dr = 6144, 2048, 32, 128, 0
    softmax_scale = float(d) ** -0.5 * float(n_heads) ** -0.5

    # The kernel needs a nonzero rope width; identity rope at Dr=64 prices the
    # NoPE model conservatively (the rope pass is included).
    dr_kernel = 64
    x, qr, wq, head_w, dqr, dwq, rope_sin, rope_cos = build_inputs(
        t, dim, q_lora, n_heads, d, dr_kernel
    )
    wq_nz = to_nz(wq)
    head_bf16 = to_nz(head_w.to(torch.bfloat16))

    # ---- native three-op path (mirrors indexer_kpool.py) ----
    w_fp8_t = wq.t().contiguous()  # [q_lora, N*D]
    ws = dwq.reshape(n_heads * d, -1)
    w_scale_t = ws.reshape(n_heads * d, -1, 2).transpose(0, 1).contiguous()

    def native_qproj():
        return torch_npu.npu_quant_matmul(
            qr,
            w_fp8_t,
            w_scale_t,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=dqr,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32],
            output_dtype=torch.bfloat16,
        )

    def native():
        q_li = native_qproj().view(t, n_heads, d)
        w = torch.nn.functional.linear(x.float(), head_w) * softmax_scale
        q8, qd = torch_npu.npu_dynamic_quant(q_li, dst_type=torch.float8_e4m3fn)
        qd.masked_fill_(qd == 0, 1.0)
        return q8, qd, w

    def native_head():
        return torch.nn.functional.linear(x.float(), head_w) * softmax_scale

    q_li_sample = native_qproj().view(t, n_heads, d)

    def native_quant():
        return torch_npu.npu_dynamic_quant(q_li_sample, dst_type=torch.float8_e4m3fn)

    # ---- fused probe ----
    q_out = torch.empty(t, n_heads, d // 2, dtype=torch.uint8, device=qr.device)
    dsc_out = torch.empty(t, n_heads, 2, 2, dtype=torch.uint8, device=qr.device)
    w_out = torch.empty(t, n_heads, dtype=torch.float32, device=qr.device)

    def fused():
        return ipqw.indexer_prologue_qw(
            x,
            qr,
            wq_nz,
            head_bf16,
            dqr,
            dwq,
            rope_sin,
            rope_cos,
            softmax_scale=softmax_scale,
            q=q_out,
            descale_q=dsc_out,
            w=w_out,
        )

    print(f"[probe] T={t} dim={dim} q_lora={q_lora} N={n_heads} D={d} Dr={dr_kernel}")

    # Native results first: they survive a fused-path failure.
    q_li = native_qproj()
    print("[probe] native_qproj shape", tuple(q_li.shape))
    q_li_sample.copy_(q_li.view(t, n_heads, d))
    native_us = {}
    native_us["native_qproj"] = time_event(native_qproj, args.warmup, args.iters)
    native_us["native_head"] = time_event(native_head, args.warmup, args.iters)
    native_us["native_quant"] = time_event(native_quant, args.warmup, args.iters)
    native_us["native_total"] = time_event(native, args.warmup, args.iters)
    for k, v in native_us.items():
        print(f"[probe] {k:14s} {v:8.2f} us")
    print(
        "[probe] sum(qproj+head+quant) "
        f"{native_us['native_qproj'] + native_us['native_head'] + native_us['native_quant']:.2f} us"
    )

    print("[probe] compiling/launching fused kernel (first call may take minutes) ...")
    try:
        t0 = time.perf_counter()
        fused()
        torch.npu.synchronize()
        print(f"[probe] fused first call {time.perf_counter() - t0:.1f}s")
        print("[probe] fused q shape", tuple(q_out.shape), "dsc", tuple(dsc_out.shape), "w", tuple(w_out.shape))
        fused_us = time_event(fused, args.warmup, args.iters)
        print(f"[probe] fused_total    {fused_us:8.2f} us")
        print(f"[probe] fused vs native-total {fused_us / native_us['native_total']:.3f}x")
    except Exception as exc:  # noqa: BLE001 - probe must keep the native numbers
        import traceback
        traceback.print_exc()
        print(f"[probe] FUSED FAILED: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
