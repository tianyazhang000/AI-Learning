#!/usr/bin/env python3
"""Kernel-only timing for the GLM indexer-prologue port.

The public host entry spends most of its per-call time in Python planning and
allocation, which a captured decode graph does not pay on replay.  This probe
replicates ``_pack_and_run`` once (compiled launcher + preallocated outputs)
and then loops the compiled call, so the number is host-launch + device time
with almost no wrapper.

Usage:
  ASCEND_RT_VISIBLE_DEVICES=4 PYTHONPATH=source:/mnt/share/y00882530/pr-maintainer-20261114/dsl080 \
    python3 -B bench_kernel.py [--t 32] [--iters 200]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "source"))

import indexer_prologue_qw as ip  # noqa: E402
from indexer_prologue_qw_format import to_nz  # noqa: E402

DIM, QL, N, D, DR = 6144, 2048, 32, 128, 64


def loop_us(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=int, default=32)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()
    torch.npu.set_device(0)
    t = args.t
    dev = torch.device("npu:0")
    torch.manual_seed(0)

    x = torch.randn(t, DIM, dtype=torch.bfloat16, device=dev)
    qr = (torch.randn(t, QL, device=dev) / 8.0).to(torch.float8_e4m3fn)
    wq = (torch.randn(N * D, QL, device=dev) / 16.0).to(torch.float8_e4m3fn)
    head_w = (torch.randn(N, DIM, device=dev) * 0.02).to(torch.float16).float()
    dqr = torch.full((t, QL // 64, 2), 127, dtype=torch.uint8, device=dev)
    dwq = torch.full((N * D, QL // 64, 2), 127, dtype=torch.uint8, device=dev)
    rope_sin = torch.zeros(t, DR, dtype=torch.float32, device=dev)
    rope_cos = torch.ones(t, DR, dtype=torch.float32, device=dev)
    wq_nz = to_nz(wq)
    head_bf16 = to_nz(head_w.to(torch.bfloat16))

    softmax_scale = float(D) ** -0.5 * float(N) ** -0.5
    geo = ip.Geometry(DIM, QL, N, D, DR, ip.resolve_cube_cores())
    op = ip._plan_for(t, geo)
    p = op.p
    n_tiles = (t + p.base_m - 1) // p.base_m
    partial_rows = p.n_head_blocks * n_tiles * p.base_m if p.w_workspace else 0
    workspace = torch.empty((partial_rows + p.used_cores, N), dtype=torch.float32, device=dev)
    q_flat = torch.empty((t, N * (D // 2)), dtype=torch.uint8, device=dev)
    dsc_flat = torch.empty((t, N * (D // 64) * 2), dtype=torch.uint8, device=dev)
    w_out = torch.empty((t, N), dtype=torch.float32, device=dev)
    lut = ip._lut_cache(dev)

    run = ip._run_for(op, geo)
    qr_in = qr.view(torch.uint8)
    dqr_in = dqr.reshape(t, -1, 2).view(torch.uint8)
    dwqb = dwq.reshape(N * D, -1, 2).view(torch.uint8)

    def kernel_call():
        run(
            x.view(torch.bfloat16),
            qr_in,
            wq_nz.view(torch.uint8),
            head_bf16.view(torch.bfloat16),
            dqr_in,
            dwqb,
            rope_sin,
            rope_cos,
            lut,
            q_flat,
            dsc_flat,
            w_out,
            workspace,
            t,
            float(softmax_scale),
        )

    # ---- native three-op reference (host + device) ----
    w_fp8_t = wq.t().contiguous()
    w_scale_t = dwq.reshape(N * D, -1).reshape(N * D, -1, 2).transpose(0, 1).contiguous()

    def native():
        q_li = torch_npu.npu_quant_matmul(
            qr,
            w_fp8_t,
            w_scale_t,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=dqr,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32],
            output_dtype=torch.bfloat16,
        ).view(t, N, D)
        w = torch.nn.functional.linear(x.float(), head_w) * softmax_scale
        q8, qd = torch_npu.npu_dynamic_quant(q_li, dst_type=torch.float8_e4m3fn)
        qd.masked_fill_(qd == 0, 1.0)
        return q8, qd, w

    print(f"[kernel] T={t} plan base_m={p.base_m} nhb={p.n_head_blocks} grid={p.used_cores}")
    kernel_call()
    torch.npu.synchronize()
    native()
    torch.npu.synchronize()
    fused_us = loop_us(kernel_call, args.warmup, args.iters)
    native_us = loop_us(native, args.warmup, args.iters)
    print(f"[kernel] fused compiled-call {fused_us:8.2f} us")
    print(f"[kernel] native three-op    {native_us:8.2f} us (host+device loop)")
    print(f"[kernel] ratio              {fused_us / native_us:.3f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
