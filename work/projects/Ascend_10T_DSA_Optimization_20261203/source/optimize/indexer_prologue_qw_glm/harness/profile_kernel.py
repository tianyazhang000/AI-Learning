#!/usr/bin/env python3
"""Kernel-duration profile: fused indexer prologue vs native three ops.

torch.npu.Event timing returns garbage on this CANN build, so read kernel
durations from the profiler instead.

Usage:
  ASCEND_RT_VISIBLE_DEVICES=4 PYTHONPATH=source:<dsl> python3 -B profile_kernel.py \
      --out-dir logs/prof_t32 --iters 5
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import statistics
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "source"))
sys.path.insert(0, str(HERE))

import bench_kernel as bk  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--t", type=int, default=32)
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.npu.set_device(0)

    # Reuse bench_kernel's setup by running its main with iters=1 to build state,
    # then re-create the closures here; simpler: import and copy the setup.
    t = args.t
    DIM, QL, N, D, DR = bk.DIM, bk.QL, bk.N, bk.D, bk.DR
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
    wq_nz = bk.to_nz(wq)
    head_bf16 = bk.to_nz(head_w.to(torch.bfloat16))
    softmax_scale = float(D) ** -0.5 * float(N) ** -0.5

    import indexer_prologue_qw as ip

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

    def fused():
        run(
            x.view(torch.bfloat16), qr_in, wq_nz.view(torch.uint8), head_bf16.view(torch.bfloat16),
            dqr_in, dwqb, rope_sin, rope_cos, lut, q_flat, dsc_flat, w_out, workspace,
            t, float(softmax_scale),
        )

    w_fp8_t = wq.t().contiguous()
    w_scale_t = dwq.reshape(N * D, -1).reshape(N * D, -1, 2).transpose(0, 1).contiguous()

    def native():
        q_li = torch_npu.npu_quant_matmul(
            qr, w_fp8_t, w_scale_t,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=dqr, pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32], output_dtype=torch.bfloat16,
        ).view(t, N, D)
        w = torch.nn.functional.linear(x.float(), head_w) * softmax_scale
        q8, qd = torch_npu.npu_dynamic_quant(q_li, dst_type=torch.float8_e4m3fn)
        qd.masked_fill_(qd == 0, 1.0)
        return q8, qd, w

    for _ in range(3):
        fused()
        native()
    torch.npu.synchronize()

    exp = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
    )
    handler = torch_npu.profiler.tensorboard_trace_handler(args.out_dir)
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=exp,
        on_trace_ready=handler,
    ):
        for _ in range(args.iters):
            fused()
            native()
        torch.npu.synchronize()

    csvs = sorted(glob.glob(os.path.join(args.out_dir, "**", "kernel_details.csv"), recursive=True))
    if not csvs:
        print("NO kernel_details.csv")
        return 2
    rows = []
    for path in csvs:
        with open(path, newline="") as f:
            rows.extend(csv.DictReader(f))
    agg = {}
    for r in rows:
        name = r.get("Type") or r.get("Name") or "?"
        try:
            dur = float(r.get("Duration(us)") or 0.0)
        except ValueError:
            continue
        agg.setdefault(name, []).append(dur)
    print(f"[prof] {len(rows)} kernel rows from {len(csvs)} csv")
    for name in sorted(agg, key=lambda k: -sum(agg[k])):
        ds = agg[name]
        print(f"[prof] {name:42s} n={len(ds):3d} med={statistics.median(ds):8.2f} tot={sum(ds):10.2f} us")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
