#!/usr/bin/env python3
"""Fused indexer query parity across T buckets and under NPUGraph replay.

The in-model C1 arm still collapses draft acceptance (median 1.0) even after
the BF16 quant fix that made T=32 standalone parity exact, and it costs
~2 ms/step at T=16.  This script checks the two remaining suspects:

  1. T buckets other than 32 (8/16/48/64) take a different kernel plan and may
     quantize differently from native.
  2. Capturing the op in an NPUGraph and replaying it may reuse stale
     arguments (wrong T plan, stale pointers) so the in-graph query differs
     from an eager call on the same inputs.

Usage (container, venv-e2e + DSL):
  ASCEND_RT_VISIBLE_DEVICES=4 PYTHONPATH=source:<dsl> python3 -B parity_graph.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

HARNESS = Path("/mnt/share/t00893162/10t_inference/optimize/dsa_c2_fusion/harness")
SOURCE = Path("/mnt/share/t00893162/10t_inference/optimize/indexer_prologue_qw_glm/source")
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(SOURCE))

from qmlap_case import make_npu_case  # noqa: E402
import indexer_prologue_qw_e4 as e4  # noqa: E402
from indexer_prologue_qw_format import to_nz  # noqa: E402


def build(dev, t, w_fp8, ws, dwqb_f, head_bf16_nz, sin, cos, qr_full, dqr_paired, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    hidden = torch.randn(t, 6144, generator=g).to(torch.bfloat16).to(dev)
    qr = qr_full[:t].contiguous()
    dqr = dqr_paired[:t].contiguous()
    return hidden, qr, dqr


def native(hidden, qr, dqr, w_fp8_t, w_scale_t, n_heads, d):
    t = qr.shape[0]
    q_li = torch_npu.npu_quant_matmul(
        qr, w_fp8_t, w_scale_t,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=dqr,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
        output_dtype=torch.bfloat16,
    ).view(t, n_heads, d)
    q8, dsc8 = torch_npu.npu_dynamic_quant(q_li, dst_type=torch.float8_e4m3fn)
    dsc8 = torch.where(dsc8 == 0, torch.ones_like(dsc8), dsc8)
    return q8, dsc8


def fused(hidden, qr, dqr, wqb_nz, head_nz, dwqb_f, sin, cos, scale):
    return e4.indexer_prologue_qw(
        hidden, qr, wqb_nz, head_nz, dqr, dwqb_f, sin, cos, softmax_scale=scale
    )


def _u8(x):
    return x.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else x


def cmp(name, qa, qb, da, db):
    qa, qb = _u8(qa), _u8(qb)
    n_diff = (qa != qb).sum().item()
    dmax = (da - db).abs().max().item()
    ok = "OK " if n_diff == 0 else "BAD"
    print("  [%s] %-22s q_diff=%d/%d  dsc_max=%.3g"
          % (ok, name, n_diff, qa.numel(), dmax))


def main() -> int:
    torch.npu.set_device("npu:0")
    vals, attrs, module = make_npu_case("npu:0")
    out = module.quant_mla_prolog(*vals, **attrs)
    torch.npu.synchronize()
    q_mla, dq, qr_full, dqr = out
    t_full = qr_full.shape[0]
    ql = qr_full.shape[1]
    dqr_paired = dqr.reshape(t_full, -1, 2)
    dev = qr_full.device
    dim, n_heads, d = 6144, 32, 128

    torch.manual_seed(0)
    wq_b = (torch.randn(n_heads * d, ql, device=dev) * 0.02).to(torch.bfloat16)
    head_w = (torch.randn(n_heads, dim, device=dev) * 0.02).to(torch.float16).float()
    w_fp8, w_scale = torch_npu.npu_dynamic_mx_quant(wq_b, dst_type=torch.float8_e4m3fn)
    ws = w_scale.reshape(n_heads * d, -1)
    if ws.shape[1] % 2:
        ws = torch.nn.functional.pad(ws, (0, 1), value=0)
    w_fp8_t = w_fp8.transpose(0, 1).contiguous()
    w_scale_t = ws.reshape(n_heads * d, -1, 2).transpose(0, 1).contiguous()
    wqb_nz = to_nz(w_fp8)
    head_nz = to_nz(head_w.to(torch.bfloat16))
    dwqb_f = ws.reshape(n_heads * d, -1, 2).contiguous()
    scale = float(d ** -0.5 * n_heads ** -0.5)
    sin = torch.zeros(64, 64, dtype=torch.float32, device=dev)
    cos = torch.ones(64, 64, dtype=torch.float32, device=dev)

    print("[parity-graph] qr full T=%d" % t_full)
    for t in (8, 16, 24, 32, 40, 48):
        if t > t_full:
            continue
        print("T=%d" % t)
        h1, qr1, dqr1 = build(dev, t, w_fp8, ws, dwqb_f, head_nz, sin, cos,
                              qr_full, dqr_paired, seed=100 + t)
        q8, dsc8 = native(h1, qr1, dqr1, w_fp8_t, w_scale_t, n_heads, d)
        qf, df, wf = fused(h1, qr1, dqr1, wqb_nz, head_nz, dwqb_f,
                           sin[:t], cos[:t], scale)
        torch.npu.synchronize()
        cmp("eager-vs-native", qf, q8.view(torch.uint8), df, dsc8)

        # Capture with static buffers, then replay on the SAME inputs.
        sx = torch.empty_like(h1)
        sq = torch.empty_like(qr1)
        sd = torch.empty_like(dqr1)
        sx.copy_(h1); sq.copy_(qr1); sd.copy_(dqr1)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            qg, dg, wg = e4.indexer_prologue_qw(
                sx, sq, wqb_nz, head_nz, sd, dwqb_f, sin[:t], cos[:t],
                softmax_scale=scale,
            )
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        cmp("graph-same-input", qg, q8.view(torch.uint8), dg, dsc8)

        # Perturb the static inputs: the replay must track them.
        h2, qr2, dqr2 = build(dev, t, w_fp8, ws, dwqb_f, head_nz, sin, cos,
                              qr_full, dqr_paired, seed=900 + t)
        sx.copy_(h2); sq.copy_(qr2); sd.copy_(dqr2)
        graph.replay()
        torch.npu.synchronize()
        qe2, de2, we2 = fused(h2, qr2, dqr2, wqb_nz, head_nz, dwqb_f,
                              sin[:t], cos[:t], scale)
        torch.npu.synchronize()
        n_diff = (_u8(qg) != _u8(qe2)).sum().item()
        dmax = (dg - de2).abs().max().item()
        print("  [%s] %-22s q_diff=%d/%d  dsc_max=%.3g"
              % ("OK " if n_diff == 0 else "BAD", "graph-vs-eager-newinput",
                 n_diff, qg.numel(), dmax))
        del graph
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
