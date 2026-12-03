#!/usr/bin/env python3
"""Top-k sensitivity proxy for the fused indexer query.

The model's PoolKeyIndexer selects the top 2100 of ~22820 pooled keys per
query token from scores that combine the per-head query dot products with the
per-head weights.  This script takes the REAL QMLAP qr/descale output, runs
the native path and the fused e4 kernel, then compares the top-2100 sets on a
shared random key matrix (same keys for both).  It measures how many index
slots a 1-ulp query difference flips, i.e. how much spec-decode acceptance the
C1 numerics can cost.

Usage (container, venv-e2e + DSL):
  ASCEND_RT_VISIBLE_DEVICES=4 PYTHONPATH=source:<dsl> python3 -B parity_topk.py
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

TOPK = 2100
NKEYS = 22820


def main() -> int:
    torch.npu.set_device("npu:0")
    vals, attrs, module = make_npu_case("npu:0")
    out = module.quant_mla_prolog(*vals, **attrs)
    torch.npu.synchronize()
    q_mla, dq, qr, dqr = out
    if dqr.numel() == 0:
        print("[topk] no descale_qr from the fixture; cannot continue")
        return 2
    t = qr.shape[0]
    ql = qr.shape[1]
    dqr_paired = dqr.reshape(t, -1, 2)

    dev = qr.device
    torch.manual_seed(0)
    dim, n_heads, d = 6144, 32, 128
    hidden = torch.randn(t, dim, dtype=torch.bfloat16, device=dev)
    wq_b = (torch.randn(n_heads * d, ql, device=dev) * 0.02).to(torch.bfloat16)
    head_w = (torch.randn(n_heads, dim, device=dev) * 0.02).to(torch.float16).float()

    # Native path (exactly sfa_v1 + indexer_kpool native branch).
    w_fp8, w_scale = torch_npu.npu_dynamic_mx_quant(wq_b, dst_type=torch.float8_e4m3fn)
    ws = w_scale.reshape(n_heads * d, -1)
    if ws.shape[1] % 2:
        ws = torch.nn.functional.pad(ws, (0, 1), value=0)
    w_fp8_t = w_fp8.transpose(0, 1).contiguous()
    w_scale_t = ws.reshape(n_heads * d, -1, 2).transpose(0, 1).contiguous()
    q_li = torch_npu.npu_quant_matmul(
        qr, w_fp8_t, w_scale_t,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=dqr_paired,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
        output_dtype=torch.bfloat16,
    ).view(t, n_heads, d)
    q8, dsc8 = torch_npu.npu_dynamic_quant(q_li, dst_type=torch.float8_e4m3fn)
    dsc8 = torch.where(dsc8 == 0, torch.ones_like(dsc8), dsc8)
    w_native = torch.nn.functional.linear(hidden.float(), head_w).to(torch.bfloat16)
    w_native = (w_native * (float(d) ** -0.5 * n_heads ** -0.5)).float()

    # Fused path.
    dwqb_f = ws.reshape(n_heads * d, -1, 2).contiguous()
    sin = torch.zeros(t, 64, dtype=torch.float32, device=dev)
    cos = torch.ones(t, 64, dtype=torch.float32, device=dev)
    q_f, dsc_f, w_f = e4.indexer_prologue_qw(
        hidden, qr, to_nz(w_fp8), to_nz(head_w.to(torch.bfloat16)),
        dqr_paired, dwqb_f, sin, cos,
        softmax_scale=float(d ** -0.5 * n_heads ** -0.5),
    )
    torch.npu.synchronize()

    q_nat = q8.float() * dsc8[..., None]
    q_fus = q_f.view(torch.float8_e4m3fn).float() * dsc_f[..., None]
    n_diff = (q8.view(torch.uint8) != q_f.view(torch.uint8)).sum().item()
    print("[topk] q codes differing: %d / %d (%.4f%%)"
          % (n_diff, q8.numel(), 100.0 * n_diff / q8.numel()))

    # Shared pooled-key matrix (bf16, like the read side dequantizes to).
    torch.manual_seed(1)
    keys = torch.randn(NKEYS, d, dtype=torch.float32, device=dev).to(torch.bfloat16)

    def scores(q: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # [T, N, D] x [K, D] -> [T, K] with per-head weights.
        s = torch.einsum("tnd,kd->tnk", q.float(), keys.float())
        return (s * w[..., None]).sum(dim=1)

    s_nat = scores(q_nat, w_native)
    s_fus = scores(q_fus, w_f)
    k_nat = s_nat.topk(TOPK, dim=1).indices
    k_fus = s_fus.topk(TOPK, dim=1).indices
    hits = sum(len(set(k_nat[i].tolist()) & set(k_fus[i].tolist())) for i in range(t))
    print("[topk] top-%d overlap: %d / %d (%.4f%%), flips/row avg %.1f"
          % (TOPK, hits, t * TOPK, 100.0 * hits / (t * TOPK),
             (t * TOPK - hits) / t))
    # Rank agreement on the score difference (how close the boundary races are).
    gap = (s_nat.gather(1, k_nat[:, :1]) - s_nat.gather(1, k_fus[:, :1])).abs()
    print("[topk] score scale: max|s|=%.3f  boundary gap med=%.3g"
          % (s_nat.abs().max().item(), gap.median().item()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
