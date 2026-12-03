#!/usr/bin/env python3
"""Parity: fused indexer query (e4 op) vs the native model path, on the REAL
QMLAP qr/scale layouts.

The C1N arm on .114 collapsed the draft acceptance length to 1.00 while the
QMLAP-only arm stayed at ~7.5, so the fused query path changes the top-k
enough to matter.  This script isolates the numerics:

  qr + descale_qr  <- quant_mla_prolog fixture (the model's own output)
  native: npu_quant_matmul(qr, wq_b_mxfp8^T) -> npu_dynamic_quant
  fused : indexer_prologue_qw_e4(...)
  compare dequantized q and the per-(token,head) descale.

Usage (inside a node/container with the venv and DSL):
  ASCEND_RT_VISIBLE_DEVICES=4 PYTHONPATH=source:<dsl> python3 -B parity_indexer.py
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


def main() -> int:
    torch.npu.set_device("npu:0")
    vals, attrs, module = make_npu_case("npu:0")
    out = module.quant_mla_prolog(*vals, **attrs)
    torch.npu.synchronize()
    q_mla, dq, qr, dqr = out
    print("[parity] QMLAP out:", [(tuple(t.shape), str(t.dtype)) for t in out])
    t = qr.shape[0]
    ql = qr.shape[1]
    if dqr.numel() == 0:
        print("[parity] no descale_qr from the fixture; cannot continue")
        return 2
    dqr_paired = dqr.reshape(t, -1, 2)
    print("[parity] qr", tuple(qr.shape), qr.dtype, "dqr", tuple(dqr.shape), dqr.dtype,
          "-> paired", tuple(dqr_paired.shape))

    dev = qr.device
    torch.manual_seed(0)
    dim, n_heads, d = 6144, 32, 128
    hidden = torch.randn(t, dim, dtype=torch.bfloat16, device=dev)
    wq_b = (torch.randn(n_heads * d, ql, device=dev) * 0.02).to(torch.bfloat16)
    head_w = (torch.randn(n_heads, dim, device=dev) * 0.02).to(torch.float16).float()

    # Native path exactly like sfa_v1 + indexer_kpool.
    w_fp8, w_scale = torch_npu.npu_dynamic_mx_quant(wq_b, dst_type=torch.float8_e4m3fn)
    ws = w_scale.reshape(n_heads * d, -1)
    if ws.shape[1] % 2:
        ws = torch.nn.functional.pad(ws, (0, 1), value=0)
    w_fp8_t = w_fp8.transpose(0, 1).contiguous()
    w_scale_t = ws.reshape(n_heads * d, -1, 2).transpose(0, 1).contiguous()
    q_li = torch_npu.npu_quant_matmul(
        qr,
        w_fp8_t,
        w_scale_t,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=dqr_paired,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
        output_dtype=torch.bfloat16,
    ).view(t, n_heads, d)
    q8, dsc8 = torch_npu.npu_dynamic_quant(q_li, dst_type=torch.float8_e4m3fn)
    dsc8 = torch.where(dsc8 == 0, torch.ones_like(dsc8), dsc8)
    ref_w = (torch.nn.functional.linear(hidden.float(), head_w) * (d ** -0.5) * (n_heads ** -0.5))

    # Fused path.
    dwqb_f = ws.reshape(n_heads * d, -1, 2).contiguous()
    sin = torch.zeros(t, 64, dtype=torch.float32, device=dev)
    cos = torch.ones(t, 64, dtype=torch.float32, device=dev)
    q_f, dsc_f, w_f = e4.indexer_prologue_qw(
        hidden,
        qr,
        to_nz(w_fp8),
        to_nz(head_w.to(torch.bfloat16)),
        dqr_paired,
        dwqb_f,
        sin,
        cos,
        softmax_scale=float(d ** -0.5 * n_heads ** -0.5),
    )
    torch.npu.synchronize()

    deq_native = q8.float() * dsc8[..., None]
    deq_fused = q_f.view(torch.float8_e4m3fn).float() * dsc_f[..., None]
    cos_sim = torch.nn.functional.cosine_similarity(
        deq_native.flatten(), deq_fused.flatten(), dim=0
    ).item()
    max_abs = (deq_native - deq_fused).abs().max().item()
    print("[parity] q dequant cos=%.6f max_abs=%.5f" % (cos_sim, max_abs))
    print("[parity] dsc native vs fused: max_abs=%.6g  ratio med=%.6f"
          % ((dsc8 - dsc_f).abs().max().item(),
             (dsc_f / dsc8.clamp_min(1e-30)).median().item()))
    print("[parity] head w: max_abs=%.6g (ref max %.4f)"
          % ((w_f - ref_w).abs().max().item(), ref_w.abs().max().item()))
    nz = (dsc8 > 0) & (dsc_f > 0)
    rel = ((deq_native - deq_fused).abs() / deq_native.abs().clamp_min(1e-6))[nz]
    print("[parity] q rel: median=%.5f p99=%.5f" % (rel.median().item(), rel.quantile(0.99).item()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
