#!/usr/bin/env python3
"""Check that the e4 kernel never writes its input buffers.

In-model, `hidden` and the QMLAP tuple (qr, descale_qr) are live model
tensors.  If the fused kernel overruns into an input, the model state is
silently corrupted for every later step - which matches the C1 symptom set
(acceptance collapse even when the pool op is fed native outputs, NOUT arm).

Run at several T buckets and verify every input tensor is bit-unchanged.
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
    _, _, qr_full, dqr = out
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
    wqb_nz = to_nz(w_fp8)
    head_nz = to_nz(head_w.to(torch.bfloat16))
    dwqb_f = ws.reshape(n_heads * d, -1, 2).contiguous()
    scale = float(d ** -0.5 * n_heads ** -0.5)
    sin = torch.zeros(64, 64, dtype=torch.float32, device=dev)
    cos = torch.ones(64, 64, dtype=torch.float32, device=dev)

    bad = 0
    for t in (8, 16, 24, 40, 48, 56, 64):
        if t > t_full:
            continue
        g = torch.Generator(device="cpu").manual_seed(300 + t)
        hidden = torch.randn(t, dim, generator=g).to(torch.bfloat16).to(dev)
        qr = qr_full[:t].contiguous()
        dqr_t = dqr_paired[:t].contiguous()
        # Canaries clone every input; compare after the kernel.
        h0 = hidden.clone()
        q0 = qr.clone()
        d0 = dqr_t.clone()
        e4.indexer_prologue_qw(
            hidden, qr, wqb_nz, head_nz, dqr_t, dwqb_f,
            sin[:t], cos[:t], softmax_scale=scale,
        )
        torch.npu.synchronize()
        dh = (hidden.view(torch.uint8) != h0.view(torch.uint8)).sum().item()
        dq = (qr.view(torch.uint8) != q0.view(torch.uint8)).sum().item()
        dd = (dqr_t.view(torch.uint8) != d0.view(torch.uint8)).sum().item()
        ok = (dh == 0 and dq == 0 and dd == 0)
        bad += 0 if ok else 1
        print("[guard] T=%2d hidden_changed=%d qr_changed=%d dsc_changed=%d %s"
              % (t, dh, dq, dd, "OK" if ok else "*** INPUT OVERRUN ***"))
    print("[guard] done, bad T buckets:", bad)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
