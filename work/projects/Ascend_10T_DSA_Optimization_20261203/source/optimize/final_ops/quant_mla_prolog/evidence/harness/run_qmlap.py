"""Run the CANNBot-DSL fused quant_mla_prolog on the trace-shaped GLM case.

Trace case (DP0 #-29..-19):
  dim=6144, q_lora=2048, kv_lora=512, N=64, (Dn,Dr)=(256,0) NoPE,
  W8A8 MXFP8 activations/weights, C8 KV cache (FP8 E4M3 group128, 528 B slot),
  T=32, PA_BSND, return_qr=True (indexer q_c).

Uses the official cannbot-dsl sample and its CPU golden/test helpers.

Run:
  ASCEND_RT_VISIBLE_DEVICES=4 PYTHONPATH=<dsl080> \
    python3 -I -B harness/run_qmlap.py --out-dir results/run_qmlap --iters 5
"""

import argparse
import csv
import glob
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

DSL_DEFAULT = "/mnt/share/y00882530/pr-maintainer-20261114/dsl080"
REPO_DEFAULT = "/mnt/share/y00882530/cannbotdsl-pr-20261103/cannbot-dsl"
SAMPLE_REL = "samples/quant_mla_prolog/quant_mla_prolog.py"
TEST_REL = "test/quant_mla_prolog/test_quant_mla_prolog.py"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dsl-root", default=DSL_DEFAULT)
    ap.add_argument("--repo-root", default=REPO_DEFAULT)
    ap.add_argument("--sample", default=None,
                    help="override path to quant_mla_prolog.py")
    ap.add_argument("--test", default=None,
                    help="override path to test_quant_mla_prolog.py")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=50)
    ap.add_argument("--no-golden", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    sys.path.insert(0, args.dsl_root)

    import torch
    import torch_npu

    repo = Path(args.repo_root)
    test_path = Path(args.test) if args.test else repo / TEST_REL
    sample_path = Path(args.sample) if args.sample else repo / SAMPLE_REL
    test = load_module("qmlap_test", test_path)
    sample = load_module("quant_mla_prolog_mod", sample_path)
    operator = sample.quant_mla_prolog

    dim, ql, heads, dn, dr = 6144, 2048, 64, 256, 0
    qm, wm, nz, cache_mode, rope_mode = 1, 1, False, 0, 0
    cpu_args, weights, attrs = test.make_inputs(
        qm, wm, nz, cache_mode, dn, dr, rope_mode,
        tokens=args.tokens, ql=ql, dim=dim, heads=heads,
    )
    attrs = dict(attrs)
    attrs.update(qr_scale=1.0, kvr_scale=1.0, norm_eps=1e-5, return_qr=True)

    width = 512 + 2 * dr + 16 if qm == 1 else 512 + dr
    initial_cache = (
        torch.full((args.blocks, args.block_size, 1, width), 0x35, dtype=torch.uint8)
        .view(torch.float8_e4m3fn)
    )
    index = torch.arange(args.tokens, dtype=torch.int64)
    cpu_args[11] = initial_cache.clone()
    cpu_args[12] = index

    record = {
        "case": "qmlap_trace_shape",
        "shape": {"T": args.tokens, "dim": dim, "q_lora": ql, "kv_lora": 512,
                  "N": heads, "Dn": dn, "Dr": dr, "cache_blocks": args.blocks,
                  "block_size": args.block_size, "slot_bytes": width},
        "modes": {"qkv_quant_mode": qm, "w_qr_quant_mode": wm, "nz": nz,
                  "cache_mode": cache_mode, "rope_mode": rope_mode},
        "dsl_root": args.dsl_root,
        "repo_root": args.repo_root,
    }

    golden_ok = None
    expected = observed = golden_cache = None
    if not args.no_golden:
        t0 = time.time()
        expected, observed = test.golden_with_observations(
            test.quant_mla_prolog_golden, cpu_args, attrs
        )
        golden_cache = cpu_args[11].clone()
        cpu_args[11] = initial_cache.clone()
        record["golden_seconds"] = round(time.time() - t0, 2)
        print("golden_seconds", record["golden_seconds"], flush=True)

    device_weights = [
        torch_npu.npu_format_cast(w.npu(), 29) if nz else w.npu() for w in weights
    ]
    device_args = [
        cpu_args[0].npu(),
        *device_weights,
        *(v.npu() if v is not None else None for v in cpu_args[4:]),
    ]

    # Latest cannbot-dsl requires enum instances; old sample accepted ints.
    for key, enum_name in (
        ("w_qr_quant_mode", "WQrQuantMode"),
        ("qkv_quant_mode", "QkvQuantMode"),
        ("cache_mode", "CacheMode"),
        ("rope_mode", "RopeMode"),
    ):
        enum_cls = getattr(sample, enum_name, None)
        if enum_cls is not None and key in attrs and not isinstance(attrs[key], enum_cls):
            attrs[key] = enum_cls(attrs[key])
    sample.quant_mla_prolog_precheck(*device_args, **attrs)
    torch.npu.synchronize()
    t0 = time.time()
    actual = operator(*device_args, **attrs)
    torch.npu.synchronize()
    record["first_call_seconds"] = round(time.time() - t0, 2)
    print("first_call_seconds", record["first_call_seconds"], flush=True)

    if not args.no_golden:
        gating = test.compare_for_acceptance(
            tuple(v.cpu() for v in actual), expected,
            device_args[11].cpu(), golden_cache, cpu_args, attrs, observed,
        )
        record["precision"] = [
            {k: (v if not isinstance(v, torch.Tensor) else "tensor")
             for k, v in m.items() if k in ("name", "passed", "gating", "method")}
            for m in gating
        ]
        golden_ok = not [m for m in gating if m.get("gating", True)
                         and not m.get("passed", False)]
        record["precision_pass"] = bool(golden_ok)
        print("precision_pass", record["precision_pass"], flush=True)

    # Warm up then profile the fused kernel.
    for _ in range(5):
        operator(*device_args, **attrs)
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
            operator(*device_args, **attrs)
        torch.npu.synchronize()

    csvs = sorted(glob.glob(os.path.join(args.out_dir, "**", "kernel_details.csv"),
                            recursive=True))
    rows = []
    for path in csvs:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                rows.append(row)
    record["profile_rows"] = [
        {"name": r.get("Name"), "type": r.get("Type"),
         "dur_us": r.get("Duration(us)"), "block": r.get("Block Num"),
         "mix": r.get("Mix Block Num"),
         "aic_mac": r.get("aic_mac_ratio"), "aic_mte2": r.get("aic_mte2_ratio"),
         "aiv_vec": r.get("aiv_vec_ratio"), "aiv_scalar": r.get("aiv_scalar_ratio")}
        for r in rows
    ]
    # The fused op should produce one main kernel per call.
    fused = [r for r in rows
             if "mla" in (r.get("Name") or "").lower()
             or "prolog" in (r.get("Name") or "").lower()]
    if fused:
        durs = [float(r["Duration(us)"]) for r in fused]
        record["fused_kernel"] = {
            "n": len(durs), "min": min(durs), "median": statistics.median(durs),
            "max": max(durs), "names": sorted({r.get("Name") for r in fused}),
        }

    # Secondary device-event timing.
    with torch.no_grad():
        for _ in range(10):
            operator(*device_args, **attrs)
        torch.npu.synchronize()
        starts = [torch.npu.Event(enable_timing=True) for _ in range(args.repeat)]
        ends = [torch.npu.Event(enable_timing=True) for _ in range(args.repeat)]
        for i in range(args.repeat):
            starts[i].record()
            operator(*device_args, **attrs)
            ends[i].record()
        torch.npu.synchronize()
        times = [starts[i].elapsed_time(ends[i]) * 1000.0 for i in range(args.repeat)]
    record["device_event_us"] = {
        "min": min(times), "p10": sorted(times)[len(times) // 10],
        "median": statistics.median(times), "max": max(times),
    }

    with open(os.path.join(args.out_dir, "run_summary.json"), "w") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0 if record.get("precision_pass", True) else 2


if __name__ == "__main__":
    sys.exit(main())
