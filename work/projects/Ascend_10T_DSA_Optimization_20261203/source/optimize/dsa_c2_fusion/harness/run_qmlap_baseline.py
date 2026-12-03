#!/usr/bin/env python3
"""Time the frozen QMLAP DSA-layer case on NPU (event timing)."""
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qmlap_case import make_npu_case  # noqa: E402


def event_times(fn, warmup=10, repeat=50):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    st = [torch.npu.Event(enable_timing=True) for _ in range(repeat)]
    en = [torch.npu.Event(enable_timing=True) for _ in range(repeat)]
    for i in range(repeat):
        st[i].record()
        fn()
        en[i].record()
    torch.npu.synchronize()
    xs = sorted(st[i].elapsed_time(en[i]) * 1000.0 for i in range(repeat))
    return {
        "min": xs[0],
        "p10": xs[max(0, int(0.1 * len(xs)) - 1)],
        "median": statistics.median(xs),
        "mean": statistics.mean(xs),
    }


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(HERE), "results", "qmlap_baseline.json"
    )
    torch.npu.set_device("npu:0")
    vals, attrs, module = make_npu_case("npu:0")
    out_tuple = module.quant_mla_prolog(*vals, **attrs)
    torch.npu.synchronize()
    rec = {
        "shape": {"tokens": 32, "q_lora": 2048, "heads": 64, "dn": 256, "dr": 0},
        "output_shapes": [list(x.shape) for x in out_tuple],
        "device_event_us": event_times(lambda: module.quant_mla_prolog(*vals, **attrs)),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(rec, f, indent=2, sort_keys=True)
    print(json.dumps(rec, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
