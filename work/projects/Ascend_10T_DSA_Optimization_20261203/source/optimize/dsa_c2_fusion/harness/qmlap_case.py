"""Build a frozen QMLAP DSA-layer case using the operator's own test fixture.

The fixture is the same one used by the QMLAP precision tests; this module only
moves it to NPU and invokes the public quant_mla_prolog entry.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

SRC = Path("/mnt/share/dsa_ops/qmlap_work_20261130/optimize/final_ops/quant_mla_prolog/source")
TEST_FILE = SRC / "test_quant_mla_prolog.py"


def load_module():
    if "qmlap_source" not in sys.modules:
        spec = importlib.util.spec_from_file_location("qmlap_source", SRC / "quant_mla_prolog.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules["qmlap_source"] = mod
    return sys.modules["qmlap_source"]


def load_make_inputs():
    spec = importlib.util.spec_from_file_location("qmlap_test_fixture", TEST_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_inputs


def make_npu_case(device: str = "npu:0"):
    """Return (inputs, attrs, module) for the GLM NoPE decode shape.

    qm=1 (KV FP8 per-token/group), wm=1 (MXFP8), NZ weights, NoPE
    (Dr=0, rope_mode=0), T=32, q_lora=2048, 64 heads x 256.
    """
    import torch_npu  # noqa: F401

    make_inputs = load_make_inputs()
    cpu_args, weights, attrs = make_inputs(
        1, 1, True, 0, 256, 0, 0, tokens=32, ql=2048, heads=64
    )
    device_weights = [
        torch_npu.npu_format_cast(weight.npu(), 29) if True else weight.npu()
        for weight in weights
    ]
    vals = [cpu_args[0].npu(), *device_weights]
    vals.extend(value.npu() if value is not None else None for value in cpu_args[4:])
    return vals, attrs, load_module()
