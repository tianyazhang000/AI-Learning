#!/usr/bin/env python3
"""Offline-parse raw Ascend profiler dumps under <arm>/prof into kernel_details.csv."""
import sys, glob, os
from pathlib import Path
import torch_npu  # noqa: F401
from torch_npu.profiler.profiler import analyse

arm = Path(sys.argv[1])
prof = arm / "prof"
dirs = sorted(p for p in glob.glob(str(prof / "**" / "*_ascend_pt"), recursive=True) if os.path.isdir(p))
print("[parse] found", len(dirs), "rank dirs")
for d in dirs[:2]:
    try:
        analyse(d, max_process_number=8)
        print("[parse] ok", d)
    except Exception as exc:
        print("[parse] fail", d, repr(exc))
print("[parse] csv:", len(glob.glob(str(prof / "**" / "kernel_details.csv"), recursive=True)))
