# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Env-gated, one-shot operator case capture for E2E replay.

Set ``DSA_DUMP_CASE_DIR`` to enable.  Only global rank 0 writes, only after
``DSA_DUMP_CASE_MIN_CALL`` matching calls (default 200) so model warm-up and
graph capture are not captured, and never while an NPU graph is being captured.
The capture is deliberately disabled by default; it is not part of the
performance path.
"""

from __future__ import annotations

import json
import os
import pathlib
import threading

import torch

CASE_DUMP_DIR = os.environ.get("DSA_DUMP_CASE_DIR", "")
CASE_DUMP_ENABLED = bool(CASE_DUMP_DIR)
_MIN_CALL = int(os.environ.get("DSA_DUMP_CASE_MIN_CALL", "200"))

_LOCK = threading.Lock()
_COUNTS: dict[str, int] = {}
_DUMPED: set[str] = set()


def _is_rank0() -> bool:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
    except Exception:
        pass
    return os.environ.get("RANK", "0") in ("0", "")


def _is_capturing() -> bool:
    try:
        return bool(torch.npu.is_current_stream_capturing())
    except Exception:
        return False


def _cpu_copy(value: torch.Tensor) -> torch.Tensor:
    return value.detach().to("cpu").contiguous()


def maybe_dump_case(name: str, *, min_calls: int | None = None, **payload) -> bool:
    """Save the first post-warm-up call of *name* on rank 0, once.

    Tensor values are copied to CPU; tuples/lists of tensors are flattened as
    ``<key>_0``, ``<key>_1``, ... .  Non-tensor values are stored verbatim.
    Returns True when a case was written.
    """
    if not CASE_DUMP_ENABLED:
        return False
    if not _is_rank0() or _is_capturing():
        return False

    threshold = _MIN_CALL if min_calls is None else int(min_calls)
    with _LOCK:
        call_index = _COUNTS.get(name, 0) + 1
        _COUNTS[name] = call_index
        if name in _DUMPED or call_index < threshold:
            return False
        _DUMPED.add(name)

    root = pathlib.Path(CASE_DUMP_DIR) / name
    root.mkdir(parents=True, exist_ok=True)

    saved: dict[str, object] = {}
    meta: dict[str, object] = {}
    copied: dict[int, torch.Tensor] = {}
    for key, value in payload.items():
        if torch.is_tensor(value):
            items = [(key, value)]
        elif isinstance(value, (tuple, list)) and any(torch.is_tensor(x) for x in value):
            items = [(f"{key}_{i}", x) for i, x in enumerate(value)]
        else:
            saved[key] = value
            if isinstance(value, (bool, int, float, str)) or value is None:
                meta[key] = value
            continue
        for item_key, tensor in items:
            if not torch.is_tensor(tensor):
                saved[item_key] = tensor
                continue
            # q/kv aliases often point at the same tensor; copy each storage once.
            ident = id(tensor)
            if ident not in copied:
                copied[ident] = _cpu_copy(tensor)
            saved[item_key] = copied[ident]
            meta[item_key] = {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "device": str(tensor.device),
            }

    path = root / "dp0_call0.pt"
    tmp = root / f".dp0_call0.pt.{os.getpid()}.tmp"
    torch.save(saved, tmp)
    os.replace(tmp, path)
    (root / "meta.json").write_text(
        json.dumps(
            {
                "op": name,
                "call_index": call_index,
                "rank": int(os.environ.get("RANK", "0") or 0),
                "pid": os.getpid(),
                "tensors": meta,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return True
