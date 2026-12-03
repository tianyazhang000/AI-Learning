#!/bin/bash
# Run the fused-indexer-prologue probe on an A5 host against one NPU.
# Usage: ASCEND_RT_VISIBLE_DEVICES=4 bash run_probe_a5.sh [--t 32] [--iters 20]
set -uo pipefail
W=/mnt/share/t00893162/10t_inference/optimize/indexer_prologue_qw_glm
DSL=/mnt/share/y00882530/pr-maintainer-20261114/dsl080
source /usr/local/Ascend/cann/set_env.sh
source /mnt/share/t00893162/10t_inference/network/venv-e2e/bin/activate
export PYTHONPATH="$W/source:$DSL:${PYTHONPATH:-}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$W/runtime/torch_extensions}"
export ASCEND_CACHE_PATH="${ASCEND_CACHE_PATH:-$W/runtime/ascend_cache}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-4}"
export IPQW_EXPORT_T="${IPQW_EXPORT_T:-8,16,24,32,48,64}"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$ASCEND_CACHE_PATH"
echo "[probe] python=$(command -v python3) dev=$ASCEND_RT_VISIBLE_DEVICES $(date)"
python3 -B "$W/harness/bench_probe.py" "$@"
