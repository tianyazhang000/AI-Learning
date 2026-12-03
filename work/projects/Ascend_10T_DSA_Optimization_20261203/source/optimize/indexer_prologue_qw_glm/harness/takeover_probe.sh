#!/bin/bash
# Wait for the A5 host to be fully idle (end of the B5 stage), then run the
# C1 fused-indexer-prologue probe on one NPU.  The reservation is manual from
# here: the caller extends/finishes the job.
set -uo pipefail
W=/mnt/share/t00893162/10t_inference/optimize/indexer_prologue_qw_glm
LOG=$W/logs/probe_t32_$(date +%m%d_%H%M%S).log
idle=0
# Wait for the B5 stage process to exit first, then for all 8 NPUs to free.
for _ in $(seq 1 240); do
  if ! kill -0 208552 2>/dev/null; then
    idle=$(npu-smi info 2>/dev/null | grep -c 'No running processes found in NPU')
    [ "${idle:-0}" -eq 8 ] && break
  fi
  sleep 10
done
{
  echo "[takeover] NPU_IDLE=$idle/8 $(date +%T)"
  if [ "${idle:-0}" -ne 8 ]; then
    echo "[takeover] ABORT: host never went idle"
    exit 5
  fi
  ASCEND_RT_VISIBLE_DEVICES=4 bash "$W/harness/run_probe_a5.sh" --t 32 --iters 20
} 2>&1 | tee -a "$LOG"
echo "[takeover] DONE rc=${PIPESTATUS[0]} $(date +%T) log=$LOG"
