#!/bin/bash
# Run one prepared A5-124 stage: R1 -> Q -> R2, same host/session.
#
# Usage (on A5-124 host, as root):
#   STAGE=A1 bash run_stage_a5_fusion.sh
#   STAGE=B4 bash run_stage_a5_fusion.sh
#
# Stages: A1 (QMLAP graph stack), B4 (all fusions), B3 (quadmerge+KeyPool),
#         B1 (quadmerge only), B2 (KeyPool only).
set -uo pipefail

STAGE=${STAGE:?usage: STAGE=A1|B4|B3|B1|B2 bash run_stage_a5_fusion.sh}
T=/mnt/share/t00893162/10t_inference
W=$T/network/stack/results/ep8_qmlap_main_20261125
RUN=$W/run_main_arm_a5_fusion.sh
ENVD=$W/arm_env_a5
OUT=$W
ARM_TIMEOUT=${ARM_TIMEOUT:-3600}

BASEENV=$ENVD/baseline.env
case "$STAGE" in
  FULLGRAPH) QENV=$ENVD/graph_qmlap.env;   QARM=Q1; BASEENV=$ENVD/graph_baseline.env ;;
  A1) QENV=$ENVD/A1_qgraph.env;            QARM=Q1 ;;
  B4) QENV=$ENVD/B4_all.env;               QARM=Q1 ;;
  B4NQ) QENV=$ENVD/B4_noquant.env;         QARM=Q1 ;;
  B3) QENV=$ENVD/B3_quadmerge_keypool.env; QARM=R1 ;;
  B1) QENV=$ENVD/B1_quadmerge.env;         QARM=R1 ;;
  B2) QENV=$ENVD/B2_keypool.env;           QARM=R1 ;;
  *) echo "unknown STAGE=$STAGE" >&2; exit 2 ;;
esac
TRACE=$OUT/trace_${STAGE}_Q

echo "[stage] $STAGE a5-124 base=$BASEENV qenv=$QENV qarm=$QARM"
date

idle=$(npu-smi info 2>/dev/null | grep -c 'No running processes found in NPU')
echo "[stage] host NPU_IDLE=${idle:-?}/8"
if [ "${idle:-0}" -ne 8 ]; then
  echo "[stage] ABORT: host does not have 8 idle NPUs" >&2; exit 5
fi

run_one() {  # run_one <env_file> <stamp> <arm> [trace_dir]
  local envf=$1 stamp=$2 arm=$3 trace=${4:-}
  local res=$OUT/${stamp}_${arm}
  echo "[stage] launch $stamp arm=$arm env=$(basename "$envf") trace=${trace:-none}"
  (
    set -a
    . "$envf"
    set +a
    export STAMP="$stamp"
    [ -n "$trace" ] && export DSA_QMLAP_TRACE_DIR="$trace"
    timeout "$ARM_TIMEOUT" bash "$RUN" "$arm"
  )
  local rc=$?
  echo "[stage] $stamp rc=$rc"
  if [ -f "$res/status.txt" ]; then
    echo "[stage] $stamp status=$(cat "$res/status.txt")"
  fi
  [ "$rc" -eq 0 ]
  return
}

run_one "$BASEENV" "${STAGE}_R1" R1 || { echo "[stage] R1 failed; stop"; exit 1; }
if [ "$QARM" = Q1 ]; then
  mkdir -p "$TRACE"
  run_one "$QENV" "${STAGE}_Q" Q1 "$TRACE" || { echo "[stage] Q failed; stop"; exit 1; }
else
  run_one "$QENV" "${STAGE}_Q" R1 || { echo "[stage] Q failed; stop"; exit 1; }
fi
run_one "$BASEENV" "${STAGE}_R2" R2 || { echo "[stage] R2 failed; stop"; exit 1; }

echo "[stage] DONE $STAGE $(date)"
for d in "$OUT/${STAGE}_R1" "$OUT/${STAGE}_Q_${QARM}" "$OUT/${STAGE}_R2"; do
  [ -d "$d" ] || continue
  echo "--- $d"
  grep -hE "'TTFT avg'|'TPOT avg'|'TPOT SLO_P90'|'E2EL avg'|output_throughput|'qps'" \
    "$d"/bench/benchmark.log 2>/dev/null | tail -1
done
exit 0
