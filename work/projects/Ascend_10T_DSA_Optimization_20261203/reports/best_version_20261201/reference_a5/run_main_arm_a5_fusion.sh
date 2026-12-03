#!/bin/bash
# One EP8 main-model arm on A5-124 host (no container, --no-profile).
# Fusion-aware A5 variant: ref/quadmerge KQSFAV, QMLAP graph stack,
# KeyPool token-kv (env-driven). Each arm: fresh service -> warmup -> measured.
# Usage: [STAMP=...] run_main_arm_a5_fusion.sh <R1|Q1|R2>
set -uo pipefail

ARM=${1:?usage: run_main_arm_a5_fusion.sh <R1|Q1|R2>}
T=/mnt/share/t00893162/10t_inference
ROOT=$T/network/stack
LAUNCH=$ROOT/launch/poolkey_optimized_swa_20261113_114646
OUTROOT=$ROOT/results/ep8_qmlap_main_20261125
BENCH=$ROOT/results/ep8_main_20261123/benchmark_ep8_fast.sh
STAMP=${STAMP:-$(date +%m%d_%H%M%S)}
RES=$OUTROOT/${STAMP}_${ARM}
IDLE_WAIT=${IDLE_WAIT:-600}
mkdir -p "$RES" "$RES/prof"
LOG=$RES/run.log
exec > >(tee -a "$LOG") 2>&1

echo "[main] arm=$ARM stamp=$STAMP res=$RES"
echo "[main] start $(date)"

# Host prep: remount /dev/shm and restore HCCL rootinfo for A5 UB mode.
bash "$ROOT/results/ep8_20261121/prep_container.sh" > "$RES/prep.log" 2>&1 || true
shm_kb=$(df -k /dev/shm | awk 'NR==2{print $2}')
if [ "${shm_kb:-0}" -lt 104857600 ]; then
  echo "[main] ABORT: /dev/shm too small (${shm_kb:-0} KB)"
  echo abort_shm > "$RES/status.txt"
  exit 7
fi
echo "[main] /dev/shm=$(df -h /dev/shm | awk 'NR==2{print $2}')"

# 0) Wait for all 8 NPUs to be idle; do not touch any other process.
idle=0
deadline=$((SECONDS + IDLE_WAIT))
while [ "$SECONDS" -lt "$deadline" ]; do
  idle=$(npu-smi info 2>/dev/null | grep -c 'No running processes found in NPU' || true)
  if [ "${idle:-0}" -eq 8 ]; then break; fi
  sleep 15
done
echo "[main] NPU_IDLE=$idle/8"
if [ "${idle:-0}" -ne 8 ]; then
  echo "[main] ABORT: NPUs not idle after ${IDLE_WAIT}s"
  echo "abort_npu_busy" > "$RES/status.txt"
  exit 5
fi

# 1) KQSFAV vendor: ref by default, quadmerge for fusion arms.
VENDOR_MODE=${KQSFA_VENDOR:-ref}
bash "$LAUNCH/../kqsfa_ab_20261120/use_vendor.sh" "$VENDOR_MODE" > "$RES/use_vendor.log" 2>&1 || {
  echo "[main] ABORT: use_vendor $VENDOR_MODE failed"; echo "abort_vendor" > "$RES/status.txt"; exit 6; }
echo "[main] vendor=$VENDOR_MODE"
if [ -n "${KEYPOOL_OPP_VENDOR:-}" ]; then
  echo "[main] keypool_vendor=$KEYPOOL_OPP_VENDOR"
fi
if [ -n "${KEYPOOL_OVERLAY:-}" ]; then
  echo "[main] keypool_overlay=$KEYPOOL_OVERLAY"
fi

# 2) Per-arm environment (A5 UB mode).
RUN_ENV=(env
  EP8_HCCL_MODE=ub
  LOCAL_IP=141.61.45.124
  NODE0_IP=141.61.45.124
  CASE=ep8
  KQSFA_ARM="$ARM"
  PROF_DIR="$RES/prof"
  WATCH_OUT="$RES")
[ -n "${EP8_GRAPH:-}" ] && RUN_ENV+=(EP8_GRAPH="$EP8_GRAPH")
[ -n "${VLLM_USE_AOT_COMPILE:-}" ] && RUN_ENV+=(VLLM_USE_AOT_COMPILE="$VLLM_USE_AOT_COMPILE")
echo "[main] ep8_graph=${EP8_GRAPH:-0} aot=${VLLM_USE_AOT_COMPILE:-default}"
if [ "$ARM" = Q1 ] || [ "$ARM" = Q2 ] || [ "$ARM" = Q3 ]; then
  RUN_ENV+=(DSA_USE_QMLAP=1)
  RUN_ENV+=(PYTHONPATH="$T/optimize/final_ops/quant_mla_prolog/source:/mnt/share/y00882530/pr-maintainer-20261114/dsl080:${PYTHONPATH:-}")
  [ -n "${DSA_QMLAP_GRAPH:-}" ] && RUN_ENV+=(DSA_QMLAP_GRAPH="$DSA_QMLAP_GRAPH")
  [ -n "${DSA_QMLAP_GRAPH_T:-}" ] && RUN_ENV+=(DSA_QMLAP_GRAPH_T="$DSA_QMLAP_GRAPH_T")
  [ -n "${DSA_QMLAP_GRAPH_INDEXER:-}" ] && RUN_ENV+=(DSA_QMLAP_GRAPH_INDEXER="$DSA_QMLAP_GRAPH_INDEXER")
  [ -n "${DSA_QMLAP_GRAPH_INDEXER_T:-}" ] && RUN_ENV+=(DSA_QMLAP_GRAPH_INDEXER_T="$DSA_QMLAP_GRAPH_INDEXER_T")
  [ -n "${DSA_QMLAP_GRAPH_QUANT:-}" ] && RUN_ENV+=(DSA_QMLAP_GRAPH_QUANT="$DSA_QMLAP_GRAPH_QUANT")
  [ -n "${DSA_QMLAP_GRAPH_QUANT_T:-}" ] && RUN_ENV+=(DSA_QMLAP_GRAPH_QUANT_T="$DSA_QMLAP_GRAPH_QUANT_T")
  [ -n "${DSA_QMLAP_PREWARM:-}" ] && RUN_ENV+=(DSA_QMLAP_PREWARM="$DSA_QMLAP_PREWARM")
  [ -n "${DSA_QMLAP_PREWARM_T:-}" ] && RUN_ENV+=(DSA_QMLAP_PREWARM_T="$DSA_QMLAP_PREWARM_T")
  [ -n "${DSA_QMLAP_TRACE_DIR:-}" ] && RUN_ENV+=(DSA_QMLAP_TRACE_DIR="$DSA_QMLAP_TRACE_DIR")
  [ -n "${DSA_QMLAP_NATIVE:-}" ] && RUN_ENV+=(DSA_QMLAP_NATIVE="$DSA_QMLAP_NATIVE")
  [ -n "${CANNBOTDSL_NATIVE_BINARY_MODE:-}" ] && RUN_ENV+=(CANNBOTDSL_NATIVE_BINARY_MODE="$CANNBOTDSL_NATIVE_BINARY_MODE")
  [ -n "${CANNBOTDSL_NATIVE_BINARY_REPORT:-}" ] && RUN_ENV+=(CANNBOTDSL_NATIVE_BINARY_REPORT="$CANNBOTDSL_NATIVE_BINARY_REPORT")
fi

# 3) Start service with profiler disabled.
cd "$LAUNCH"
setsid "${RUN_ENV[@]}" bash "$LAUNCH/launch.sh" 0 --no-profile > "$RES/service.log" 2>&1 &
SVC_PID=$!
echo "[main] service pgid=$SVC_PID"
cleanup() {
  kill -TERM -"$SVC_PID" 2>/dev/null || true
  sleep 5
  kill -KILL -"$SVC_PID" 2>/dev/null || true
}
trap cleanup EXIT

# 4) Health gate.
ok=0
for _ in $(seq 1 180); do
  if ! kill -0 "$SVC_PID" 2>/dev/null; then
    echo "[main] service exited before health"
    break
  fi
  if curl -fsS -m 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then ok=1; break; fi
  sleep 5
done
if [ "$ok" -ne 1 ]; then
  echo "[main] ABORT: service health failed"
  tail -80 "$RES/service.log" || true
  echo "abort_health" > "$RES/status.txt"
  exit 4
fi
echo "[main] health OK $(date)"

# 5) Warmup run: same workload, discarded.
BENCH_OUT="$RES/bench_warm" timeout 1800 bash "$BENCH" || true
echo "[main] warmup done $(date)"
sleep 30

# 6) Measured run with /metrics scrape.
rm -f "$RES/metrics.stop"
bash "$OUTROOT/watch_metrics_local.sh" "$RES/metrics_watch.txt" "$RES/metrics.stop" \
  > "$RES/metrics_watch.out" 2>&1 &
MW=$!
BENCH_OUT="$RES/bench" timeout 2400 bash "$BENCH" || true
echo "[main] measured done $(date)"
touch "$RES/metrics.stop"
wait "$MW" 2>/dev/null || true

# 6b) Reject sentinel benchmark.
BENCH_LOG="$RES/bench/benchmark.log"
if ! grep -q "'TPOT avg'" "$BENCH_LOG" 2>/dev/null || \
   grep -q "'input_len': 99999" "$BENCH_LOG" 2>/dev/null; then
  echo "[main] ABORT: benchmark produced no valid metrics (sentinel/missing)"
  tail -30 "$BENCH_LOG" 2>/dev/null || true
  echo "abort_bench" > "$RES/status.txt"
  exit 8
fi

# 7) Preserve the service log, then stop the service.
SRVLOG=$(ls -t "$T"/network/stack/logs/ep8_server_node0_*.log 2>/dev/null | head -1)
[ -n "$SRVLOG" ] && cp "$SRVLOG" "$RES/service_node0.log" || true
echo "ok" > "$RES/status.txt"
echo "[main] DONE arm=$ARM res=$RES $(date)"
