#!/bin/bash
# C1 profile arm: torch profiler on a 6 s steady-decode window, then the
# usual measured run.  Used to check whether the fused kernel replays per step.
set -uo pipefail
W=/mnt/share/dsa_ops/qmlap_work_20261130/network/stack/results/ep8_qmlap_main_20261125
SSH=(sshpass -f /root/.cluster_ssh_pass ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 -o PreferredAuthentications=password -o PubkeyAuthentication=no root@141.62.17.180)
n=0
for i in $(seq 1 60); do
  n=$("${SSH[@]}" 'npu-smi info 2>/dev/null | grep -c "No running processes found in NPU"' 2>/dev/null | tail -1)
  [ "$n" = 8 ] && break
  sleep 10
done
echo "[kptp] idle=$n; settle 120 $(date +%T)"
sleep 120
"${SSH[@]}" "docker exec -d dsa_ops_ep8_180 bash -lc 'cd $W && set -a && . arm_env/graph_qmlap.env && set +a && export KEYPOOL_OPP_VENDOR=/mnt/share/dsa_ops/qmlap_work_20261130/keypool_tokenkv/kp_tokenkv/vendors/kp_tokenkv_transformer KEYPOOL_OVERLAY=/mnt/share/dsa_ops/qmlap_work_20261130/keypool_tokenkv/overlay/cann_ops_transformer_tokenkv VLLM_STEP_TIMING=1 STAMP=STACK180_KPTP LOCAL_IP=141.62.17.180 NODE0_IP=141.62.17.180 HCCL_IF_IP=172.27.17.180 && nohup bash run_main_arm_any_profile30.sh Q1 > $W/STACK180_KPTP_run.out 2>&1'" >/dev/null 2>&1
echo "[kptp] launched $(date +%T)"
F="$W/STACK180_KPTP_Q1/run.log"
until grep -qE 'measured done|ABORT|service exited' "$F" 2>/dev/null; do sleep 15; done
echo "[kptp] end $(date +%T): $(grep -hE 'measured done|ABORT|service exited' "$F" | tail -1)"
ls "$W/STACK180_KPTP_Q1/prof" 2>/dev/null | head
