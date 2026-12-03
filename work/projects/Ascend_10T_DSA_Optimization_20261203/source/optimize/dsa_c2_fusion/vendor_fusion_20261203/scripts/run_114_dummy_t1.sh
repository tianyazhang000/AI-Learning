#!/bin/bash
# In-model A/B diagnostic: fused vs native indexer query through the real
# PoolKeyIndexer, same step, same metadata.  Logs DSA_IDXPRO_PARITY lines.
set -uo pipefail
W=/mnt/share/dsa_ops/qmlap_work_20261130/network/stack/results/ep8_qmlap_main_20261125
SSH=(sshpass -f /root/.cluster_ssh_pass ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 -o PreferredAuthentications=password -o PubkeyAuthentication=no root@141.62.17.114)
n=0
for i in $(seq 1 60); do
  n=$("${SSH[@]}" 'npu-smi info 2>/dev/null | grep -c "No running processes found in NPU"' 2>/dev/null | tail -1)
  [ "$n" = 8 ] && break
  sleep 10
done
echo "[dt1] idle=$n; settle 120 $(date +%T)"
sleep 120
"${SSH[@]}" "docker exec -d dsa_ops_ep8_114 bash -lc 'cd $W && set -a && . arm_env/C1_idxpro.env && set +a && export DSA_IDXPRO_T64_ONLY=0 DSA_IDXPRO_NATIVE_OUT=1 DSA_IDXPRO_DUMMY_T=1 VLLM_STEP_TIMING=1 STAMP=STACK114_DT1 LOCAL_IP=141.62.17.114 NODE0_IP=141.62.17.114 HCCL_IF_IP=172.27.17.114 && nohup bash run_main_arm_any.sh Q1 > $W/STACK114_DT1_run.out 2>&1'" >/dev/null 2>&1
echo "[dt1] launched $(date +%T)"
F="$W/STACK114_DT1_Q1/run.log"
until grep -qE 'measured done|ABORT|service exited' "$F" 2>/dev/null; do sleep 15; done
echo "[dt1] end $(date +%T): $(grep -hE 'measured done|ABORT|service exited' "$F" | tail -1)"
L="$W/STACK114_DT1_Q1/service.log"
grep -m8 "DSA_IDXPRO" "$L" | cut -c1-220
python3 -I - "$L" <<'PY'
import re,sys,statistics
p=sys.argv[1]
vals=[]
for ln in open(p,errors='ignore'):
    m=re.search(r"Mean acceptance length: ([0-9.]+)",ln)
    if m: vals.append(float(m.group(1)))
print("PAR acceptance: n",len(vals),"max",max(vals) if vals else None,
      "median",statistics.median(vals) if vals else None)
pat=re.compile(r"STEP_TIMING n=(\d+) forward_ms=([0-9.]+) drafter_ms=([0-9.]+) step_ms=([0-9.]+) overhead_ms=([0-9.]+) full_cudagraph=(\w+) num_tokens=(\d+) num_reqs=(\d+)")
rows=[]
for ln in open(p,errors='ignore'):
    m=pat.search(ln)
    if m: rows.append((float(m.group(2)),int(m.group(7)),int(m.group(8))))
sel=sorted(r[0] for r in rows if r[1]==8 and r[2]==1)
print("PAR floor n",len(sel),"min",round(sel[0],2) if sel else None,
      "p10",round(sel[max(0,len(sel)//10-1)],2) if sel else None)
PY
