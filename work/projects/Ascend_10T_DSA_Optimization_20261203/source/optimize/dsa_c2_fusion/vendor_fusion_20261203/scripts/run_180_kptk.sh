#!/bin/bash
# QMLAP + KeyPool token_kv output extension (tail key/gate duplicate projections removed).
set -uo pipefail
W=/mnt/share/dsa_ops/qmlap_work_20261130/network/stack/results/ep8_qmlap_main_20261125
KPV=/mnt/share/dsa_ops/qmlap_work_20261130/keypool_tokenkv/kp_tokenkv/vendors/kp_tokenkv_transformer
KPO=/mnt/share/dsa_ops/qmlap_work_20261130/keypool_tokenkv/overlay/cann_ops_transformer_tokenkv
SSH=(sshpass -f /root/.cluster_ssh_pass ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 -o PreferredAuthentications=password -o PubkeyAuthentication=no root@141.62.17.180)
n=0
for i in $(seq 1 60); do
  n=$("${SSH[@]}" 'npu-smi info 2>/dev/null | grep -c "No running processes found in NPU"' 2>/dev/null | tail -1)
  [ "$n" = 8 ] && break
  sleep 10
done
echo "[kptk] idle=$n; settle 120 $(date +%T)"
sleep 120
"${SSH[@]}" "docker exec -d dsa_ops_ep8_180 bash -lc 'cd $W && set -a && . arm_env/graph_qmlap.env && set +a && export KEYPOOL_OPP_VENDOR=$KPV KEYPOOL_OVERLAY=$KPO VLLM_STEP_TIMING=1 STAMP=STACK180_KPTK LOCAL_IP=141.62.17.180 NODE0_IP=141.62.17.180 HCCL_IF_IP=172.27.17.180 && nohup bash run_main_arm_any.sh Q1 > $W/STACK180_KPTK_run.out 2>&1'" >/dev/null 2>&1
echo "[kptk] launched $(date +%T)"
F="$W/STACK180_KPTK_Q1/run.log"
until grep -qE 'measured done|ABORT|service exited' "$F" 2>/dev/null; do sleep 15; done
echo "[kptk] end $(date +%T): $(grep -hE 'measured done|ABORT|service exited' "$F" | tail -1)"
L="$W/STACK180_KPTK_Q1/service.log"
grep -m4 -E "keypool_vendor|keypool_overlay|ASCEND_CUSTOM_OPP_PATH" "$F" "$W/STACK180_KPTK_Q1/service.log" 2>/dev/null | cut -c1-160
python3 -I - "$L" <<'PY'
import re,sys,statistics
p=sys.argv[1]
vals=[]
for ln in open(p,errors='ignore'):
    m=re.search(r"Mean acceptance length: ([0-9.]+)",ln)
    if m: vals.append(float(m.group(1)))
print("KPTK acceptance: n",len(vals),"median",statistics.median(vals) if vals else None,
      "max",max(vals) if vals else None,"p90",sorted(vals)[int(len(vals)*0.9)] if vals else None)
f=p.replace("service.log","bench/benchmark.log")
try:
    for ln in open(f,errors='ignore'):
        if "'TPOT avg'" in ln:
            m=re.search(r"'TPOT avg': ([0-9.]+)",ln); o=re.search(r"output_throughput': ([0-9.]+)",ln)
            print("KPTK TPOT/out",m.group(1) if m else None,o.group(1) if o else None)
except FileNotFoundError:
    print("no bench")
pat=re.compile(r"STEP_TIMING n=(\d+) forward_ms=([0-9.]+) drafter_ms=([0-9.]+) step_ms=([0-9.]+) overhead_ms=([0-9.]+) full_cudagraph=(\w+) num_tokens=(\d+) num_reqs=(\d+)")
rows=[]
for ln in open(p,errors='ignore'):
    m=pat.search(ln)
    if m: rows.append((float(m.group(2)),int(m.group(7)),int(m.group(8))))
sel=sorted(r[0] for r in rows if r[1]==8 and r[2]==1)
print("KPTK floor n",len(sel),"min",round(sel[0],2) if sel else None,
      "p10",round(sel[max(0,len(sel)//10-1)],2) if sel else None)
mm=re.search(r"NPU KV cache size: ([0-9,]+)", open(p,errors='ignore').read())
print("KPTK kv=",mm.group(1) if mm else None)
PY
