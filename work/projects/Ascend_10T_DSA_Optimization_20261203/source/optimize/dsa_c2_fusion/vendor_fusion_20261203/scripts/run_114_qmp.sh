#!/bin/bash
# Same-window QA (QMLAP-only) reference right after the C1F arm.
set -uo pipefail
W=/mnt/share/dsa_ops/qmlap_work_20261130/network/stack/results/ep8_qmlap_main_20261125
SSH=(sshpass -f /root/.cluster_ssh_pass ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 -o PreferredAuthentications=password -o PubkeyAuthentication=no root@141.62.17.114)
n=0
for i in $(seq 1 60); do
  n=$("${SSH[@]}" 'npu-smi info 2>/dev/null | grep -c "No running processes found in NPU"' 2>/dev/null | tail -1)
  [ "$n" = 8 ] && break
  if [ "$i" = 24 ] || [ "$i" = 48 ]; then
    "${SSH[@]}" 'pids=$(npu-smi info 2>/dev/null | awk -F"|" "\$4 ~ /VLLMWorker/ {gsub(/ /,\"\",\$3); print \$3}" | sort -u); for p in $pids; do kill -9 $p 2>/dev/null; done' >/dev/null 2>&1
  fi
  sleep 10
done
echo "[qmp] idle=$n; settle 120 $(date +%T)"
sleep 120
"${SSH[@]}" "docker exec -d dsa_ops_ep8_114 bash -lc 'cd $W && set -a && . arm_env/graph_qmlap.env && set +a && export KQSFA_VENDOR=quadmerge VLLM_STEP_TIMING=1 STAMP=STACK114_QMP LOCAL_IP=141.62.17.114 NODE0_IP=141.62.17.114 HCCL_IF_IP=172.27.17.114 && nohup bash run_main_arm_any_profile90.sh Q1 > $W/STACK114_QMP_run.out 2>&1'" >/dev/null 2>&1
echo "[qmp] launched $(date +%T)"
F="$W/STACK114_QMP_Q1/run.log"
until grep -qE 'measured done|ABORT|service exited' "$F" 2>/dev/null; do sleep 15; done
echo "[qmp] end $(date +%T): $(grep -hE 'measured done|ABORT|service exited' "$F" | tail -1)"
L="$W/STACK114_QMP_Q1/service.log"
python3 -I - "$L" <<'PY'
import re,sys,statistics
p=sys.argv[1]
vals=[]
for ln in open(p,errors='ignore'):
    m=re.search(r"Mean acceptance length: ([0-9.]+)",ln)
    if m: vals.append(float(m.group(1)))
print("QA2 acceptance: n",len(vals),"max",max(vals) if vals else None,
      "median",statistics.median(vals) if vals else None,
      "p90",sorted(vals)[int(len(vals)*0.9)] if vals else None)
f=p.replace("service.log","bench/benchmark.log")
try:
    for ln in open(f,errors='ignore'):
        if "'TPOT avg'" in ln:
            m=re.search(r"'TPOT avg': ([0-9.]+)",ln); o=re.search(r"output_throughput': ([0-9.]+)",ln)
            print("QA2 TPOT/out",m.group(1) if m else None,o.group(1) if o else None)
except FileNotFoundError:
    print("no bench")
pat=re.compile(r"STEP_TIMING n=(\d+) forward_ms=([0-9.]+) drafter_ms=([0-9.]+) step_ms=([0-9.]+) overhead_ms=([0-9.]+) full_cudagraph=(\w+) num_tokens=(\d+) num_reqs=(\d+)")
rows=[]
for ln in open(p,errors='ignore'):
    m=pat.search(ln)
    if m: rows.append((float(m.group(2)),int(m.group(7)),int(m.group(8))))
sel=sorted(r[0] for r in rows if r[1]==8 and r[2]==1)
print("QA2 floor n",len(sel),"min",round(sel[0],2) if sel else None,
      "p10",round(sel[max(0,len(sel)//10-1)],2) if sel else None,
      "tail",round(statistics.median(sel[-20:]),2) if sel else None)
mm=re.search(r"NPU KV cache size: ([0-9,]+)", open(p,errors='ignore').read())
print("QA2 kv=",mm.group(1) if mm else None)
PY
