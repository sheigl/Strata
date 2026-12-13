#!/bin/bash
# F3 decode-pair round: launch server with arm env, run f3_dec5.py, stop.
# usage: f3_decpair.sh <arm-tag> [VAR=VAL ...]
arm="$1"; shift
T=/tmp/opencode/f3
ELOG=/mnt/500GB/AI/Strata/terminal/strata-qwen4-q6-intel.log
cd /mnt/500GB/AI/Strata/terminal || exit 1
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
eval "$(grep -m1 '^export STRATA_API_KEY=' "$HOME/.bashrc")"
if [ $# -gt 0 ]; then export "$@"; fi
echo "$arm: env: $*"
off=$(stat -c %s "$ELOG" 2>/dev/null || echo 0)
nohup .venv/bin/python serve/server.py --engine strata --config strata-qwen4-q6-intel.json --port 8111 > "$T/$arm-server.log" 2>&1 &
spid=$!
ready=""
for i in $(seq 1 420); do
  if ! kill -0 $spid 2>/dev/null; then echo "$arm: server died early"; break; fi
  if tail -c +$((off+1)) "$ELOG" 2>/dev/null | grep -q "session is up"; then ready=1; break; fi
  sleep 1
done
if [ -n "$ready" ]; then
  python3 /tmp/opencode/f3_dec5.py "$arm" "$T"
  tail -c +$((off+1)) "$ELOG" > "$T/$arm-engine-seg.log"
  grep -E "PCIe share" "$T/$arm-engine-seg.log" > "$T/$arm-pcie-share.txt" || true
else
  echo "$arm: NOT READY"
fi
fuser -k 8111/tcp >/dev/null 2>&1
sleep 5
cp -f "$T/$arm-"*.json "$T/$arm-"*.log "$T/$arm-"*.txt /mnt/500GB/AI/Strata/docs/bench-results/2026-12-12-sycl-b580-switches/ 2>/dev/null
echo "$arm decpair done"
