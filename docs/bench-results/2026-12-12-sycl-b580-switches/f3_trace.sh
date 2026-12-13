#!/bin/bash
# F3 trace arm (needs the STRATA_SYCL_WORKLOAD_TRACE=ON build): launches the B580 test
# server with the workload-trace env, runs a long decode load (>=30 verify windows),
# archives the trace JSON, engine segment and procenv, stops the server.
# usage: f3_trace.sh <arm-tag> <config-name-or-path> <trace-json-path> [VAR=VAL ...]
# NOTE: no `set -u` - setvars.sh references unset variables.
arm="$1"; CFG="$2"; TRC="$3"; shift 3
EV=/mnt/500GB/AI/Strata/docs/bench-results/2026-12-12-sycl-b580-switches
T=/tmp/opencode/f3
mkdir -p "$EV" "$T"
ELOG=/mnt/500GB/AI/Strata/terminal/strata-qwen4-q6-intel.log
rm -f "$TRC"
cd /mnt/500GB/AI/Strata/terminal || exit 1
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
eval "$(grep -m1 '^export STRATA_API_KEY=' "$HOME/.bashrc")"
export STRATA_WORKLOAD_TRACE_FILE="$TRC" STRATA_WORKLOAD_TRACE_DECODE_ONLY=1 STRATA_SPLIT_TIMING=1 STRATA_DECODE_TIMING=1
if [ $# -gt 0 ]; then export "$@"; fi
echo "$arm: config: $CFG | trace: $TRC | extra env: $*"
off=$(stat -c %s "$ELOG" 2>/dev/null || echo 0)
nohup .venv/bin/python serve/server.py --engine strata --config "$CFG" --port 8111 > "$T/$arm-server.log" 2>&1 &
spid=$!
ready=""
for i in $(seq 1 420); do
  if ! kill -0 $spid 2>/dev/null; then echo "$arm: server process died early"; break; fi
  if tail -c +$((off+1)) "$ELOG" 2>/dev/null | grep -q "session is up"; then ready=1; break; fi
  sleep 1
done
rc=1
if [ -n "$ready" ]; then
  epid=$(pgrep -x strata | head -1)
  echo "$arm: engine pid $epid"
  tr '\0' '\n' < /proc/$epid/environ | sed -E 's/(TOKEN|KEY|PASSWORD|SECRET)[A-Za-z0-9_]*=.*/\1=[REDACTED]/' | sort > "$T/$arm-procenv.txt"
  # long decode load: three greedy generations (>=30 verify windows total, ~500 here)
  python3 /tmp/opencode/f3_load.py "$arm" "$T"; rc=$?
else
  echo "$arm: NOT READY (startup failure)"
fi
sleep 3   # let the trace writer flush
tail -c +$((off+1)) "$ELOG" > "$T/$arm-engine-seg.log"
cp -f "$TRC" "$T/$arm-trace.json" 2>/dev/null
cp -f "$T/$arm-"*.json "$T/$arm-"*.log "$T/$arm-"*.txt "$EV/" 2>/dev/null
fuser -k 8111/tcp >/dev/null 2>&1
sleep 5
echo "$arm done, rc=$rc (command: f3_trace.sh $arm $CFG $TRC $*)"
