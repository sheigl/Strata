#!/bin/bash
# F2 arm runner: start the B580 test server (port 8111) with the arm's env exports, wait for
# "session is up", dump the ENGINE process env (/proc/<pid>/environ, redacted - F1 review N2),
# run f2_suite.py, archive the engine log segment, scan for guard lines, stop the server.
# usage: f2_arm.sh <arm-tag> [VAR=VAL ...]
# NOTE: no `set -u` - setvars.sh references unset variables and would kill the shell.
arm="$1"; shift
EV=/mnt/500GB/AI/Strata/docs/bench-results/2026-12-12-sycl-b580-vram-budget
T=/tmp/opencode/f2
mkdir -p "$EV" "$T"
ELOG=/mnt/500GB/AI/Strata/terminal/strata-qwen4-q6-intel.log
cd /mnt/500GB/AI/Strata/terminal || exit 1
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
eval "$(grep -m1 '^export STRATA_API_KEY=' "$HOME/.bashrc")"
if [ $# -gt 0 ]; then export "$@"; fi
echo "$arm: launcher env: $*"
off=$(stat -c %s "$ELOG" 2>/dev/null || echo 0)
nohup .venv/bin/python serve/server.py --engine strata --config strata-qwen4-q6-intel.json --port 8111 > "$T/$arm-server.log" 2>&1 &
spid=$!
ready=""
for i in $(seq 1 420); do
  if ! kill -0 $spid 2>/dev/null; then echo "$arm: server process died early"; break; fi
  if tail -c +$((off+1)) "$ELOG" 2>/dev/null | grep -q "session is up"; then ready=1; break; fi
  sleep 1
done
if [ -z "$ready" ]; then echo "$arm: NOT READY in 420 s"; tail -20 "$T/$arm-server.log"; exit 1; fi
epid=$(pgrep -f "build-sycl-q4lite/strata --serve" | head -1)
echo "$arm: engine pid $epid"
tr '\0' '\n' < /proc/$epid/environ | sed -E 's/(TOKEN|KEY|PASSWORD|SECRET)[A-Za-z0-9_]*=.*/\1=[REDACTED]/' | sort > "$T/$arm-procenv.txt"
python3 /tmp/opencode/f2_suite.py "$arm" "$T"; rc=$?
tail -c +$((off+1)) "$ELOG" > "$T/$arm-engine-seg.log"
# VRAM used/free while the engine is loaded (xe sysfs), best effort
for f in /sys/class/drm/card*/device/mem_info_vram_used /sys/class/drm/card*/device/mem_info_vram_total; do
  echo "$f: $(cat $f 2>/dev/null)" ; done > "$T/$arm-vram.txt" 2>&1 || true
grep -Ein "guard|WARNING|LOW|alias|refus|shrink|out of memory|cannot" "$T/$arm-engine-seg.log" > "$T/$arm-guardscan.txt" || true
fuser -k 8111/tcp >/dev/null 2>&1
sleep 5
echo "$arm done, suite rc=$rc (command: f2_arm.sh $arm $*, device: ONEAPI_DEVICE_SELECTOR=level_zero:0 from config env, exit: $rc)"
