#!/bin/bash
# F6 final-integration arm runner. Starts the test server (port 8111) with the arm's env
# exports on top of the shipped config, waits for "session is up" (or catches a startup
# death), dumps the ENGINE process env from /proc (redacted AT DUMP TIME), runs the chosen
# mode, archives the engine log segment, scans for guard lines, stops the server.
# Same discipline as f5b_arm.sh / f5_arm.sh (waits for the port to release).
# usage: f6_arm.sh <arm-tag> [--full|--prof|--nosuite] [VAR=VAL ...]
# modes: full = suite + tools + deep(needle+deep-decode) + parallel + decode2
#        prof = 4x512 decay (for the STRATA_VERIFY_PROFILE arm)
# NOTE: no `set -u` - setvars.sh references unset variables and would kill the shell.
arm="$1"; shift
EV=/mnt/500GB/AI/Strata/docs/bench-results/2026-12-13-sycl-b580-rev2-final
T=/tmp/opencode/f6
mkdir -p "$EV" "$T"
ELOG=/mnt/500GB/AI/Strata/terminal/strata-qwen4-q6-intel.log
CFG=${CFG:-strata-qwen4-q6-intel.json}
MODE=full
if [ "$1" = "--full" ]; then shift; fi
if [ "$1" = "--prof" ]; then MODE=prof; shift; fi
if [ "$1" = "--nosuite" ]; then MODE=none; shift; fi
cd /mnt/500GB/AI/Strata/terminal || exit 1
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
eval "$(grep -m1 '^export STRATA_API_KEY=' "$HOME/.bashrc")"
if [ $# -gt 0 ]; then export "$@"; fi
echo "$arm: launcher env: $* | config: $CFG | mode: $MODE"
# RAM dance guard: the 3060 must be unloaded
if pgrep -f build-cuda-q4lite >/dev/null; then echo "$arm: ABORT - build-cuda-q4lite process present (3060 loaded)"; exit 2; fi
avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
echo "$arm: MemAvailable ${avail} MB"
if [ "$avail" -lt 40000 ]; then echo "$arm: ABORT - only ${avail} MB available (<40 GB)"; exit 2; fi
# wait for the port to be free (previous arm's teardown)
for i in $(seq 1 30); do ss -tln 2>/dev/null | grep -q ':8111 ' || break; sleep 2; done
off=$(stat -c %s "$ELOG" 2>/dev/null || echo 0)
nohup .venv/bin/python serve/server.py --engine strata --config "$CFG" --port 8111 > "$T/$arm-server.log" 2>&1 &
spid=$!
ready=""
for i in $(seq 1 600); do
  if ! kill -0 $spid 2>/dev/null; then echo "$arm: server process died early"; break; fi
  seg=$(tail -c +$((off+1)) "$ELOG" 2>/dev/null)
  if printf '%s' "$seg" | grep -q "session is up"; then ready=1; break; fi
  if printf '%s' "$seg" | grep -qE "terminate called|REFUSED|exchange failed|adaptive refill failed|does not fit|no error"; then
    echo "$arm: engine startup issue: $(printf '%s' "$seg" | grep -E 'terminate called|REFUSED|exchange failed|adaptive refill failed|does not fit|no error' | head -3)"; break; fi
  sleep 1
done
rc=0
if [ -n "$ready" ]; then
  epid=$(pgrep -f build-sycl-q4lite/strata | head -1)
  echo "$arm: engine pid $epid"
  tr '\0' '\n' < /proc/$epid/environ | sed -E 's/(TOKEN|KEY|PASSWORD|SECRET)[A-Za-z0-9_]*=.*/\1=[REDACTED]/' | sort > "$T/$arm-procenv.txt"
  if [ "$MODE" = full ]; then
    python3 "$EV/f6_suite.py" "$arm" "$T"; rc=$?
    python3 "$EV/f6_tools.py" "$arm-tools" "$T" || rc=1
    python3 "$EV/f6_deep.py" "$arm" "$T" || rc=1
    solo=$(python3 -c "import json,statistics;d=[r['predicted_per_second'] for r in json.load(open('$T/$arm-decode.json'))];print(round(statistics.median(d),1))")
    python3 "$EV/f6_parallel.py" "$arm" "$T" "$solo" || rc=1
    python3 "$EV/f6_decode2.py" "$arm" "$T" || rc=1
  elif [ "$MODE" = prof ]; then
    python3 /mnt/500GB/AI/Strata/docs/bench-results/2026-12-13-sycl-b580-interleave/f5b_decay.py "$arm" "$T" 4 512; rc=$?
  else
    curl -s -m 120 -H "Authorization: Bearer $STRATA_API_KEY" -H "Content-Type: application/json" \
      -d '{"model":"qwen4-35b-a3b-ud-q6_k_xl","messages":[{"role":"user","content":"Reply with exactly one word: OK"}],"max_tokens":8,"temperature":0}' \
      http://127.0.0.1:8111/v1/chat/completions > "$T/$arm-chat.json"
    echo "$arm: chat: $(python3 -c "import json;print(json.load(open('$T/$arm-chat.json'))['choices'][0]['message']['content'][:80])" 2>/dev/null || echo NO-REPLY)"
  fi
else
  echo "$arm: NOT READY (startup failure) - run skipped"; rc=99
fi
tail -c +$((off+1)) "$ELOG" > "$T/$arm-engine-seg.log"
for f in /sys/class/drm/card*/device/mem_info_vram_used /sys/class/drm/card*/device/mem_info_vram_total; do
  echo "$f: $(cat $f 2>/dev/null)" ; done > "$T/$arm-vram.txt" 2>&1 || true
grep -Ein "guard|WARNING|LOW|alias|refus|shrink|out of memory|cannot|terminate|WSTAT|PCIe share|PCIe probe|verify stages|mirror|KV streaming|slots" "$T/$arm-engine-seg.log" | head -60 > "$T/$arm-guardscan.txt" || true
fuser -k 8111/tcp >/dev/null 2>&1
for i in $(seq 1 30); do ss -tln 2>/dev/null | grep -q ':8111 ' || break; sleep 2; done
sleep 5
cp -f "$T/$arm-"*.json "$T/$arm-"*.log "$T/$arm-"*.txt "$EV/" 2>/dev/null
echo "$arm done, rc=$rc (command: f6_arm.sh $arm [mode] $*, config: $CFG)"
