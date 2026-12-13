#!/bin/bash
# F5b arm runner (window-loop interleave diagnostics). Starts the test server (port 8111)
# with the arm's env exports on top of the adopted config (CFG env may point at a variant
# config, e.g. the --pcie-mode dma one), waits for "session is up" (or catches a startup
# death), dumps the ENGINE process env from /proc (redacted at dump time), runs the chosen
# mode (suite | decay), archives the engine log segment, scans for guard lines, stops the
# server.  Same discipline as F5's f5_arm.sh (waits for the port to release).
# usage: f5b_arm.sh <arm-tag> [--suite|--decay|--nosuite] [VAR=VAL ...]
# env: CFG=config file (default strata-qwen4-q6-intel.json)
# NOTE: no `set -u` - setvars.sh references unset variables and would kill the shell.
arm="$1"; shift
EV=/mnt/500GB/AI/Strata/docs/bench-results/2026-12-13-sycl-b580-interleave
T=/tmp/opencode/f5b
mkdir -p "$EV" "$T"
ELOG=/mnt/500GB/AI/Strata/terminal/strata-qwen4-q6-intel.log
CFG=${CFG:-strata-qwen4-q6-intel.json}
MODE=suite
if [ "$1" = "--suite" ]; then shift; fi
if [ "$1" = "--decay" ]; then MODE=decay; shift; fi
if [ "$1" = "--nosuite" ]; then MODE=none; shift; fi
cd /mnt/500GB/AI/Strata/terminal || exit 1
if [ -f "$CFG" ]; then ELOG=$(python3 -c "import json;print(json.load(open('$CFG')).get('log') or '/mnt/500GB/AI/Strata/terminal/strata-qwen4-q6-intel.log')"); fi
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
eval "$(grep -m1 '^export STRATA_API_KEY=' "$HOME/.bashrc")"
if [ $# -gt 0 ]; then export "$@"; fi
echo "$arm: launcher env: $* | config: $CFG | mode: $MODE"
# wait for the port to be free (previous arm's teardown)
for i in $(seq 1 30); do ss -tln 2>/dev/null | grep -q ':8111 ' || break; sleep 2; done
off=$(stat -c %s "$ELOG" 2>/dev/null || echo 0)
nohup .venv/bin/python serve/server.py --engine strata --config "$CFG" --port 8111 > "$T/$arm-server.log" 2>&1 &
spid=$!
ready=""
for i in $(seq 1 420); do
  if ! kill -0 $spid 2>/dev/null; then echo "$arm: server process died early"; break; fi
  seg=$(tail -c +$((off+1)) "$ELOG" 2>/dev/null)
  if printf '%s' "$seg" | grep -q "session is up"; then ready=1; break; fi
  if printf '%s' "$seg" | grep -qE "terminate called|REFUSED|exchange failed|adaptive refill failed|does not fit|no error"; then
    echo "$arm: engine startup issue: $(printf '%s' "$seg" | grep -E 'terminate called|REFUSED|exchange failed|adaptive refill failed|does not fit|no error' | head -3)"; break; fi
  sleep 1
done
rc=99
if [ -n "$ready" ]; then
  epid=$(pgrep -x strata | head -1)
  echo "$arm: engine pid $epid"
  tr '\0' '\n' < /proc/$epid/environ | sed -E 's/(TOKEN|KEY|PASSWORD|SECRET)[A-Za-z0-9_]*=.*/\1=[REDACTED]/' | sort > "$T/$arm-procenv.txt"
  if [ "$MODE" = suite ]; then
    python3 /mnt/500GB/AI/Strata/docs/bench-results/2026-12-12-sycl-b580-pcie-balance/f5_suite.py "$arm" "$T"; rc=$?
  elif [ "$MODE" = decay ]; then
    python3 "$EV/f5b_decay.py" "$arm" "$T"; rc=$?
  else
    curl -s -m 120 -H "Authorization: Bearer $STRATA_API_KEY" -H "Content-Type: application/json" \
      -d '{"model":"qwen4-35b-a3b-ud-q6_k_xl","messages":[{"role":"user","content":"Reply with exactly one word: OK"}],"max_tokens":8,"temperature":0}' \
      http://127.0.0.1:8111/v1/chat/completions > "$T/$arm-chat.json"
    echo "$arm: chat: $(python3 -c "import json;print(json.load(open('$T/$arm-chat.json'))['choices'][0]['message']['content'][:80])" 2>/dev/null || echo NO-REPLY)"
    rc=0
  fi
else
  echo "$arm: NOT READY (startup failure) - run skipped"
fi
tail -c +$((off+1)) "$ELOG" > "$T/$arm-engine-seg.log"
for f in /sys/class/drm/card*/device/mem_info_vram_used /sys/class/drm/card*/device/mem_info_vram_total; do
  echo "$f: $(cat $f 2>/dev/null)" ; done > "$T/$arm-vram.txt" 2>&1 || true
grep -Ein "guard|WARNING|LOW|alias|refus|shrink|out of memory|cannot|terminate|PCIE_BALANCE|balance model|WSTAT|pcie-mode|PCIe share|PCIe probe|verify stages" "$T/$arm-engine-seg.log" | head -40 > "$T/$arm-guardscan.txt" || true
fuser -k 8111/tcp >/dev/null 2>&1
for i in $(seq 1 30); do ss -tln 2>/dev/null | grep -q ':8111 ' || break; sleep 2; done
sleep 5
cp -f "$T/$arm-"*.json "$T/$arm-"*.log "$T/$arm-"*.txt "$EV/" 2>/dev/null
echo "$arm done, rc=$rc (command: f5b_arm.sh $arm [mode] $*, config: $CFG)"
