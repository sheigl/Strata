#!/bin/bash
# F7 arm runner: one B580 instance on card 1, port 8111, two 400-token requests.
# usage: run_arm.sh <mmap|direct|ram>
# Evicts the PLE file's page cache (posix_fadvise DONTNEED) before launch, launches the
# standard server with the arm's temp config, waits for the engine, runs the bench client,
# stops the server, and verifies no SYCL engine is left.
arm="${1:?usage: $0 <mmap|direct|ram>}"
T=/tmp/opencode/f7
EV=/mnt/500GB/AI/Strata/docs/bench-results/2026-12-13-sycl-b580-ssd-streaming
CFG=$T/config-$arm.json
ELOG=$EV/engine-$arm.log
PLE=/mnt/500GB/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-PLE-Q8_0.gguf
mkdir -p "$T" "$EV"
cd /mnt/500GB/AI/Strata/terminal || exit 1

echo "== $arm: $(date -Is) =="
# A clean port and no other SYCL engine.
if ss -tln 2>/dev/null | grep -q ':8111 '; then echo "$arm: port 8111 busy - abort"; exit 3; fi
if pgrep -f 'build-sycl-q4lite/strata --serve' >/dev/null; then echo "$arm: SYCL engine already running - abort"; exit 3; fi

# Make the PLE file cold in the page cache (same starting condition for every arm).
python3 - "$PLE" <<'PY'
import os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
os.close(fd)
print("PLE page cache evicted:", sys.argv[1])
PY
free -h > "$T/$arm-pre-free.txt"

rm -f "$ELOG"
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
nohup .venv/bin/python serve/server.py --engine strata --config "$CFG" --port 8111 \
  > "$T/$arm-server.log" 2>&1 &
spid=$!
echo "$arm: launcher pid $spid, config $CFG"

ready=""
for i in $(seq 1 480); do
  if ! kill -0 $spid 2>/dev/null; then echo "$arm: server process died early"; break; fi
  if grep -q "session is up" "$ELOG" 2>/dev/null; then ready=1; break; fi
  if grep -qE "terminate called|REFUSED|exchange failed|out of memory|Cannot allocate" "$ELOG" 2>/dev/null; then
    echo "$arm: engine startup issue: $(grep -E 'terminate called|REFUSED|exchange failed|out of memory|Cannot allocate' "$ELOG" | head -3)"
    break
  fi
  sleep 1
done
if [ -z "$ready" ]; then
  echo "$arm: NOT READY"
  tail -30 "$T/$arm-server.log" || true
  tail -30 "$ELOG" || true
  fuser -k 8111/tcp >/dev/null 2>&1
  sleep 5
  pkill -f 'build-sycl-q4lite/strata --serve' 2>/dev/null
  exit 4
fi

code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $STRATA_API_KEY" http://127.0.0.1:8111/health)
echo "$arm: engine up, /health $code"
meminfo_snapshot() { awk '/MemTotal|MemFree|MemAvailable|Cached|Buffers|SwapFree/{print}' /proc/meminfo; }
meminfo_snapshot > "$T/$arm-post-up-meminfo.txt"
free -h > "$T/$arm-post-up-free.txt"
ps -eo pid,rss,args --sort=-rss | grep -E 'build-sycl-q4lite/strata' | grep -v grep | cut -c1-160 > "$T/$arm-strata-procs.txt"
pid=$(awk '{print $1}' "$T/$arm-strata-procs.txt" | head -1)
echo "$arm: engine pid $pid (all strata-serve procs in $arm-strata-procs.txt)"
cat "$T/$arm-strata-procs.txt"
tr '\0' '\n' < /proc/$pid/environ \
  | sed -E 's/(^|_)(KEY|TOKEN|PASSWORD|SECRET)[A-Za-z0-9_]*=.*/\1\2=[REDACTED]/' \
  | sort > "$T/$arm-procenv.txt"
grep -E 'VmRSS|VmLck|VmSwap|VmHWM' /proc/$pid/status > "$T/$arm-vmstatus-up.txt"
for f in /sys/class/drm/card*/device/mem_info_vram_used /sys/class/drm/card*/device/mem_info_vram_total; do
  echo "$f: $(cat $f 2>/dev/null)"
done > "$T/$arm-vram.txt" 2>&1 || true

python3 "$T/f7_bench.py" "$arm"
rc=$?

grep -E 'VmRSS|VmLck|VmSwap|VmHWM' /proc/$pid/status > "$T/$arm-vmstatus-end.txt" 2>/dev/null || true
for f in /sys/class/drm/card*/device/mem_info_vram_used; do
  echo "$f: $(cat $f 2>/dev/null)"
done > "$T/$arm-vram-end.txt" 2>&1 || true

# stop and verify
fuser -k 8111/tcp >/dev/null 2>&1
for i in $(seq 1 60); do ss -tln 2>/dev/null | grep -q ':8111 ' || break; sleep 1; done
sleep 5
if pgrep -f 'build-sycl-q4lite/strata --serve' >/dev/null; then
  echo "$arm: engine still alive after server stop - killing it"
  pkill -f 'build-sycl-q4lite/strata --serve' 2>/dev/null
  sleep 5
fi
echo "$arm: 8111 $(ss -tln 2>/dev/null | grep -q ':8111 ' && echo BUSY || echo free); sycl engines: $(pgrep -f 'build-sycl-q4lite/strata --serve' | tr '\n' ' ')"
echo "$arm: bench rc=$rc"
exit $rc
