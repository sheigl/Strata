#!/bin/bash
# F7 supplementary: one mmap session, N identical requests, warm-up curve.
set -o pipefail
T=/tmp/opencode/f7
EV=/mnt/500GB/AI/Strata/docs/bench-results/2026-12-13-sycl-b580-ssd-streaming
ARM=${1:-mmap}
CFG=$T/config-$ARM-warm.json
ELOG=$EV/engine-$ARM-warm.log
PLE=/mnt/500GB/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-PLE-Q8_0.gguf
cd /mnt/500GB/AI/Strata/terminal || exit 1
if ss -tln 2>/dev/null | grep -q ':8111 '; then echo "curve: 8111 busy - abort"; exit 3; fi
if pgrep -x strata >/dev/null; then echo "curve: engine running - abort"; exit 3; fi
python3 - "$PLE" <<'PY'
import os,sys
fd=os.open(sys.argv[1],os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)
print("PLE page cache evicted")
PY
rm -f "$ELOG"
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
nohup .venv/bin/python serve/server.py --engine strata --config "$CFG" --port 8111 > "$T/$ARM-warm-server.log" 2>&1 &
spid=$!
ready=""
for i in $(seq 1 480); do
  if ! kill -0 $spid 2>/dev/null; then echo "curve: server died"; break; fi
  if grep -q "session is up" "$ELOG" 2>/dev/null; then ready=1; break; fi
  sleep 1
done
if [ -n "$ready" ]; then
  for i in $(seq 1 60); do
    code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $STRATA_API_KEY" http://127.0.0.1:8111/health)
    [ "$code" = "200" ] && { echo "curve: /health 200"; break; }
    sleep 1
  done
fi
if [ -z "$ready" ]; then echo "curve: NOT READY"; tail -20 "$T/$ARM-warm-server.log"; fuser -k 8111/tcp >/dev/null 2>&1; exit 4; fi
echo "curve: engine up"
python3 "$T/f7_curve.py" 10 "$ARM-warm"
rc=$?
grep -E 'VmRSS|VmLck|VmSwap|VmHWM' /proc/$(pgrep -x strata | head -1)/status > "$T/$ARM-warm-vmstatus-end.txt" 2>/dev/null || true
fuser -k 8111/tcp >/dev/null 2>&1
for i in $(seq 1 60); do ss -tln 2>/dev/null | grep -q ':8111 ' || break; sleep 1; done
sleep 5
pgrep -x strata >/dev/null && { echo "curve: killing engine"; pkill -f 'build-sycl-q4lite/strata --serve'; sleep 5; }
echo "curve: 8111 free=$(ss -tln 2>/dev/null | grep -q ':8111 ' && echo no || echo yes), rc=$rc"
exit $rc
