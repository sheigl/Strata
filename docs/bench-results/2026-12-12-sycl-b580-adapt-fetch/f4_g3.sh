#!/bin/bash
# F4 bisect probe: fresh server, two G3 requests (the byte-identity canary), stop.
# usage: f4_g3.sh <tag> [VAR=VAL ...]
arm="$1"; shift
T=/tmp/opencode/f4
ELOG=/mnt/500GB/AI/Strata/terminal/strata-qwen4-q6-intel.log
cd /mnt/500GB/AI/Strata/terminal || exit 1
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
eval "$(grep -m1 '^export STRATA_API_KEY=' "$HOME/.bashrc")"
if [ $# -gt 0 ]; then export "$@"; fi
off=$(stat -c %s "$ELOG" 2>/dev/null || echo 0)
nohup .venv/bin/python serve/server.py --engine strata --config strata-qwen4-q6-intel.json --port 8111 > "$T/$arm-server.log" 2>&1 &
spid=$!
ready=""
for i in $(seq 1 420); do
  if ! kill -0 $spid 2>/dev/null; then echo "$arm: server died early"; break; fi
  seg=$(tail -c +$((off+1)) "$ELOG" 2>/dev/null)
  if printf '%s' "$seg" | grep -q "session is up"; then ready=1; break; fi
  sleep 1
done
if [ -n "$ready" ]; then
  for r in 1 2; do
    curl -s -m 300 -H "Authorization: Bearer $STRATA_API_KEY" -H "Content-Type: application/json" \
      -d '{"model":"qwen4-35b-a3b-ud-q6_k_xl","messages":[{"role":"user","content":"Output a JSON object with keys name (string), age (integer), tags (array of exactly 2 strings). Output only the JSON."}],"max_tokens":120,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"off"}}' \
      http://127.0.0.1:8111/v1/chat/completions | python3 -c "import json,sys;print(json.load(sys.stdin)['choices'][0]['message']['content'])" > "$T/$arm-g3-run$r.txt"
  done
  probe=$(tail -c +$((off+1)) "$ELOG" | grep -m1 "PCIe probe")
  echo "$arm probe: $probe"
  if grep -q '"name"' "$T/$arm-g3-run1.txt"; then
    head -c 60 "$T/$arm-g3-run1.txt" | head -1 | sed "s/^/$arm G3 run1: /"
    head -c 60 "$T/$arm-g3-run2.txt" | head -1 | sed "s/^/$arm G3 run2: /"
    cmp -s "$T/$arm-g3-run1.txt" "$T/$arm-g3-run2.txt" && echo "$arm: runs identical" || echo "$arm: RUNS DIFFER"
    grep -q '^```' "$T/$arm-g3-run1.txt" && echo "$arm VERDICT: FENCED (divergent)" || echo "$arm VERDICT: UNFENCED (matches 3060)"
  else
    echo "$arm: G3 unexpected: $(head -c 100 "$T/$arm-g3-run1.txt")"
  fi
else
  echo "$arm: NOT READY"
fi
tail -c +$((off+1)) "$ELOG" > "$T/$arm-engine-seg.log"
fuser -k 8111/tcp >/dev/null 2>&1
sleep 4
echo "$arm g3-probe done"
