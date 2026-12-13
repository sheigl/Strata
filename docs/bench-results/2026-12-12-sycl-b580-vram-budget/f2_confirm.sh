cd /mnt/500GB/AI/Strata/terminal || exit 1
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
eval "$(grep -m1 '^export STRATA_API_KEY=' "$HOME/.bashrc")"
off=$(stat -c %s strata-qwen4-q6-intel.log)
nohup .venv/bin/python serve/server.py --engine strata --config strata-qwen4-q6-intel.json --port 8111 > /tmp/opencode/f2/f2final-server.log 2>&1 &
for i in $(seq 1 420); do tail -c +$((off+1)) strata-qwen4-q6-intel.log 2>/dev/null | grep -q "session is up" && break; sleep 1; done
epid=$(pgrep -x strata | head -1)
echo "engine pid: $epid"
tr '\0' '\n' < /proc/$epid/environ | sed -E 's/(TOKEN|KEY|PASSWORD|SECRET)[A-Za-z0-9_]*=.*/\1=[REDACTED]/' | sort > /tmp/opencode/f2/f2final-procenv.txt
tail -c +$((off+1)) strata-qwen4-q6-intel.log > /tmp/opencode/f2/f2final-engine-seg.log
python3 - <<'PY'
import json, os, urllib.request
req = urllib.request.Request("http://127.0.0.1:8111/v1/chat/completions",
  data=json.dumps({"model":"qwen4-35b-a3b-ud-q6_k_xl",
    "messages":[{"role":"user","content":"What is the capital of France? Answer in one word."}],
    "max_tokens":8,"temperature":0,
    "chat_template_kwargs":{"reasoning_effort":"off"}}).encode(),
  headers={"Content-Type":"application/json","Authorization":"Bearer "+os.environ["STRATA_API_KEY"]})
b = json.loads(urllib.request.urlopen(req, timeout=120).read())
print("chat:", repr(b["choices"][0]["message"]["content"]))
PY
fuser -k 8111/tcp >/dev/null 2>&1
echo "confirmation done"
