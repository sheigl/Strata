#!/usr/bin/env python3
"""F3 decode-pair harness: 5 greedy ~200-token decodes (same shape as f2_suite decode).
usage: f3_dec5.py <arm-tag> <outdir>"""
import json, os, sys, time, urllib.request
URL = "http://127.0.0.1:8111"
MODEL = "qwen4-35b-a3b-ud-q6_k_xl"
APIKEY = os.environ["STRATA_API_KEY"]

def chat(content, max_tokens):
    req = urllib.request.Request(URL + "/v1/chat/completions",
        data=json.dumps({"model": MODEL, "messages": [{"role": "user", "content": content}],
                         "max_tokens": max_tokens, "temperature": 0,
                         "chat_template_kwargs": {"reasoning_effort": "off"}}).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + APIKEY})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        b = json.loads(r.read().decode())
    b["_wall_s"] = round(time.time() - t0, 1)
    return b

arm, outdir = sys.argv[1], sys.argv[2]
out = []
for i in range(5):
    b = chat("Explain in a few sentences why the sky is blue.", 200)
    t = b.get("timings") or {}
    out.append({"run": i + 1, "predicted_n": t.get("predicted_n"),
                "predicted_per_second": t.get("predicted_per_second"),
                "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                "wall_s": b["_wall_s"]})
    print(arm, "dec", i + 1, out[-1], flush=True)
json.dump(out, open(f"{outdir}/{arm}-dec5.json", "w"), indent=1)
ps = [d["predicted_per_second"] or 0 for d in out]
warm = sorted(ps[1:])
print(arm, f"best {max(ps):.1f} | warm-median {warm[len(warm)//2]:.1f} | all {['%.1f' % x for x in ps]}", flush=True)
