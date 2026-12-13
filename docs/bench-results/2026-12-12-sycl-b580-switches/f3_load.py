#!/usr/bin/env python3
"""F3 trace-arm decode load: greedy generations long enough for >=30 verify windows.

usage: f3_load.py <arm-tag> <outdir>   (same URL/key/shape as f2_suite.py)
Writes <outdir>/<arm>-load.json with per-request timings.
"""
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
    with urllib.request.urlopen(req, timeout=1800) as r:
        b = json.loads(r.read().decode())
    b["_wall_s"] = round(time.time() - t0, 1)
    return b

def main():
    arm, outdir = sys.argv[1], sys.argv[2]
    out = []
    for i, (prompt, mt) in enumerate([
        ("Explain in detail why the sky is blue and why sunsets are red.", 300),
        ("Write a detailed essay on how a refrigerator moves heat from inside to outside.", 600),
        ("Explain in detail how a bicycle stays upright when ridden.", 300),
    ]):
        b = chat(prompt, mt)
        t = b.get("timings") or {}
        rec = {"run": i + 1, "max_tokens": mt, "predicted_n": t.get("predicted_n"),
               "predicted_per_second": t.get("predicted_per_second"),
               "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
               "wall_s": b["_wall_s"]}
        out.append(rec)
        print(arm, "load", i + 1, rec, flush=True)
    json.dump(out, open(f"{outdir}/{arm}-load.json", "w"), indent=1)
    print(arm, "LOAD DONE", flush=True)

if __name__ == "__main__":
    main()
