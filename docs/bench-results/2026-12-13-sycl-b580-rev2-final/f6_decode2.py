#!/usr/bin/env python3
"""F6 paired extra decode round: 3 more solo decode runs (temp 0, MTP on, 200 tokens),
same shape as the suite's decode triple, minutes later in the same server session.
Usage: f6_decode2.py <arm-tag> <outdir>
"""
import json, os, sys, time, urllib.request

URL = "http://127.0.0.1:8111"
MODEL = "qwen4-35b-a3b-ud-q6_k_xl"
APIKEY = os.environ["STRATA_API_KEY"]

def post(payload, timeout=1800):
    req = urllib.request.Request(URL + "/v1/chat/completions",
        data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + APIKEY})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
    body["_wall_s"] = round(time.time() - t0, 1)
    return body

def main():
    arm, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    dec = []
    for i in range(3):
        b = post({"model": MODEL, "messages": [{"role": "user",
                 "content": "Explain in a few sentences why the sky is blue."}],
                  "max_tokens": 200, "temperature": 0,
                  "chat_template_kwargs": {"reasoning_effort": "off"}})
        t = b.get("timings") or {}
        dec.append({"run": i + 1, "predicted_n": t.get("predicted_n"),
                    "predicted_per_second": t.get("predicted_per_second"),
                    "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                    "wall_s": b["_wall_s"]})
        print(arm, "decode2 run", i + 1, dec[-1], flush=True)
        time.sleep(5)
    json.dump(dec, open(f"{outdir}/{arm}-decode2.json", "w"), indent=1)

main()
