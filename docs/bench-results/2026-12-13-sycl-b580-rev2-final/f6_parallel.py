#!/usr/bin/env python3
"""F6 parallel load: two concurrent decode requests (same shape as the suite decode:
temp 0, MTP on, 200 tokens). Report per-stream tok/s and degradation vs the solo median
passed in as argv[3] (from this session's suite decode runs).
Usage: f6_parallel.py <arm-tag> <outdir> [solo_median]
"""
import json, os, sys, threading, time, urllib.request

URL = "http://127.0.0.1:8111"
MODEL = "qwen4-35b-a3b-ud-q6_k_xl"
APIKEY = os.environ["STRATA_API_KEY"]
PROMPTS = ["Explain in a few sentences why the sky is blue.",
           "Explain in a few sentences why metals conduct electricity."]

def post(payload, timeout=1800):
    req = urllib.request.Request(URL + "/v1/chat/completions",
        data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + APIKEY})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
    body["_wall_s"] = round(time.time() - t0, 1)
    return body

def run(i, out):
    b = post({"model": MODEL, "messages": [{"role": "user", "content": PROMPTS[i]}],
              "max_tokens": 200, "temperature": 0,
              "chat_template_kwargs": {"reasoning_effort": "off"}})
    t = b.get("timings") or {}
    out[i] = {"stream": i + 1, "predicted_n": t.get("predicted_n"),
              "predicted_per_second": t.get("predicted_per_second"),
              "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
              "wall_s": b["_wall_s"]}

def main():
    arm, outdir = sys.argv[1], sys.argv[2]
    solo = float(sys.argv[3]) if len(sys.argv) > 3 else None
    os.makedirs(outdir, exist_ok=True)
    res = {}
    # warm the second slot/context shape with one solo request first (not timed)
    post({"model": MODEL, "messages": [{"role": "user", "content": "Reply with exactly one word: OK"}],
          "max_tokens": 8, "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "off"}})
    streams = [None, None]
    ths = [threading.Thread(target=run, args=(i, streams)) for i in (0, 1)]
    for th in ths: th.start()
    for th in ths: th.join()
    res["streams"] = streams
    agg = [s["predicted_per_second"] for s in streams if s and s["predicted_per_second"]]
    res["sum_tok_s"] = round(sum(agg), 1) if agg else None
    if solo and agg:
        res["solo_tok_s"] = solo
        res["degradation_pct_per_stream"] = [round(100.0 * (1.0 - a / solo), 1) for a in agg]
    json.dump(res, open(f"{outdir}/{arm}-parallel.json", "w"), indent=1)
    print(arm, "parallel:", json.dumps(res), flush=True)

main()
