#!/usr/bin/env python3
"""F4b settling runner: N identical long greedy generations on the B580 test server.
Same workload as F4's f4_decay.py (same prompt, temp 0, 4 x 512 tokens) so the arms are
directly comparable with each other AND with the F4 decay arms (f4d0/f4d1).

The STRATA_SYCL_WINDOW_STATS lines in the engine log carry the per-window CPU pool ms,
the promotion delta and (F4b) the cumulative pinned set; this script only drives the
generations so both arms see the same routing workload.
Usage: f4b_decay.py <arm-tag> <outdir> [runs=4] [max_tokens=512]
"""
import json, os, sys, time, urllib.request

URL = "http://127.0.0.1:8111"
MODEL = "qwen4-35b-a3b-ud-q6_k_xl"
APIKEY = os.environ["STRATA_API_KEY"]
PROMPT = ("Write a detailed, well-organized explanation of how an electric car's battery "
          "management system works, covering cell balancing, thermal management, state of "
          "charge estimation, and safety monitoring. Aim for a thorough answer.")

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
    runs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    mt = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    os.makedirs(outdir, exist_ok=True)
    out = []
    for i in range(runs):
        b = post({"model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
                  "max_tokens": mt, "temperature": 0,
                  "chat_template_kwargs": {"reasoning_effort": "off"}})
        t = b.get("timings") or {}
        out.append({"run": i + 1, "predicted_n": t.get("predicted_n"),
                    "predicted_per_second": t.get("predicted_per_second"),
                    "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                    "wall_s": b["_wall_s"],
                    "content_head": b["choices"][0]["message"]["content"][:120]})
        print(arm, "decay run", i + 1, out[-1], flush=True)
    json.dump(out, open(f"{outdir}/{arm}-decay.json", "w"), indent=1)

main()
