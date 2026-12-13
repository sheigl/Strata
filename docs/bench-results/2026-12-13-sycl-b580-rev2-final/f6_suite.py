#!/usr/bin/env python3
"""F6 final suite: golden G1-G5 (byte-compare G1-G3 vs the reconstructed 3060 reference),
decode x3, prompt 4K x4, prompt 32K x2. Same shapes as f5_suite.py; the 32K prompt is
the reconstructed 4K prompt repeated 8x (provenance: reconstructed-a1-prompt-4k.txt
lineage, F4/F5 dirs; absolutes are NOT comparable to pre-wipe 32K numbers).
Usage: f6_suite.py <arm-tag> <outdir>
Writes <outdir>/<arm>-{golden,decode,prompt4k,prompt32k}.json; exits 0 iff G1-G3
byte-identity passed.
"""
import json, os, sys, time, urllib.request

EV = os.path.dirname(os.path.abspath(__file__))
URL = "http://127.0.0.1:8111"
MODEL = "qwen4-35b-a3b-ud-q6_k_xl"
APIKEY = os.environ["STRATA_API_KEY"]
PROMPT4K = open(f"{EV}/prompt-4k.txt").read()
PROMPT32K = (" ".join([PROMPT4K.strip()] * 8))

GOLDEN = [
    ("G1", "Name the three primary colors in one short sentence.", 40),
    ("G2", "What is the capital of France? Answer in one word.", 8),
    ("G3", "Output a JSON object with keys name (string), age (integer), tags (array of exactly 2 strings). Output only the JSON.", 120),
    ("G4", "Write a Python function fizzbuzz(n) that returns a list of fizzbuzz strings for 1..n. Code only.", 300),
    ("G5", "Write a detailed 400-word explanation of how a refrigerator moves heat from inside to outside.", 800),
]

def post(payload, timeout=1800):
    req = urllib.request.Request(URL + "/v1/chat/completions",
        data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + APIKEY})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
    body["_wall_s"] = round(time.time() - t0, 1)
    return body

def chat(content, max_tokens):
    return post({"model": MODEL, "messages": [{"role": "user", "content": content}],
                 "max_tokens": max_tokens, "temperature": 0,
                 "chat_template_kwargs": {"reasoning_effort": "off"}})

def main():
    arm, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    ok = True

    g = {}
    for gid, prompt, mt in GOLDEN:
        b = chat(prompt, mt)
        g[gid] = {"prompt": prompt, "max_tokens": mt,
                  "content": b["choices"][0]["message"]["content"],
                  "finish": b["choices"][0].get("finish_reason"),
                  "usage": b.get("usage"), "timings": b.get("timings"), "wall_s": b["_wall_s"]}
        print(arm, gid, "ok", len(g[gid]["content"]), "chars", flush=True)
    json.dump(g, open(f"{outdir}/{arm}-golden.json", "w"), indent=1)
    ref = json.load(open(f"{EV}/golden-reference-3060.json"))
    byte_ok = {k: ref[k]["content"] == g[k]["content"] for k in ("G1", "G2", "G3")}
    print(arm, "G1-G3 byte-identical vs 3060 reference:", byte_ok, flush=True)
    if not all(byte_ok.values()):
        ok = False

    dec = []
    for i in range(3):
        b = chat("Explain in a few sentences why the sky is blue.", 200)
        t = b.get("timings") or {}
        dec.append({"run": i + 1, "predicted_n": t.get("predicted_n"),
                    "predicted_per_second": t.get("predicted_per_second"),
                    "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                    "wall_s": b["_wall_s"]})
        print(arm, "decode run", i + 1, dec[-1], flush=True)
    json.dump(dec, open(f"{outdir}/{arm}-decode.json", "w"), indent=1)

    p4 = []
    for i in range(4):
        b = chat(f"Bench marker {arm} {i + 1}: " + PROMPT4K +
                 "\nAnswer in one short sentence: what does this text describe?", 30)
        t = b.get("timings") or {}
        p4.append({"run": i + 1, "prompt_n": t.get("prompt_n"),
                   "prompt_per_second": t.get("prompt_per_second"),
                   "cache_n": t.get("cache_n"), "wall_s": b["_wall_s"]})
        print(arm, "prompt4k run", i + 1, p4[-1], flush=True)
    json.dump(p4, open(f"{outdir}/{arm}-prompt4k.json", "w"), indent=1)

    p32 = []
    for i in range(2):
        b = chat(f"Bench marker {arm} 32k {i + 1}: " + PROMPT32K +
                 "\nAnswer in one short sentence: what does this text describe?", 30)
        t = b.get("timings") or {}
        p32.append({"run": i + 1, "prompt_n": t.get("prompt_n"),
                    "prompt_per_second": t.get("prompt_per_second"),
                    "cache_n": t.get("cache_n"), "wall_s": b["_wall_s"]})
        print(arm, "prompt32k run", i + 1, p32[-1], flush=True)
    json.dump(p32, open(f"{outdir}/{arm}-prompt32k.json", "w"), indent=1)

    dbest = max((d["predicted_per_second"] or 0) for d in dec)
    pbest = max((d["prompt_per_second"] or 0) for d in p4)
    p32best = max((d["prompt_per_second"] or 0) for d in p32)
    print(arm, f"decode best {dbest:.1f} | prompt4k best {pbest:.1f} | prompt32k best {p32best:.1f} tok/s", flush=True)
    print(arm, "SUITE DONE, correctness gates:", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
