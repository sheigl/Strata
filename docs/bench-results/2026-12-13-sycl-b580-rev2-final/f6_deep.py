#!/usr/bin/env python3
"""F6 needle at >=128K + 256K-DEEP decode (F1's uncovered item).

Needle: the deterministic F1 paragraph corpus (needle-prompt.txt, the f1b-clean file,
128,026 tokens with the ORIGINAL harness question). The F1 harness script was lost with
/tmp, so the question is RECONSTRUCTED here (the file ends with a trailing space and no
question; the needle paragraph is "[P0000] The launch code for station Kestrel-5518 is
2947-lyra-cobalt."). Gate: the answer contains the exact code "2947-lyra-cobalt"; the
server prompt_tokens are reported as measured.

Deep decode: immediately after the needle request, a follow-up request carries the full
needle conversation (user needle + assistant answer + a ~150-token continuation ask), so
the decode runs at ~128K depth. Report predicted_per_second at depth honestly, with
cache_n / prompt_n so the reader sees whether the KV prefix was reused.

Usage: f6_deep.py <arm-tag> <outdir>
"""
import json, os, sys, time, urllib.request

EV = os.path.dirname(os.path.abspath(__file__))
URL = "http://127.0.0.1:8111"
MODEL = "qwen4-35b-a3b-ud-q6_k_xl"
APIKEY = os.environ["STRATA_API_KEY"]
NEEDLE = open(f"{EV}/needle-prompt.txt").read()
QUESTION = "\n\nQuestion: What is the launch code for station Kestrel-5518? Answer with only the code."
CODE = "2947-lyra-cobalt"

def post(payload, timeout=3600):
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
    out = {}

    # 1) needle at >=128K
    b = post({"model": MODEL, "messages": [{"role": "user", "content": NEEDLE + QUESTION}],
              "max_tokens": 24, "temperature": 0,
              "chat_template_kwargs": {"reasoning_effort": "off"}})
    content = b["choices"][0]["message"]["content"]
    t = b.get("timings") or {}
    out["needle"] = {"question_reconstructed": True, "question": QUESTION,
                     "code": CODE, "content": content,
                     "exact_code_in_answer": CODE in content,
                     "prompt_tokens_server": (b.get("usage") or {}).get("prompt_tokens"),
                     "completion_tokens_server": (b.get("usage") or {}).get("completion_tokens"),
                     "timings": t, "wall_s": b["_wall_s"]}
    print(arm, "needle:", repr(content[:80]), "| exact:", CODE in content,
          "| prompt_tokens:", out["needle"]["prompt_tokens_server"],
          "| prefill", t.get("prompt_per_second"), "tok/s", flush=True)

    # 2) deep decode at the needle depth: continuation right after the needle answer
    b2 = post({"model": MODEL, "temperature": 0,
               "chat_template_kwargs": {"reasoning_effort": "off"},
               "max_tokens": 200,
               "messages": [
                   {"role": "user", "content": NEEDLE + QUESTION},
                   {"role": "assistant", "content": content.strip() or CODE},
                   {"role": "user", "content":
                    "Now write about 150 words on why a pinned host mirror keeps the "
                    "expert hot path fast on a small graphics card."}]})
    t2 = b2.get("timings") or {}
    out["deep_decode"] = {
        "content_head": b2["choices"][0]["message"]["content"][:160],
        "prompt_tokens_server": (b2.get("usage") or {}).get("prompt_tokens"),
        "completion_tokens_server": (b2.get("usage") or {}).get("completion_tokens"),
        "timings": t2, "wall_s": b2["_wall_s"]}
    print(arm, "deep decode: prompt_n", t2.get("prompt_n"), "cache_n", t2.get("cache_n"),
          "| predicted", t2.get("predicted_n"), "@", t2.get("predicted_per_second"),
          "tok/s at depth", flush=True)

    json.dump(out, open(f"{outdir}/{arm}-deep.json", "w"), indent=1)
    sys.exit(0 if out["needle"]["exact_code_in_answer"] else 1)

if __name__ == "__main__":
    main()
