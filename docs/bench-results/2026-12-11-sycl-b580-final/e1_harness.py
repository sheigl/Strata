#!/usr/bin/env python3
"""Story E1 harness: golden set + benchmarks (prompt best-of-4, decode best-of-2)
+ one agent-style tool-call round-trip. Same prompts as A1/C1/D1."""
import json, sys, time, urllib.request

GOLDEN = [
    ("G1", "Name the three primary colors in one short sentence.", 40),
    ("G2", "What is the capital of France? Answer in one word.", 8),
    ("G3", "Output a JSON object with keys name (string), age (integer), tags (array of exactly 2 strings). Output only the JSON.", 120),
    ("G4", "Write a Python function fizzbuzz(n) that returns a list of fizzbuzz strings for 1..n. Code only.", 300),
    ("G5", "Write a detailed 400-word explanation of how a refrigerator moves heat from inside to outside.", 800),
]

def post(url, payload, apikey=None, timeout=1200):
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    if apikey:
        req.add_header("Authorization", "Bearer " + apikey)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
    body["_wall_s"] = round(time.time() - t0, 1)
    return body

def chat(url, content, max_tokens, apikey, model):
    return post(url, {"model": model, "messages": [{"role": "user", "content": content}],
                      "max_tokens": max_tokens, "temperature": 0,
                      "chat_template_kwargs": {"reasoning_effort": "off"}}, apikey)

def golden(url, model, apikey, out):
    res = {}
    for gid, prompt, mt in GOLDEN:
        b = chat(url, prompt, mt, apikey, model)
        res[gid] = {"prompt": prompt, "max_tokens": mt,
                    "content": b["choices"][0]["message"]["content"],
                    "finish": b["choices"][0].get("finish_reason"),
                    "usage": b.get("usage"), "timings": b.get("timings"),
                    "wall_s": b["_wall_s"]}
        print(gid, "ok", len(res[gid]["content"]), "chars", flush=True)
    json.dump(res, open(out, "w"), indent=1)
    print("saved", out)

def bench(url, model, apikey, out):
    prompt4k = open("/tmp/opencode/a1-prompt-4k.txt").read()
    res = {"prompt_runs": [], "decode_runs": []}
    for i in range(4):
        b = chat(url, f"Bench marker {i + 1}: " + prompt4k +
                 "\nAnswer in one short sentence: what does this text describe?", 30, apikey, model)
        t = b.get("timings") or {}
        res["prompt_runs"].append({"run": i + 1, "prompt_n": t.get("prompt_n"),
                                   "prompt_per_second": t.get("prompt_per_second"),
                                   "cache_n": t.get("cache_n"), "wall_s": b["_wall_s"]})
        print("prompt run", i + 1, res["prompt_runs"][-1], flush=True)
    for i in range(2):
        b = chat(url, "Explain in a few sentences why the sky is blue.", 200, apikey, model)
        t = b.get("timings") or {}
        res["decode_runs"].append({"run": i + 1, "predicted_n": t.get("predicted_n"),
                                   "predicted_per_second": t.get("predicted_per_second"),
                                   "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                                   "wall_s": b["_wall_s"]})
        print("decode run", i + 1, res["decode_runs"][-1], flush=True)
    res["prompt_best"] = max((r["prompt_per_second"] or 0) for r in res["prompt_runs"])
    res["decode_best"] = max((r["predicted_per_second"] or 0) for r in res["decode_runs"])
    json.dump(res, open(out, "w"), indent=1)
    print("saved", out, "prompt_best", res["prompt_best"], "decode_best", res["decode_best"])

def tools(url, model, apikey, out):
    """One agent-style round-trip: ask with a tool, expect a tool_call, feed the
    result back, expect a final answer that uses it."""
    res = {}
    payload = {"model": model, "temperature": 0,
               "chat_template_kwargs": {"reasoning_effort": "off"},
               "max_tokens": 120,
               "messages": [{"role": "user",
                             "content": "What is the weather in Paris? You must call the get_weather tool."}],
               "tools": [{"type": "function", "function": {
                   "name": "get_weather",
                   "description": "Get current weather for a city",
                   "parameters": {"type": "object", "properties": {
                       "city": {"type": "string", "description": "City name"}},
                       "required": ["city"]}}}],
               "tool_choice": "auto"}
    b = post(url, payload, apikey)
    msg = b["choices"][0]["message"]
    tc = msg.get("tool_calls") or []
    res["step1"] = {"message": msg, "finish": b["choices"][0].get("finish_reason"),
                    "usage": b.get("usage"), "timings": b.get("timings"), "wall_s": b["_wall_s"]}
    ok1 = bool(tc) and tc[0].get("function", {}).get("name") == "get_weather"
    res["step1_tool_call_ok"] = ok1
    if ok1:
        args = tc[0]["function"].get("arguments", "")
        res["step1_args"] = args
        payload2 = dict(payload)
        payload2["messages"] = payload["messages"] + [msg, {
            "role": "tool", "tool_call_id": tc[0]["id"],
            "content": json.dumps({"city": "Paris", "temp_c": 21, "condition": "sunny"})}]
        payload2["tools"] = []
        payload2.pop("tool_choice", None)
        b2 = post(url, payload2, apikey)
        final = b2["choices"][0]["message"]["content"]
        res["step2"] = {"content": final, "finish": b2["choices"][0].get("finish_reason"),
                        "usage": b2.get("usage"), "timings": b2.get("timings"), "wall_s": b2["_wall_s"]}
        low = final.lower()
        res["step2_uses_result"] = ("21" in low or "sunny" in low) and "paris" in low
        print("tool_call:", ok1, "| final uses result:", res["step2_uses_result"], "|", final[:120], flush=True)
    else:
        res["step2_uses_result"] = False
        print("tool_call: FAIL — no tool_calls in reply", flush=True)
    res["overall"] = "PASS" if (res["step1_tool_call_ok"] and res["step2_uses_result"]) else "FAIL"
    json.dump(res, open(out, "w"), indent=1)
    print("saved", out, "OVERALL:", res["overall"])

if __name__ == "__main__":
    cmd, url, model, out = sys.argv[1:5]
    apikey = sys.argv[5] if len(sys.argv) > 5 else None
    {"golden": golden, "bench": bench, "tools": tools}[cmd](url, model, apikey, out)
