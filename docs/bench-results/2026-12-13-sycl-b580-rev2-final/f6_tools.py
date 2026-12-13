#!/usr/bin/env python3
"""F6 tool round-trip: the rev-1 E1 pattern (e1_harness.py tools()) — ask with a tool,
expect a tool_call, feed the result back, expect a final answer that uses it.
Usage: f6_tools.py <arm-tag> <outdir>
"""
import json, os, sys, time, urllib.request

URL = "http://127.0.0.1:8111"
MODEL = "qwen4-35b-a3b-ud-q6_k_xl"
APIKEY = os.environ["STRATA_API_KEY"]

def post(payload, timeout=1200):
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
    res = {}
    payload = {"model": MODEL, "temperature": 0,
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
    b = post(payload)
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
        b2 = post(payload2)
        final = b2["choices"][0]["message"]["content"]
        res["step2"] = {"content": final, "finish": b2["choices"][0].get("finish_reason"),
                        "usage": b2.get("usage"), "timings": b2.get("timings"), "wall_s": b2["_wall_s"]}
        low = final.lower()
        res["step2_uses_result"] = ("21" in low or "sunny" in low) and "paris" in low
        print("tool_call:", ok1, "| final uses result:", res["step2_uses_result"], "|", final[:120], flush=True)
    else:
        res["step2_uses_result"] = False
        print("tool_call: FAIL - no tool_calls in reply", flush=True)
    res["overall"] = "PASS" if (res["step1_tool_call_ok"] and res["step2_uses_result"]) else "FAIL"
    json.dump(res, open(f"{outdir}/{arm}-tools.json", "w"), indent=1)
    print("saved", f"{arm}-tools.json", "OVERALL:", res["overall"], flush=True)
    sys.exit(0 if res["overall"] == "PASS" else 1)

if __name__ == "__main__":
    main()
