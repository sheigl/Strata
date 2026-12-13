#!/usr/bin/env python3
"""F7 bench client: two identical 400-token requests, request 1 discarded.

Records wall time, usage, /proc/<engine>/io deltas, MemAvailable and VmRSS/VmLck
around each request. Saves everything as JSON. Never prints the API key.
"""
import json
import os
import pathlib
import re
import subprocess
import threading
import sys
import time
import urllib.request

PROMPT = "Explain in 300 words how expert caching trades VRAM for PCIe traffic."
MODEL = "qwen4-35b-a3b-ud-q6_k_xl"
PORT = 8111
OUT = pathlib.Path("/tmp/opencode/f7")
PLE = "/mnt/500GB/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-PLE-Q8_0.gguf"


def all_engines():
    hits = []
    for d in pathlib.Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            rss = 0
            for line in (d / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
                    break
        except OSError:
            continue
        if "build-sycl-q4lite/strata" in cmd and " --serve" in cmd:
            hits.append((rss, int(d.name), cmd.strip()))
    return hits


def engine_pid():
    hits = all_engines()
    if not hits:
        raise SystemExit("no SYCL engine process found")
    hits.sort(reverse=True)
    if len(hits) > 1:
        print("engine candidates (VmRSS kB, pid):", [(r, p) for r, p, _ in hits])
    return hits[0][1]


def read_io(pid):
    vals = {}
    for line in pathlib.Path(f"/proc/{pid}/io").read_text().splitlines():
        k, v = line.split(":", 1)
        vals[k.strip()] = int(v)
    return vals


def read_status(pid):
    vals = {}
    for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmLck:", "VmSwap:", "VmHWM:")):
            k, v = line.split(":", 1)
            vals[k] = v.strip()
    return vals


def meminfo():
    vals = {}
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        if k in ("MemTotal", "MemFree", "MemAvailable", "Cached", "Buffers", "SwapFree"):
            vals[k] = int(v.strip().split()[0])
    return vals


def fadvise_dontneed(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def request(tag, api_key, pid):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 400,
        "temperature": 0,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"},
    )
    d_samples = []
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            waiting = []
            try:
                for t in pathlib.Path(f"/proc/{pid}/task").iterdir():
                    try:
                        stat_line = (t / "stat").read_text()
                        rp = stat_line.rfind(")")
                        if rp >= 0 and stat_line[rp + 2:rp + 3] == "D":
                            wchan = (t / "wchan").read_text().strip() or "?"
                            waiting.append(wchan)
                    except OSError:
                        pass
            except OSError:
                pass
            d_samples.append(len(waiting))
            stop.wait(0.5)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            raw = r.read()
        wall = time.monotonic() - t0
    finally:
        stop.set()
        th.join(timeout=2)
    resp = json.loads(raw)
    resp["_d_state_samples"] = {
        "samples": len(d_samples),
        "max_threads_in_D": max(d_samples) if d_samples else 0,
        "mean_threads_in_D": round(sum(d_samples) / len(d_samples), 2) if d_samples else 0,
    }
    return wall, resp


def main():
    arm = sys.argv[1]
    api_key = os.environ["STRATA_API_KEY"]
    pid = engine_pid()
    print(f"{arm}: engine pid {pid}")
    seq = []
    for tag in ("warmup", "measured"):
        before_io = read_io(pid)
        before_mem = meminfo()
        before_status = read_status(pid)
        wall, resp = request(tag, api_key, pid)
        after_io = read_io(pid)
        after_mem = meminfo()
        after_status = read_status(pid)
        usage = resp.get("usage", {})
        content = resp["choices"][0]["message"].get("content") or ""
        rec = {
            "tag": tag,
            "wall_s": round(wall, 3),
            "usage": usage,
            "content_chars": len(content),
            "content_head": content[:300],
            "content_tail": content[-120:],
            "engine_io_before": before_io,
            "engine_io_after": after_io,
            "read_bytes_delta": after_io.get("read_bytes", 0) - before_io.get("read_bytes", 0),
            "rchar_delta": after_io.get("rchar", 0) - before_io.get("rchar", 0),
            "mem_before_kib": before_mem,
            "mem_after_kib": after_mem,
            "engine_status_before": before_status,
            "engine_status_after": after_status,
            "response_id": resp.get("id"),
            "d_state": resp.get("_d_state_samples"),
        }
        seq.append(rec)
        print(f"{arm} {tag}: wall {wall:.2f}s, prompt {usage.get('prompt_tokens')}, "
              f"completion {usage.get('completion_tokens')}, "
              f"read_bytes +{rec['read_bytes_delta']}, "
              f"rchar +{rec['rchar_delta']}, chars {len(content)}")
        if tag == "warmup":
            time.sleep(5)

    out = {
        "arm": arm,
        "prompt": PROMPT,
        "max_tokens": 400,
        "temperature": 0,
        "model": MODEL,
        "engine_pid": pid,
        "requests": seq,
    }
    path = OUT / f"bench-{arm}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{arm}: wrote {path}")


if __name__ == "__main__":
    main()
