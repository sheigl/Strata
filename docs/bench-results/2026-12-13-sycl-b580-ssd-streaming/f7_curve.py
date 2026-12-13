#!/usr/bin/env python3
"""F7 supplementary: the mmap arm's warm-up curve. Same prompt, N requests in one
server session; records wall, /proc io deltas, MemAvailable and the file-cache share
of the PLE table and the expert GGUF after each request."""
import json
import os
import pathlib
import subprocess
import sys

sys.path.insert(0, "/tmp/opencode/f7")
import f7_bench as B

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
arm = sys.argv[2] if len(sys.argv) > 2 else "mmap-warm"
api_key = os.environ["STRATA_API_KEY"]
pid = B.engine_pid()
print(f"{arm}: engine pid {pid}")

def fincore(files):
    out = {}
    for f in files:
        try:
            line = subprocess.check_output(["fincore", "--bytes", f], text=True).splitlines()[-1]
            parts = line.split()
            out[pathlib.Path(f).name] = {"resident_bytes": int(parts[0]), "size_bytes": int(parts[2])}
        except Exception as e:
            out[pathlib.Path(f).name] = {"error": str(e)}
    return out

FILES = [
    "/mnt/500GB/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-PLE-Q8_0.gguf",
    "/mnt/500GB/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/trunk40.gguf",
]
seq = []
for i in range(1, N + 1):
    before = B.read_io(pid)
    mem_before = B.meminfo()
    wall, resp = B.request(f"req{i}", api_key, pid)
    after = B.read_io(pid)
    usage = resp.get("usage", {})
    content = resp["choices"][0]["message"].get("content") or ""
    rec = {
        "req": i,
        "wall_s": round(wall, 3),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "read_bytes_delta": after["read_bytes"] - before["read_bytes"],
        "rchar_delta": after["rchar"] - before["rchar"],
        "mem_before": mem_before,
        "d_state": resp.get("_d_state_samples"),
    }
    seq.append(rec)
    fc = fincore(FILES)
    print(f"{arm} req{i}: wall {wall:.2f}s, decode {usage.get('completion_tokens')}/{wall:.2f} = "
          f"{usage.get('completion_tokens') / wall:.1f} tok/s, read_bytes +{rec['read_bytes_delta']}, "
          f"PLE cached {fc[pathlib.Path(FILES[0]).name]['resident_bytes'] / 2**30:.2f} GiB, "
          f"trunk cached {fc[pathlib.Path(FILES[1]).name]['resident_bytes'] / 2**30:.2f} GiB")
    pathlib.Path(f"/tmp/opencode/f7/bench-{arm}.json").write_text(
        json.dumps({"arm": arm, "requests": seq, "fincore_last": fc}, indent=1) + "\n")
    if i < N:
        import time
        time.sleep(3)
print(f"{arm}: wrote /tmp/opencode/f7/bench-{arm}.json")
