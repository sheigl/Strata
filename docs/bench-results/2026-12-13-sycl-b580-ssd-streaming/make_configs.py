#!/usr/bin/env python3
"""F7: derive the three arm configs from the shipped card-1 config.

Only --ple-io and log change. Everything else (card env, args) is byte-identical
to terminal/strata-qwen4-q6-intel-1.json.
"""
import json
import pathlib

BASE = pathlib.Path("/mnt/500GB/AI/Strata/terminal/strata-qwen4-q6-intel-1.json")
OUT = pathlib.Path("/tmp/opencode/f7")
LOG_DIR = pathlib.Path("/mnt/500GB/AI/Strata/docs/bench-results/2026-12-13-sycl-b580-ssd-streaming")

cfg0 = json.loads(BASE.read_text())
for arm in ("mmap", "direct", "ram"):
    cfg = json.loads(json.dumps(cfg0))
    args = cfg["args"]
    idx = args.index("--ple-io")
    assert args[idx + 1] in ("mmap", "direct", "ram"), args[idx + 1]
    args[idx + 1] = arm
    cfg["log"] = str(LOG_DIR / f"engine-{arm}.log")
    path = OUT / f"config-{arm}.json"
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    print(f"{path}: --ple-io {arm}, gpu {cfg.get('gpu')}, "
          f"selector {cfg.get('env', {}).get('ONEAPI_DEVICE_SELECTOR')}")
