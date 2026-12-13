#!/usr/bin/env python3
"""F7 analysis: pair the client requests with the engine's own per-request lines and
compute the derived numbers used in the README."""
import csv
import json
import pathlib
import re

EV = pathlib.Path("/mnt/500GB/AI/Strata/docs/bench-results/2026-12-13-sycl-b580-ssd-streaming")
F7 = pathlib.Path("/tmp/opencode/f7")
PLE_BYTES = 21_760_487_616
PLE_GIB = PLE_BYTES / 2**30
SEQ_MBS = 349.9
RAND_MBS = 388.2
IOPS4K = 24_102


def engine_lines(log):
    out = []
    for line in log.read_text(errors="replace").splitlines():
        m = re.search(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
                      r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)", line)
        if m:
            out.append({"prompt_tokens": int(m.group(1)), "reused": int(m.group(2)),
                        "read": int(m.group(3)), "prefill_ms": int(m.group(4)),
                        "prefill_toks": float(m.group(5)), "generated": int(m.group(6)),
                        "decode_ms": int(m.group(7)), "decode_toks": float(m.group(8))})
        m = re.search(r"decode expert cache hit rate: ([\d.]+)% \((\d+) hits / (\d+) lookups\); "
                      r"(\d+) more read by the GPU", line)
        if m:
            out[-1].update({"hit_pct": float(m.group(1)), "hits": int(m.group(2)),
                            "lookups": int(m.group(3)), "pcie_experts": int(m.group(4))})
    return out


def arm(name, bench_path, log_path):
    bench = json.loads(bench_path.read_text())
    eng = engine_lines(log_path)
    rows = []
    for req, e in zip(bench["requests"], eng):
        rows.append({
            "arm": name, "tag": req.get("tag", f"req{req.get('req', '')}"), "wall_s": req["wall_s"],
            "completion_tokens": req["usage"].get("completion_tokens") if "usage" in req else req.get("completion_tokens"),
            "engine_decode_tok_s": e["decode_toks"], "engine_decode_ms": e["decode_ms"],
            "engine_prefill_tok_s": e["prefill_toks"], "prefill_ms": e["prefill_ms"],
            "read_bytes": req["read_bytes_delta"], "rchar": req["rchar_delta"],
            "expert_hit_pct": e.get("hit_pct"), "expert_misses": (e.get("lookups", 0) - e.get("hits", 0)) if e.get("hits") is not None else None,
            "d_state": req.get("d_state"),
            "mem_available_kib": (req.get("mem_after_kib") or req.get("mem_before") or {}).get("MemAvailable"),
        })
    return rows, bench


out = {"arms": {}, "warm": {}, "drive": {
    "file": "/mnt/500GB/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-PLE-Q8_0.gguf",
    "file_bytes": PLE_BYTES, "ple_gib": round(PLE_GIB, 3),
    "seq_1GiB_MB_s": [349.9, 339.5], "random_2_58MB_MB_s": RAND_MBS,
    "random_4k_iops": {"QD1": 4581, "QD8": 19296, "QD32": 24102, "QD64": 24258},
    "engine_ple_probe_rows_s": {"mmap": None, "direct": 19997},
}}

for name in ("mmap", "direct"):
    rows, _ = arm(name, F7 / f"bench-{name}.json", EV / f"engine-{name}.log")
    out["arms"][name] = rows
    measured = rows[-1]
    miss_per_tok = measured["expert_misses"] / measured["completion_tokens"]
    out["arms"][name].append({
        "derived": {
            "read_bytes_per_token": measured["read_bytes"] / measured["completion_tokens"],
            "rchar_per_token": measured["rchar"] / measured["completion_tokens"],
            "expert_misses_per_token": miss_per_tok,
            "expert_miss_bytes_per_token_2_58MB": miss_per_tok * 2.58e6,
            "ceiling_tok_s_if_all_expert_misses_from_ssd": RAND_MBS * 1e6 / (miss_per_tok * 2.58e6),
            "ceiling_tok_s_at_measured_read_bytes": RAND_MBS * 1e6 / (measured["read_bytes"] / measured["completion_tokens"]),
            "ple_direct_16x4k_bytes_per_token": 16 * 4096,
            "ceiling_tok_s_ple_direct_iops": IOPS4K / 16,
        }
    })

for name in ("mmap-warm", "direct-warm"):
    rows, _ = arm(name, F7 / f"bench-{name}.json", EV / f"engine-{name}.log")
    out["warm"][name] = rows

(EV / "arm-summary.json").write_text(json.dumps(out, indent=1) + "\n")

def curve_cache(log):
    vals = []
    for line in log.read_text(errors="replace").splitlines():
        m = re.search(r"PLE cached ([\d.]+) GiB, trunk cached ([\d.]+) GiB", line)
        if m:
            vals.append((float(m.group(1)), float(m.group(2))))
    return vals

with (EV / "warm-curve.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arm", "req", "engine_decode_tok_s", "client_wall_s", "read_bytes", "MB_per_s_read",
                "expert_hit_pct", "ple_cached_gib", "trunk_cached_gib"])
    for name, runlog in (("mmap-warm", "curve-run.log"), ("direct-warm", "curve-direct-run.log")):
        cache = curve_cache(F7 / runlog)
        for i, row in enumerate(out["warm"][name], 1):
            ple, trunk = cache[i - 1] if i - 1 < len(cache) else ("", "")
            w.writerow([name, i, row["engine_decode_tok_s"], row["wall_s"], row["read_bytes"],
                        round(row["read_bytes"] / row["wall_s"] / 1e6, 1), row["expert_hit_pct"], ple, trunk])
print(json.dumps(out, indent=1)[:4000])
