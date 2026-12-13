# Contended first attempt (Arm A, superseded) — kept as evidence

2026-12-12 ~10:47-11:20. The 3060 CUDA engine (pid 550781, 31 GB RSS) reloaded at 10:42:46 —
4 s after the mandatory `systemctl --user restart llama-swap` — because another agent session
(107K-token contexts, tool calls) was actively using :8080 and its client reconnected. With
45 GB total RAM and both engines resident (31 GB CUDA + SYCL needing ~25 GiB pinned mirror+KV),
the box swapped (swap 3->7 GB during the run).

Consequences, all measured:
- The SYCL host mirror NEVER BUILT: no "mirrored in pinned host memory" log line (rev-1 had
  "9318 of 9318 experts mirrored, 22.39 GiB, 54.9 s"); SYCL engine RSS stayed 2.28 GB.
  Experts streamed from the GGUF instead -> pool+plan 1.2-4.5 s/window (rev-1: ~0.05-0.07 s).
- Every request ran 30-100x slow: golden prompt reads 0.8-2.6 tok/s (rev-1: ~1,030),
  needle 128K prefill 98.9 tok/s in 1,294 s, post-needle decode 0.7 tok/s.

What is STILL VALID from this attempt (correctness is RAM-independent; tokens are deterministic):
- `f1a-contended-golden.json`: golden G1-G5 semantic PASS (`a1_check.py`), G1-G3 BYTE-IDENTICAL
  to `/tmp/opencode/a1-golden-3060.json` at temp 0 — the 256K + kv-resident path answers exactly.
- `f1a-contended-needle.json`: needle EXACT ("2947-lyra-cobalt") found in a 128,026-token
  context (server-reported prompt_tokens), needle planted after filler paragraph 889/1040.
- KV streaming hit-rate lines worked: 84-99.8% of block reads hit VRAM per request.

All TIMING numbers from this attempt are invalid. Clean re-run follows with llama-swap STOPPED
(not restarted) for the measurement window so the 3060 stays unloaded.
