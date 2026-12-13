# Single Arc B580 baseline — Qwen4-35B-A3B UD-Q6_K_XL, SYCL engine (Story A1)

Date: 2026-12-11. Engine: source `build-sycl-q4lite` (0.1.78 source, `-DSTRATA_SYCL_AOT=bmg-g21`).
Hardware: one Arc B580 12 GB (xe driver), 45 GB RAM, PCIe host→device 9.5 GB/s (engine probe).
Model: Qwen4-35B-A3B UD-Q6_K_XL, 32K context, int8 KV, MTP `mtp-rt-dec7-stripped` (`--spec 3`).
Config: `terminal/strata-qwen4-q6-intel.json`, served by `terminal/serve/server.py` on port 8111.
The RTX 3060 served the same model on :8080 as the reference. It stayed on `cuda` throughout.

## What ran

The documented single-card xe config: `--stream-experts`, `--vram-reserve-mib 1536`,
`ONEAPI_DEVICE_SELECTOR=level_zero:0`, `ZES_ENABLE_SYSMAN=1`, `SYCL_CACHE_PERSISTENT=0`,
`STRATA_VERIFY_DEVICE_PLAN=1`. Two runs, the same config, one env switch:

- **Run A** — `STRATA_VERIFY_NO_HOST=1` with the device plan (the docs' mode for a card whose
  experts are not all in VRAM).
- **Run B** — `STRATA_VERIFY_NO_HOST=0` (the host answers for experts outside VRAM).

The engine put 909 of 10,240 experts in VRAM (2.18 GiB) and mirrored the other 9,331 in
22.42 GiB of pinned host memory. The MTP draft head took 968 MiB of VRAM.

Correctness: five prompts at temperature 0, reasoning off, checked against the 3060's own
answers. The gate is semantic, not byte-identical — the int8 expert path differs bitwise by
design. G1 colors, G2 capital, G3 JSON schema, G4 code that runs and passes a fizzbuzz check,
G5 a ~400-word explanation that must stay on topic. Speed: a 4,102-token prompt and a decode
of up to 200 tokens (Run B stopped at EOS after ~115), two runs each, the better one reported,
from the API `timings` field.

## Results

| | Run A `NO_HOST=1` | Run B `NO_HOST=0` |
| --- | --- | --- |
| G1 colors | FAIL — starts right, turns to garbage | PASS |
| G2 capital | PASS | PASS |
| G3 JSON | PASS | PASS |
| G4 fizzbuzz code | FAIL — corrupt code, does not parse | PASS |
| G5 400-word prose | FAIL — corrupts mid-answer | PASS |
| Prompt tok/s (4,102 tok) | 1,053.8 | 1,025.8 |
| Decode tok/s (MTP on) | 18.4 | 33.8 |
| Drafts accepted | 129 of 192 (67%) | 67 of 95 (70%) |

Run B's G1, G2 and G3 came back byte-identical to the 3060 at temperature 0. Run A's failures
are not the old `'!' x N` garbage: short answers are right, and long ones start right and
corrupt after a few dozen tokens (for example "…the primary colors of the RYBZX2158 FCCD7823978
Traxian iCanikxylgryML"). The engine log shows no faults — the verify windows captured "no
error" — so the corruption is silent.

**Fastest correct mode: `NO_HOST=0`.** The config is left in it, with MTP on.

## Context for the numbers

- The earlier single-B580 run (host arena, no `--stream-experts`, reserve 512, no MTP on the
  prompt path) measured 33–39 tok/s decode with MTP and 1,264/1,460 tok/s prompt. Run B's
  decode (33.8) sits in that band. Its prompt (1,025.8) is lower: the draft head (968 MiB) and
  the bigger reserve (1,536 against 512 MiB) leave the expert cache 909 slots instead of 2,323.
- The 3060 reference for the same model: about 73 tok/s chat, 1,520–1,600 tok/s prompt.
- `NO_HOST=1` without `--stream-experts` is now a hard startup refusal (the engine's #4698
  guard), not garbage. With `--stream-experts` and the device plan it loads and answers short
  prompts, but corrupts long ones — so `NO_HOST=1` is not usable on this B580 and engine, even
  with the documented pairing. This refines the earlier "NO_HOST=1 corrupts" finding.

## What changed in the config vs the old file

- `ONEAPI_DEVICE_SELECTOR`: `level_zero:0,1` → `level_zero:0` (one card).
- Removed `--layer-split auto` and `--trim-stage-weights` (multi-card leftovers).
- `--vram-reserve-mib`: 512 → 1536 (docs: leave about 1.5 GB free on `xe`).
- Added `ZES_ENABLE_SYSMAN=1` (docs require it natively; earlier runs lacked it).
- Added `--stream-experts` (the documented `xe` path; also what the engine asks for by name).
- Added MTP: `qwen4_mtp=mtp-rt-dec7-stripped`, `qwen4_mtp_mode=on`, `qwen4_mtp_spec=3`.
- Kept: `--expert-cache auto`, `--prefill 2048`, `--spec 2` (the server rewrites it to
  `--spec 3` from `qwen4_mtp_spec`), `--kv int8`, `--max-context 32768`, PLE and profile paths,
  `STRATA_VERIFY_DEVICE_PLAN=1`, `SYCL_CACHE_PERSISTENT=0`, `STRATA_SPLIT_TIMING=1`.

## Files

- `golden-3060.json` — the reference answers (RTX 3060, :8080).
- `golden-A-nohost1.json`, `golden-B-nohost0.json` — the two runs' answers.
- `bench-A-nohost1.json`, `bench-B-nohost0.json` — the two runs' timings.
- `prompt-4k.txt` — the benchmark prompt (4,102 tokens with the chat wrapper).
- Logs: `/tmp/opencode/a1-runA.log`, `/tmp/opencode/a1-runB.log`,
  `terminal/strata-qwen4-q6-intel.log` (engine).
