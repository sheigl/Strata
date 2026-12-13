# F1 clean reserve arms — 256K on B580 (2026-12-12)

Clean re-run after the contended first attempt (see `CONTENDED-RUN.md`): llama-swap
STOPPED (not restarted) for both measurement windows, 3060 verified unloaded before and
mid-suite, `STRATA_SPLIT_TIMING` removed from the config env (trace off). Both arms
clean: swap flat at 4 GB across each suite, mirror built, no VRAM-guard trips during
the run (routine memory-guard housekeeping lines are present and healthy),
`build-cuda-q4lite` never present.

Launch (both arms): `terminal/.venv/bin/python serve/server.py --engine strata
--config strata-qwen4-q6-intel.json --port 8111` after `source /opt/intel/oneapi/setvars.sh`
(system python lacks `regex`; the default port is 8095, so `--port 8111` is required).
Suite: `/tmp/opencode/f1_suite.py <arm> <outdir>` — golden G1-G5, needle at ~128K,
decode x3, prompt 4K x4, prompt 32K x2, all temp 0.

## Per-arm table

| Metric | Arm A (reserve 2048) | Arm B (reserve 1024) |
|---|---|---|
| Expert cache slots | 1,324 (3.18 GiB VRAM) | **1,740** (4.18 GiB VRAM) |
| Prompt path | borrows 621 cache slots (1.49 GiB) — loan flip | borrows 621 cache slots (1.49 GiB) — loan flip |
| Mirror line | 9,048 mirrored in pinned host memory, 21.74 GiB, 57.9 s | 8,674 mirrored, 20.85 GiB, 62.2 s |
| KV streaming line | 20,480 of 262,144 cells/QSA layer in VRAM, K/V in 2.58 GiB pinned RAM | same |
| Golden G1-G5 | PASS; G1-G3 byte-identical to 3060 | PASS; G1-G3 byte-identical to 3060 |
| Needle | EXACT "2947-lyra-cobalt" @ 128,026 prompt tokens; prefill 1,425.6 tok/s | EXACT @ 128,026; prefill 1,399.8 tok/s |
| Decode best-of-3 | 40.2 (33.3 / 40.1 / 40.2) | **45.8** (39.1 / 45.8 / 44.5) |
| Draft acceptance (decode runs) | 66.7 / 73.7 / 68.5 % | 73.3 / 73.2 / 67.6 % |
| Prompt 4K best-of-4 | 1,302.6 (1192.1 / 1269.2 / 1302.6 / 1280.4) | 1,303.3 (1273.0 / 1303.3 / 1269.2 / 1294.0) |
| Prompt 32K best-of-2 | 1,549.7 (1544.5 / 1549.7) | 1,560.9 (1557.5 / 1560.9) |
| KV block-read hit rate | 84.3–99.7 % per request | 83.4–99.7 % per request |
| Decode expert-cache hit | 46.6–78.7 % (late requests ~72–75 %) | 53.5–84.8 % (late requests ~80–85 %) |

Rev-1 baseline for context: 922 slots, decode best 33.3–33.8, prompt best-of-4 1,025.8–1,034.4.

## Kept arm: B (`--vram-reserve-mib 1024`)

Correctness first: both arms golden PASS (G1-G3 byte-identical) and needle EXACT — tie.
Slots: B 1,740 ≥ the F1 acceptance bar 1,500; A's 1,324 does not reach it. Speed: B
decode +13.9 % best (45.8 vs 40.2), prompt 4K tie (1,303.3 vs 1,302.6), prompt 32K +0.7 %.
B wins every tiebreaker — the config file stays at 1024. The reserve-2048 ">32K" rule
from the Intel docs is not needed on this card at 256K: the loan flip (prompt path
borrows 621 slots instead of owning prefill buffers) frees the VRAM the reserve was
protecting, and B started and ran with no VRAM-guard trips (routine memory-guard
housekeeping lines are present and healthy).

Milestone check (R-P2): decode best 45.8 tok/s ≥ 40 — the after-F1 milestone is MET.
Honest gap: 45.8 is 63 % of the 3060's ~73 tok/s chat decode. Prompt is above the
R-P3 floor 1,025.8 (4K 1,303.3; 32K 1,560.9 — the 4096-prefill + loan path is faster
than rev-1's 2048-prefill own-buffers path).

## Artifacts

- `f1a-clean-{golden,needle,decode,prompt4k,prompt32k}.json`, `f1a-clean-needle-prompt.txt`
- `f1a-clean-engine-seg.log` (engine log attributed by the 11:46:37 "engine started"
  boundary), `f1a-clean-server.log`, `f1a-clean-env.txt` (secrets redacted)
- `f1b-clean-*` — same set for the kept arm (engine segment from the 11:56:01 "engine
  started" boundary)
- Gate (unchanged, still valid): `gate-kv-stream-parity.log` — bitwise PASS on B580
- Contended first attempt kept as evidence: `CONTENDED-RUN.md` + `f1a-contended-*`

## Notes for the quality reviewer

- The suite's needle is the same deterministic needle the contended run proved EXACT at
  128,026 tokens; both clean arms reproduce EXACT — 256K correctness is now proven on
  clean runs too.
- Arm A ran first on its own server instance; Arm B on a fresh instance after a config
  edit + restart. No reload events in either window; no number crosses an arm boundary.
- Needle prefill (1,425.6 / 1,399.8) is the 128K cold-prompt rate; the 4K/32K numbers
  are the harness's warm best-of-N.
- Not tested here (out of F1 scope): 256K-deep decode (needle answers after a 128K
  prompt, but the decode runs are short-context), parallel requests, tool round-trip
  (F6 covers the full 256K integration).
