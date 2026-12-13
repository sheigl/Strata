# SYCL parity final integration check — combined config on one Arc B580 (Story E1)

Date: 2026-12-12. Engine: source `build-sycl-q4lite` (0.1.78 source, `-DSTRATA_SYCL_AOT=bmg-g21`,
the C1-rebuilt binary: mtime 2026-12-12 04:41, 217 `tla_prompt_fp32` symbols via `nm`).
Hardware: one Arc B580 12 GB, 45 GB RAM, i7-11700K. Model: Qwen4-35B-A3B UD-Q6_K_XL,
32K context, int8 KV, MTP `mtp-rt-dec7-stripped` (`--spec 3`).
Config: `terminal/strata-qwen4-q6-intel.json`, served by `terminal/serve/server.py` on :8111,
exactly as production starts it. No code changed for this story: `git diff --stat` shows the
same 4 `engine/sycl` files as before (stepped-barrier fix from B2; `STRATA_L3_PF` wiring from
B3, default off). The 3060 stayed on `cuda` on :8080 (unloaded during the run to free RAM,
reloaded after).

This story does one thing: benchmark the assembled end state of the six stories in one clean
session, and write the parity summary. Story numbers are cited from their own evidence dirs,
not re-run.

## The combined config (what is adopted, and which story decided it)

| field / switch | value | decided by |
| --- | --- | --- |
| `STRATA_VERIFY_NO_HOST` | `0` (host answers for non-resident experts) | A1 — `NO_HOST=1` corrupts long answers on this card |
| `--stream-experts` | on | A1 — the documented `xe` path |
| `--vram-reserve-mib` | 1536 | A1 — docs' ~1.5 GB spare on `xe` |
| `STRATA_VERIFY_DEVICE_PLAN` | `1` | A1 — with the mirror pairing |
| `ZES_ENABLE_SYSMAN=1`, `SYCL_CACHE_PERSISTENT=0`, `ONEAPI_DEVICE_SELECTOR=level_zero:0` | set | A1 — docs requirements, one card |
| `qwen4_mtp_mode` / spec | `on` / 3 | D1 — safe on B580 + 0.1.78, +9.2 % decode |
| `STRATA_VERIFY_STEPPED` (overlap) | unset | B2 — overlap loses 13 % on Battlemage; the join-barrier fix is kept, the mode is not |
| `STRATA_L3_PF` (prefetch) | unset | B3 — +4.3 %, inside noise; pool is compute-bound |
| `STRATA_SYCL_TLA_ATTN` | unset | C1 — kernel needs 24 query heads, model ships 16; switch is inert |

The serve env was dumped at launch (`e1-env.txt`, API key redacted): zero occurrences of
`STRATA_VERIFY_STEPPED`, `STRATA_L3_PF` or `STRATA_SYCL_TLA_ATTN` — the default path is what
ran. The dump is the server process env taken before `server.py` applies the config's `env`
block to the engine child; the config fields above are quoted from the config file, and the
engine log confirms the effect (launch line `--stream-experts --vram-reserve-mib 1536 --mtp
… --spec 3`; draft layer 968 MiB; cache 922 slots; 9,318 of 9,318 experts mirrored in 22.39
GiB pinned host; device hit path "922 resident experts, decided on the device"; no switch
lines in the log).

## Fresh E1 numbers vs the 3060 reference (plan §1)

Same harness as A1/C1/D1: temperature 0, reasoning off, API `timings`; decode best of 2,
4,102-token prompt best of 4.

| measure | E1 (this session) | 3060 reference | ratio |
| --- | ---: | ---: | ---: |
| Decode (chat, MTP on) | **33.3 tok/s** (runs 30.2 / 33.3) | ~73 tok/s | 46 % |
| Prompt (4,102 tok) | **1,034.4 tok/s** (warm 1,022.7 / 1,030.6 / 1,034.4; first run 834.6 cold) | 1,520–1,600 tok/s | 65–68 % |
| Draft acceptance | bench 70/98 (71 %) and 54/75 (72 %); whole segment 589/775 (76 %) | — | — |
| Context | 32K | 256K | 12.5 % |
| Agent tool round-trip | PASS (tool_call emitted, final answer used the tool result) | ~86 tok/s agent | not measured as a rate here |

Correctness: golden G1–G5 **PASS** (semantic gate vs `golden-3060.json`); G1–G3 byte-identical
to the 3060 at temperature 0. Checker: `e1_check.py` (the A1 checker with the D1 hyphen fix).

Plain statement of the gap: the single B580 reaches about half the 3060's chat decode and
about two-thirds of its prompt speed, at one-eighth of the context. R3's prompt floor
(1,025.8) is met. The decode sits inside the band every story measured (30.1–33.8); the
prompt best equals the best warm number seen all run (C1's 1,034.4).

## The levers, one line each

| lever | result | evidence |
| --- | --- | --- |
| A1 baseline | fastest-correct mode `NO_HOST=0`: decode 33.8, prompt 1,025.8, golden PASS; `NO_HOST=1` corrupts long answers | `../2026-12-11-sycl-b580-baseline/` |
| B1 trace | steady window 70.59 ms = GPU wait 28.34 + CPU pool 26.20, fully serialized; zero launches in steady windows | `../2026-12-11-sycl-b580-trace/` |
| B2 overlap | stepped/PIPE best 27.9 vs serial 32.1 (−13 %): 81 segments/window cost more than the overlap saves. NOT adopted; the join-barrier capture fix is kept | `../2026-12-11-sycl-b580-overlap/` |
| B3 prefetch | `STRATA_L3_PF` on 33.7 vs 32.3 (+4.3 %, inside noise): pool is compute-bound, reads already under the GPU wait. NOT adopted | `../2026-12-11-sycl-b580-prefetch/` |
| C1 TLA | attention kernel compiled in but inert (needs 24 heads, model ships 16); expert-GU unbuildable + out of scope for Q6_K/256. NOT adopted | `../2026-12-11-sycl-b580-tla/` |
| D1 MTP | safe on this card+engine (golden PASS, deterministic prompts byte-exact ON vs OFF, zero garbage at 76 % acceptance); decode +9.2 %. **Adopted** | `../2026-12-11-sycl-b580-mtp/` |
| E1 combined | decode 33.3, prompt 1,034.4, golden PASS, tool round-trip PASS — the state above, measured fresh | this dir |

## What is left on the table for a single B580

- **Decode is CPU-expert-pool-bound.** B1: the pool (26.2 ms) and the GPU wait (28.3 ms) are
  the same size and serialized per layer. B2 showed the overlap cannot be bought with the
  current segment machinery (per-segment submit/drain on the Battlemage driver costs more
  than it saves). B3 showed the pool's remaining time is VNNI compute, not RAM reads — the
  host tier is a warm pinned mirror. So the remaining decode levers are faster host expert
  compute or higher VRAM residency, not more overlap or prefetch.
- **The VRAM squeeze.** The MTP draft head (968 MiB) and the 1,536 MiB reserve leave 922
  expert-cache slots (1,320 without MTP; 2,323 at the old 512 MiB reserve without MTP).
  D1 bought +9.2 % decode for −2.3 % prompt and −398 slots. Residency is 9 % (922 of 10,240);
  12 GB cannot reach the full-residency case.
- **Multi-card is the open scope.** 2-card split answers wrong, 3-card faults; the root seam,
  ranked suspects and fix candidates are archived in
  `.opencode/plan/notes-sycl-split-handoff.md` for the deferred multi-card work.

## Limits of this check

- One PC, one session, one serving process. Run-to-run spread stands: decode 30.1–33.8
  across all sessions (E1: 30.2–33.3); prompt warm 1,013–1,034 with cold first runs
  795–835 (E1: 834.6 cold, 1,022.7–1,034.4 warm). Single runs scatter across the band; the
  best-of-N numbers are comparable across stories because every story used the same harness.
- Not re-tested here: `NO_HOST=1`, stepped mode, `STRATA_L3_PF`, the TLA switch (each was
  measured in its own story and is off in the adopted state), 256K context on the B580
  (config is 32K), long-duration stability, and the GATE-INTEL origin case
  (Arc Pro B70 / Windows / older engine) that D1's verdict does not cover.
- The golden gate is semantic vs the 3060, not byte-identity across backends — the int8
  expert path differs bitwise by design (plan approval note).
- The 3060 reference numbers are the plan §1 table (same PC, engine 0.1.78
  `build-cuda-q4lite`), not re-measured in this session.

## Files

- `e1-golden.json` + `e1-golden-check.txt` — golden answers and the checker output (PASS,
  G1–G3 identical to the 3060).
- `e1-bench.json` — prompt (4 runs) and decode (2 runs) raw API timings.
- `e1-tools.json` — the agent-style tool-call round-trip (PASS).
- `timing-lines.log` — engine startup, cache/mirror, per-request timing and acceptance, and
  stage lines for this session; `engine-segment.log` — the full segment
  (`terminal/strata-qwen4-q6-intel.log` lines 2359–2450, bounded by the "engine started" line).
- `e1-env.txt` — full server env at launch, `STRATA_API_KEY` redacted (D1-F3 process note).
- `e1_harness.py`, `e1_check.py` — the harness and checker used (archived copies).
- `server.log` — server stdout.

## Restore

:8111 stopped (`fuser -k 8111/tcp`); the 3060 reloaded on :8080 (llama-swap on demand) and
answered; `~/.config/strata/settings.json` untouched (`engine_backend: cuda`); `git diff`
still shows only the 4 pre-existing `engine/sycl` files.
