# B580 L3 expert prefetch — `STRATA_L3_PF` wired into the SYCL drive path (Story B3)

Date: 2026-12-12. Engine: source `build-sycl-q4lite` (0.1.78 source, `-DSTRATA_SYCL_AOT=bmg-g21`),
wiring added in `engine/sycl` only, rebuilt. Hardware: one Arc B580 12 GB, 45 GB RAM,
i7-11700K (8 cores + SMT). Model: Qwen4-35B-A3B UD-Q6_K_XL, 32K context, int8 KV,
MTP `mtp-rt-dec7-stripped` (`--spec 3`), config `terminal/strata-qwen4-q6-intel.json` in the
A1 fastest-correct mode (`NO_HOST=0`), port 8111. Harness: the A1 harness (`golden`/`bench`),
temperature 0, reasoning off, two runs, better reported.

**Verdict: the 10 % bar was NOT met. Decode with the prefetch on reached 33.7 tok/s best against
the default arm's 32.3 in the same session (the earlier band is 30.1–33.8); the difference is
inside run-to-run noise. The code stays in the tree behind the switch, default off; the config is
unchanged.**

## What was wired

CUDA's L3 prefetch (`STRATA_L3_PF`, `engine/src/program/generate.cpp`) now has a SYCL twin.
After each layer's pool dispatch, the 7 pool workers compute the NEXT layer's router on the
current MoE input, vote for the top `STRATA_L3_PF_TOP` (default 4) experts that are not resident
in VRAM, and read those blobs' static row slices — the rows each worker computes — into their
caches while the GPU runs. A prediction moves no data the plan depends on; the next batch of any
kind stops it (`ExpertPool::prefetch_next`, `engine/src/kernels/cpu/pool.cpp`).

The switch is the same name as CUDA's, and the gate is strict: set and non-zero. CUDA's
auto-default (`l3_pf_auto_default`) is deliberately not used — it would flip the feature ON for
this 12 GB card (over 50 % of the experts on the host, 7 workers), and the SYCL default path
must stay exactly today's.

Files changed (all under `engine/sycl`, no shared header touched):

- `engine/sycl/src/program/generate.cpp` — the `Drive` struct carries the host routers, the
  source pointer and the top count; `drive_pool_multi` calls `prefetch_next` beside the pool
  dispatch; a startup block reads the env, turns on the pool's static row slices, copies the
  BF16 routers to host with a `dpct` memcpy (the `STRATA_LOOKAHEAD` block's pattern), and prints
  `L3 prefetch on: the next layer's top 4 non-resident experts, 40 MiB of routers in RAM`.
  Needs: the env, the pool, a native pack, AVX2, one GPU, and a host expert copy.
- `engine/sycl/include/strata/core/expert_source.hpp`, `engine/sycl/src/core/expert_source.cpp` —
  the SYCL fork's `ArenaExpertSource` gains `blob_at` (the CUDA shared header's const,
  counter-free blob accessor). The workers call the blob lambda concurrently; the fork's
  `blob()` bumps a plain `int64_t` counter, which would race. `blob_at` is the race-free port.

The blob source on this harness is `GgufExpertSource` (`--stream-experts`): its `blob()` returns
the pinned-mirror pointer (stable, built at start: "9318 of 9318 experts … mirrored in pinned
host memory (22.39 GiB)"), and the lambda skips an expert with no mirror. `FileExpertSource`
(`resident_blob`) and `ArenaExpertSource` (`blob_at`) are wired the same way for the other
source modes.

## Results (A1 harness, same session, same machine state)

| arm | decode run 1 | decode run 2 | best | prompt run 1 | prompt run 2 | golden |
| --- | --- | --- | --- | --- | --- | --- |
| `STRATA_L3_PF=1` | 29.8 | 33.7 | **33.7** | 808.9 | 1013.4 | PASS G1–G5 |
| default (no switch) | 30.5 | 32.3 | **32.3** | 823.7 | 1013.4 | PASS G1–G5 |

tok/s, short question, `max_tokens` 200, temp 0, reasoning off, better of two. The prefetch's
+4.3 % best-on-best is below the 10 % bar and inside the spread within one arm (29.8–33.7).
Prompt is unchanged arm to arm (both arms hit 1013.4 on run 2; run 1 pays the cold page cache).
Both arms' best prompt sits just under R3's floor 1,025.8 — the same in both arms, so it is the
harness state today, not the prefetch.

`timing-lines.log` holds the engine's `STRATA_DECODE_TIMING` lines for both arms (engine 31 =
prefetch on, engine 32 = default; the switch adds nothing to the default log — verified: engine
32 printed no `L3 prefetch` line and no static-slices line).

## Why it does not move the B580

The decode windows say the read the prefetch was meant to hide is not on the critical path here:

```
PF on   (decode run 2): 67.39 ms/window = GPU-reach wait 31.19 + per-layer host 25.49 [CPU 21.72]
default (decode run 2): 66.26 ms/window = GPU-reach wait 27.91 + per-layer host 27.56 [CPU 25.29]
```

Three reasons, all visible in these lines:

1. **The host copy is already hot.** The experts live in a pinned 22.39 GiB mirror; the pool's
   reads are RAM reads, not disk reads. Warming cache lines the dispatch is about to touch saves
   LLC misses, not page faults.
2. **The CPU saving was real but cancelled.** The prefetch did shorten the host tier: CPU
   25.3 → 21.7 ms (−3.6 ms). But the GPU-reach wait grew in the same window (27.9 → 31.2 ms,
   +3.3 ms), so the net window was flat (66.3 → 67.4 ms). What the pool still spends after
   the reads are warmed is VNNI compute, which the prefetch cannot shorten.
3. **The window already overlaps.** After B1's trace and B2's fix, the GPU wait (28–31 ms) and
   the host pool (25–28 ms) run inside the same window; the reads the prefetch moves were already
   under the GPU's feet.

The speculative accept rate (66–77 % across the four runs, `predicted_n` 91–126) moves decode
tok/s by more than the prefetch does, which is why single runs scatter across the whole 30–34
band.

## What was adopted / left in place

- **Nothing adopted.** `terminal/strata-qwen4-q6-intel.json` is unchanged; the SYCL default path
  is byte-identical to before (the switch prints nothing and allocates nothing when off).
- The wiring stays in the tree behind `STRATA_L3_PF=1` for a machine where the host tier is a
  cold file (`FileExpertSource` without a warm page cache) — CUDA's win case. Untested here.
- The `blob_at` port stays: it is a const accessor with no callers unless the switch is on.

## Files

- `timing-lines.log` — both arms' engine timing lines, with the engine-start boundaries.
- `bench-pf-on.json`, `bench-default.json` — raw API bench results (both arms).
- `golden-pf-on.json`, `golden-default.json` — golden G1–G5 outputs (both arms, both PASS).

## Limits

- One machine, one model, two runs per arm; the bar is a tok/s ratio, and the arms' spreads
  overlap. A larger sample could show a small win or loss either way — nothing near 10 %.
- The prefetch's read-hiding premise needs a cold host tier; this harness's pinned mirror is
  warm by design. The `--mmap-experts` (file) mode was not measured.
- `STRATA_L3_PF_TOP` was left at its default 4; a bigger top reads more RAM per window and was
  not swept.
