# B580 pool-vs-doorbell overlap — `STRATA_VERIFY_STEPPED` experiment (Story B2)

Date: 2026-12-12. Engine: source `build-sycl-q4lite` (0.1.78 source, `-DSTRATA_SYCL_AOT=bmg-g21`),
one code fix (below), rebuilt. Hardware: one Arc B580 12 GB, 45 GB RAM, i7-11700K (8 cores + SMT).
Model: Qwen4-35B-A3B UD-Q6_K_XL, 32K context, int8 KV, MTP `mtp-rt-dec7-stripped` (`--spec 3`),
config `terminal/strata-qwen4-q6-intel.json` in the A1 fastest-correct mode (`NO_HOST=0`), port 8111.
Harness: the A1 harness (`golden`/`bench`), temperature 0, reasoning off, two runs, better reported.

**Verdict: the 20 % bar was NOT met. Stepped (pipelined) mode is a net loss on this B580
(27.9 tok/s best against the default serial loop's 32.1–33.8). The default mode stays adopted;
the config is unchanged. One code fix ships: stepped mode never ran at all on Battlemage before it.**

## What was tried

1. `STRATA_VERIFY_STEPPED=1` (helper-thread pool + split segments, `STRATA_VERIFY_PIPE` default on) —
   crashed at graph capture on the first request (below), fixed, then measured.
2. `STRATA_VERIFY_PIPE=0` (serial segments, no helper) — knob A/B.
3. `STRATA_VERIFY_SPLIT=0` (no split segments; the helper never runs) — isolates the segment machinery.
4. `STRATA_PIPE_HELPER_SIBLING` — not applicable here: it needs the host thread pinned to one logical
   CPU (`verify.cpp:234-236`), and the engine pins nothing in `engine/sycl` (grep: the only affinity
   calls are the helper's own). Unpinned it prints "host thread is not pinned to one CPU; unchanged"
   and returns −1. Not run.
5. `STRATA_WINDOW_SYNC` was left unset (default 0 on Battlemage, `verify.cpp:2758-2760`).

## The blocker found in step 1: stepped mode never captured on Battlemage

Every request under `STRATA_VERIFY_STEPPED=1` failed with (exact lines, `capture-error-evidence.log`):

```
strata serve: verify: segment capture: Event dependency from handler::depends_on does not correspond to a node within the graph
```

Identical with `STRATA_VERIFY_PIPE=0` — the pipe knob is read only in the serve loop
(`verify.cpp:2815`), never during capture, so it cannot change this.

Root cause (static analysis, confirmed by the fix): the per-layer shared-expert **join** barrier
(`verify.cpp:1961`) ran whenever `sh_stream_on()` and the fork queues exist — but in stepped mode
the **fork** is disabled (`sh_fork` carries `!g_stepped`, `verify.cpp:1652`), so `ev_join_` is never
recorded. Inside a captured segment the barrier then depends on an event with no node in that graph.
The Alchemist Level Zero driver tolerated that (stepped ran on A750/A770); the Battlemage driver
rejects the finalize. The barrier's own comment already said it should mirror the `sh_fork` condition.

### The code change (the only one)

- `engine/sycl/src/core/verify.cpp:1961-1970`: add `!g_stepped` to the join-barrier condition
  (one condition term + comment). With `STRATA_VERIFY_STEPPED` unset the condition is the old one —
  the default path is unchanged. No new env switch: the stepped path is itself the opt-in
  (`STRATA_VERIFY_STEPPED`), and its "today's behavior" is "fails every request".
  `engine/src` untouched; `engine/include` untouched; `build-cuda-q4lite` not rebuilt.

After the fix the engine logs `strata verify: the 5-token window as 81 graph segments` (T=1..5,
`STRATA_VERIFY_NODES=1`) and answers correctly — stepped mode runs on B580 for the first time.

## Decode results (A1 harness: short question, max_tokens 200, temp 0, reasoning off)

| mode | run 1 | run 2 | best tok/s | vs default best |
|---|---:|---:|---:|---:|
| default serial — this session, rebuilt binary | 30.4 | 32.1 | **32.1** | — |
| default serial — A1 baseline (12-11, pre-fix binary) | 30.1 | 33.8 | 33.8 | reference |
| stepped + pipe (the overlap mode) | 24.9 | 27.9 | 27.9 | −13 % vs 32.1, −17 % vs 33.8 |
| stepped `PIPE=0` (serial segments, no helper) | 14.5 | 22.3 | 22.3 | −31 % |
| stepped `SPLIT=0` (no split, helper never runs) | 14.5 | 23.2 | 23.2 | −28 % |

The helper thread does help stepped (27.9 vs 22.3): without it the `jobs` stage balloons
(0.7 → 22.6 ms/window) because routing/staging serializes behind every segment drain. But even
the best stepped mode stays below the serial doorbell loop.

## Why: the steady-window counters (`STRATA_DECODE_TIMING`, best decode run each)

| ms/window | default serial (this session) | stepped + pipe | stepped PIPE=0 |
|---|---:|---:|---:|
| total | 69.50 | 80.07 | 102.45 |
| GPU-reach wait | 29.54 | **47.09** | 48.73 |
| CPU (pool run) | 27.27 | 18.35 | 18.54 |
| jobs | 0.61 | 0.72 | 22.55 |
| draft (MTP) | 5.14 | 5.87 | 6.29 |

The overlap is real — the CPU pool and jobs shrink by ~10 ms/window — but the GPU-reach wait grows
by ~18 ms: the window is served as 81 graph segments, and each segment's `ext_oneapi_graph` submit
plus queue drain leaves the GPU idle until the host submits the next one. On this driver the
per-segment cost exceeds what the overlap saves. This is the dependency cap B1 warned about,
measured: the split segment (plan copy + the 13 % resident experts) is too short to hide the pool
behind, and lengthening it is a redesign, not a minimal fix.

## Golden set (semantic gate vs `golden-3060.json`)

| mode | G1 | G2 | G3 | G4 | G5 |
|---|---|---|---|---|---|
| stepped + pipe | PASS | PASS | PASS | PASS (executes, fizzbuzz(15) exact) | PASS (360 words, on topic) |
| default (rebuilt binary) | PASS | PASS | PASS | PASS | PASS (393 words, on topic) |

G1–G3 byte-identical to the 3060 in both modes (checked with a content diff).

## Prompt speed (4,102-token prompt, R3 check)

| mode | runs | best |
|---|---|---:|
| default (this session, rebuilt binary) | 825.7 / 1,016.3 (bench-default.json) + 986.4 / 1,005.8 (engine-default.log:1781,1786) | **1,016.3** |
| default (A1, 12-11) | 832 / 1,025.8 | 1,025.8 |
| stepped + pipe | 817.9 / 1,008.7 | 1,008.7 |

The adopted mode is the default one, so R3's floor 1,025.8 is unchanged as a target; this session's
best (1,016.3) is 0.9 % under A1's number — inside the run-to-run spread both sessions show
(A1: 832–1,026; this one: 826–1,016), and the code change is inactive when `STRATA_VERIFY_STEPPED`
is unset, so it cannot explain the gap. Reported, not explained away.

## Pool read-vs-compute split

Not obtained: the `pool multi` line (`ms_multi_gu/ms_multi_q/ms_multi_down`,
`engine/sycl/src/program/generate.cpp:15069-15074`) prints only on the offline `--generate`
benchmark path, never in serve mode (0 occurrences in every serve log here). Per the story brief
this was noted, not coded around. B3's read-dominated question stays open.

## What was adopted / left in place

- `terminal/strata-qwen4-q6-intel.json` **unchanged** — the default serial mode won; no env additions.
- The `verify.cpp` join-barrier fix stays in the source: it repairs the documented opt-in
  `STRATA_VERIFY_STEPPED` on Battlemage (correct answers, golden PASS) without touching the default path.
- Stepped mode is **not recommended** on this card until the per-segment submit/drain cost drops.

## Files

- `timing-lines.log` — the engine's `graph segments` + `decode timing` lines for every run above.
- `capture-error-evidence.log` — the pre-fix capture failures (both PIPE states).
- `golden-stepped.json`, `golden-default.json`, `bench-stepped.json`, `bench-stepped-pipe0.json`,
  `bench-stepped-split0.json`, `bench-default.json` — raw API results.
- `engine-stepped.log`, `engine-stepped-pipe0.log`, `engine-stepped-split0.log`, `engine-default.log` —
  full engine logs copied at each phase end. The engine appends one log, so per-run
  attribution uses the "engine started" boundaries, not file copies.
- `server-*.log` — server stdout per run.
- Restore DONE: 8111 stopped, llama-swap `qwen4-q6` reloaded on :8080 and answering, `engine_backend`
  still `cuda`, `engine/src` untouched (`git status` clean there).
