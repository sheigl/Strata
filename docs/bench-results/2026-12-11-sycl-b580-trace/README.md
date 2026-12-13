# B580 decode pool+plan breakdown — SYCL workload trace (Story B1)

Date: 2026-12-11. Engine: source `build-sycl-q4lite` (0.1.78 source, `-DSTRATA_SYCL_AOT=bmg-g21`),
rebuilt with `-DSTRATA_SYCL_WORKLOAD_TRACE=ON` for this measurement and rebuilt back to `OFF` after it.
Hardware: one Arc B580 12 GB, 45 GB RAM. Model: Qwen4-35B-A3B UD-Q6_K_XL, 32K context, int8 KV,
MTP `mtp-rt-dec7-stripped` (`--spec 3`), config `terminal/strata-qwen4-q6-intel.json` in the A1
fastest-correct mode (`NO_HOST=0`), served on port 8111. No source file was edited.

## How the trace was enabled

- CMake switch `STRATA_SYCL_WORKLOAD_TRACE` (`engine/sycl/CMakeLists.txt:44-56`). The existing build
  directory was reconfigured with `-DSTRATA_SYCL_WORKLOAD_TRACE=ON` and rebuilt; the switch adds a
  compile definition to nine sources. After the run it was set back to `OFF` and rebuilt, so the
  shipping binary ignores every trace variable.
- Runtime switches actually used: `STRATA_WORKLOAD_TRACE_FILE=/tmp/opencode/b1-trace.json` (the file
  to write), `STRATA_WORKLOAD_TRACE_DECODE_ONLY=1` (record only scopes labelled `decode.*`), plus the
  engine's own counters `STRATA_DECODE_TIMING=1` and the config's `STRATA_SPLIT_TIMING=1`.
  `STRATA_WORKLOAD_TRACE=1` is not a real switch — the file variable is the runtime gate.
- The routing audit (`STRATA_SYCL_ROUTING_AUDIT_FILE`) was not captured: it needs another server
  restart, and A1 already measured residency (909 of 10,240 expert slots in VRAM).

## What the hooks report

The workload trace writes chrome-trace scopes on the window thread. Four facts came out of it:

1. **A steady decode window contains no kernel launches at all.** The GPU replays the recorded
   command list and rings a doorbell per layer. The window thread waits for the ring, waits for the
   layer's payload, and runs the CPU expert pool. None of that calls the SYCL launch API, so none of
   it is a launch overhead.
2. **The command list is recorded once per window shape (T), not per window.** The first window of
   each new T (T=1, 2, 3 at the first request's start, T=5 once later) shows 583 traced launches,
   all issued within about 4.4 ms. Every later window of the same T replays it with zero launch
   scopes. Recording is not a steady-state cost. (Two T=4 windows carry no recording scope: that
   graph was recorded outside the decode-only capture. It does not affect the steady-state result.)
3. **One thread does everything.** verify + draft + commit add up to the wall time. The CPU expert
   pool and the GPU's own work never overlap.
4. **The per-layer chain is serial by construction.** The CPU can compute layer l's non-resident
   experts only after the GPU rings layer l (its activations arrive), and the GPU waits for the CPU
   result before it combines. The window is GPU work → CPU experts → GPU work, 48 times.

## The breakdown

The engine's own counters (`STRATA_DECODE_TIMING`, one line per request, independent of the trace
build). Steady request: 50 windows, avg T 2.82, 2.30 tokens/window, **70.59 ms/window**:

| cost | ms/window | share | what it is |
|---|---:|---:|---|
| GPU-reach wait | 28.34 | 40% | spinning until the GPU rings each layer's doorbell (the GPU's own dense + resident-expert work) |
| CPU expert pool | 26.20 | 37% | host compute of the non-resident experts (5.42 per layer-window) |
| jobs | 3.62 | 5% | routing, activation gather, PCIe entry staging (1.18 entries per layer-window) |
| draft (MTP) | 5.69 | 8% | the draft model's forward |
| host staging | 1.46 | 2% | window inputs onto the device |
| payload spin + loop misc | 1.48 | 2% | `doorbell_wait_payload` plus per-layer bookkeeping (pool 31.49 − plan − actq − jobs − CPU) |
| commit/emit | 0.18 | — | |
| actq | 0.14 | — | |
| plan publish | 0.05 | — | |
| not in any counter | 3.43 | 5% | wall 70.59 minus the rows above; about 1.8 ms sits inside the engine's own verify total (63.08 vs 61.29 summed) and the rest is policy/sampling/emit outside verify |

The two big rows — GPU wait 28.3 and CPU pool 26.2 — are the same size and fully serialized. That
is the 50 ms the plan calls "pool + plan": the plan's number is the cumulative stage-0 line (this
run: 50.874 ms over 149 windows), which mixes prompt windows in; the per-request line above is the
steady decode truth. The plan's "GPU wait 11.7 ms" did not reproduce in either run's logs; treat
11.7 as superseded. It likely measured a per-row wait before MTP: 28.34 ms ÷ 2.82 rows ≈ 10 ms/row,
close to 11.7 at T=1. (A1's engine log was overwritten by this run, so its stage lines cannot be
re-checked; future stories keep their engine stage lines in the results directory.)

The previous request (57 windows, avg T 2.74, 92.79 ms/window) has the same shape with `jobs` at
18.52 ms/window instead of 3.62 — the routing-staging cost varies per request, while the CPU pool
(30.2 vs 26.2) and the GPU wait (30.3 vs 28.3) are stable.

## Speed under the trace

Same A1 harness, trace ON vs the A1 baseline (trace OFF):

| run | A1 (OFF) | B1 (ON) |
|---|---:|---:|
| decode run 1 | 30.1 tok/s | 23.6 |
| decode run 2 | 33.8 tok/s | 32.6 |
| prompt run 1 | 832 tok/s | 675 |
| prompt run 2 | 1026 tok/s | 767 |

Steady decode is about 3.5% slower under the trace. The prompt runs were lower under the trace; the
cause was not isolated — the trace is a diagnostic build only and is not shipped. The breakdown
above comes from the engine's runtime counters, which exist in the shipping build too.

## Ranked fix candidates

1. **Overlap the CPU expert pool with the GPU doorbell wait.** The two costs are the same size
   (26.2 vs 28.3 ms) and never run together. The port already has a helper-thread path
   (`STRATA_VERIFY_STEPPED` + `STRATA_VERIFY_PIPE`, `engine/sycl/src/core/verify.cpp:2816-2840`) but
   it is opt-in and tuned on the A-series; B580 runs the serial doorbell loop. Ceiling: hide most of
   the 26 ms → about 45 ms/window → roughly 50 tok/s. The per-layer dependency (activations → CPU
   experts → combine) caps the achievable overlap, so B2 must measure, not assume.
2. **Wire the L3 prefetch into the SYCL drive path.** The shared CPU pool can read the next layer's
   likely experts from RAM into the workers' caches while the GPU works
   (`engine/src/kernels/cpu/pool.cpp:1758`, called by the CUDA drive path at
   `engine/src/program/generate.cpp:1751`). SYCL's `drive_pool_multi`
   (`engine/sycl/src/program/generate.cpp:1153`) never calls it. It hides the RAM blob reads inside
   the 26.2 ms pool; cheap, proven on CUDA, opt-in (`STRATA_L3_PF`). The read-versus-compute split
   inside the pool is not measured yet — `pool.cpp` exposes `ms_multi_gu/ms_multi_q/ms_multi_down`
   for B2 to read.
3. **Raise VRAM expert residency** (now 8.9%: 909 of 10,240 slots). Fewer resident misses cuts both
   the CPU pool (5.42 experts per layer-window) and the PCIe staging (1.18 entries). Bounded by the
   1,536 MiB reserve, which stories B/C must not lower (plan R3).

## Files

- `trace-excerpt.log` — raw trace excerpt (one recording window, one steady window, the analyzer's
  scope table) plus the engine's timing lines and the bench result.
- Logs: `/tmp/opencode/b1-run.log` (server), `/tmp/opencode/b1-trace.json` (full trace, 3,441
  events), `/tmp/opencode/b1-bench.json`, `terminal/strata-qwen4-q6-intel.log` (engine).
