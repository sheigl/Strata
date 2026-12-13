# SYCL engine parity: single B580 vs the 3060

Run: `sycl-parity-1` · Plan revision: **2 APPROVED** (user UI answer 2026-12-12,
"Approve rev 2 — start F1 (256K gate + enable)") · Rev 1: APPROVED (user UI answer
2026-12-11) and DELIVERED 2026-12-12 (all stories complete + quality-PASSed) · Rev 2 added
2026-12-12 after user rejection of delivery as insufficient: true parity = 256K context AND
speed. See "Rev 2" section below.

## 1. Outcome and scope

Make the Strata SYCL engine (`engine/sycl`, build `build-sycl-q4lite`) run
Qwen4-35B-A3B UD-Q6_K_XL on **one Arc B580** at speeds approaching the CUDA engine
on this PC's RTX 3060 (reference: ~73 tok/s chat with MTP, 1,520–1,600 tok/s prompt,
~86 tok/s agent, 256K). Current B580: 33–39 tok/s chat (MTP), 1,264/1,460 tok/s prompt,
32K context.

**In scope:** single-card B580 config correctness, the decode pool/overlap path,
XMX/TLA kernel enablement, MTP on Arc, all changes inside `engine/sycl/` only.

**Excluded (explicit):** multi-card layer-split hand-off (2-card wrong output,
3-card `INVALID_MEM_OBJECT`) — deferred, findings preserved in HANDOFF.md and the
project todo; any edit to `engine/src` (the port rule forbids it); CUDA engine
changes; packaging/update-feed work; XeMaya.

## 2. Requirements and acceptance criteria

- R1 Correctness: golden prompt set (colors, capitals, JSON, short code, 500-token
  prose) answers identically to the 3060 reference at temperature 0, reasoning off.
- R2 Decode speed: chat decode ≥ 50 tok/s as first milestone, target ≥ 70 tok/s
  (3060 parity) with MTP on; every story reports measured tok/s with the same prompts.
- R3 Prompt speed: no regression below the documented-config baseline **1,025.8 tok/s**
  (4,102-token prompt, Run B, A1). The earlier 1,264 figure was measured on a different
  config (no MTP, reserve 512, no `--stream-experts`); with MTP's 968 MiB draft head and
  the 1,536 MiB reserve the expert cache shrinks to 909 slots, which explains the gap
  (A1 quality review A1-F3). Stories B/C must not lower R3 and should report any recovery.
- R4 The 3060 production path is untouched: `git diff` shows no `engine/src` change,
  `build-cuda-q4lite` is not rebuilt, llama-swap `qwen4-q6` answers after every story.
- R5 Engine changes are opt-in (env or CMake switch); the default path stays
  byte-identical, per CONTRIBUTING.
- R6 No claim without a measurement: every accepted story carries before/after numbers.

## 3. Technical design

Measured facts driving the design (2026-12-11, engine main 7db50583b):

- Per verify window (STRATA_SPLIT_TIMING, 13% experts resident):
  **pool + plan 50.1 ms | GPU wait 11.7 ms | host staging 2.3 ms | commit 0.16 ms**.
  The CPU expert pool, not the GPU, is the decode bottleneck.
- The build lacks the TLA kernels: `engine/third_party/sycl-tla` was absent, so
  `STRATA_SYCL_TLA_ATTN=AUTO` and `STRATA_SYCL_TLA_EXPERT_GU=AUTO` silently omitted
  them ("TLA expert kernels were not built" in the binary). The repo is now cloned
  (intel/sycl-tla, header-only, B580/Xe2 supported, 166 MB, untracked).
- `docs/INTEL_ARC.md` requires natively: `ZES_ENABLE_SYSMAN=1` (never set in our
  runs), `STRATA_VERIFY_DEVICE_PLAN=1` (set), `SYCL_CACHE_PERSISTENT=0` (set),
  ~1.5 GB spare per card (we used 512 MiB), and `STRATA_VERIFY_NO_HOST=1` when
  experts are not fully resident — valid only with the device plan, which we never
  tested together (our garbage runs used NO_HOST=1 without it).
- The port's `verify.cpp` (~L274) says the window overlap "pays off on CUDA, where
  it was added (cfd3b72)" — that fork (`sh_fork`) is already ON by default on B580.
  The real CUDA-only gaps, from the code map (explore ses_d98044cdbffe8VAjs558YePTq1):
  (1) `STRATA_L3_PF` next-layer expert prefetch — CUDA `src/program/generate.cpp:1735-1752`
  calls `ExpertPool::prefetch_next` (`src/kernels/cpu/pool.cpp:1758`, already compiled
  into the SYCL binary via `sycl/CMakeLists.txt:205`); SYCL's `drive_pool_multi`
  (`sycl/program/generate.cpp:1153-1174`) never calls it. (2) Helper-thread pool
  overlap exists in the port (`sycl/core/verify.cpp:2816-2840`, `STRATA_VERIFY_STEPPED`
  + `STRATA_VERIFY_PIPE`, SMT-sibling pinning) but is opt-in and A-series-tuned; B580
  runs the serial one-graph doorbell loop with a SYCL-only `doorbell_wait_payload`
  spin (2984-2989). (3) CUDA `device_hits_` on-device hit detection at partial
  residency (`src/core/verify.cpp:1669,5372`) — SYCL's device plan requires an
  all-resident cache (`sycl/core/verify.cpp:2905-2910`). The CPU pool itself is
  shared code (`src/kernels/cpu/pool.cpp`), identical construction on both engines.
  `overlap_main.cpp` is a benchmark tool, not runtime — not a target. Decode has no
  BMG/XMX kernels on the port (they are prefill-side), which raises C1's value.
- Debug hooks available: CMake `STRATA_SYCL_WORKLOAD_TRACE=ON` and
  `STRATA_SYCL_TEST_HOOKS=ON` (verify.cpp), runtime `STRATA_SPLIT_TIMING`, `STRATA_TRACE=1`.

Architecture of the work: config baseline → trace-driven diagnosis → targeted
opt-in code change → kernel enablement → MTP. Each step measured against the same
benchmark harness before the next begins.

## 4. Stories (dependency order)

### Feature A — documented single-card baseline
**Story A1: correct documented config + baseline** (no code change; depends: none)
- Update `terminal/strata-qwen4-q6-intel.json` to one card (`level_zero:0`),
  `--vram-reserve-mib 1536`, drop `--layer-split`/`--trim-stage-weights`, env adds
  `ZES_ENABLE_SYSMAN=1`; run twice: `NO_HOST=1` (with device plan) and `NO_HOST=0`.
- Golden set vs the 3060; benchmark: 4K prompt tok/s, chat decode tok/s (MTP on,
  `mtp-rt-dec7-stripped`), 2 runs each.
- Files: `terminal/strata-qwen4-q6-intel.json`, results appended to
  `docs/bench-results/` working notes (untracked).
- Accept: golden set correct in at least one mode; a named fastest-correct mode;
  numbers recorded. If NO_HOST=1 + device plan is now correct, that supersedes the
  earlier "NO_HOST=1 corrupts" finding.

### Feature B — pool + plan diagnosis and overlap
**Story B1: workload trace breakdown** (build flag only; depends: A1)
- Reconfigure `build-sycl-q4lite` with `-DSTRATA_SYCL_WORKLOAD_TRACE=ON`, rebuild,
  run the decode benchmark, capture the per-window trace.
- Deliver: the 50 ms broken into sub-costs (CPU expert GEMM, planning, mirror/cache
  lookup, sync waits), ranked fix candidates with expected savings.
- Accept: a table of sub-costs summing to the measured pool+plan time.

**Story B2: overlap the CPU pool with the GPU doorbell wait** (experiment first, code only
if needed; depends: B1 — B1's trace re-ranked this above the prefetch wiring)
- Measured basis: GPU-reach wait 28.34 ms and CPU pool 26.20 ms per 70.59 ms window, fully
  serialized; arithmetic ceiling ~45 ms/window ≈ 50 tok/s (per-layer activation→experts→
  combine dependency caps achievable overlap — measure, don't assume).
- Step 1 (no code): run the A1 harness on B580 with `STRATA_VERIFY_STEPPED=1`
  (`STRATA_VERIFY_PIPE` defaults on; SMT-sibling pinning via `STRATA_PIPE_HELPER_SIBLING`),
  golden set + decode benchmark; record pool `ms_multi_*` read-vs-compute counters and the
  engine's timing lines (keep them in the results dir — B1-F3 lesson).
- Step 2 (code, only if step 1 gives < 20%): minimal fix in `engine/sycl/src/core/` for the
  identified cause (segment boundaries, helper pinning, MTP/stepped interaction), behind a
  new env switch, default off = today's behavior.
- Accept: ≥20% decode gain (33.8 → ≥40.6 tok/s) with the switch on, golden set PASS,
  default path byte-identical, `engine/src` untouched, prompt speed reported (R3 floor
  1,025.8). If under 20%: report measured numbers + counters; orchestrator decides on B3.

**Story B3 (conditional): wire `ExpertPool::prefetch_next` into the SYCL drive path**
(code; depends: B2; open only if B2 underdelivers or its counters show the pool is
read-dominated)
- Mirror CUDA `STRATA_L3_PF`: CUDA calls `prefetch_next` (`engine/src/kernels/cpu/pool.cpp:1758`)
  at `engine/src/program/generate.cpp:1751`; SYCL's `drive_pool_multi`
  (`engine/sycl/src/program/generate.cpp:1153-1174`) never does, though `pool.cpp` is
  compiled into the SYCL binary (`sycl/CMakeLists.txt:205`). Env-gated, default off.
- Accept: measured decode gain, golden set unchanged, `engine/src` untouched.

### Feature C — XMX/TLA kernels
**Story C1: rebuild with sycl-tla and measure** (build + config; depends: A1)
- Reconfigure with `engine/third_party/sycl-tla` present (TLA_ATTN, TLA_EXPERT_GU
  resolve to ON), rebuild, confirm the "not built" line is gone; check Qwen4 Q6_K
  eligibility for the expert-GU path in code (paired-walk needs IQ2_*/Q2_0 — likely
  ineligible; TLA prompt attention needs int8 KV — we run `--kv int8`, eligible).
- Benchmark `STRATA_SYCL_TLA_ATTN=1` on/off; golden set unchanged.
- Accept: measured prompt/decode deltas; eligibility documented either way.

### Feature D — MTP on Arc
**Story D1: MTP correctness and gain** (config + measurement; depends: A1)
- The setup writes "drafting off … on Intel Arc that changes the answers", but our
  MTP run answered correctly at 33–39 tok/s with 70% acceptance. Re-verify against
  the golden set in the A1-selected mode; measure decode with MTP on/off.
- Accept: a documented verdict — MTP safe on B580 with this engine, or the exact
  divergence observed.

Final: integration check — best combined config (A1 mode + B2 switch + C1 kernels +
D1 MTP) benchmarked against the 3060 table; quality review of the assembled feature.

## 5. Test strategy and mandatory commands

- Build (after `source /opt/intel/oneapi/setvars.sh`):
  `cmake --build /mnt/500GB/AI/Strata/build-sycl-q4lite` (reconfigure only where a story says).
- Serve: `terminal/serve/server.py --engine strata --config strata-qwen4-q6-intel.json --port 8111`
  (B580 tests need ~40 GB RAM: `systemctl --user restart llama-swap` to unload the 3060 first;
  reload the 3060 after each test session and confirm `qwen4-q6` answers on :8080).
- Correctness: golden curl set vs 3060 answers (temperature 0, reasoning off).
- Speed: same fixed prompts every story; report prompt tok/s and decode tok/s from
  the API `timings` field, two runs, take the better.
- Safety: `git status`/`git diff` must show no `engine/src` change; never rebuild
  `build-cuda-q4lite`; never touch `~/.config/strata/settings.json` `engine_backend` (cuda).
- Before proposing anything upstream (not required per story): `python tools/check`.

## 6. Risks

- The 50 ms pool may be CPU expert GEMM throughput (AVX2 vs CUDA's card-resident
  experts): then overlap buys less and the honest ceiling is lower — B1 decides.
- TLA expert GU may be ineligible for Q6_K experts; TLA attention only helps prompt.
- MTP "changes the answers" on Arc may be real for longer generations; D1 measures.
- 12 GB VRAM caps residency at ~13%; no config reaches the B70's full-residency case.

## Rev 2 — true parity: 256K context AND speed (added 2026-12-12, pending approval)

**Why rev 2.** The user rejected rev 1 delivery: "the b580 needs to be on par with the
3060… that means context and speed. It's still half as fast." Rev 1 closed every lever
reachable *within* the 32K config. Two read-only code maps (MAP-KV, MAP-DECODE, sessions
ses_d956cd151ffezoBZNDE4xZWjHV / ses_d955071ebffevcvAZxVYjDPiXP) located the real gaps.

### R2.1 Outcome and scope

One B580 serving Qwen4-35B-A3B UD-Q6_K_XL at **256K context** and **decode approaching the
3060's ~73 tok/s**, same rules: changes only in `engine/sycl/`, opt-in (default path
byte-identical), no claim without a measurement, 3060 production stays working.

### R2.2 Rev-2 requirements

- **R-P1 (context):** 256K int8 KV with `--kv-resident` streaming works on B580, gated by
  the port's own bitwise parity test (`kv_stream_parity`) run ON THIS CARD, plus golden
  PASS and a needle check at >=128K.
- **R-P2 (speed):** decode milestones with evidence at each step: >=40 after F1-F3,
  target >=65 after F4-F5. Parity (~73) is the goal, not a promise; the gap at each step
  is stated as a measurement.
- **R-P3 (prompt):** stays >= the 1,025.8 floor; the 4096-prefill + loan effect recorded.
- **R-P4 (production):** unchanged rev-1 rules (engine/sycl only, opt-in, 3060 works).
- **R-P5 (evidence):** per-story README, full env dump at launch, engine timing lines
  archived, golden gate every story.

### R2.3 Root cause (from the maps — the design of rev 2 follows from this)

1. **256K is already built in the port** — full KV streaming (`--kv-resident`, hybrid
   pinned-host pools, in-graph page resolve, bitwise parity test; same engine does 256K at
   55.9 tok/s on Arc B70, `docs/INTEL.md:185-196`). The intel config never enables it.
   Risk gate: zero-copy in-graph host reads validated on B70 only.
2. **Expert-cache starvation is a VRAM-budget mess**: 922 slots vs CUDA's 2,466. Causes
   (MAP-KV §5): prompt-path loan off at ctx<=32K prices 1,712 MiB of owned prefill buffers
   (`sycl generate.cpp:2601` — flips to borrowing at 256K, ~+700 slots); embedding pinned
   in VRAM 515 MiB (`sycl native_head.cpp:210`, CUDA host-maps by default); reserve 1536
   vs 512 (provenance unknown); missing 256 MiB late-alloc term. Vicious cycle: 922 <
   loan-minimum -> own buffers -> fewer slots.
3. **The decode gap is admission logic, not kernels** (MAP-DECODE §A,E): CPU expert speed
   is IDENTICAL (shared kernels, 0.121 ms/unique both boxes); uncached doorbell bias is
   already on (handoff note stale). CUDA hides its pool under the GPU and shrinks it
   toward zero per request via **ADAPT_FETCH** (usage-ranked promotion of fetched experts
   into VRAM slots, `engine/src/core/expert_source.cpp:5719-5758`), **mirror-synced
   adaptive swaps**, per-window **PCIE_BALANCE** rebalance, and **PcieAuto**. The port has
   NONE of the first two wired for production (MIRROR_ADAPT gate exists but unvalidated;
   ADAPT_FETCH absent), PcieAuto opt-in and never set, no balance model — so 26.2 ms of
   pool persists every window while CUDA's decays.
4. **Slot count alone is second-order**: quantified (MAP-DECODE §D) 922->2466 slots buys
   only +2..+5 tok/s. The admission mechanisms are the first-order parity bet.
5. Secondary lead: periodic ~20 ms draft spikes every ~5 windows (B1 trace) — unexplained,
   characterized in F3.

### R2.4 Rev-2 stories (dependency order; one focused pass each)

**F1 — 256K on B580: gate, enable, verify** (config + verification, NO code) · deps: none.
- Run `kv_stream_parity` (bitwise streamed-vs-resident) ON B580 first — hard gate; a FAIL
  is the story's product (exact defect capture), not a retry.
- Config: `--max-context 262144 --kv-resident 16384 --prefill 4096`; reserve arms 2048
  (documented Intel >32K rule) and 1024 (loan flip frees ~1.7 GiB) — measure both.
- Verify: golden G1-G5; needle at >=128K; prompt 4K + a 32K prompt; decode; KV block-read
  hit rate; expert slot count (expect ~1,600+ from the loan flip); memory guard sane
  (llama-swap restarted for RAM; 3060 reloaded after).
- Files: `terminal/strata-qwen4-q6-intel.json`; evidence
  `docs/bench-results/2026-12-12-sycl-b580-256k/`.
- Acceptance: parity test bitwise PASS on B580; golden PASS; needle correct; slots >=1,500
  or the blocker documented; all numbers recorded.

**F2 — VRAM budget: reclaim to CUDA-scale expert cache** (S code, opt-in) · deps: F1.
- Embedding host-map opt-in env (gate `native_head.cpp:210`, default path unchanged);
  port the 256 MiB late-alloc pricing term (`generate.cpp:5105-5140` vs CUDA
  `auto_cache.hpp:23`); reserve tuned by measurement.
- Acceptance: expert slots >=2,400 at the 256K config (or documented ceiling with math);
  golden PASS; decode A/B vs F1; default path byte-identical (env unset).

**F3 — Enable the existing switches + draft-spike trace** (config + measurement) · deps: F2.
- A/B each and combined: `STRATA_SYCL_MIRROR_ADAPT=1` (mirror-synced swaps + device-plan
  usage counters, `sycl generate.cpp:176-178,9432,9580-9600`) and
  `STRATA_PCIE_FRAC_DEFAULT=auto` (PcieAuto). Golden gate per arm; adoption per switch.
- Characterize the ~20 ms draft spikes (trace lines; on critical path or not; fix
  candidate named).
- Acceptance: A/B table + per-switch verdict + spike verdict. Milestone check vs R-P2 (>=40).

**F4 — Port ADAPT_FETCH** (M code, opt-in env, default off) · deps: F3.
- Usage-ranked promotion of hot PCIe-fetched experts into VRAM slots in the port's miss
  path (`sycl expert_source.cpp:2570-2669` + drive), CUDA refs `expert_source.cpp:5719-5758`
  + `nv_defaults.cpp:31-36`; reuse the MIRROR_ADAPT exchange machinery; race gates like
  CUDA's fetch_min/margin/pin.
- Acceptance: golden PASS with switch on; default byte-identical; trace shows pool ms
  DECAYING across a request's windows (the mechanism working); decode A/B recorded.
  Correctness note: device-of-compute can change tokens — same caveat CUDA ships
  ("does not give bit-for-bit the same text", 3060 log line 3) and the existing cache.

**F4b — fetch_pin analog + settling experiment** (S code, opt-in; added 2026-12-12 as
F4's named follow-on per F4-Q2) · deps: F4. Promoted experts get victim-exclusion
protection (CUDA fetch-pin semantics, `engine/src/core/expert_source.cpp:5736`) in BOTH
the promotion round and the tier's own round. Settling experiment: control vs
ADAPT_FETCH+pin, same WSTAT arms; success = promotions accumulate (plateau, not linear)
AND steady pool+pcie below control AND decode win beyond launch noise -> adopt; else the
ADAPT_FETCH hypothesis is bounded here, F5 becomes the priority and F6 states the honest
ceiling.

**F5 — Port PCIE_BALANCE per-window rebalance** (M-L code, opt-in) · deps: F4 (same files).
- Continuous CPU-vs-PCIe split from measured pool ms in the port's window loop
  (`sycl verify.cpp` + `expert_source.cpp:2642`), CUDA refs `verify.cpp:5369-5376,5646`.
- Acceptance: same gates; combined F4+F5 decode number vs the milestone table.

**F5b — window-loop interleave trace** (diagnostic, plan-named by R2.5; added 2026-12-13
after F5-Q) · deps: F5. Decompose the ~19 ms/window doorbell wait at the shipped operating
point and quantify how much of step k's PCIe expert copy overlaps step k+1's CPU-pool work
— the discriminating measurement for the serial-vs-overlapped hypothesis (F5-Q assessment).
Deliverable: window decomposition + overlap fraction + ranked structural fix candidates
(CUDA refs, size, risk, token impact). NO adoption; orchestrator decides fix-vs-ceiling
from it, then F6.

**F6 — Final integration at 256K + rev-2 parity summary** (verification) · deps: F5 (or F3
if F4/F5 stop with documented blockers).
- Fresh full benchmark at 256K (golden, needle, decode, prompt, tool round-trip), parity
  table vs the 3060 with ratios, honest gap statement, `python tools/check` for the
  engine/sycl steps; assembled-feature quality review.

**Deferred (named, not silently dropped):** `kv_stream_resolve_groups` batch fast path
(batched-serve throughput only, single-user decode unaffected); Foresight/tail-skip (off in
the CUDA reference itself); multi-card split (existing todo + handoff map); `strata_control`
Arc drafting gate narrowing (open item from rev 1).

### R2.5 Test strategy (rev 2 additions)

- Hard gates: `kv_stream_parity` bitwise on B580 (F1); golden G1-G5 every story; needle at
  >=128K (F1, F6); default-path byte-identity for every code story (env unset).
- A/B discipline: A1 harness; best-of-N as before; engine timing lines + FULL env dump per
  arm; acceptance stats from the engine segment.
- RAM dance unchanged: `systemctl --user restart llama-swap` before B580 work; reload the
  3060 (`:8080`, `qwen4-q6`) after every story; never touch `build-cuda-q4lite` or
  `engine_backend`.
- Milestone honesty: after F3 and after F5, the decode number is reported against R-P2
  with no interpolation. If F5 lands and decode < 55, the next step is a fresh trace story
  on the window-loop interleave — named here, not pre-scheduled.

### R2.6 Risks (rev 2)

- B580 in-graph zero-copy host reads may be broken despite B70 evidence -> F1's parity gate
  catches it before any config ships; defect capture is an acceptable F1 outcome.
- ADAPT_FETCH promotion may race the device-built plan (MAP-DECODE C1 risk) -> opt-in,
  gated, golden + race review; never default-on.
- Parity may not be reachable on 12 GB + 9.7 GB/s link even with all mechanisms (B70 gets
  55.9 at full coverage) -> milestones make the honest ceiling visible at each step.
- 256K host-RAM footprint (KV 2.58 GiB + mirror 22.4 GiB) + 3060 reload pressure on 47 GB
  -> llama-swap restart discipline; memory-guard lines watched at launch.

## Orchestrator checkpoint

- Run: `sycl-parity-1` · worktree `/mnt/500GB/AI/Strata` (branch main, 7db50583b) ·
  plan `.opencode/plan/2026-12-11-sycl-parity.md` rev 1.
- Approval: **APPROVED** rev 1 (user UI answer 2026-12-11: "Approve - start with Story A1").
  Note: R1 "identically" is interpreted as semantic correctness vs the 3060 reference
  (cross-backend byte-identity is impossible — int8 expert path differs bitwise by design).
- Implementer: **`implement_session`** for rev 2 from F1-continuation onward (user UI answer
  2026-12-12: "Switch to implement_session (recommended)" — after `implement_qwen` proved
  structurally incompatible: its brain is the gateway's `qwen4` = llama-swap on the 3060,
  which every B580 story must unload; two child deaths, evidence in F1-progress +
  CONTENDED-RUN.md). Earlier in run: implement_qwen per user request 2026-12-12 (superseded
  by the above, same day). Reviewer: **`quality_session`** (unchanged). Rev 1 used
  implement_session for A1-E1; that history stands.
- User constraint 2026-12-12: **only one subagent at a time** (applies to read-only mappers
  too — two parallel explore dispatches were cancelled by user). Dispatch children strictly
  one at a time, sequentially, for the rest of the run.
- Stage: **implementing (rev 2)** — rev 2 APPROVED 2026-12-12 (UI answer "Approve rev 2 —
  start F1"). Story statuses: F1 in-progress (dispatched below), F2-F6 pending.
- Dispatch F1: implement_qwen, action=256K on B580 — run kv_stream_parity bitwise gate ON
  B580 (hard gate; FAIL = defect capture, not retry), then config 262144/--kv-resident
  16384/--prefill 4096 with reserve arms 2048+1024, golden+needle>=128K+prompt+decode+slot
  count, evidence docs/bench-results/2026-12-12-sycl-b580-256k/, state=running, child
  session id to be recorded on return (observation only).
- Infra note (F1 dispatch attempt 1, 2026-12-12): implement_qwen failed to START —
  "Model unavailable: litellm/qwen" (ses_d95190b23ffecgoy4XjUn9K7zJ, zero work done).
  Cause: gateway catalog has `qwen4` (live, verified via chat completion) but no `qwen`
  alias; agent files pinned the stale alias. FIX: `~/.config/opencode/agents/
  implement_qwen.md` + `quality_qwen.md` model line -> `litellm/qwen4` (user asked for
  "implement qwen 4" — matches intent). Infra retry #1 for this operation, NOT a code
  failure; re-dispatched with identical brief. Re-dispatch state=running, child session
  ses_d9516e6faffeMV4auZavwrEbrq (observation only).
- F1 attempt 2 RESULT (2026-12-12): child state=error — **structural self-kill**: the child
  obeyed the RAM dance and stopped llama-swap at 11:30 to free RAM; llama-swap serves the
  gateway's `qwen4` = the child's own brain; gateway returned upstream_unavailable
  immediately (no wait/retry, verified by curl) -> session died mid-story. NOT a code
  failure (infra #2 for this operation, root cause structural: every B580 story needs the
  3060's RAM freed, which unloads qwen4). PARTIAL WORK PRESERVED: (1) HARD GATE **PASS** —
  kv_stream_parity BITWISE on B580 (int8/fp16/q4_0/k8v4, exit 0, plan F1-progress section);
  (2) **needle PASS at 128,026 tokens** (exact code, /tmp/opencode/f1-needle-result.json);
  (3) Arm A config applied (262144/kv-resident 16384/prefill 4096/reserve 2048, MTP spec 3).
  NEW FINDING (needs re-measure): needle run showed prompt 98.9 tok/s at 128K and decode
  0.7 tok/s at 128K depth — streamed-KV slow on B580 link and/or RAM-pressure contaminated
  (ran with 3060 loaded, llama-swap mem peak 35.1 G, swap 2.7 G). Config env carries
  STRATA_SPLIT_TIMING=1 (~3.5% cost) — remove for clean speed arms. NOT DONE: golden at
  256K, short-chat decode + prompt 4K/32K suite, Arm B (reserve 1024), slot count from log.
  Orchestrator restore DONE: llama-swap active (:8080), 8111 down, 36 GB free.
- Implementer decision RESOLVED 2026-12-12 (user UI answer): **implement_session** for the
  rest of rev 2 ("Switch to implement_session (recommended)"). Verified safe: llama-swap
  config carries only Qwen4-35B-A3B UD-Q6_K_XL (+audio/image models) — session-model
  traffic cannot reload the 3060; rev 1 proved survival. Reviewer unchanged:
  quality_session. qwen4 remains available for non-B580 work if the user asks.
- Dispatch F1-continuation: implement_session, action=clean timing arms A (reserve 2048) +
  B (1024) at 256K with llama-swap STOPPED (mirror-build line mandatory), golden+needle+
  decode+prompt per arm via /tmp/opencode/f1_suite.py, keep better arm, restore; state=
  running, child session ses_d94df7254ffe1A8WxAsMtqhXE0 (observation only).
- F1-continuation RESULT (2026-12-12): **COMPLETE**. Both arms clean (3060 unloaded, mirror
  built, no guard lines). KEPT ARM B (reserve 1024): slots 1,740 (+89% vs 922; >=1,500 met),
  loan flip confirmed (borrows 621 slots), KV streaming 20,480/262,144 cells + 2.58 GiB
  pinned, golden PASS byte-identical, needle EXACT @128,026 tok, decode best 45.8 tok/s
  (= 63% of 3060; R-P2 after-F1 milestone >=40 MET), prompt 4K 1,303.3 / 32K 1,560.9 (R-P3
  floor 1,025.8 beaten). Config at arm B, STRATA_SPLIT_TIMING removed. Restore verified
  (8111 free, 3060 answering :8080, engine_backend cuda). Evidence
  docs/bench-results/2026-12-12-sycl-b580-256k/ (CLEAN-RUNS.md + per-arm artifacts).
  Orchestrator hygiene: scrubbed HF_TOKEN/LITELLM_API_KEY/STRATA_API_KEY values from 3 env
  dumps (9 lines) — reviewer asked to confirm no other secrets remain.
  Story status: F1 implemented, **awaiting-quality**.
- Dispatch F1-Q: quality_session, action=initial story review of F1 (256K gate+enable+
  verify, kept arm B), state=running, child session ses_d94c58579ffeEXMlivM0KWd4xn
  (observation only).
- F1-Q RESULT (2026-12-12): **PASS**, zero blocking findings. Reviewer independently
  re-ran kv_stream_parity on the B580 (PASS, exit 0, lookup counts identical), re-verified
  golden byte-identity in all three goldens, recomputed every best-of-N claim from raw
  JSONs, confirmed kept config = arm B exactly, production safety (3060 config mtime
  predates window, engine_backend cuda, no new engine diffs), secret sweep clean.
  NON-BLOCKING (carry into later briefs): N1 CLEAN-RUNS.md wording "no guard lines" should
  read "no VRAM-guard trips" (routine page-cache housekeeping lines exist, healthy);
  N2 future stories dump /proc/<engine>/environ (launcher-shell dump misses config-injected
  vars); N3 gate logs should append command + device selector + exit code.
  **F1 COMPLETE.** Replanning passes used: 0/2. Code-failure attempts: 0.
- Dispatch F2: implement_session, action=VRAM budget reclaim to CUDA-scale expert cache
  (embedding host-map opt-in env; late-alloc pricing term; reserve measurement; target
  >=2,400 slots or documented ceiling; default path byte-identical), state=running, child
  session ses_d94ba46daffeyEPb9TxHohzoiA (observation only).
- F2 RESULT (2026-12-12): **COMPLETE**. Code (engine/sycl only, opt-in envs, default
  byte-identical): STRATA_SYCL_EMB_HOSTMAP=1 (native_head.cpp ~L210, host-maps 515 MiB
  token_embd; +253 slots, decode 48.5 vs 44.8 control — no link collapse) ADOPTED;
  STRATA_SYCL_LATE_PRICE=1 (generate.cpp ~L5106, CUDA #4474 kLateAllocMib 256 MiB term via
  shared auto_cache_slots; −104 slots exact-math) ADOPTED; reserve 512 ADOPTED (+~220, zero
  guard trips). Final ~1,950-1,999 slots (absolute scale drifted ~160 below F1 from
  external desktop/Chrome VRAM on level_zero:0 — between-arm deltas valid). Target >=2,400
  NOT met: documented ceiling ~2,053 (lm_head full-read-per-token cannot host-map at
  9.7 GB/s = ~53 ms/token; draft layer + dense projections fixed). All MAP-KV budget faults
  closed; slots second-order per MAP-DECODE. Decode 45.5-48.5 (62-66% of 3060); prompt 4K
  ~1,282-1,318; golden byte-identical all arms; default-identity proven (f2d control).
  Config at adopted state (reserve 512 + both envs). Extra secrets found+redacted by F2 in
  F1 env dumps (OPENCODE_PASSWORD/OPENCODE_SERVER_PASSWORD/OPENCHAMBER_AGENT_TOOL_TOKEN —
  orchestrator scrub had missed password-style vars). Restore verified. Evidence
  docs/bench-results/2026-12-12-sycl-b580-vram-budget/ (41 artifacts).
  Story status: F2 implemented, **awaiting-quality**.
- Dispatch F2-Q: quality_session, action=initial story review of F2 (VRAM budget levers,
  opt-in gates, ceiling math, secret sweep incl. new procenv dumps), state=running, child
  session id to be recorded on return. F2-Q child session ses_d9483b748ffeuf9D8dgCTkX160
  (observation only).
- F2-Q RESULT (2026-12-12): **PASS**, zero blocking. Reviewer read both hunks (unset paths
  reduce to original expressions; min_slots hoist proven safe), verified −104 = 256/2.46
  from logs, ceiling arithmetic 2,053 traces to log lines, f2d control corroborates default
  identity, runtime-confirmed production live on :8080 + both evidence dirs credential-
  clean. NON-BLOCKING: F2-Q1 README says strict =="1" but code uses v[0]=='1' (still
  opt-in, mirrors CUDA idiom — wording fix); F2-Q2 deliberate deviation: port's #496
  adapt-branch KEEPS the late term where CUDA drops it (more conservative, never fires at
  measured config) — orchestrator call: KEEP behavior, add honest code comment (F3
  preamble); F2-Q3 README arithmetic nits (lm_head ~55-59 ms not 53; late consumption
  ~0-77 MiB) — wording fixes strengthen conclusions. **F2 COMPLETE.** Replanning 0/2;
  code-failure attempts 0.
- Dispatch F3: implement_session, action=enable+AB existing switches (STRATA_SYCL_MIRROR_
  ADAPT, STRATA_PCIE_FRAC_DEFAULT=auto, individually + combined) with golden gates +
  per-switch verdicts; characterize periodic ~20 ms draft spikes (critical path? fix
  candidate named); preamble: F2-Q1/Q3 README wording + F2-Q2 code comment; evidence
  docs/bench-results/2026-12-12-sycl-b580-switches/, state=running, child session
  ses_d9475ac93ffeWhQPAqZRzn6UtK (observation only).
- F3 RESULT (2026-12-12): **COMPLETE**. Preambles done (F2-Q1/Q3 README wording, F2-Q2
  comment-only code note, rebuilt behavior-identical). Switch A/B: **PcieAuto ADOPTED**
  (refine fired 0.26->0.20 from measured 130 us/miss pool vs 9.5 GB/s link; paired decode
  rounds inside noise; shipped f3final decode 51.3, prompt 1,323.2, golden byte-identical,
  zero guard trips). **MIRROR_ADAPT NOT ADOPTABLE**: its own gate demands no-borrow, the
  256K loan flip borrows 621 slots -> startup refusal; diagnostic arm (NO_HOST=1) runs the
  machinery clean ~1,500 windows but reproduces the A1 NO_HOST corruption. CONTROL decode
  rose to 51.2 (2,012 slots) = 70% of 3060. Draft spikes SOLVED: every-4-windows blocking
  adaptive tier (<=96 blob copies/4th round) on critical path, ~0.6% at current slots;
  causal pair adapt-every 0 -> 0 spikes; tier worth 2.2x decode (keep); fix candidate
  --adapt-async 1 named, not attempted. Story status: F3 implemented, **awaiting-quality**.
  IMPLICATION FOR F4: promotion machinery must NOT rely on the MIRROR_ADAPT gate (blocked
  by loan/borrow); F4 needs its own gate compatible with the 256K loan config.
- Dispatch F3-Q: quality_session, action=initial story review of F3 (switch A/B arms,
  PcieAuto adoption rationale incl. noise analysis, MIRROR_ADAPT refusal evidence, spike
  causal pair, comment-only code change, config shipped state, secret hygiene),
  state=running, child session ses_d93f08825ffeqBIr7OSaWmSKS7 (observation only).
- F3-Q RESULT (2026-12-12): **PASS**, zero blocking. Crux (PcieAuto noise-vs-regression)
  verified: launch ranges fully overlap (CONTROL 46.9-51.2, PCIE_AUTO 46.4-51.3), shipped
  launch reproduces control best, README reports the unfavorable launch honestly, refine
  formula matches CUDA PcieAuto (engine/src generate.cpp:3206-3248). MIRROR_ADAPT refusal
  verified in code (generate.cpp:6067-6073 requires !no_prefill_borrow) + logs; f3m2
  correctly scoped. Spike analysis independently recomputed (9/569, gaps mult-4, +13.68 ms
  additive, 0.64%, causal pair 0/568, tier 2.2x). NON-BLOCKING for F4 preamble: F3-Q1
  missing build-log artifacts cited in README; F3-Q2 median wording (upper vs true);
  F3-Q3 gate citation 6059-6066 -> 6067-6073 + state R-P2 milestone met explicitly;
  F3-Q5 stray terminal/strata-f3-{mirror,adapt0}.log to move into evidence dir.
  **F3 COMPLETE.** Decode shipped state 51.3 = 70% of 3060. Replanning 0/2; code failures 0.
- Dispatch F4: implement_session, action=port ADAPT_FETCH (usage-ranked promotion of hot
  PCIe-fetched experts into VRAM slots) behind own strict opt-in env, compatible with the
  256K loan/borrow config (NOT the MIRROR_ADAPT gate), reusing the proven adapt() swap
  path; acceptance = golden semantic PASS with switch on (byte-divergence captured +
  reported, CUDA ships same caveat), default byte-identical, trace shows pool ms DECAYING
  across a request's windows, decode A/B vs 51.2-51.3; preamble = F3-Q1/Q2/Q3/Q5 doc
  fixes; evidence docs/bench-results/2026-12-12-sycl-b580-adapt-fetch/, state=running,
  child session id to be recorded on return. F4 child session ses_d93e319b8ffeorNKRhKpEoMMmQ
  (observation only).
- F4 silence incident (2026-12-12 ~20:55): child went SILENT mid-story after ~17:38
  (f4g1 golden arm completed cleanly server-side — 80.5% expert-cache hit; then no
  artifacts, no processes, no background-result for 3h14m; session never reported
  idle/error). Recovery: follow-up dispatched to the SAME child session (documented
  resume mechanism; not a new-story continuation) with re-orient + resume-from-rung-2
  instructions + machine-state note (3060 had been externally reloaded). Infra note,
  NOT a code failure; rung 1 (build) + code + F3 carry-overs were already complete.
  State=running again on ses_d93e319b8ffeorNKRhKpEoMMmQ.
- F4 RESULT (2026-12-12): **COMPLETE, recommend NOT adopt** (honest measured negative).
  Built STRATA_SYCL_ADAPT_FETCH=1 (usage-ranked PCIe share + fetch-cand marking +
  promotion round in adapt() on the proven copy path; works in loan config; no fetch_pin
  analog) + STRATA_SYCL_WINDOW_STATS=1 diagnostic. KEY ENGINEERING FINDING: a guarded,
  never-taken call site inside expert_pool_dispatch_multi broke golden G3 byte-identity
  with the gate OFF via FP-codegen drift; bisected (f4b1-b4) and FIXED via
  expert_pool_dispatch_multi_impl<bool FETCH> template (if constexpr blocks discarded in
  default instantiation; selection as distinct[] reorder). Ladder: build PASS; default
  identity PASS; functional ON PASS (ARMED, 114 events/637 experts, 0 failures); DECAY:
  no differential (control 1,020 win vs ON 989; steady 12.5 vs 13.0 ms/window = equal; ON
  churns 1,435 promotions without settling - no pin table, tier re-evicts); golden ON
  semantic PASS (G1-G3 byte-identical even armed; G4/G5 coherent divergence captured);
  A/B no win (decode medians 47.4 vs 48.0). Config keeps ADAPT_FETCH OFF; code stays
  opt-in; named follow-on = fetch_pin-style protection. Deviations: WSTAT on shipping
  binary for rung 4; /tmp golden+prompt refs wiped mid-story, rebuilt from F3 evidence
  (reconstructed-*; prompt absolutes not comparable to pre-wipe). Evidence 72 artifacts
  incl f4-final.patch. IMPLICATIONS: (a) F5 MUST use the if-constexpr pattern + gate-off
  byte-identity rung (same dispatch code); (b) pool is now only ~13 ms/window - the
  parity gap is no longer pool-dominated; (c) F4b (fetch_pin) decision after F4-Q verdict.
  Story status: F4 implemented, **awaiting-quality**.
- Dispatch F4-Q: quality_session, action=initial story review of F4 (ADAPT_FETCH impl,
  codegen-drift fix soundness, decay-test fairness + churn explanation, NOT-adopt
  verdict support, reconstructed-refs honesty), state=running, child session id to be
  recorded on return. F4-Q child session ses_d928bb3fbffeBlOg8vPmwxz7QM (observation only).
- F4-Q RESULT (2026-12-12): **PASS**, zero blocking. Reviewer independently reproduced the
  decay stats (steady 12.52/11.88 ctrl vs 12.96/12.01 ON — ON NOT lower, so the negative
  verdict is robust to wording), verified churn in data (1.49 promotions/window forever =
  linear in/out balance) AND code (victim list = every resident, no exclusion table; CUDA's
  fetch_pin real at engine/src expert_source.cpp:5736), structurally verified the
  if-constexpr fix (default instantiation body identical to HEAD modulo wrapping), bisect
  trail verified in run files, race safety confirmed (adapt_thr spawn/join brackets
  dispatches), golden byte-level verified, reconstructed-refs lineage verified, hygiene
  clean. NON-BLOCKING: F4-Q1 fix f4_decay_analyze.py window-label before reuse; F4-Q2 =
  KEY INPUT: "pin table fixes decay" is HYPOTHESIS not proven fact; port's usage counter
  ALREADY counts all routed entries (expert_source.cpp:2669-2671) so F4b needs ONLY victim
  exclusion; settling experiment = F4b same WSTAT arms. F4-Q3 helper-victim parity note
  (null on this rig). **F4 COMPLETE** (negative result, code stays opt-in OFF).
  ORCHESTRATOR DECISION: dispatch **F4b** (fetch_pin victim exclusion + settling
  experiment) BEFORE F5 — small S-code increment testing the run's first-order hypothesis;
  scope-preserving decomposition of F4's named follow-on, no new approval needed. If F4b
  settles (promotions accumulate, pool+pcie drop below control, decode win beyond noise)
  -> adopt + F5; if not -> ceiling is elsewhere, F5 priority, honest ceiling at F6.
- Dispatch F4b: implement_session, action=fetch_pin analog (promoted experts excluded from
  victim selection in BOTH the promotion round and the tier's own round, CUDA fetch-pin
  semantics), same env gate, if-constexpr pattern + gate-off byte-identity rung mandatory,
  settling experiment = control vs ADAPT_FETCH+pin WSTAT arms (procenv diff = env only),
  fix F4-Q1 label first; evidence docs/bench-results/2026-12-12-sycl-b580-fetch-pin/,
  state=running, child session ses_d927fd120ffeLyE12Ngd0QrcTw (observation only).
- F4b RESULT (2026-12-12): **COMPLETE — hypothesis CLOSED NEGATIVE, decisive**. Pin table
  ported (generate.cpp only, 10 hunks; armed only in ADAPT_FETCH branch; if-constexpr
  instantiation untouched; pins set at commit surviving truncation+filtering; both victim
  selections skip pinned; CUDA pinned_pair semantics = set-once-never-released, verified).
  Settling arms (same binary, procenv diff = 1 var, 993/1,001 windows): (1) NO plateau -
  churn 1.43/win persists despite guaranteed retention (pinned set grows linearly to 485);
  (2) pool/pcie ABOVE control (14.04/11.00 vs 13.00/7.35); (3) decode -1.3 pooled, wrong
  direction. Extra pin-tunable arm NOT run with sound reasoning (weaker retention cannot
  flip 1+2). Pre-registered fallback fires verbatim: ADAPT_FETCH ceiling = PCIe-share size
  / window structure, NOT the missing pin. **F5 = priority; F6 states honest ceiling.**
  Gate-off byte-identity PASS x2 launches before ON; golden ON semantic PASS; harness bug
  (arm script env not consumed) caught, first bad arm archived as third control repeat,
  ON re-run procenv-verified. F4-Q1 label fixed + F4 re-analysis saved (first-20 corrected
  39.54/40.70). Restore verified. Evidence docs/bench-results/2026-12-12-sycl-b580-
  fetch-pin/ incl f4b-final.patch. Story status: F4b implemented, **awaiting-quality**.
  NOTE FOR F5: ON's pcie/window rose (usage-ranked selection moves hot misses to PCIe) -
  the per-window cost model must own that split; ADAPT_FETCH stays OFF in shipped config.
- Dispatch F4b-Q: quality_session, action=initial story review of F4b (pin port fidelity,
  settling-experiment fairness, closed-negative verdict support incl. the not-run tunable
  arm, gate-off identity, harness-bug quarantine honesty), state=running, child session id
  to be recorded on return. F4b-Q child session ses_d9249d8f7ffeESAUxwt4Ox5ft6
  (observation only).
- F4b-Q RESULT (2026-12-12): **PASS**, zero blocking. Independent recomputation matched
  README to the printed digit (pool 13.00/14.04, pcie 7.35/11.00, churn 1.43/win, pinned
  485); verdict logic SOUND incl. the not-run tunable (never-release pin IS the
  max-retention arm; adoption requires the plateau it didn't produce); pin port fidelity
  verified against ALL CUDA sites incl. commit-survival through both filter stages and the
  MIRROR_ADAPT mutual-exclusion (no silent no-op combo); gate-off safety via patch
  reverse-apply + mtimes + two byte-identical controls; harness quarantine honest; hygiene
  clean. NON-BLOCKING: F4b-Q1 soften fetch_pinned comment (:9551-9553, counter can
  double-count) when F5 next touches the file; F4b-Q2 G4/G5 run-to-run nondeterminism
  weakens them as ON-effect evidence (semantic PASS rests on coherence). Reviewer: NO gap
  in the negative closure, no re-measurement before F5. **F4b COMPLETE.** Replanning 0/2;
  code failures 0.
- Dispatch F5: implement_session, action=port PCIE_BALANCE per-window CPU<->PCIe rebalance
  (CUDA verify.cpp:5369-5376/:5457/:5646 + expert_source.cpp:5622-5629 pcie_model.pick;
  port verify.cpp has no h_bal_, dispatch static m at expert_source.cpp:2642), strict
  opt-in, if-constexpr/codegen-drift discipline + gate-off byte-identity rung MANDATORY
  (touches dispatch hot loop), WSTAT evidence the split ADAPTS per window from measured
  pool ms, decode A/B vs shipped band, F4b-Q1 comment softening as preamble; evidence
  docs/bench-results/2026-12-12-sycl-b580-pcie-balance/, state=running, child session
  ses_d923a493fffeth3OGUF2I2eX3L (observation only).
- F5 dispatch incident (2026-12-13 00:09): child ses_d923a493fffeth3OGUF2I2eX3L returned a
  CORRUPTED result (truncated tool-call fragment) on its FIRST turn; verified zero work:
  no F5 progress section, no evidence dir, no processes, machine clean. Infra failure #1
  for this operation (model glitch, not code). Re-dispatching F5 fresh with identical
  brief (no partial work to preserve). Retry state=running, child session
  ses_d923155a8ffeyAsXX4ybmammWb (observation only).
- F5 RESULT (2026-12-13): **COMPLETE, kept OFF** per pre-registered rule (third honest
  negative). PCIE_BALANCE ported faithfully (PcieModel verbatim: CPU/GPU fits, lambda
  0.995, ridge solve, pick=min-max, explore/64; dispatch template <bool FETCH,bool BAL>,
  shipping <false,false> clean of balance logic; per-step sampling + per-window solve;
  documented deltas: no in-graph stamps -> GPU time proxied by NEXT step's doorbell wait,
  last sample dropped, >=1000ms waits skipped; pause condition delta). Gate-off
  byte-identity PASS x2 BEFORE ON; functional ON PASS; golden ON semantic PASS.
  ADAPTATION (a) PASS: pcie/window 7.84+-9.1 -> 50.6+-52.9, buckets 14.5->149.5, fits
  differ launch-to-launch (live fitting). STEADY (b) FAIL: pool+wait 33.75 vs 32.48
  (+3.9%, never settles); DECODE (c) FAIL: medians 46.8 vs 49.1 (-2.3). Interpretation
  (marked UNCONFIRMED): pick's max(GPU,CPU) objective fits CUDA's OVERLAPPED window; the
  port's loop is serial per layer and the doorbell-wait proxy under-reads the link ->
  model over-provisions PCIe (pool 13.4->9.8, wait 19.0->24.0). Shipped baseline stays
  53.1 best-of-3 (band 48-53); **R-P2 >=65 NOT met** -> plan-named next step: fresh
  window-loop interleave trace story before F6. Preamble F4b-Q1 done. Evidence
  docs/bench-results/2026-12-12-sycl-b580-pcie-balance/ (f5-final.patch byte-verified).
  Config untouched; restore verified. Story status: F5 implemented, **awaiting-quality**.
- Dispatch F5-Q: quality_session, action=initial story review of F5 (PcieModel port
  fidelity, adaptation evidence, steady/decode A/B fairness, pre-registered rule honored,
  codegen discipline of <false,false>, port-delta honesty incl. wait proxy, unconfirmed
  interpretation properly hedged), state=running, child session id to be recorded on
  return. F5-Q child session ses_d91e3ab4bffeiabcozkJ82CBrw (observation only).
- F5-Q RESULT (2026-12-13): **PASS**, zero blocking. PcieModel struct BYTE-IDENTICAL to
  CUDA (mechanical diff); call sites semantically equivalent; deltas minimal/honest;
  adaptation + steady + decode numbers all reproduced exactly; pre-registration honored
  with strong counterfactual (pool ALONE would have passed ON - the stricter pool+WAIT
  rule produced the negative); codegen discipline structurally verified (every new
  statement inside if constexpr (BAL); only unconditional change an inert copy rename).
  MINOR: F5-Q1 "never settles" slightly stronger than data (last-100 32.00 vs 32.42;
  verdict unaffected); F5-Q2 v[0]=='1' parse (port convention, cosmetic); F5-Q3 pause
  edge (documented); F5-Q4 build log is freshness re-run (labeled); F5-Q5 "byte for byte"
  comment true at codegen level not literal source. REVIEWER ASSESSMENT for next story:
  serial-vs-overlapped hypothesis ADEQUATELY SUPPORTED (4 points incl. fit reading GPU
  slope as 0 us/PCIe + implied true link cost ~116 us/expert vs fitted 0-55); the
  interleave trace is the right discriminating measurement: how much of step k's PCIe
  copy overlaps step k+1's pool. **F5 COMPLETE.** Replanning 0/2; code failures 0.
- Dispatch F5b (plan-named interleave trace, R2.5): implement_session, action=diagnostic
  trace story - decompose the ~19 ms/window doorbell wait at the shipped operating point,
  quantify PCIe-copy vs CPU-pool overlap (the discriminating measurement), ranked
  structural fix candidates with CUDA refs; NO adoption; preamble F5-Q1 README wording +
  F5-Q5 comment accuracy; evidence docs/bench-results/2026-12-13-sycl-b580-interleave/,
  state=running, child session ses_d91d1c3d9ffezktDhNRpJ9KB59 (observation only).
- F5b partial-return incident (2026-12-13 02:45): child's return corrupted (2nd glitch of
  this type; infra, not code). Partial work PRESERVED + high-value: (1) STRUCTURAL PROOF
  overlap(copy(k), pool(k+1)) = 0 BY CONSTRUCTION (in-order queue: copy(k) precedes
  ring(k+1) precedes pool(k+1); designed overlap is copy vs SAME-layer pool via
  plan+flagB-before-CPU-work); (2) WSTAT re-analysis OLS wait = 19.31 - 17.9us/cpu +
  121.9 us/pcie-expert, wall slope 125.3 - CONFIRMS F5-Q's ~116us implied link cost,
  REFUTES fitted 0-55. Missing: profiler decomposition arm, README + ranked candidates,
  RESTORE (llama-swap was inactive + ORPHAN build-cuda-q4lite process). Follow-up sent to
  SAME child: kill orphan, restore, finish profiler arm + README + ranked candidates +
  shipping-rebuild identity + full report. State=running (resumed).
- F5b repeated-glitch incident 2+3 (2026-12-13 ~03:00): TWO more corrupted/aborted returns
  from the same child session (profiler arm f5b-p1 COMPLETED meanwhile: decomposition.txt +
  paired-windows.csv on disk; preambles ticked; orphan 3060 process killed by child; RAM
  free). Session judged cursed/unreliable after 4th failed turn - NOT poked again. Final
  stretch handed to a FRESH continuation child: shipping rebuild + golden identity, README
  (decomposition vs B1, structural overlap finding, 121.9 us/pcie link cost, ranked fix
  candidates, recommendation), RESTORE (llama-swap still inactive), checklist + HANDOFF.
  All analysis inputs on disk in the evidence dir + plan F5b-progress section. Fresh
  continuation child ses_d919af6d9ffeTCNDBcQrkRez9Z dispatched (rebuild-to-shipping +
  golden identity, profiler analysis, README + ranked candidates, restore, continuity),
  state=running (observation only).
- F5b RESULT (2026-12-13): **COMPLETE (diagnostic)**. Shipped-point window decomposition
  (n=924): wall 32.48 ms/win = pool 13.42 (NOW HIDDEN under GPU chain) + wait 19.05 = the
  GPU TAIL (copy+combine + attention/router + draft-head replay). vs B1: pool 26.2->13.4,
  wait 28.3->19.1, pool+wait 54.5->32.5; PCIe ~6% of GPU busy -> window NO LONGER
  pool-bound or PCIe-bound. Same-layer overlap FIRES WITHIN CAPACITY (T=3 corr(pcie,wait)
  -0.015 hidden vs serial-122us counterfactual +0.61; T=1 +0.944 short-pool leaks; F5-ON
  +0.906 @ 121.9us/expert = capacity exceeded = why F5 lost). F5-Q points: 1 CONFIRMED,
  2 REFUTED (proxy under-reads via floored sampling), 3 artifact-CONFIRMED/reality-REFUTED,
  4 CONFIRMED (121.9/125.3 vs fitted 0-55; full blob ~260us, ~half absorbed). Top
  candidate: tail-stage KERNEL efficiency (wait IS the tail; BMG spills in build log; CUDA
  s2_expert_grouped.cu:611/fused_gdn.cu refs) ~+2-3 tok/s, needs own profile story.
  RECOMMENDATION: no interleave candidate clears the 48-53 band -> **F6 states the
  ceiling**; R-P2 65 needs ~-11.8 ms/window which must come from the 19.05 ms GPU tail
  (62%); pool not a lever either way (hidden per waitCPU=0; closed by B3/F4/F5/F1/F2);
  no candidate (max ~3.8 ms) approaches it [F5bQ-1 corrected sentence];
  optional no-code tail-kernel profile folded into F6. Golden byte-identical on final
  binary; restore verified; engine/src empty. Story status: F5b implemented,
  **awaiting-quality** (pivotal negative analysis -> independent check before endgame).
- Dispatch F5b-Q: quality_session, action=review of the diagnostic analysis (decomposition
  arithmetic, correlation methodology + counterfactual, same-layer-overlap verdict, F5-Q
  point verdicts, recommendation logic incl. the -11.8 ms/window ceiling math),
  state=running, child session ses_d917e964affeZozdxkxWNPiT3I (observation only).
- F5b-Q RESULT (2026-12-13): **NEEDS_CHANGES -> RESOLVED by orchestrator doc-fixes**
  (reviewer-supplied exact text; no behavior change, no re-measurement). F5bQ-1 (P1,
  blocking): the "-11.8 ms/window > the whole pool" inequality was FALSE (11.8 < 13.42)
  and the wrong axis (hidden pool saves ~0) - README (e) + plan checkpoint corrected to
  "must come from the 19.05 ms GPU tail (62%); pool not a lever either way; no candidate
  (max ~3.8 ms) approaches it". Endgame conclusion UNCHANGED (F6 states the ceiling).
  F5bQ-2 header wording (F5b's own delta comment-only; gated F4/F4b/F5 code from prior
  stories OFF by default) fixed. F5bQ-3 evidence-strength sentence added to (b)
  (wait~tail rests on waitCPU=0 + structure). F5bQ-4 nits fixed (blob 2.46 MiB; 2,106
  slots per engine log). ALL other claims independently reproduced EXACTLY (decomposition,
  correlations, counterfactual +0.614 vs observed -0.015 at ~17 sigma, structural code
  citations, candidate ranking incl. conservative +2.5-3 vs reviewer's +4-4.6 for
  candidate 1, honesty items, production, hygiene). **F5b COMPLETE.** Replanning 0/2;
  code failures 0. ENDGAME DECISION TAKEN: F6 = final integration + honest ceiling
  statement + optional no-code tail-kernel profile folded in.
- Dispatch F6: implement_session, action=final integration at 256K (fresh full benchmark:
  golden+needle+decode+prompt 4K/32K+tool round-trip+256K-deep decode+parallel load;
  parity table vs 3060 with ratios; python tools/check; optional no-code tail-kernel
  profile; rev-2 final README with honest ceiling using the CORRECTED sentence),
  state=running, child session ses_d916ca523ffeV6ObpIdeCkbt7U (observation only).
- F6 RESULT (2026-12-13): **COMPLETE**. Parity table (this session): 256K/2,106 slots
  (85% of 3060's 2,466); decode best 49.8 / median 47.5 (n=6) = 76% of 3060 p50 65.4;
  prompt 4K 1,034.6 / 32K 1,476.3 (recon prompt, provenance noted); golden G1-G3
  byte-identical; needle EXACT @128,000; tool round-trip PASS; DEEP decode @128K 34.5
  (52% of 3060's 65.9@116K); parallel 2x agg 91.5 (2nd stream -13.7%); zero guard trips;
  PcieAuto fired. tools/check FULL: cmake-cpu/host-build/snapshot/app-gate/py-serve(2812)
  PASS; settings-register (docs+py-tools) FAIL = ONLY rev-2-caused failure (7 new gated
  SYCL env names unregistered; fix belongs to the diff's shipping commit; registration
  lives OUTSIDE approved engine/sycl scope -> flagged for user, NOT patched); 11 other
  failures pre-existing at HEAD (clean-env repros); py-optional not run (no torch).
  Tail profile: tail = copy+combine 53% + attention/router 42%; top candidates
  elementwise.dp.cpp:554 + s2_expert_grouped.dp.cpp:1716 (fusion, zero spills), spill
  sites qsa_select.dp.cpp:685 (155) / prefill kernels.dp.cpp:2817 (106) /
  qsa_decode_attn.dp.cpp:1007 (62), sampler.dp.cpp:1472 (34); est +2-3 tok/s UNMEASURED.
  R-P scorecard: R-P1 MET, R-P2 >=40 MET / >=65 NOT MET (best 49.8 this session, run best
  53.1), R-P3 MET, R-P4 MET, R-P5 MET. Restore verified; evidence 38 artifacts clean.
  Story status: F6 implemented, **awaiting assembled-feature quality review (F6-Q)**.
- Dispatch F6-Q: quality_session, action=ASSEMBLED-FEATURE review of rev-2 as delivered
  (parity table vs artifacts, tools/check attribution incl. the settings-register scope
  call, scorecard honesty, shipped config state, production safety, cross-story
  integration: adopted envs together, closed switches absent, continuity current),
  state=running, child session ses_d90e2b8b5ffeju7oaaNazg3CZR (observation only).
- F6-Q RESULT (2026-12-13): **NEEDS_CHANGES -> RESOLVED by orchestrator doc-fixes;
  feature itself PASS at integration level, deliverable.** All 8 criteria verified:
  config-vs-adopted-evidence PASS (every env maps to an adopted measurement; closed
  switches absent; engine log proves refine/loan/2,106 slots fired); parity table PASS
  (all numbers recomputed from raw JSONs; 3060 reference re-derived p50 65.4/p90 70.5;
  run-best 53.1 vs session 49.8 never blended); scorecard backed; tools/check attribution
  PASS (7 env names genuinely absent from settings-register.json; 11 pre-existing
  failures unreachable by engine/sycl diff; py-serve environmental explanation holds);
  default-path safety PASS (6 files +632/-11, every hunk attributable, shipping
  <false,false>, golden byte-identical x2 on final binary by reviewer); production PASS
  live-checked (3060 mtimes pre-rev-2, :8080 health OK, secret sweep clean all 8 dirs);
  continuity PASS after fixes; cross-story arithmetic PASS (1,740+253-104+220~2,109 vs
  2,106 drift-documented). F6Q-1 (blocking): HANDOFF:100 still carried the FALSE
  "> the whole pool" inequality -> replaced with corrected F5bQ-1 sentence. F6Q-2:
  stale F5b/F6 story statuses -> updated. Grep confirms the forbidden inequality now
  appears ONLY inside explicit correction statements. REVIEWER DELIVERY ANSWERS:
  (a) honest-ceiling framing FULLY BACKED, defensible as the run's final word; (b) open
  items: settings-register registration at shipping commit (only red rev-2-caused check),
  tail-kernel story (only multi-ms lever), multi-card todo a46951b7, strata_control gate
  (D1), --pcie-mode dma never run, commit the gated diff when user wants.
  **REV 2 COMPLETE: F1-F6 all implemented + quality-approved. Replanning 0/2; code
  failures 0; infra retries: F5 dispatch 1, F5b returns 3 (all recovered, zero work
  lost).** Stage: complete.
- SHIP (2026-12-13, user request "commit and push to my fork, no PRs or issues"):
  FOUR commits on `7db50583b` -> pushed to `sheigl/Strata` branch `sycl-rev2`
  (069d2f6e1, verified by ls-remote). (1) engine/sycl 6 files +632/-11; (2) settings
  register: 7 gated SYCL names (opt-in: EMB_HOSTMAP, LATE_PRICE; research: ADAPT_FETCH
  +_MIN/_MARGIN, PCIE_BALANCE, WINDOW_STATS) + docs/SETTINGS.md + bench index (stale by
  3 files/8 folders -> docs step green, `--only docs` 7/0, register test 17 passed);
  (3) 15 SYCL evidence dirs + 9 RTX-3060 reference dirs (index consistency requires
  them); (4) HANDOFF + plan. Excluded on purpose: `engine/third_party/sycl-tla` (166 MB
  vendored checkout) and `terminal/strata-qwen4-35b-a3b-ud-q6_k_xl.json.bak`. SECURITY:
  one pre-publication leak found in docs/bench-results/2026-12-11-sycl-b580-final/
  e1-env.txt (a rev-1 full shell env dump: HF_TOKEN, LITELLM_API_KEY, OPENCODE_PASSWORD,
  OPENCODE_SERVER_PASSWORD, OPENCHAMBER_AGENT_TOOL_TOKEN) -> all credentials/keys/
  agent-socket values [REDACTED] with a header note BEFORE the commit; rescan of the
  whole commit set = 0 raw key shapes (OPENCHAMBER_INJECTED_ENV lists names only).
  User told to consider rotating those keys. Branch base is 4 commits behind upstream
  main 68d642db (ancestor verified) - rebase is a user call. py-tools full step NOT
  re-run after the register fix (interrupted on request); the affected test passes.

**FOLLOW-UP (user request 2026-12-13, after rev 2 shipped): "can we benchmark streaming
  from the ssd?"** The B580 config sets `--ple-io mmap` (page cache); the engine's DEFAULT is
  `--ple-io direct` ("unbuffered SSD random reads", generate.cpp:877/1904) and `ram` loads the
  21.8 GB table whole. Through llama-swap warm this session: 38-39 tok/s on cards 0 and 1 vs
  48-53 in the dedicated runs, with MemAvailable 15.6 GB against a ~43.7 GB working set and
  32.8 GB read from disk - i.e. even one instance is RAM-starved, so direct-vs-mmap is the
  measurement that explains it. Dispatching story F7 (SSD streaming bench, NO code change,
  three arms direct/mmap/ram-if-RAM-allows, same card + prompt, plus raw dd --direct
  throughput for the ceiling), evidence docs/bench-results/2026-12-13-sycl-b580-ssd-streaming/,
  state=running, child session ses_d90934708ffe3kp0weQ901Y1zc (observation only).
- F7 RESULT (2026-12-13): **COMPLETE**. mmap 34.7 vs **direct 36.4 tok/s** (+4.9% in this
  session); 10-request warm medians 43.2 vs **45.9** (+6.3%); cold request equal (22.4 vs
  22.1). Arms ran back to back, not interleaved; the direct arm started with 15 GB of model
  cache freed (`direct-server.log:6`), a sign that favours direct, so the answer stands.
  **PREMISE CORRECTED - orchestrator's PLE-thrash explanation REFUTED**: the page cache
  never held the PLE table (fincore 0.03->0.17 GiB of 20.27 GiB after 10 mmap requests; PLE
  0.00 in direct). Reads fall from 2.27 GB to 0.05-0.16 GB over 10 requests (direct 2.53 ->
  0.04-0.09 GB) while rchar stays 3.2-4.5 GB, so host memory serves them; attributing that
  to the EXPERT GGUF is INFERRED,
  not traced (no per-file tracer) - trunk40 shows 8-9.5 GiB during the curves and 13.23 GiB
  in the post-bench fincore (`fincore-after-direct.txt`, 08:09:40). `direct` is therefore
  equal-or-better AND keeps 20 GB out of RAM. Drive EDILOCA ES106 SATA: 340-350 MB/s
  sequential, 388 MB/s in 2.58 MB random reads; 4K IOPS 4,581/24,102 (C helper, 1/32
  threads; Python probe 3.4x lower, blocking reads under the GIL). PLE direct's one-token
  DESIGN cost is 64 KiB (~3.0 MB/s at 46 tok/s; IOPS ceiling 1,506 tok/s); measured traffic
  was 85-137 MB/s on the cold requests and 4.3-16.6 MB/s warm, so **SSD is not the decode
  limit**. Experts at 63-67 misses/token x 2.58 MB = 163-173 MB/token -> **2.2-2.4 tok/s at
  388 MB/s**: no SATA SSD and not this drive can serve that, though a ~7-8 GB/s NVMe (what
  46 tok/s would need) is NOT excluded; the 19.35 GiB pinned mirror is mandatory. No stall
  report in any log (weaker than "no drive wait": `disk_wait_threads()` runs only inside
  `stall_report`, generate.cpp:1385/:1452); direct req 2 peaked at 1 thread in D, the warm
  curve up to 8 at req 9. `ram` arm NOT RUN (MemAvailable 15.8 GiB < 25 needed). Restore
  verified (3060 "OK" :8080, 74.2 tok/s), docs check PASS, no engine/config diff. Story
  status: awaiting-quality (F7-Q dispatched, ses_d90720a1dffe4kCFg9FYd7DoNo).
- F7-Q RESULT (2026-12-13): **NEEDS_CHANGES -> 9 doc findings, fix pass dispatched.** All
  headline numbers REPRODUCED (34.7/36.4, medians 43.2/45.9, misses 63.1/67.0, 163/173
  MB/token -> 2.38/2.24 tok/s at 388 MB/s, fincore PLE 0.17/0.00 GiB, MemAvailable
  15.76/15.61). Two answers HOLD: `--ple-io direct` is a free win here (equal cold 22.4
  vs 22.1, slightly faster warm, table out of page cache); expert streaming from THIS SATA
  drive caps at ~2.2-2.4 tok/s. BLOCKING: F7-01 the 48-53 explanation is asserted with a
  wrong freed-cache number (artifacts say 13/10/15 GB) and is unsupported - F7's
  own curve ran at LOWER MemAvailable than the llama-swap session yet was FASTER -> the
  gap must be stated as NOT ESTABLISHED (candidates: expert-file page-cache state, VRAM
  hit-rate 77.9->85.8%). F7-02 "no SSD can serve" -> scope to SATA/this drive (46 tok/s
  would need ~7.5-8 GB/s, which NVMe approaches). F7-03 4K IOPS quoted from an unnamed C
  test while a listed artifact (Python) disagrees 3.4x. F7-04 arms sequential not
  interleaved, direct arm began with 15 GB cache freed - disclose. F7-05 warm-gain
  evidence (trunk40 cached FALLING) undercuts the cited cause -> cite rchar/read_bytes
  collapse, label attribution inferred. F7-06 64 KiB/token is a design bound vs measured
  85-101 MB/s (headroom ~3.8x not 130x). F7-07/08/09 low nits (13.23 GiB fincore moment,
  340-350 sequential vs 388 random, "no stall report" wording). Fix pass dispatched to
  ses_d90629371ffenxFtkslhdtpNzs; then fresh F7-Q re-review of the changed text only.

**F8 (user request 2026-12-13: "please add vision on cpu"): vision on the B580 configs,
  encoder on CPU.** Facts: the 3060 config has a `vision` section (component `strata-vision`
  0.1.74 CUDA build, `gpu: false`, 8 threads, `mmproj-BF16.gguf`, model trunk40) + `--vision`;
  the three B580 configs have neither; `engine/sycl` has NO vision helper target and
  `build-sycl-q4lite/` no `strata-vision`, though the engine parses `--vision`
  (generate.cpp:2196). Candidate path: reuse the component helper CPU-only (config choice,
  no code change) and verify with a real image round-trip against the 3060 baseline, measure
  the cost (encoder CPU, slots must not shrink, text path unchanged), and only then set
  `in: [text, image]` on qwen4-b580-0/1/2. Dispatched to ses_d8ff07367ffeCNXzsCfYmpmIle;
  evidence docs/bench-results/2026-12-13-sycl-b580-vision-cpu/.
- F8 RESULT (2026-12-13): **COMPLETE, CPU encoder WORKS on the SYCL box**. Engine log:
  `strata-vision: own tower (qwen3vl_merger, 27 layers, width 1152) loaded in 0.7 s, on the
  CPU, 8 threads`; the encoder process has no --gpu (gpu:false -> CUDA never initialised); the
  live identical process (the 3060 config's) idles at 1 thread, ~1.07 GB RSS
  (artifacts/encoder-3060-proc.txt). Same image+question as the 3060 baseline: the B580 returns
  nearly the same strings, with one SHARED misread (both engines read the fixture's port 8095
  as 8085) and more verifiable detail (G0 2/2 G1 2/2 G2 2/2 **G3 0/2**, r08-r11,
  15.0s/2.0s/1.234s); the proxy answer adds r12 and a 5-of-6 tab enumeration. COST: image
  prompt 326 tok at 195.4/164.2 tok/s vs 38-tok text at 37.1 (+~644 ms for 288 image tokens);
  encoder 10.6 s CPU ~1.4 s wall per UNIQUE picture (raw /proc capture not archived), 0 on
  repeats BY CODE (content cache, server.py:3777); slots 2428 vs 2429 and free VRAM 685-697 MiB
  across the two vision runs vs 697-698 without the image (one slot, 0.04%; the 12 MiB is NOT
  isolated and one vision run matched 697 exactly; no VRAM instrument). Text path unchanged (38
  prompt tokens both, no encoder step). Configs: identical vision block byte-for-byte in all
  three B580 configs (the 3060's copied verbatim) + --vision in args/args_written; llama-swap
  `in:[text,image]` on exactly the three entries, backup
  config.yaml.bak-vision-20261213-105033, /v1/models reports it. Restore verified (3060
  "RESTORED" 77.1 tok/s; image 200), docs 7/7. UNVERIFIED: 1 of 3 cards measured with vision
  (configs proven byte-identical, so the path is card-independent by inspection), one unique
  image (10.6 s scales with size), the picture is a layout fixture with illustrative values
  (docs/TERMINAL.md:268), "cold expert cache" is an interpretation (hit rates 71.4/78.7/70.8;
  the 3060's 64.8 only in a later restore run), no sysfs VRAM counter, 3060 encoder CPU not
  measured. Awaiting F8-Q (dispatched ses_d8fde45f1ffeCusQBVeJjZhQRS).
- F8-Q RESULT (2026-12-13): **NEEDS_CHANGES -> 7 doc/evidence findings, fix pass dispatched.**
  CONFIRMED GOOD: no-CUDA is ESTABLISHED in code (server.py:3405-3412 appends --gpu only when
  vision.gpu is truthy; vision/strata_vision.cpp:96-106 sets CUDA_VISIBLE_DEVICES=-1 on the CPU
  path before the runtime is reached; own_reader.cpp builds VitGpu only under o.gpu; no
  compute-app in nvidia-smi with libcuda mapped); the richer B580 answer is REAL (pixel/OCR
  check confirms G0-G3 rows, 12.0/24.0G, 50-53%, 60-63 C, 200-203 W, r08-r11, wait 15.0/2.0,
  1.234 s); cost arithmetic recomputed (643.6 ms for 288 image tokens); configs byte-identical
  across all four; llama-swap edit exactly the 3 entries; hygiene/restore clean. BLOCKING FIXES:
  F8-Q1 VRAM attribution contradicted by the second vision run (2428/697, same as no-vision;
  12 MiB not isolated; no mrope causation); F8-Q2 encoder CPU/wall numbers unarchived (label or
  capture; "0 on repeats" is code at server.py:3777, not measurement); F8-Q3 the 10:54 proxy
  run's log slice missing (153.0/19.2/112.6 s live only); F8-Q4 "reads it correctly" overstated
  - fixture port is 8095, BOTH engines read 8085 (shared misread), proxy answer also invents r12
  and a 6th tab; F8-Q5 HANDOFF+plan say "G0-G3 2/2, r08-r12" but truth is **G3 0/2, r08-r11**;
  F8-Q6 288 not 300 image tokens, md5 not reproducible, threads-from-log not /proc (1 idle,
  ~1.07 GB); F8-Q7 limits (1 of 3 cards measured, layout fixture with illustrative values per
  docs/TERMINAL.md:268, "cold expert cache" an interpretation, hit rates 71.4/78.7/70.8).
  Fix pass ses_d8fd266acffel1Gymz112MvgM4; then F8 re-review.
- F8 fix pass DONE (ses_d8fd266acffel1Gymz112MvgM4): all 7 findings applied; artifacts added
  `engine-intel-1-vision-run2.log` (live log slice: 697 MiB and 153.0/19.2 lines) and
  `encoder-3060-proc.txt` (labelled as the 3060's encoder, not the B580 arm's). Unarchived
  numbers (10.6 s encoder CPU, 112.6 s proxy wall) labelled as such. docs 7/7, index ok,
  engine/serve diff empty. HANDOFF+plan corrected to **G3 0/2, r08-r11**.
- F7 fix pass also DONE: "14 GB" gone from the F7 claim (the phrase survives only in unrelated
  logs and prose elsewhere), band gap now "cause not established"
  (F6 median 47.5 vs F7 plateau 45.9) with candidates only.
- COMBINED re-review dispatched (both doc-fix sets): quality_session
  ses_d8fcb8943ffevlDVd638gtjGr4 — verifies every finding landed, cross-file consistency,
  new artifacts real, docs/index green, no code/config drift. Then: commit the two evidence
  dirs + HANDOFF/plan, and report.
- COMBINED RE-REVIEW RESULT (2026-12-13): **F7 PASS, F8 PASS**. All nine F7 findings and all
  seven F8 findings verified landed with line pointers; both new F8 artifacts genuine
  (`engine-intel-1-vision-run2.log` byte-identical to source lines 66-119, 697 MiB at :39,
  153.0/19.2 at :51; `encoder-3060-proc.txt` correctly labelled as the 3060's process);
  docs 7/7, index ok, engine/serve diff empty, secrets clean, cross-file numbers agree.
  Six LOW polish items (warm-band 4.3-16.6 MB/s wording, 2.8-3.2x headroom, GiB/GB, F8
  "answer above" -> proxy artifact name, "one tracked edit" -> index + continuity, and
  plan:859 "gone repo-wide" -> scoped) FIXED by the orchestrator; docs re-run green.
- COMMITTED + PUSHED (2026-12-13): `6352bc5fd` on fork `sycl-rev2` (F7 + F8 evidence dirs,
  bench index, HANDOFF, plan). Local-only by design (gitignored): `terminal/run-*.sh`
  (incl. the new run-qwen4-q6-intel.sh with STRATA_ALLOWED_HOSTS), `terminal/strata-*.json`,
  and llama-swap's own config. `engine/third_party/sycl-tla` and the 3060 config .bak stay
  untracked. Run state: rev 2 + F7 + F8 delivered and reviewed; open decisions for the user:
  switch the three B580 configs to `--ple-io direct` (one word each, equal-or-better and
  keeps 20 GB out of page cache), the tail-kernel story, multi-card split, rebase sycl-rev2
  onto upstream main, rotate HF/LiteLLM keys.
- F8 FIX (2026-12-13, ses_d8fd266acffel1Gymz112MvgM4): 7 doc/evidence findings applied, no
  code/config touched (`git diff engine/ terminal/serve/` empty). README: Q1 VRAM attribution
  (2428 vs 2429 slots; 685-697 vs 697-698 MiB free, not isolated, no mrope cause), Q2 encoder
  numbers labeled measured-this-session with the raw capture unarchived, Q3 proxy run's log
  slice archived, Q4 shared 8095->8085 misread + proxy r12/tab errors, Q6 288 image tokens and
  thread/RSS attribution, Q7 limits (1 of 3 cards, layout fixture, interpretation). New
  artifacts: `artifacts/engine-intel-1-vision-run2.log` (live log 66-119),
  `artifacts/encoder-3060-proc.txt` (labeled 3060 process, not the B580 arm). HANDOFF and the
  F8 lines above corrected to G3 0/2, r08-r11. Checks: docs 7/7, bench index `--check` ok.
  Awaiting F8 re-review.

### F8 progress (ses_d8ff07367ffeCNXzsCfYmpmIle, 2026-12-13) — implemented; F8-Q fixed, awaiting re-review

- [x] 3060 baseline through llama-swap (:8080, `qwen4-q6`): image read with the same
      one-digit port misread as the B580 (8095 read as 8085), 326 prompt tokens, 31.8 tok/s
      decode.
- [x] Card 1 (`strata-qwen4-q6-intel-1.json`): 3060's `vision` block verbatim + `--vision`;
      launched on :8111 → **works**. Encoder's own line: `strata-vision: own tower
      (qwen3vl_merger, 27 layers, width 1152) loaded in 0.7 s, on the CPU, 8 threads`; the
      CUDA-linked component runs CPU-only because `gpu: false` adds no `--gpu`.
- [x] Answers: both engines read nearly the same strings (one shared 8095→8085 misread); the
      direct answer has G3 0/2 and r08–r11, the proxy answer adds r12 and a 5-of-6 tab
      enumeration; a second image question: "four GPU sensors, 60–63 C".
- [x] Cost: cold image prefill 195.4 / 164.2 tok/s (326–328 tok) vs 37.1 tok/s text (38 tok,
      +~644 ms for 288 image tokens); decode 32.7–36.1 tok/s (first requests after a load 18.2
      and 19.2, interpreted as a cold expert cache; hit rates 71.4/78.7/70.8); encoder 10.6 s
      CPU ≈ 1.4 s wall per unique image (raw /proc capture not archived), 0 for repeats by code
      (content cache, `server.py:3777`); **2428 vs 2429 slots, free VRAM 685–697 MiB across the
      two vision runs vs 697–698 without** (one slot, 0.04%; the 12 MiB is not isolated and one
      vision run matched 697; no VRAM instrument).
- [x] Text path: same answer class as the 3060, 38 prompt tokens both, no encoder step.
- [x] Cards 0 and 2 got the identical block (byte-for-byte); llama-swap
      `qwen4-b580-0/1/2` now `in: [text, image]` (backup `config.yaml.bak-vision-20261213-105033`),
      `/v1/models` reports `input_modalities: ["text","image"]` for all three, and an image through
      the proxy (`"model": "qwen4-b580-1"`) returned HTTP 200 with the description right apart from
      r12 and the tab names; 112.6 s client wall (load + encode + 397 tokens), not archived.
- [x] Restore: llama-swap active, `qwen4-q6` loaded and answering on :8080, :8111 free, no SYCL
      engine or `strata-vision` left; `engine_backend` untouched; evidence index regenerated
      (`tools/bench_results_index.py --check` ok).
- [x] F8-Q fix pass (ses_d8fd266acffel1Gymz112MvgM4): README/HANDOFF/plan corrected (Q1-Q7);
      artifacts added `engine-intel-1-vision-run2.log` (live log 66-119, the 10:54 proxy run)
      and `encoder-3060-proc.txt` (labeled 3060 process). Docs check 7/7, bench index `--check`
      ok; `git diff engine/ terminal/serve/` empty.
- [ ] Independent quality review of the evidence and config edits.

HANDOFF (F8): config-only change, no engine/server/doc code touched (`git diff engine/
terminal/serve/` empty; tracked doc edits are the generated `docs/bench-results/README.md`
index entry and the continuity files). CPU vision works on the SYCL engine and costs at most
one expert slot on the GPU (2428 vs 2429; free VRAM 685-697 MiB across the two vision runs vs
697-698 without, so the 12 MiB is not isolated and no mrope cause is claimed; no VRAM
instrument); its cost is host CPU (~10.6 s per unique picture at 8 threads, raw /proc capture
not archived), absorbed inside the request. Left unmeasured: 1 of 3 cards (cards 0 and 2 only
inspection on a byte-identical config block); one unique image; the picture is a layout
fixture with illustrative values; no sysfs VRAM counter exists for the B580, so the slot count
and the engine's own free-VRAM line are the evidence. Next: F8 re-review, then the user-facing
note that vision is on for all three B580 entries.
- F7 FIX PASS (2026-12-13, ses_d90629371ffenxFtkslhdtpNzs): doc-only; all 9 findings applied
  to the evidence README, the F7 result line above and HANDOFF. F7-01 cause stated as NOT
  ESTABLISHED (candidates: expert-file page-cache state, VRAM hit-rate 77.9->85.8%) and the
  freed-cache figure corrected to 13/10/15 GB; F7-02 scoped to SATA/this drive + ~7-8 GB/s
  NVMe not excluded; F7-03 C helper `raw4k.c` named (threads ~ queue depth) + Python probe
  understatement explained;
  F7-04 back-to-back/non-interleaved + 15 GB direct-arm cache disclosure; F7-05 warm-gain
  evidence switched to the rchar/read_bytes collapse, attribution labelled inferred; F7-06
  64 KiB labelled one-token design bound + measured 2.3-2.9 MB/token; F7-07
  `fincore-after-direct.txt` 13.23 GiB labelled post-bench + 8-9.5 = curve values; F7-08
  340-350 sequential vs 388 random separated; F7-09 "no stall report" wording. No code,
  config or measurement change. Status: awaiting fresh F7-Q re-review of the changed text.
- Stage note (rev 1 history): **re-planning (rev 2)** — user rejected delivery 2026-12-12: "the b580 needs to be on
  par with the 3060… that means context and speed. It's still half as fast." New hard
  requirements: ~73 tok/s decode AND 256K context on the single B580. Rev 1 delivered
  33.3/1,034.4/32K with all config-level levers closed; parity now requires porting the CUDA
  engine's decode-path and KV/context mechanisms into engine/sycl. Approval for rev 2 pending.
  Rev 1 history below stands. Story A1 detail: **complete + quality PASS**
  (ses_d97ec4568ffetmk3Vo7S4n89WG; review ses_d979711c8ffe1XuXEiGkvT6M34; fastest-correct
  mode NO_HOST=0 + stream-experts + MTP, 33.8 tok/s decode, 1,025.8 tok/s prompt, golden
  PASS; NO_HOST=1 corrupts long answers even with the documented pairing — port defect).
  Findings: A1-F1/A1-F2 (README wording) fixed by orchestrator; A1-F3 reconciled in R3
  (baseline re-based to 1,025.8). Story B1: **complete + quality PASS** (evidence
  docs/bench-results/2026-12-11-sycl-b580-trace/; steady window 70.6 ms = GPU wait 28.3 + CPU
  pool 26.2 serialized, no launches in steady windows; #1 fix = overlap pool with doorbell wait).
  Story B2: **complete + quality PASS** — 20% bar NOT met (stepped best 27.9 tok/s
  vs serial 32.1–33.8; segment submit/drain overhead > overlap gain). One fix kept: stepped
  join barrier `!g_stepped` (sycl/core/verify.cpp:1961) — stepped now captures on Battlemage;
  reviewer confirmed ship-safe (inert unless STEPPED=1; removes a barrier on a never-recorded
  event). Default mode adopted, config unchanged. Findings B2-F1/F2 (README wording) fixed by
  orchestrator; B2-F3 accepted (pool counters offline-only). Evidence:
  docs/bench-results/2026-12-11-sycl-b580-overlap/. Story B3: **complete + quality PASS** —
  `STRATA_L3_PF` wiring (sycl/generate.cpp +77; SYCL expert_source fork +10, race-safe
  `blob_at`); A/B +4.3% decode (33.7 vs 32.3, inside spread; window net flat: CPU −3.6 ms
  cancelled by GPU-wait +3.3 ms) — below 10% bar, NOT adopted; code stays behind the strict
  gate, reviewer-confirmed ship-safe (inert when unset). Finding B3-N1 (README reason #2
  wording) fixed by orchestrator. Evidence: docs/bench-results/2026-12-11-sycl-b580-prefetch/.
  Pool-side levers now closed with data: pool is compute-bound; overlap (B2) loses,
  prefetch (B3) cancels. C1: **complete + quality PASS** (nothing adopted — TLA attention
  inert for the 16-head
  model, expert-GU unbuildable + Q6_K out of scope). D1: **complete + quality PASS**
  — verdict MTP safe on B580 + 0.1.78: golden PASS both arms (G1-G3 byte-identical to the 3060),
  deterministic long prompts exact and byte-identical ON vs OFF, zero garbage at 76% acceptance;
  free-form deltas reproduce with MTP off (engine nondeterminism, not MTP); decode 32.0 vs 29.3
  (+9.2%), prompt 1,031.4 vs 1,055.8 (922 vs 1,320 slots); Arc blanket refusal stale for this
  card+engine (gate-narrowing = orchestrator call); config stays MTP ON. Evidence:
  docs/bench-results/2026-12-11-sycl-b580-mtp/. E1: **complete + quality PASS (assembled-
  feature review)** —
  combined config (A1 mode + MTP ON, switches off) measured fresh: golden PASS (G1-G3
  byte-identical), decode 33.3 (46% of 3060), prompt 1,034.4 (above R3 floor), tool round-trip
  PASS; no band shifted; no code changed. Evidence: docs/bench-results/2026-12-11-sycl-b580-final/.
  RUN DELIVERED: all stories complete + PASSed; Q-FINAL PASS (0 blocking; F-F1/F-F2 status
  staleness fixed by orchestrator; F-F3 switch-combination caution recorded in HANDOFF).
- Dispatch A1: implement_session, action=implement Story A1, state=complete
  (ses_d97ec4568ffetmk3Vo7S4n89WG; COMPLETE, evidence docs/bench-results/2026-12-11-sycl-b580-baseline/).
- Dispatch Q-A1: quality_session, action=initial story review of A1, state=complete
  (ses_d979711c8ffe1XuXEiGkvT6M34; PASS, 3 non-blocking findings, all resolved).
- Dispatch B1: implement_session, action=implement Story B1 (workload-trace breakdown),
  state=complete, child session ses_d9783e154ffenwGyujjjt4oSgW (COMPLETE, evidence
  docs/bench-results/2026-12-11-sycl-b580-trace/; build + 3060 restored).
- Dispatch Q-B1: quality_session, action=initial story review of B1, state=complete
  (ses_d9723c96effeeJwmWlECLH4QtT; PASS, 4 non-blocking findings B1-F1..F4 — all fixed by
  orchestrator in the trace README; process note kept: future stories keep engine stage
  lines in the results dir). Story B2 rewritten to the overlap fix per B1's ranking;
  Story B3 (prefetch_next) added as conditional. 
- Dispatch B2: implement_session, action=implement Story B2 (pool-vs-doorbell overlap:
  STEPPED/PIPE experiment, code only if <20%), state=complete,
  child session ses_d970fab3dffecPYgh9chZTOk2X. Verdict: 20% bar NOT met — stepped
  overlap loses 13% on BMG (pool 27.3->18.4 but GPU wait 29.5->47.1; 81 segment
  submits/drains per window). Default serial mode stays adopted, config unchanged.
  KEPT: one-condition fix verify.cpp:1961 (+!g_stepped) — stepped mode never captured a
  graph on Battlemage before (real port defect; Alchemist tolerated the bad dependency).
  Evidence: docs/bench-results/2026-12-11-sycl-b580-overlap/. Pool read/compute split
  NOT obtainable in serve mode (counters print only on offline --generate) — B3 decision
  input. Default re-verified on rebuilt binary: golden PASS, decode 32.1 (A1 band),
  prompt 1,016.3 (within spread).
- Dispatch Q-B2: quality_session, action=initial story review of B2 (fix + measurements),
  state=complete (ses_d96d162f7ffeQWzJcY3xrSpuhE; PASS — fix ship-safe, evidence verified,
  3 non-blocking findings resolved/accepted).
- Dispatch B3: implement_session, action=implement Story B3 (wire ExpertPool::prefetch_next
  into SYCL drive_pool_multi behind STRATA_L3_PF, default off; offline read/compute split
  best-effort first; adopt if >=10% decode), state=complete,
  child session ses_d96bd66d9ffe0S2P0lMG2iAqNq. Result: +4.3% decode (33.7 vs 32.3, inside
  within-arm spread) — BELOW the 10% bar, NOT adopted; config unchanged; code stays behind
  the strict env gate (CUDA's auto-default deliberately not ported — would flip ON for this
  card). Why small: host tier is a warm pinned mirror (RAM not disk) and the remaining pool
  time is VNNI compute — the pool is compute-bound, so pool-side levers are exhausted
  (B2 overlap loses, B3 prefetch marginal). Diff: sycl/generate.cpp +77, sycl expert_source
  +10 (blob_at port, race-safe), verify.cpp +7 (B2 fix). Golden PASS both arms; default
  re-verified in band. Evidence: docs/bench-results/2026-12-11-sycl-b580-prefetch/.
- Dispatch Q-B3: quality_session, action=initial story review of B3 (wiring + A/B),
  state=complete (ses_d968c2e38ffeTTyA2TuzQ2MzhL; PASS — gate strict, guards fail-safe,
  wiring mirrors CUDA, blob_at race claim verified, evidence cross-checked, switch-off code
  ship-safe; 1 non-blocking nuance B3-N1 fixed by orchestrator in README).
- Dispatch C1: implement_session, action=implement Story C1 (rebuild with sycl-tla, measure
  TLA attention/expert-GU, document Q6_K eligibility), state=complete,
  child session ses_d967e57c3ffer3shVQDIs3tRIp. Result: rebuild clean (exit 0); TLA attention
  compiled in but INERT — kernel needs 24 heads, model ships 16 (gate declines, zero TLA log
  lines with the switch on); expert-GU unbuildable with this checkout (missing legacy MMA
  headers, forced-ON = CMakeLists.txt:509 error) and Q6_K/256-expert out of scope for the
  paired window (needs Q2_0 down + IQ2_*/type-29 gu + 512 experts). On/off: golden PASS both,
  decode 30.2 vs 33.8, prompt 1,034.4 vs 1,025.3 — noise in band; NOT adopted, config
  unchanged; default re-verified 33.8 / 1,025.3 (top of band). Evidence:
  docs/bench-results/2026-12-11-sycl-b580-tla/.
  Mid-story (2026-12-12): reconfigure clean — TLA attention ON, expert-GU AUTO-OFF (2 required
  headers never existed in sycl-tla history; forced ON hits documented CMakeLists.txt:509
  fatal). Q6_K/256-expert Qwen4 ineligible for paired window regardless (needs Q2_0 down +
  IQ2_*/type-29 gate/up + 512 experts). TLA attention compiled in, but kernel hard-requires
  24 query heads; model ships head_count=16 -> runtime gate declines, switch predicted inert;
  on/off benchmark will confirm empirically. Build 334/365 edges at report time.
  RESULT: complete — both TLA paths ineligible for this model (attention: kernel needs 24
  query heads, model ships 16 -> runtime gate declines, switch inert, zero TLA lines in the
  on-arm log; expert-GU: headers never existed in sycl-tla + Q6_K/256-expert fails the
  paired-window layout). A/B: TLA on 30.2/1,034.4 vs default 33.8/1,025.3 — deltas are
  session noise (switch inert), default at top of both bands = no rebuild regression. NOT
  adopted, config unchanged. Evidence: docs/bench-results/2026-12-11-sycl-b580-tla/.
- Dispatch Q-C1: quality_session, action=initial story review of C1 (eligibility audit +
  A/B + no-regression claim), state=complete (ses_d964b1bc2ffe7fRcxE41W0qW2S; PASS — code
  audit verified line-by-line incl. independent GGUF metadata parse (head_count=16,
  expert_count=256), 217 symbols confirmed via nm, goldens re-run, no-regression logic
  sound; 3 non-blocking findings: C1-F1/F3 README wording fixed by orchestrator, C1-F2
  process note adopted — future stories dump the server env at launch).
- Dispatch D1: implement_session, action=implement Story D1 (MTP correctness + gain on
  B580: golden vs 3060 in MTP-on mode, long-generation divergence check, MTP on/off
  decode A/B, documented verdict), state=complete,
  child session ses_d963bad36ffexwMvwkbdjfdxqv. VERDICT: MTP safe on B580 with engine
  0.1.78 — the Arc refusal claim did not reproduce: golden PASS both arms (G1-G3
  byte-identical to 3060); 5/5 exactness-gated long prompts exact AND byte-identical
  ON vs OFF; free-form ON-vs-OFF diffs shown to be run-to-run nondeterminism by an
  OFF-vs-OFF control (d1-repeat-off.json). Decode 32.0 ON vs 29.3 OFF (+9.2%); prompt
  1,031.4 vs 1,055.8 (draft head costs 398 cache slots). Config left MTP ON. Scope
  limit: GATE-INTEL origin (B70/Windows/older engine) not re-tested; narrowing the
  strata_control gate is an orchestrator call (deferred — outside approved engine/sycl
  scope). Evidence: docs/bench-results/2026-12-11-sycl-b580-mtp/.
- Dispatch Q-D1: quality_session, action=initial story review of D1 (verdict logic +
  evidence), state=complete (ses_d96262ae9ffeoMoS1BY7lAR27s; PASS — verdict endorsed as
  written incl. scope limits; control independently re-derived (same server, greedy
  near-tie prefix-divergence signature, 260/260 ON-arm acceptance); exactness gates
  re-checked independently; 4 non-blocking findings: D1-F1/F2/F4 wording fixed by
  orchestrator in README+HANDOFF, D1-F3 process note (archive harness/params) adopted
  for E1).
- Dispatch E1: implement_session, action=integration-verification story (final combined
  config = A1 mode + MTP ON, all unadopted switches off; fresh golden+decode+prompt vs
  the 3060 table; parity summary README tying A1/B1/B2/B3/C1/D1; no code changes),
  state=complete, child session ses_d961a3f78ffeEyY7xIZw4KrQFi. Result: combined config
  verified fresh — golden G1-G5 PASS (G1-G3 byte-identical to the 3060), decode best 33.3
  tok/s (46% of the 3060's ~73; acceptance 76% segment), prompt best-of-4 1,034.4 (65-68%
  of 1,520-1,600; above R3 floor), agent tool round-trip PASS; env dump proves no
  STEPPED/L3_PF/TLA switches; no band shifted; no code changed. Parity summary:
  docs/bench-results/2026-12-11-sycl-b580-final/. Restore DONE: 8111 stopped, 3060
  reloaded and answered, engine_backend still cuda.
- Dispatch Q-FINAL: quality_session, action=assembled-feature review (whole run: combined
  config correctness, cross-story consistency of the kept-diff integration, production +
  continuity state), state=complete (ses_d960ac24effedd4tcOAMMJItjb; PASS — delivery claim
  supportable as written; 4-file diff safe to ship (coexistence traced at code level, no shared
  state, both default-off); run complete. 3 non-blocking findings: F-F1/F-F2 status staleness
  fixed by orchestrator in plan+HANDOFF; F-F3 switch-combination caution recorded in HANDOFF
  Measured facts. R2's >=50 tok/s milestone honestly reported as not met (33.3).)
- Dispatch MAP-KV: explore (read-only mapper), action=map CUDA 256K KV/context + VRAM-budget
  mechanisms vs the SYCL port (kv int8/kv-resident/hybrid KV wiring, draft-head 7 MiB vs
  968 MiB, expert-slot budget 2466 vs 922, pcie-frac/PcieAuto/ADAPT_FETCH), state=complete
  (ses_d956cd151ffezoBZNDE4xZWjHV). KEY FINDINGS: (1) 256K is ALREADY BUILT in the port —
  full KV streaming (--kv-resident, hybrid pinned-host pools via sycl::malloc_host USM,
  in-graph resolve, kv_stream_parity.cpp bitwise test; Arc B70 validated 256K int8 at
  55.9 tok/s, docs/INTEL.md:185-196) — intel config just never enables it; at 256K the
  prompt-loan rule (sycl generate.cpp:2601 no_prefill_borrow = max_context <= 32768) flips
  to borrowing, returning ~1712 MiB ~= +700 expert slots. (2) CORRECTION to earlier read:
  draft head is NOT a 960 MiB gap — CUDA also loads a 926 MiB draft layer (mtp.cpp:899);
  the "+7 MiB" was the bind term only. (3) 922 vs 2466 slots = VRAM budget: owned-prefill
  pricing 1712 MiB (loan off at <=32K), embedding-in-VRAM 515 MiB (sycl native_head.cpp:210
  vs CUDA host-mapped default), reserve 1536 (provenance UNKNOWN; documented Intel rule
  1024/2048) vs 512, missing late-alloc 256 MiB term. (4) Missing port mechanisms:
  STRATA_ADAPT_FETCH usage-re-ranked miss admission (CUDA default <=16 GiB; SYCL takes
  misses in routing order), kv_stream_resolve_groups batch fast path, #4870 mid-coverage
  adaptive defaults, PcieAuto opt-in unset. (5) RISK: sycl::malloc_host zero-copy reads
  inside captured Level-Zero graphs unverified on B580+q4_lite (B70 evidence only) —
  kv_stream_parity test must run on B580 first. (6) Vicious cycle confirmed: 922 slots <
  min_slots for loan -> own prefill buffers -> 1712 MiB priced -> smaller cache.
- Dispatch MAP-DECODE: explore (read-only mapper), action=quantify coverage lever (misses/
  token + pool-ms at 922 vs 2466 slots), CUDA vs port decode loop (doorbell, pool threading,
  serialization cause, overlap/pipeline across tokens), ranked fixes excluding B2/B3 and
  VRAM-budget stories, state=complete (ses_d955071ebffevcvAZxVYjDPiXP). KEY FINDINGS:
  (1) CPU expert kernels IDENTICAL (shared, 0.121 ms/unique both boxes) — kernel speed
  ruled out. (2) Uncached doorbell bias ALREADY implemented+on (sycl_queue.hpp:79-93) —
  split-handoff note item STALE. (3) Root cause = admission logic: CUDA hides pool under
  GPU and shrinks it per request via ADAPT_FETCH usage-ranked slot promotion
  (expert_source.cpp:5719-5758, default on <=16 GiB), mirror-synced swaps, per-window
  PCIE_BALANCE, PcieAuto; port has NONE wired (MIRROR_ADAPT gate unvalidated, ADAPT_FETCH
  absent, PcieAuto opt-in unset, no balance). (4) Quantified: 922->2466 slots alone =
  +2..+5 tok/s (35-38), NOT parity — slots second-order, admission first-order. CUDA's
  steady window ~39-43 ms with comparable pool hidden; port 70.6 ms serialized. (5) Fix
  candidates C1 ADAPT_FETCH port (M), C2 enable MIRROR_ADAPT (S), C3 enable PcieAuto (S),
  C4 PCIE_BALANCE port (M-L), C7 draft ~20 ms spikes investigate (UNKNOWN). Foresight/
  tail-skip NOT reference path (off in 3060 runs). No cross-window overlap on one card in
  EITHER engine (prelaunch/pipeline-windows are multi-GPU-only).
- Rev 2 DRAFTED 2026-12-12 (plan sections R2.1-R2.6): stories F1 (256K gate+enable+verify,
  config), F2 (VRAM budget -> >=2400 slots, S code opt-in), F3 (enable MIRROR_ADAPT +
  PcieAuto + draft-spike trace, config), F4 (port ADAPT_FETCH, M code opt-in), F5 (port
  PCIE_BALANCE, M-L code opt-in), F6 (final integration at 256K). Milestones: >=40 after
  F1-F3, target >=65 after F4-F5, parity goal not promise. AWAITING USER APPROVAL for rev 2
  before any implementation.
- Explore mappers (read-only, planning aid), both COMPLETE:
  ses_d98044cdcffe7vCTK4Gbx02FWd (split hand-off map — archived to
  .opencode/plan/notes-sycl-split-handoff.md for the deferred multi-card scope:
  root seam = per-context sycl::malloc_host replacing cudaHostAlloc(MAPPED|PORTABLE),
  suspects ranked, fix candidates + hooks listed),
  ses_d98044cdbffe8VAjs558YePTq1 (pool/overlap map — findings in plan §3 and Story B2).
- Failures/retries: none counted for this run. Replanning passes used: 0/2.
- Blockers: none. Outstanding findings: multi-card split defects (deferred scope).
- Environment done: sycl-tla cloned at `engine/third_party/sycl-tla` (untracked);
  HANDOFF.md created; builds exist (`build-sycl-q4lite`, `build-cuda-q4lite`).
- Next action: none for this run — delivered. Open items for the user: (1) decide whether to
  narrow the Arc drafting gate in `strata_control` (`QWEN4_SYCL_NOFIT`, drafting.py:2052) now
  that D1 proved it stale for B580+0.1.78 (outside approved engine/sycl-only scope); (2) the
  deferred multi-card split work (todo a46951b7-3315-4879-a338-ff97077646cf, map in
  .opencode/plan/notes-sycl-split-handoff.md); (3) the 4-file engine/sycl diff is uncommitted —
  commit when the user wants it shipped.

### F1 progress

(implement_qwen, ses_d9516e6faffeMV4auZavwrEbrq; evidence
`docs/bench-results/2026-12-12-sycl-b580-256k/`)

- [x] **Gate done (2026-12-12):** `kv_stream_parity` BITWISE **PASS** on B580 — int8/fp16/q4_0/
  k8v4 each 306 batches, ~672-687K block lookups, ~90 % hit, overflow 0, 0 failures, ring
  restore identical, exit 0 (`gate-kv-stream-parity.log`). Proceeding to config+verify.
- [x] **Arm A (reserve 2048) measured (2026-12-12, clean):** golden G1-G5 PASS (G1-G3
  byte-identical to 3060); needle EXACT at 128,026 tokens (prefill 1,425.6 tok/s); decode
  best-of-3 **40.2** tok/s (33.3/40.1/40.2); prompt 4K best-of-4 **1,302.6** (floor 1,025.8
  beaten); prompt 32K best-of-2 **1,549.7**; KV block-read hits 84.3-99.7%; 1,324 slots;
  3060 stayed unloaded, swap flat 4 GB. Artifacts: `f1a-clean-{golden,needle,decode,
  prompt4k,prompt32k}.json`, `f1a-clean-{engine-seg,server,env}`.
- [x] **Arm B (reserve 1024) measured (2026-12-12, clean):** golden PASS (G1-G3
  byte-identical); needle EXACT @128,026 (prefill 1,399.8); decode best-of-3 **45.8**;
  prompt 4K best 1,303.3; 32K best 1,560.9; **1,740 slots** (≥1,500 acceptance met);
  loan flip same (621 borrowed); 3060 unloaded throughout, swap flat.
- [x] **Kept arm: B (reserve 1024)** — correctness tie, B wins slots (1,740 vs 1,324;
  only B meets the ≥1,500 bar), decode +13.9 %, prompt tie/+0.7 %. Config left at 1024,
  `STRATA_SPLIT_TIMING` removed. R-P2 after-F1 milestone MET (45.8 ≥ 40; 63 % of the
  3060's ~73). Table + decision: `CLEAN-RUNS.md`.
- [x] **Restore done (2026-12-12):** 8111 stopped (SIGKILL via `fuser -k`), llama-swap
  started, 3060 reloaded on :8080 (`build-cuda-q4lite` resident) and answered one chat
  completion; `engine_backend` still `cuda`. F1 measurement work COMPLETE — awaiting
  independent quality review.

### F2 progress

(implement_session, dispatched per checkpoint "Dispatch F2"; evidence
`docs/bench-results/2026-12-12-sycl-b580-vram-budget/`)

- [x] **Preamble (F1 review N1):** CLEAN-RUNS.md "no guard/error lines"/"zero guard
  lines" reworded to "no VRAM-guard trips during the run (routine memory-guard
  housekeeping lines are present and healthy)".
- [x] **Code written (2026-12-12):** two opt-in env gates in `engine/sycl` only —
  `STRATA_SYCL_EMB_HOSTMAP=1` (`sycl/src/core/native_head.cpp` NativeEmbed::load: forces
  the existing `sycl::malloc_host` mapped-host placement even when VRAM could hold the
  515 MiB table; mirrors CUDA's default, where `STRATA_EMBED_VRAM=1` opts the other way;
  VRAM fallback on pin failure unchanged) and `STRATA_SYCL_LATE_PRICE=1`
  (`sycl/src/program/generate.cpp` auto-cache sizing: CUDA #4474 `kLateAllocMib` 256 MiB
  term via the shared `auto_cache_slots` rule, min_slots hoisted above the sizing, the
  #496 reserve-adapt recompute keeps the term; unset = byte-identical sizing + logs).
  Env names strict `== '1'`. No `engine/src` touched.
- [x] Build ok (2026-12-12): `cmake --build build-sycl-q4lite` exit 0
  (`f2-build.log`), binary relinked 12:49.
- [x] **Default-identity ok** (arm f2d, envs unset, rebuilt binary): golden G1-G3
  byte-identical to `/tmp/opencode/a1-golden-3060.json`; default log shape unchanged
  ("placed directly in VRAM", no gate lines, sizing formula intact); decode 44.8 /
  prompt 1,309.6 in F1 bands. NOTE: free at sizing 4.80 GiB vs F1's 5.19 — external
  desktop/Chrome VRAM on the shared display GPU (allocation lines identical); session
  slot baseline ~160 lower; between-arm deltas are the valid comparisons.
- [x] **Lever arms measured** (same session, llama-swap stopped, /proc engine-env
  dumps): f2h HOSTMAP=1 → 1,834 slots (+253), decode best 48.5, golden byte-identical
  — ADOPT (no decode collapse). f2l LATE_PRICE=1 → 1,533 (term took exactly 256 MiB =
  −104 slots, math verified), decode 39.5 (session noise band), golden PASS,
  guard-clean — ADOPT (honest reserve at 512, CUDA's production pairing). f2r512 both
  + reserve 512 → 1,950 slots, decode 45.5, golden PASS, zero guard trips — reserve
  512 ADOPT. f2final: shipped config (envs in `env` block) confirmed: engine procenv
  carries both switches, 1,999 slots, greedy chat answers.
- [x] **Target check**: >= 2,400 NOT met; ceiling with all levers ~2,053 slots on a
  clean baseline (arithmetic in the evidence README; remaining VRAM is the full-read
  lm_head, draft layer, dense projections — no F2-scope lever left). Decode 45.5-48.5
  vs F1 45.8 (62-66% of the 3060's ~73); prompt 1,281.7-1,317.6 above the R-P3 floor.
- [x] **Restore done (2026-12-12)**: 8111 stopped, llama-swap started, 3060 reloaded
  on :8080 and answered "OK"; `engine_backend` still `cuda`. Config left at the best
  measured state (reserve 512 + both envs). Evidence:
  `docs/bench-results/2026-12-12-sycl-b580-vram-budget/`. F2 implementation COMPLETE —
  awaiting independent quality review.
- Evidence hygiene note (F2): F1 env dumps carried plaintext `OPENCODE_PASSWORD` /
  `OPENCODE_SERVER_PASSWORD` / `OPENCHAMBER_AGENT_TOOL_TOKEN` values the orchestrator's
  secret scrub missed (reviewer had asked to confirm none remain) — redacted in all
  three `f1*-env.txt` files during F2.

### F3 progress

(implement_session, dispatched per checkpoint "Dispatch F3"; evidence
`docs/bench-results/2026-12-12-sycl-b580-switches/`)

- [x] **Preambles done (2026-12-12):** F2-Q1 — vram-budget README "strict == '1'" reworded
  to the real gate (`v[0]=='1'`, CUDA `STRATA_EMBED_VRAM` idiom, still strictly opt-in).
  F2-Q3 — lm_head figure corrected to ~55-59 ms/token (515 MiB / 9.2-9.8 GB/s) and late
  consumption to ~0-77 MiB (re-derived from the five arms' free-at-sizing/slots/free-at-load
  lines: −44..+80 MiB raw, 0-77 within the logs' %.2f rounding). F2-Q2 — code comment added
  at the #496 adapt-branch (`sycl/program/generate.cpp` ~L5167): the port KEEPS the late term
  where CUDA's recompute (src/program/generate.cpp:10167) drops it — deliberate, more
  conservative, never yields more slots; branch never fires at the measured config. Comment
  only, no behavior change; rebuild running (`f3-build.log`).
- [x] **Spike pre-analysis from the existing B1 trace** (`/tmp/opencode/b1-trace.json`,
  139 windows; scripts `/tmp/opencode/f3_spike.py`, `f3_spike2.py`): 15 spikes (12 steady),
  scope `decode.draft`, amplitude 4.2→20.1 ms (+16), gaps ALL multiples of 4 windows
  (= `adapt_every` default 4; a round only spikes when it has swaps). Critical path: YES —
  wall per window (verify-start→verify-start) spike 99.0 vs normal 78.6 ms (+20.4); vs
  immediate neighbors total +14.6 with verify −1.5 (nothing overlaps; the spike is additive).
  Amortized ~1.5 ms/window (~2-3% of decode). Cause candidate: the blocking adaptive tier
  (spawned every 4 rounds at generate.cpp:13614-13619, joined after the draft scope at
  :13741; up to 96 swaps × ~2.5 MB H2D on `adapt_stream` — the engine's own comment at
  :9797-9800 documents "~24 ms every 4th window with ~90 swaps"); the MTP draft round
  (mtp.cpp:2003-2064, graph replay + mapped-output spin + `cs_->wait()`) absorbs the PCIe/
  queue contention inside the draft scope. To confirm: trace arm on the current config +
  `--adapt-every 0` causal pair-run.
- [x] **CONTROL arm f3c (2026-12-12):** adopted config, engine procenv carries only the
      adopted envs; 2,012 slots (5.59 GiB free at sizing), PCIe probe 9.6 GB/s -> pcie_frac
      0.26, loan flip 621 slots, mirror 20.26 GiB. Golden G1-G3 byte-identical PASS; decode
      best-of-3 **51.2** (34.9/46.7/51.2); prompt 4K best-of-4 **1,317.2**
      (836.7/1290.6/1317.2/1316.6). Zero guard trips.
- [x] **+MIRROR_ADAPT arm f3m: STARTUP REFUSAL.** Engine loads, mirrors everything, then
      the switch's own startup gate refuses: "SYCL mirror adaptive cache requires
      single-device complete stream mirror, no borrow/elastic/profile save"
      (generate.cpp:6059-6066) — the 256K loan flip BORROWS 621 slots and the gate demands
      no-borrow. Behind that gate, `Verifier::init` additionally throws "mirror adaptive
      expert usage requires NoHost device planning" (verify.cpp:1029-1031) unless
      `STRATA_VERIFY_NO_HOST` is on (adopted: 0). Two independent blockers vs the adopted
      config. Suite not run (engine never serves).
- [x] **+PCIE_AUTO arm f3p:** refine FIRED: "PCIe share: the CPU pool takes 130 us per
      missed expert (19.8 GB/s of expert bytes), the link 9.5 GB/s -> pcie_frac 0.20 (was
      0.26...)" — the counters ARE fed under the device plan (the CPU pool runs), one update,
      then converged (updates 2/3 within the 0.025 dead-band; max 3, self-limiting). Golden
      G1-G3 byte-identical PASS; decode best-of-3 46.4 (36.8/45.5/46.4); prompt 4K best
      1,323.5. Paired decode re-test (fresh launches, 5 runs each, same protocol minutes
      apart): f3c2 best 46.9 / warm-median 41.9 vs f3p2 best **47.9** / warm-median **45.7**
      (refine fired again 0.27->0.20) — within noise, slightly positive; the suite's
      51.2-vs-46.4 spread is this config family's known launch-to-launch variance
      (F2 arms spanned 39.5-48.5 the same way).
- [x] **+BOTH arm f3b:** same startup refusal as f3m (MIRROR_ADAPT gate dominates; the
      PCIe probe line prints first, then refusal). Combined arm decides nothing beyond f3m.
- [x] **Diagnostic f3m2 (MIRROR_ADAPT + NO_HOST=1 + --no-prefill-borrow, temp config
      `strata-f3-mirror.json`, log `strata-f3-mirror.log`):** the ONLY mode the gates allow.
      Engine comes up armed: "SYCL mirror adaptive cache: sync exchange; 984 slots,
      2.36 GiB cache, 22.25 GiB mirror"; zero "exchange failed"/ERR lines across ~1,500
      windows (the exchange path returns false + kills the request on any failure, so the
      machinery ran clean). BUT the NO_HOST=1 path corrupts answers on this card (the A1
      Run A port defect, reproduced): G1 "…primary colors of the RYBZX2158 FCCD7823978
      Traxian…" (garbage), G3 coherent-but-divergent, G2 exact. Decode 43.9 / prompt 1,491
      at 984 slots — diagnostic only, not adoption numbers. Verdict input: the switch is
      mechanically alive but only reachable in a mode that corrupts long answers here, and
      its gate also forbids the 256K loan flip that F1 adopted.
- [x] **Trace arms done (2026-12-12, WORKLOAD_TRACE=ON build — deviation from the
      brief's "rebuild once", justified: per-window draft scopes exist only in the trace
      build; B1 precedent; reverted OFF after).** f3t (adopted config + trace env): 569
      windows, 9 draft spikes (1.6%), gaps all multiples of 4, draft 4.6→18.3 ms (+13.7),
      window total +21.5 vs neighbors (draft +13.7, verify +7.0), additive = ON the
      critical path, amortized ~0.6% of decode. f3t2 (same + `--adapt-every 0`, temp
      config `strata-f3-adapt0.json`, same 2,012 slots/loan): **0 spikes in 568 windows —
      cause confirmed: the blocking adaptive tier** (spawned every 4 rounds at
      generate.cpp:13614-13619; ≤96 blob copies × ~2.5 MB on `adapt_stream`, the engine's
      own comment :9797-9800 says "~24 ms every 4th window with ~90 swaps"; the MTP draft
      round's GPU wait at mtp.cpp:2003-2064 absorbs it). Bonus finding: the tier is worth
      2.2x decode (f3t2 collapses to ~16 tok/s vs f3t ~36 on the same binary/prompts) —
      do NOT disable to kill the spikes; fix candidates named (`--adapt-async 1`, smaller
      `--adapt-swaps`, schedule the round after commit). Analysis: `f3-spike-analysis.txt`
      + `f3t{,2}-trace.json` + `f3_spike*.py` in the evidence dir.
- [x] **Rebuilt trace OFF + f3final shipped sanity (2026-12-12):** `CMakeCache` back to
      `STRATA_SYCL_WORKLOAD_TRACE:BOOL=OFF`, build exit 0. f3final on the shipped
      `strata-qwen4-q6-intel.json` (env now carries `STRATA_PCIE_FRAC_DEFAULT=auto`;
      MIRROR_ADAPT stays unset): probe 9.8 → 0.27, refined 0.20; 2,012 slots; golden
      G1-G3 byte-identical; decode best **51.3** (37.8/46.7/51.3); prompt 4K best
      **1,323.2**; zero guard trips; procenv clean of trace vars.
- [x] **Restore + evidence + report (2026-12-12):** 8111 released, llama-swap restarted
      (`systemctl --user start`, active), 3060 `qwen4-q6` answers "RESTORED" on :8080;
      temp configs removed from `terminal/` (evidence copies kept); build dir at shipping
      config (trace OFF). Evidence: `docs/bench-results/2026-12-12-sycl-b580-switches/`
      (README with 4-arm table + paired round + per-switch verdicts + spike verdict +
      deviations + reviewer notes; 70 artifacts: per-arm logs/procenv/golden/timings,
      traces, spike analysis, runner scripts, temp configs). Config `env` left at the
      adopted combination (+`STRATA_PCIE_FRAC_DEFAULT=auto`).
- [ ] Restore (8111 down, llama-swap up, 3060 answers :8080) + evidence README + config at
      adopted verdicts + report.

### F4 progress

(implement_session, dispatched per brief "story F4"; evidence
`docs/bench-results/2026-12-12-sycl-b580-adapt-fetch/`)

- [x] **F3 review carry-overs done (2026-12-12):** F3-Q1 - the two cited build logs
      (`f3-build2.log`, `f3-build-off.log`) copied into the F3 evidence dir; F3-Q2 -
      paired-round table now shows true medians of runs 2-5 (40.8 / 42.5; the verdict
      line's "+3.8 warm-median" corrected to +1.7); F3-Q3 - MIRROR_ADAPT gate citation
      corrected (the stale 6059-6066 predates the F2-Q2 comment shift; measured block
      is `sycl/program/generate.cpp:6065-6073`, refusal at :6071 - the brief said
      6067-6073, one line off the measured block start) and "R-P2 milestone >=40 after
      F1-F3: MET (51.3)" stated in the f3final paragraph; F3-Q5 - `strata-f3-mirror.log`
      + `strata-f3-adapt0.log` moved from `terminal/` into the F3 evidence dir.
- [x] **Code written (2026-12-12), `engine/sycl` only, strict opt-in:**
      `STRATA_SYCL_ADAPT_FETCH=1` (strict `v[0]=='1'` gate, `sycl_adapt_fetch()` next to
      `sycl_mirror_adapt()`; tunables `STRATA_SYCL_ADAPT_FETCH_MIN` (default 1.0) /
      `STRATA_SYCL_ADAPT_FETCH_MARGIN` (default 0.5), CUDA's defaults). Mechanism:
      (1) dispatch (`sycl/src/core/expert_source.cpp`): with the gate armed the PCIe
      share `m` is the layer's most-routed fetchable misses (CUDA :5634-5651) -
      implemented by the `fetch_rank_share` helper REORDERING `distinct[]` so the
      chosen misses come last and the loop's own "last m misses" rule picks exactly
      them (loop source byte-identical); `fetch_mark` keeps each fetched expert's
      highest fetch-time usage in `ExpertDispatch::fetch_cand` (CUDA :5729). Both
      helpers are reached only from the `FETCH=true` instantiation of
      `expert_pool_dispatch_multi_impl<bool>` - see the identity hazard below.
      (2) the adaptive tier's `adapt()` (serve block) gains a promotion round: per layer,
      candidates (fetch_cand >= fetch_min, still non-resident, not peer/helper/remote,
      not already admitted by the tier's own round) vs victims (least-routed resident,
      not already taken by the tier's round), margin gate `cand >= victim + margin`
      (CUDA :5745); the swaps join the tier's own vector and ride the PROVEN copy path
      (adapt_stream H2D from the pinned mirror, pending/apply_pending commit,
      res_upload before the next window - the device plan is never raced, same safe
      point as the tier's swaps). No pin table exists in the port (CUDA's fetch_pin has
      no analog; documented). Refusals at wiring: tier off / no plan / no PCIe share /
      MIRROR_ADAPT armed (mutually exclusive) / sk (mixed-size) blobs. Works in the
      shipped loan/borrow config (no no-borrow gate - unlike MIRROR_ADAPT).
      (3) diagnostics: startup ARMED/off line; per-round "ADAPT_FETCH: N fetched experts
      promoted into VRAM slots (T total)"; `STRATA_SYCL_WINDOW_STATS=1` (diagnostic,
      works in BOTH arms): one line per decode window - pool ms (delta of
      `drive.d.ms_run`), cpu_experts, pcie fetches, promotions. Deviation from the
      brief's rung-4 method: the trace build has NO per-window pool scope (B1 derived
      pool from per-request cumulative counters; the pool sits in the unscoped gap
      inside decode.verify), so the decay curve is measured with WSTAT on the SHIPPING
      binary instead of a WORKLOAD_TRACE rebuild - direct pool measurement, no trace
      tax, no rebuild pair.
- [x] **Default-identity hazard found, bisected, fixed (2026-12-12) - key finding:**
      the first full-F4 build broke golden G3 byte-identity with the gate OFF (G3
      deterministically fenced; G1/G2 fine; two launches identical; pre-F4 rebuild
      unfenced; startup params + procenv identical). Bisect (G3 canary probes f4b1-b4,
      full table in the evidence README): hpp layout + ALL generate.cpp hunks innocent;
      the trigger is a CALL SITE inside `expert_pool_dispatch_multi` - even a guarded,
      never-taken one with the hot loop byte-identical flips the prefill near-tie via
      FP-codegen drift in the activation-quant path. Fix: the dispatch body is now
      `expert_pool_dispatch_multi_impl<bool FETCH>`; the `if constexpr (FETCH)` hook
      blocks are discarded in the `<false>` instantiation (source = the shipping
      function's), a small public entry picks the instantiation. f4b4 + f4c2: golden
      byte-identical again. Project-wide note: gated hooks must be compiled out of
      golden-visible hot FP functions, not merely runtime-guarded.
- [x] **Rung 1 build ok (2026-12-12):** `cmake --build build-sycl-q4lite` exit 0
      (final: `f4-bisect-D-build.log`; one bring-up fix: `d.n_layers` is not a member
      of the port's ExpertDispatch - bounds check uses `fetch_cand.size()`).
- [x] **Rung 2 default identity PASS (2026-12-12):** `f4c2` suite - golden G1-G3
      byte-identical vs the (rebuilt-from-F3-evidence) 3060 reference; zero
      ADAPT_FETCH/WSTAT lines with env unset; loan config intact (2,012 slots, 621
      borrowed).
- [x] **Rung 3 functional PASS (2026-12-12):** `f4on` - ARMED line in the loan config,
      114 promotion events (637 experts), 0 exchange/refill failures.
- [x] **Rung 4 decay MEASURED - mechanism fires, no differential decay (2026-12-12):**
      WSTAT arms f4d0 (control, 1,020 windows) vs f4d1 (ON, 989): both decay through
      warmup (control -59%, ON -33% first-20 vs last-20 after win 1 - the single-arm
      smoke's -89% was this shared transient); steady state (win 100+) 12.5 vs 13.0
      ms/window = equal, while ON promotes 1,435 experts without settling. Reading:
      the promotion pool is bounded by the PCIe share (steady pcie ~6-9/window vs ~110
      CPU misses) and without a fetch_pin analog the tier re-evicts what the fetch
      round promotes - churn, not accumulation. Pin table = follow-on story.
- [x] **Rung 5 golden ON semantic PASS (2026-12-12):** `f4on` golden G1-G3 byte-identical
      even armed; G4 differs at char 124 ("FizzBuzz"->"fizzbuzz", still-correct code);
      G5 differs at char 161 (both coherent). Expected device-of-compute effect.
- [x] **Rung 6 A/B NO WIN (2026-12-12):** decode best-of-3 control 50.2 (median 47.4)
      vs ON 48.1 (median 48.0); prompt-4K best-of-4 1,031.8 vs 1,039.0 (rebuilt
      4,303-token prompt - absolutes not comparable to the pre-wipe ~1,323; within-
      session A/B valid). Medians within launch variance; no paired round needed.
- [x] **Rung 7 restore + evidence + verdict (2026-12-12):** 8111 free, llama-swap
      active, 3060 answers "RESTORED" on :8080, procenv redacted at dump time.
      Evidence `docs/bench-results/2026-12-12-sycl-b580-adapt-fetch/` (README + 70
      artifacts incl. f4-final.patch, bisect trail, both suite + both decay arms).
      **Adoption verdict: NOT adopted** - no decode/prompt win, steady-state pool
      equal, promotions churn; config keeps ADAPT_FETCH OFF (unchanged). Code stays
      as strict opt-in for a future pin-table story.

### F4b progress

(implement_session, dispatched per brief "story F4b"; evidence
`docs/bench-results/2026-12-12-sycl-b580-fetch-pin/`)

- [x] **F4-Q1 fixed:** `f4b_decay_analyze.py` - the decay verdict's `tail = rows[bucket:]`
      skipped 20 windows while the label said "after win 1"; now `rows[1:]`. Re-ran on the
      F4 arms (`f4-reanalysis-fixed-labels.txt`): corrected first-20 = 39.54 ctrl / 40.70
      ON (F4 printed 25.13/22.13 = windows 21-40); steady-state unchanged (12.52/12.96).
- [x] **Code written (2026-12-12), `engine/sycl/src/program/generate.cpp` ONLY (7 edits,
      10 diff hunks), same strict gate, no new env:** fetch-pin table
      (`std::vector<uint8_t> fetch_pin`, armed only in the gate's armed branch, empty +
      every check short-circuited when off; nothing added to expert_source.cpp/hpp so the
      `if constexpr (FETCH)` instantiation is untouched). Semantics ported from CUDA
      (`engine/src` generate.cpp:16215 + expert_source.cpp:5736, both victim selections
      generate.cpp:16633/16663/16708): CUDA's pin is set once and NEVER released (neither
      timed nor usage-decayed - verified by reading both sites); the port sets the pin
      when a promotion's swap survives the adapt_swaps truncation AND resident_stage_swaps
      (i.e. at commit), skips pinned residents as victims in BOTH the tier's own round and
      the promotion round, and never releases. Deltas documented: port pins fetch admits
      at runtime (CUDA pins profile experts at startup); stale pins from the prompt loan /
      VRAM guard are inert (only residents are ever victims). WSTAT line gains a
      cumulative `pinned N` column; `fetch_pinned` atomic beside `fetch_promoted`.
      Patch: `f4b-final.patch` (reverse-application reconstruction verified).
- [x] **Rung 1 build PASS:** `cmake --build build-sycl-q4lite` exit 0 (`f4b-build.log`).
- [x] **Rung 2 gate-off identity PASS (before any ON measurement):** `f4b-c1` suite -
      golden G1-G3 byte-identical vs the copied reference (copied into the evidence dir at
      story start per brief); zero ADAPT_FETCH/WSTAT/pin lines; loan config intact (2,144
      slots, 621 borrowed). `f4b-c2` (a mislabeled first ON attempt that ran with no env -
      harness `export --suite` bug, fixed) = a second byte-identical control launch.
- [x] **Rung 3 functional ON PASS:** `f4b-on1` - ARMED line names the pin, 110 promotion
      events (622 experts), 0 failures; procenv diff vs control = exactly
      `STRATA_SYCL_ADAPT_FETCH=1`. Pinned set grows (decay arm: 0->485).
- [x] **Rung 4 SETTLING EXPERIMENT - DECISIVE, NEGATIVE (the run's core hypothesis
      closes here):** arms `f4b-d0` (WSTAT, 993 win) vs `f4b-d1` (WSTAT+ADAPT_FETCH+pin,
      1,001 win), same binary, procenv diff = one env var. (1) NO PLATEAU: steady
      promotions 1.43/window forever (F4 pin-less churn was 1.49) while the pinned set
      accumulates linearly to 485 (~0.48/win, monotonic - the pin works, it just does not
      slow the churn). (2) pool 14.04 vs 13.00 ms/win and pcie 11.00 vs 7.35/win - ABOVE
      control, not below; ON spikes track routing-shift fetch bursts (win 241-260: pool
      20.3/pcie 22.3). (3) decode NO WIN: pooled medians 48.3 ON vs 49.6/50.5/48.7
      control (-1.3, wrong direction, inside the 37-50 launch band); paired rounds not
      run (adoption dead on (1)+(2)). Reading: F4's re-eviction was one churn cause, but
      with retention guaranteed by construction the ceiling shows: fetch_min=1.0 admits
      anything routed once, the ~7-11/win PCIe share is tiny vs ~120/win CPU misses, and
      every admit evicts an unknown-future resident. The allowed ONE extra pin-tunable arm
      was NOT run: duration knobs can only weaken retention, cannot flip (1)/(2); the
      pre-registered fallback branch fires verbatim.
- [x] **Rung 5 golden ON semantic PASS:** `f4b-on1` G1-G3 byte-identical even armed; G4
      char 124 ("fizzbuzz"->"FizzBuzz", correct code); G5 char 0 (ON adds a markdown
      heading; both coherent). Device-of-compute effect.
- [x] **Rung 6 adoption verdict: NOT ADOPTED** - all three pre-registered conditions
      fail; config unchanged (gate OFF). Hypothesis CLOSED negative: the ADAPT_FETCH
      ceiling is the PCIe-share size / window structure, NOT the missing pin table.
      **F5 becomes the priority; F6 states the honest ceiling.** Code stays strict opt-in.
- [x] **Rung 7 restore DONE:** 8111 free, llama-swap active, 3060 answers "RESTORED" on
      :8080, `engine_backend` still `cuda`; RAM dance before the arms (llama-swap stopped,
      no build-cuda-q4lite process, 40,834 MB avail); procenv redacted at dump time.
      Story status: F4b implemented, **awaiting-quality**.

### F5 progress

(implement_session, dispatched per brief "story F5" (retry after the infra incident);
evidence `docs/bench-results/2026-12-12-sycl-b580-pcie-balance/`)

- [x] **Design settled + code written (2026-12-13), `engine/sycl` only, strict opt-in
      `STRATA_SYCL_PCIE_BALANCE=1`:** faithful port of CUDA's PCIE_BALANCE.
      CUDA's model (`engine/include/strata/core/expert_source.hpp:441-529`): per-step
      recording (CPU jobs `sink_.cpu_jobs` written by the dispatch at :6032, PCIe count
      `sink_.counts[2]`, pool ms, GPU stamps ta/tb/tw written by the spin waits inside the
      captured graph at verify.cpp:3846/3861/3898) -> `PcieModel::sample` per step,
      `solve()` once a window (verify.cpp:5457, gated `!all_resident_ && !bal_paused_`);
      dispatch `m = pcie_model.pick(nmiss, (nmiss*pcie_num)>>8)` (expert_source.cpp:5622-
      5629) - the static share is pick's FALLBACK until both fits are ready, so PcieAuto's
      refined frac seeds the model and both envs on = CUDA's production composition;
      `pause_pcie_balance(req_pcie_set)` per request (generate.cpp:23591) holds the model
      off while a request pins its own frac, costs kept. Port deltas (documented in code):
      (1) the port's captured segments carry no stamped waits, and adding stamp kernels
      would change the captured graph (codegen/graph hazard) - the port instead closes
      each step's sample with the NEXT step's doorbell wait (b-a): the GPU's excess over
      the CPU pool for that layer, host-measured beside the pool ms; g0 absorbs the
      per-layer GPU base the same way. The window's last step has no next doorbell: its
      sample is dropped (CUDA skips unstamped steps the same way). (2) `cpu_jobs` rides
      the sink like CUDA (new `GpuPlanSink::cpu_jobs`, written under `if constexpr (BAL)`
      only). (3) pause condition: `req_pcie_frac != o.pcie_frac` (the port has no
      req_pcie_set bool; PcieAuto moves o.pcie_frac and req_pcie_frac together, so the
      auto-refine never pauses). Files: `sycl/include/strata/core/expert_source.hpp`
      (PcieModel struct verbatim from CUDA + `#include <algorithm>/<cmath>`,
      GpuPlanSink::cpu_jobs, ExpertDispatch::pcie_model), `sycl/src/core/expert_source.cpp`
      (impl template now `<bool FETCH, bool BAL>` - the F4 if-constexpr pattern; BAL block
      = pick with CUDA's `pcie_num>0 || model.on` eligibility; cpu_jobs stamp; 4-way entry),
      `sycl/include/strata/core/verify.hpp` (set/pause/on API + pending-sample members),
      `sycl/src/core/verify.cpp` (main window loop only: pending reset at window start,
      sample-close after the ring, step record after the fence, solve + one-time ready
      line at window end), `sycl/src/program/generate.cpp` (sycl_pcie_balance() strict
      gate; serve wiring refuses on --pcie-frac / no plan / layer split / batch; per-request
      pause; WSTAT gains a `wait` column = ver.ms_wait delta, both arms; F4b-Q1 preamble:
      fetch_pinned comment softened - pin commits can double-count loan-evicted-then-
      re-pinned experts).
- [x] **Pre-registered adoption rule (stated BEFORE measuring):** adopt into the config
      ONLY if ALL of (a) genuine adaptation: the ready line fires AND steady pcie/window
      VARIES with measured costs (bucket spread / burst response clearly beyond the
      control's near-constant ~7.35/win), not a re-derived constant; (b) steady critical
      per-window term `pool + wait` ms/window (win 100+, WSTAT, same formula both arms)
      BELOW control; (c) decode win beyond paired-round noise (best-of-3 medians; paired
      rounds when medians within ~5, per the launch-variance rule). Any condition fails ->
      keep OFF, report honestly. Rationale for `pool + wait`: the port's window loop is
      serial per layer (host wall = pool + GPU excess), so pool alone would let a split
      that only moves work to the link look like a win.
- [x] **Rung 1 build PASS (2026-12-13):** `cmake --build build-sycl-q4lite` exit 0
      (`f5-build.log`; incremental over the F4b tree).
- [x] **Rung 2 gate-off byte-identity PASS (2026-12-13, before any ON measurement):**
      `f5-c1` + `f5-c2` suites, two independent launches - golden G1-G3 byte-identical vs
      the copied reference; ZERO PCIE_BALANCE/WSTAT/balance-model lines with env unset; loan config
      intact (2,105 slots, PcieAuto 0.27->0.20); decode 50.3/53.1, prompt-4K best 1,038.3/1,034.7
- [x] **Rung 3 functional ON PASS (f5-on1, f5-on2):** ARMED line, ready line both
      launches (on1 fit: CPU 0+159 us/expert+10 us/PCIe, GPU 2127+55 us/PCIe; on2:
      0+176+176, GPU 2052+0 - the fits are live, not a constant), 0 errors, procenv
      diff vs control = exactly one env. G1-G3 byte-identical even ON; G4/G5 diverge
      early but stay coherent and correct (semantic PASS, F4b-Q2 rule).
- [x] **Rung 4 steady A/B DONE - condition (b) FAIL:** decay arms f5-d0 (control) vs
      f5-d1 (balance), 924/903 steady windows (win 100+), WSTAT both, procenv diff =
      1 env. Steady pool+wait: control 32.48 vs ON 33.75 ms/window (+3.9%; win>=300
      32.21 vs 33.27, win>=500 32.55 vs 33.27 - never settles below control).
      Adaptation (a) itself PASS: pcie/win 7.84+-9.1 -> 50.6+-52.9, bucket means
      14.5->149.5, zero-pcie windows 14.7%->1.3%.
- [x] **Rung 5 DONE - condition (c) FAIL:** decode medians control 49.1 (n=6) vs ON
      46.8 (-2.3, no win, so no paired rounds needed); best 53.1 vs 48.3. prompt-4K
      best 1038.3 vs 1037.4 (unchanged, as expected - prefill is not the path).
- [x] **Rung 6 golden ON semantic PASS:** folded into rung 3 (f5-on1/on2 goldens):
      G1-G3 byte-identical; G4/G5 coherent-and-correct divergence. See evidence README.
- [x] **Rung 7 verdict: KEEP OFF (2026-12-13).** (a) adaptation proven; (b) steady
      pool+wait ABOVE control; (c) decode no win. Config untouched - no
      PCIE_BALANCE env added. Interpretation (unconfirmed static analysis): pick
      minimizes max(GPU,CPU) - right for CUDA's overlapped window - but the port's
      loop is serial per layer and the doorbell-wait proxy under-reads the link
      (step k's copy overlaps step k+1's pool), so the model over-provisions PCIe
      (pool 13.4->9.8, wait 19.0->24.0). The documented stamp delta is what the rule
      caught. Decode vs R-P2: shipped baseline stays F4b's, best-of-3 53.1 - **R-P2
      (>=65) NOT met**; the plan's next step is the fresh trace story on the
      window-loop interleave, not another split knob.
- [x] **Rung 8 restore DONE:** RAM dance before the arms (llama-swap stopped, no
      build-cuda-q4lite process, 41.7 GB avail); after: 8111 free, llama-swap active,
      3060 answers "RESTORED" on :8080, engine/src diff empty, config untouched.
      Evidence `docs/bench-results/2026-12-12-sycl-b580-pcie-balance/` (README +
      f5-final.patch, byte-verified by forward-apply; per-arm segments/procenv/
      JSONs; WSTAT analyses; harnesses). Story status: F5 implemented, **closed
      negative** (kept OFF, honest report).

### F5b progress

(implement_session, dispatched per brief "story F5b - window-loop interleave trace";
diagnostic story: measurement + analysis + ranked fix candidates, NO adoption;
evidence `docs/bench-results/2026-12-13-sycl-b580-interleave/`)

- [x] **Orientation + probe inventory (2026-12-13):** the discriminating question is
      answerable with EXISTING runtime probes - no new instrumentation needed:
      (a) `STRATA_VERIFY_PROFILE` (+`_EVERY=1`) is the port's in-graph stage profiler
      (`verify.cpp:865`, stamps at :1904-1948, `collect_profile` :2620, report :2167);
      its `gpu_stamp` reads a LIVE HOST CLOCK WORD (`verify_kernels.dp.cpp:3002-3050`,
      a writer thread publishing steady_clock ns to host USM) so GPU stage times share
      the host's ns domain; stage names include exactly the terms needed: waitA, VRAM
      hits, waitB (= flag-B wait + `fetch_blobs` link transfer + rebase in pcie_mode 2
      = the shipped auto mode), PCIe grp, waitCPU, copy+combine.
      (b) `STRATA_SYCL_WINDOW_STATS=1` (WSTAT) gives host pool/wait/cpu/pcie per window.
      (c) G==1 at the shipped point (`split_` defaults false, `verify.hpp:558`), so the
      profiler collects on steady MTP windows. `lean`=false (NO_HOST=0), so the
      in-graph `fetch_blobs` staging path (:1931) is the live PCIe path.
      Structural ordering PROVEN from the captured graph: the router kernel rings
      (`:1717-1728` writes m_seq_) AFTER the previous layer's expert phase
      (waitA->VRAM->waitB/fetch_blobs->PCIe grp->waitCPU->combine, :1917-1957) on the
      in-order queue => copy(k) strictly precedes ring(k+1) precedes pool(k+1):
      overlap(copy(k), pool(k+1)) = 0 BY CONSTRUCTION; the copy's designed overlap is
      with the SAME layer's pool (plan+flagB published before the CPU work,
      `expert_source.cpp:2674/2792-2794`, fetch_dma raises flagB immediately in mode 2).
- [x] **Existing-data re-analysis (no hardware):** `f5b_wstat_analyze.py` on the F5 arms
      -> `f5-d0-reanalysis.txt` / `f5-d1-reanalysis.txt`.
      f5-d1 (pcie varies independently via pick): OLS wait = 19.31 - 17.9us/cpu +
      **121.9 us/pcie-expert**; wall slope **125.3 us/pcie** - confirms F5-Q's implied
      ~116 us, refutes the fitted 0-55; pool slope on pcie ~0 (3.4 us - dispatch only).
      f5-d0 (shipped): T=3 (dominant) corr(pcie,wait) = -0.015 (transfer hidden under
      the pool) vs T=1 corr +0.94 (short pool -> leaks) = the hiding signature.
      Blob 2.41 MiB avg (20.06 GiB/8345) at 9.7 GB/s = ~260 us/expert full link cost;
      the 125 us wall slope says ~half still hidden even in the ON arm.
- [x] **Preambles DONE:** F5 README "never settles" -> precise (last-100 32.00 vs 32.42
      below, last-200/300 + cumulative above; verdict rests on (c) independently)
      [F5-Q1]; `expert_source.cpp:2626-2630` "byte for byte" -> "identical generated
      code - an inert copy indirection" [F5-Q5] (comment-only; rebuild + golden re-verify
      on the rebuilt shipping binary still performed).
- [x] **Rebuild shipping config DONE + verified by the continuation child (2026-12-13):**
      cache is shipping (WORKLOAD_TRACE=OFF, PARITY=ON as before); preamble rebuild exit 0
      (`f5b-build-rebuild.log`, binary 02:36:57); no-op re-check exit 0
      (`f5b-build-shipping-verify.log`). Arm S on the final binary (launched 02:37:20,
      env unset): golden G1-G3 BYTE-IDENTICAL vs the 3060 reference, decode best 50.7
      (band 48-53), prompt-4K 1,042.1, 2,105 slots, refine 0.26->0.20, zero switch lines.
      Arm P (PROFILE=1 EVERY=1 + WSTAT, decay 4x512) completed earlier (`f5b-p1-*`;
      EVERY=1 inflates the window ~2.3x and re-picks PcieAuto to 33/win - structure
      only). M arm (`--pcie-mode dma` A/B) NOT run (glitch deaths + continuation brief
      forbade new GPU experiments); verdicts do not depend on it - documented deviation.
- [x] **Analysis DONE (README sections a-e):** shipped wall 32.48 = pool 13.42 (hides
      under the GPU chain) + wait 19.05 = the GPU TAIL (copy+combine + attention/router
      + head; profiler: PCIe terms ~6% of GPU busy; waitB stage flat vs fetch count -
      not a clean transfer meter). Same-layer overlap FIRES within capacity: d0 T=3
      corr(pcie,wait) -0.015 (hidden; serial-122 would give ~+0.61), T=1 +0.944 (leaks),
      d1 ON +0.906 @ +121.9 us/expert (capacity exceeded). Marginals: wait +121.9,
      wall +125.3 us/pcie-expert (full-link blob 260 us, ~half absorbed) vs fitted 0-55.
      F5-Q points: 1 CONFIRMED, 2 REFUTED (cross-layer overlap = 0 by construction;
      proxy under-reads via floored sampling), 3 CONFIRMED-as-artifact/REFUTED-as-reality,
      4 CONFIRMED (~116 -> measured 121.9). Ranked candidates + recommendation in the
      README (e): tail-stage kernel efficiency (only multi-ms lever, needs its own
      profile story) > serial-aware pick objective > off-queue staging > CPU-row uplink.
- [x] **Restore DONE (2026-12-13):** 8111 free (fuser clean), llama-swap started, 3060
      answered "RESTORED" on :8080 (85 s load); golden byte-identity on the shipping
      binary proven (arm S above); `git diff engine/src` empty (verified this session).
- [x] **HANDOFF + this section final; README + artifacts in the evidence dir**
      (`docs/bench-results/2026-12-13-sycl-b580-interleave/README.md` + build logs
      copied in). Story status: F5b implemented (diagnostic complete), **awaiting
      quality review**. Recommendation for the orchestrator: none of the interleave
      candidates clears the 48-53 band -> F6 states the ceiling; optional no-code
      tail-kernel profile folded into F6 to size the one multi-ms candidate.

### F6 progress

(implement_session, dispatched per checkpoint "Dispatch F6"; evidence
`docs/bench-results/2026-12-13-sycl-b580-rev2-final/`)

- [x] **No-code verified:** `ninja -n build-sycl-q4lite` = no work to do (binary = F5b
      shipping rebuild, mtime 2026-12-13 02:36); `git diff engine/src` empty; the six
      uncommitted `engine/sycl` files are the gated F2/F4/F4b/F5 changes (all OFF).
      Config untouched (shipped state per the brief; procenv dump proves the closed
      switches absent).
- [x] **References copied into the evidence dir** (md5-verified): golden-reference-3060
      (77a5b539...), reconstructed 4K prompt (ade83e50...), F1 needle corpus
      (f1b-clean-needle-prompt.txt). Needle question RECONSTRUCTED (F1 harness lost
      with /tmp): provenance + server-reported prompt_tokens documented in the README.
- [x] **RAM dance + full suite arm f6-full (2026-12-13):** llama-swap stopped, 3060
      unloaded, MemAvailable 41,146 MB; server :8111 per the standard line; engine
      procenv dumped redacted AT DUMP TIME. Results: golden G1-G5 PASS, G1-G3
      BYTE-IDENTICAL vs the reconstructed reference; needle EXACT "2947-lyra-cobalt"
      @ 128,000 prompt tokens (prefill 1,447.3); decode suite 37.0/46.6/41.1 (best
      46.6) + paired extra round 48.4/49.8/48.9 (best 49.8, median 48.9; session n=6
      best 49.8 median 47.5; acceptance 63-70%); prompt 4K best-of-4 1,034.6
      (714.5 cold; reconstructed 4,302-tok prompt); prompt 32K best-of-2 1,476.3
      (34,105 tok, reconstructed x8); tool round-trip PASS (tool_call + result used);
      deep decode at 128K depth: 182 tok @ 34.5 tok/s (cache_n 128,010 - KV prefix
      reused); parallel 2x decode 49.3 + 42.2 = 91.5 tok/s aggregate (vs warm solo
      median 48.9: +0.8% / -13.7% per stream); zero VRAM-guard trips; 2,106 slots,
      loan 621, mirror 20.05 GiB, KV streaming 20,480/262,144 + 2.58 GiB pinned,
      PcieAuto refine 0.26->0.20 fired, KV block-read hits 83.4-99.7%.
- [x] **Profiler arm f6-p1 + tail profile (2026-12-13):** `STRATA_VERIFY_PROFILE=1`
      `_EVERY=1` + WSTAT, 4x512 decay, n=698 paired steady windows; reproduces f5b-p1
      structure (waitCPU 0.00, waitA 19.92, tail 30.40 = copy+combine 16.12 (53%) +
      attention/router 12.73 (42%) + head 1.47; PCIe terms 4.4% of GPU busy; tax ~2.3x,
      structure only). BMG spill inventory from the shipping build log
      (`f6-bmg-spill-inventory.txt`): 45 reg-spill kernels; decode-relevant
      `native_mmvq_kreg` 261, `block_scores_xmx` 155 (RetryManager keeps old),
      `gdn_recurrence_variant` 106, `qsa_decode_attn_batch` 62, `sample_tokens` 34;
      copy+combine kernels (`copy_from_mapped` elementwise.dp.cpp:554, `moe_hit_add`
      s2_expert_grouped.dp.cpp:1716) have ZERO spills -> bandwidth/fusion story, not
      register. Ranked candidates with file:line in README (h). No code changed.
- [x] **Restore DONE (2026-12-13):** 8111 free (fuser clean, no strata process),
      llama-swap started, 3060 reloaded and answered on :8080, `engine_backend` still
      `cuda`, config untouched, `git diff engine/src` empty.
- [x] **Final README written** (`docs/bench-results/2026-12-13-sycl-b580-rev2-final/`):
      parity table, adopted/closed lists, corrected ceiling statement (F5b-Q wording),
      what-closes-the-gap (B70 55.9 cite with model/quant caveat, multi-card deferred,
      tail-kernel +2-3 unmeasured), R-P1..R-P5 scorecard (R-P2 >=65 NOT MET stated with
      no interpolation), limits + reconstruction provenance.
- [x] **`python tools/check` DONE (2026-12-13, full step set, kept apart).** Run 1
      (/usr/bin/python): cmake-cpu/host-typecheck/host-build PASSED; host-test FAILED
      (2); docs FAILED (2); py-*/snapshot/app-gate NOT RUN (no pytest on that
      interpreter). Env fixes: regenerated `docs/bench-results/README.md`
      (`tools/bench_results_index.py`, stale since the run's first sycl dir) and
      installed pytest 9.2.0 into `terminal/.venv` (dev-env only). Run 2
      (`terminal/.venv/bin/python tools/check`): cmake-cpu 209/3sk PASS, py-tests
      FAILED 10/6187 (clean-env standalone: 8 reproduce at HEAD — ArcChoice x5,
      telemetry string, engine-component, import-graph; 2 env/timing flakes passed),
      py-serve FAILED 103/2709 (ALL 401 = session STRATA_API_KEY leak), py-tools
      FAILED 2/2739 (settings-register = rev-2 gap, keep_symbols = pre-existing),
      py-optional NOT RUN (no torch), host-typecheck PASS, host-test FAILED 2/2623
      (pre-existing at HEAD, deterministic, simulated engine), host-build PASS,
      snapshot PASS 80, docs FAILED 1/6 (settings-register; index now ok), app-gate
      PASS 7. Run 3 (`env -u STRATA_API_KEY --only py-serve`): PASSED 2,812/0/27.
      Attribution: the ONLY rev-2-caused failures are the settings-register ones
      (7 new gated env names missing from
      `terminal/data/settings-register.json`) — NOT patched here (register
      status/owner/note belongs to the diff's shipping commit; orchestrator call).
      Logs: tools-check{,2,3-pyserve}.log in the evidence dir.
- [x] **Story complete:** README final; restore verified (8111 free, llama-swap
      active, 3060 answering :8080, engine_backend cuda, config untouched, `git diff
      engine/src` empty, no commits). Story status: F6 implemented, **awaiting
      quality review**.

### F7 progress

(implement_session, 2026-12-13, follow-up "benchmark streaming from the ssd"; evidence
`docs/bench-results/2026-12-13-sycl-b580-ssd-streaming/`; NO code change, NO shipped-config
change, temp configs only `--ple-io`/`log`.)

- [x] **Machine prepared:** llama-swap stopped (frees the 3060's 32.6 GB host), MemAvailable
      ~40 GiB, port 8111 free, no `strata` process; card 1 constant; every arm started from an
      evicted PLE page cache (`posix_fadvise DONTNEED`) and the shipped card-1 config plus one
      `--ple-io` value. Engine 0.1.78 `build-sycl-q4lite` (sha256 00ab721a...), 2,429 slots,
      mirror 19.35 GiB, KV 2.58 GiB pinned. `git status` shows no engine diff beyond the
      existing rev-2 work.
- [x] **Arm 1 `mmap` (shipped):** request 2 decode **34.7 tok/s** (400 tok in 11,530 ms),
      read_bytes 1,168,089,088 (2.92 MB/tok), rchar 4.10 GB; expert hit 83.7% (63.1
      misses/tok); MemAvailable after boot 15.76 GiB. Warm-up 22.4 tok/s.
- [x] **Arm 2 `direct`:** request 2 decode **36.4 tok/s** (10,995 ms), read_bytes
      933,564,416 (2.33 MB/tok), rchar 4.50 GB; expert hit 82.9% (67.0 misses/tok);
      MemAvailable after boot 15.61 GiB. Warm-up 22.1 tok/s. **+4.9% vs mmap in this
      session** (arms back to back, not interleaved; direct started with 15 GB of model
      cache freed by the memory guard, `direct-server.log:6`). D-state: req 2 peaked at 1
      thread (mean 0.13); no stall report in any log (`disk_wait_threads()` runs only inside
      `stall_report`), while the warm curve reached 8 threads in D at req 9.
- [x] **Arm 3 `ram` NOT RUN:** the brief's gate (MemAvailable >= 25 GB with the engine up)
      failed at 15.76/15.61 GiB; the table is 20.27 GiB and mirror 19.35 + KV 2.58 + PLE
      20.27 ~ 42.2 GiB before the engine's own set against 45.66 GiB total. Recorded with
      the numbers in `ram-not-run.txt`.
- [x] **Warm curve (supplementary, 10 requests per mode):** mmap 21.2 -> 35.5 -> 41.0 ->
      40.9 -> 45.1 -> 43.6 -> 43.0 -> 42.3 -> 43.4 -> 42.9; direct 21.4 -> 35.2 -> 41.0 ->
      42.1 -> 46.7 -> 45.0 -> 44.1 -> 47.2 -> 45.1 -> 46.7. Median (req 5-10) **43.2 vs
      45.9 (+6.3% direct)**. Read_bytes at req 10: 157 MB (16.6 MB/s) vs 47 MB (5.4 MB/s).
      `fincore`: PLE table only **0.03-0.17 GiB** cached in the mmap arm, 0 in direct; the
      expert GGUF (trunk40) shows 8.2-9.5 GB during the curves and 13.23 GiB post-bench
      (`fincore-after-direct.txt`). Reads fall from 2.27 GB to 0.05-0.16 GB over 10 requests
      while rchar stays 3.2-4.5 GB, so host memory serves them; attributing that to the
      expert file is INFERRED (no per-file tracer), and the cached figure falls as speed
      rises.
- [x] **Raw SSD:** sequential 1 GiB O_DIRECT 349.9/339.5 MB/s; random 2.58 MB x200
      388.2 MB/s (p50 6.42 ms); 4 KiB random O_DIRECT from the C helper `raw4k.c` (one fd
      per thread; threads ~ QD): 1 thread 4,581 / 8 19,296 / 32 **24,102** / 64 24,258
      IOPS; Python probe 2,412 (QD1) / 7,039 (QD32), 3.4x lower because its blocking reads
      run in QD threads under the GIL; engine PLE probe 19,997 rows/s. `dd iflag=direct`
      failed (uutils dd 0.10.0, unaligned O_DIRECT buffer, EINVAL) - equivalent Python
      O_DIRECT used and documented.
- [x] **Derived:** PLE direct = 16 reads x 4 KiB = 64 KiB/tok ONE-TOKEN DESIGN bound
      (~3.0 MB/s at 46 tok/s; MTP 4-token window and mmap read-ahead add to that) ->
      24,102/16 = **1,506 tok/s** IOPS ceiling; measured traffic 85-137 MB/s cold and
      4.3-16.6 MB/s warm (2.33-2.92 MB/tok -> 133-166 tok/s ceiling); expert misses 63-67/tok
      x 2.58 MB = 163-173 MB/tok -> 2.2-2.4 tok/s at 388 MB/s, so no SATA SSD and not this
      drive serves them (46 tok/s would need ~7.5-8 GB/s; an NVMe at that rate is not
      excluded) and the 19.35 GiB mirror is mandatory. Measured 34.7-36.4 cold and 43-47
      warm, so the drive is not the limit (4.3-16.6 MB/s warm).
- [x] **README + artifacts:** README with the three arms, warm curve, raw drive, derived
      ceiling, verdict, limits, restore; 61 files (configs, four engine logs, four server
      logs, bench JSONs, redacted env dumps, raw tests, scripts). Bench index regenerated
      (`tools/bench_results_index.py`; `--check` ok).
- [x] **Restore verified:** llama-swap active, `qwen4-q6` answered "OK" on :8080 (first
      load 92 s; 74.2 tok/s on the verify), 8111 free, no SYCL engine, no code/config
      changes. **Story status: F7 implemented, awaiting quality review.**
