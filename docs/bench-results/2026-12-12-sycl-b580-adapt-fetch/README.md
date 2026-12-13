# F4 — SYCL `STRATA_SYCL_ADAPT_FETCH` (ADAPT_FETCH port) — implemented, verified, NOT adopted

Story F4 of the rev-2 SYCL-parity plan
(`.opencode/plan/2026-12-11-sycl-parity.md`), implemented 2026-12-12 in
`engine/sycl/` only, strict opt-in. **Verdict: the mechanism works as designed
(promotions fire through the tier's proven copy path, zero failures, no device-plan
races) but it does not produce pool-cost decay beyond the default tier's own
convergence on this rig, so it is NOT adopted — the shipped config keeps the gate
OFF.** The story's most valuable finding is a golden-identity hazard found and fixed
on the way (below).

## The switch

| Env | Default | Effect |
| --- | --- | --- |
| `STRATA_SYCL_ADAPT_FETCH=1` | unset | arms the port (strict `v[0]=='1'` gate, `sycl_adapt_fetch()`) |
| `STRATA_SYCL_ADAPT_FETCH_MIN` | `1.0` | routing count a fetched expert needs to be a promotion candidate (CUDA's default) |
| `STRATA_SYCL_ADAPT_FETCH_MARGIN` | `0.5` | count it must have over its victim (CUDA's default) |
| `STRATA_SYCL_WINDOW_STATS=1` | unset | diagnostic, works in BOTH arms: one line per decode verify window — `WSTAT win N T=x pool ms cpu_experts n pcie n promoted n` (pool ms = delta of `ExpertDispatch::ms_run`) |

Unset: no line, no log, no behavior change (verified — rung 2). Works in the shipped
loan/borrow config (unlike `STRATA_SYCL_MIRROR_ADAPT`, whose gate forbids it).
Refusals at wiring (each prints `STRATA_SYCL_ADAPT_FETCH is off (reason)`): adaptive
tier off / no GPU plan / no PCIe share / `MIRROR_ADAPT` armed (mutually exclusive) /
Q4S mixed-size blobs.

## Mechanism (CUDA parity notes)

1. **Usage-ranked PCIe share** (`sycl/src/core/expert_source.cpp`): with the gate
   armed the share `m` is the layer's most-routed *fetchable* misses (pinned,
   non-peer, non-helper) instead of the last `m` in routing order (CUDA
   `expert_source.cpp:5634-5651`). Implemented by REORDERING `distinct[]` so the
   chosen misses come last — the dispatch loop's own "last m misses" rule then picks
   exactly them, and the loop source stays byte-identical to the default path.
2. **Fetch-time candidate marking**: each fetched expert keeps its highest
   fetch-time routing count in `ExpertDispatch::fetch_cand` (CUDA gates on the count
   at fetch time, `:5729`); the tier consumes and zeroes it.
3. **Promotion round in the adaptive tier** (`sycl/src/program/generate.cpp`, the
   serve `adapt()` lambda): per layer, candidates (`fetch_cand >= fetch_min`, still
   non-resident, not peer/helper/remote-held, not already moved by the tier's own
   round) vs victims (least-routed residents not already taken), margin gate
   `cand >= victim + fetch_margin` (CUDA `:5745`). The swaps join the tier's own
   vector and ride the PROVEN copy path: same `adapt_stream` H2D from the pinned
   mirror, same `pending`/`apply_pending` commit, same residency upload before the
   next window — the in-flight device plan is never raced (same safe point as the
   tier's own swaps, `adapt_lag` default 1).

CUDA deltas (documented): the port has **no `fetch_pin` table** — promoted experts
are unprotected against the tier's own later rounds (the port's tier already evicts
profile-seeded experts the same way); the promotion round does not size-match
candidates (mixed-size blobs refused instead).

## The default-identity hazard (found, bisected, fixed) — the story's core finding

The first full-F4 build **broke the golden byte-identity with the gate OFF**: G3
("Output only the JSON") deterministically answered fenced (```` ```json ````)
instead of bare JSON, while G1/G2 stayed identical. Two launches of the F4 binary:
identical fenced text; the pre-F4 binary: unfenced, byte-identical to the reference.
Startup parameters were identical across the arms (probe 0.26/0.27 → refined 0.20,
2,012 slots, 621 borrowed) and the procenv dumps proved no env leaked — the binary
itself flipped G3's first token (a near-tie in the prefill logits, decided by the
last ULPs of the host-side activation-quant/dispatch FP codegen).

Bisect ladder (G3 canary probe = 2 requests, fresh server each):

| Probe | Tree | Verdict |
| --- | --- | --- |
| f4c/f4g1 | full F4 (v1: prepass + ternary in the dispatch loop + marking) | **FENCED** (2/2 launches, identical) |
| f4g0 | F4 hunks reverted, rebuilt | UNFENCED |
| f4b1 | hpp + generate.cpp hunks only (no expert_source.cpp) | UNFENCED → hpp layout + all generate.cpp hunks innocent |
| f4b2 | restructured es.cpp: helpers `noinline`, hot loop byte-identical, guarded calls outside the loop, nothing live across it | **FENCED** → the CALL SITES are the trigger |
| f4b3 | helpers defined (`used`) but call sites commented out | UNFENCED → not a TU-level effect |
| f4b4 | **final design**: `expert_pool_dispatch_multi_impl<bool FETCH>` template; the `if constexpr (FETCH)` blocks are discarded in the `<false>` instantiation, whose source is the shipping function's; a small public entry picks the instantiation | UNFENCED |

Lesson (worth a project-wide note): in this engine a *semantically dead* call site
inside `expert_pool_dispatch_multi` measurably shifts the golden text — the FP
codegen of that function's activation-quant path is golden-visible through the
prefill near-tie. Opt-in mechanisms that need a hook inside it must be compiled
out of the default instantiation (template + `if constexpr`), not merely guarded at
runtime. The same hazard did NOT apply to `generate.cpp` (hundreds of gated lines
there are harmless — f4b1).

## Verification ladder (final binary = f4b4 tree)

| Rung | Result |
| --- | --- |
| 1 build | PASS — `cmake --build build-sycl-q4lite` exit 0 (`f4-bisect-D-build.log`) |
| 2 default identity | **PASS** — `f4c2` suite: golden G1-G3 byte-identical vs the 3060 reference; zero `ADAPT_FETCH`/`WSTAT` lines in the control log; loan config intact (2,012 slots, borrows 621) |
| 3 functional ON | **PASS** — `f4on`: ARMED line, **114 promotion events (637 experts)** in the suite, 0 exchange/refill failures; `f4s1` smoke: promotions from window 5 |
| 4 decay (centerpiece) | **MECHANISM FIRES, NO DIFFERENTIAL DECAY** — see below |
| 5 golden ON | **SEMANTIC PASS** — `f4on` golden G1-G3 byte-identical even armed; G4 differs at char 124 (`"FizzBuzz"`→`"fizzbuzz"`, still-correct code); G5 differs at char 161 (both coherent); divergence is the expected device-of-compute effect |
| 6 A/B | **NO WIN** — decode best-of-3: control 37.1/50.2/47.4 (best 50.2, median 47.4) vs ON 38.0/48.1/48.0 (best 48.1, median 48.0); prompt-4K best-of-4: control 1,031.8 vs ON 1,039.0 (reconstructed prompt, 4,303 tokens — absolute values not comparable to the historical 4,105-token ~1,323; within-session A/B is) |
| 7 restore | DONE — 8111 free, llama-swap active, 3060 answers "RESTORED" on :8080, procenv dumps redacted at dump time |

### Rung 4 — per-window pool cost (`STRATA_SYCL_WINDOW_STATS`, shipping binary, 4×512-token generations/arm)

| | windows | first 20 (after win 1) | last 20 | steady state (win 100+) | promotions |
| --- | --- | --- | --- | --- | --- |
| control (gate off) | 1,020 | 25.13 ms/win | 10.30 (−59%) | ≈12.5 ms/win | 0 |
| ON (ADAPT_FETCH) | 989 | 22.13 ms/win | 14.76 (−33%) | ≈13.0 ms/win | 1,435 |

Both arms decay through warmup (the default tier's own convergence — the earlier
single-arm smoke's −89% was this transient, not a differential effect). In steady
state the arms are equal (12.5 vs 13.0 ms/window, within noise) while ON keeps
promoting (~30 per tier round, never settling). Reading: the promotion pool is
bounded by the PCIe share (steady-state pcie ≈ 6–9 experts/window against ≈110 CPU
misses — the CPU pool's bulk is outside the share by design, as on CUDA), and
without a `fetch_pin` analog the tier's own rounds re-evict what the fetch round
promotes, so promotions churn instead of accumulating. The decay the CUDA story
predicts needs the pin table the port lacks; that is a follow-on story, not a
bug in this port. Full bucket tables: `f4-decay-analysis.txt`.

## Adoption verdict

**Do not adopt.** No decode win (medians 47.4 vs 48.0 — inside launch variance),
no prompt win, steady-state pool cost equal, and the ON arm churns ~1.5
promotions/window forever. The config (`terminal/strata-qwen4-q6-intel.json`) is
unchanged — the gate stays OFF. The code stays on the branch as a strict opt-in
for a future pin-table story (the named fix candidate: protect fetch-promoted
experts from the tier's victim choice for N rounds, CUDA `fetch_pin` style).

## Deviations

- Rung 4 method: the trace build has no per-window pool scope (the pool sits in the
  unscoped gap inside `decode.verify`), so decay was measured with
  `STRATA_SYCL_WINDOW_STATS` on the shipping binary (direct pool measurement, no
  trace tax, works in both arms) instead of a `WORKLOAD_TRACE` rebuild pair.
- The F3 review carry-over note said the MIRROR_ADAPT gate block is
  `generate.cpp:6067-6073`; the measured block is 6065-6073 (refusal fprintf at
  6071) — cited as measured.
- `/tmp/opencode/a1-golden-3060.json` and `a1-prompt-4k.txt` were lost when the
  scratch dir was wiped mid-story. The golden reference was rebuilt from
  `f3{c,p,final}-golden.json` (all three verified byte-identical to the 3060
  reference for G1-G3 in the F3 story; archived as
  `reconstructed-a1-golden-3060.json`); the 4K prompt was regenerated
  (`reconstructed-a1-prompt-4k.txt`, 4,303 tokens) — prompt-4K absolutes are
  therefore not comparable to pre-wipe numbers, within-session A/B is.
- The pre-fix arms (`f4c`, `f4g0`, `f4g1`) are kept as the bisect trail; their
  suite numbers are superseded by `f4c2`/`f4on` (final binary).

## Artifacts

Code: `f4-final.patch` (the 11 F4 hunks), `full-uncommitted.patch` (F1-F4 carry-overs
included), `post-f4-files/` (the three touched files).
Builds: `f4-bisect-{A,B,C,D}-build.log` (D = final).
Bisect trail: `f4b{1,2,3,4}-g3-run{1,2}.txt` + `-engine-seg.log`, `f4s1-*` (ON smoke),
plus the pre-fix `f4c-*`, `f4g0-*`, `f4g1-*`.
Final arms: `f4c2-*` (control suite), `f4on-*` (ON suite), `f4d0-*` (control decay),
`f4d1-*` (ON decay) — each with `-golden/-decode/-prompt4k/-decay.json`,
`-engine-seg.log`, `-guardscan.txt`, `-procenv.txt` (redacted), `-server.log`.
Analysis: `f4-decay-analysis.txt`. Harness: `f4_arm.sh`, `f4_g3.sh`, `f4_decay.py`,
`f4_decay_analyze.py`. Reference: `reconstructed-a1-{golden-3060,prompt-4k}.*`.
