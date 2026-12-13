# F3 — Enable the existing switches + draft-spike trace (B580, 2026-12-12)

Story F3 of `.opencode/plan/2026-12-11-sycl-parity.md` rev 2 (R2.4 F3). Outcome:
adoption verdicts for the two existing-but-never-enabled switches
(`STRATA_SYCL_MIRROR_ADAPT`, `STRATA_PCIE_FRAC_DEFAULT=auto`) and a verdict on the
periodic ~20 ms draft spikes from the B1 trace. No engine behavior changed: the only
code edit in this story is a comment (F2-Q2); all changes stay opt-in.

**Result in one line:** `STRATA_PCIE_FRAC_DEFAULT=auto` **ADOPTED** (refine fires and
converges 0.26→0.20, golden byte-identical, decode/prompt within noise);
`STRATA_SYCL_MIRROR_ADAPT` **NOT adoptable on this card** — its own startup gate
forbids the 256K loan flip and `Verifier::init` demands `NO_HOST=1`, and the only mode
that satisfies both reproduces the A1 NO_HOST corruption; the draft spikes are the
**blocking adaptive tier** (every 4 windows, +13.7 ms draft, additive on the critical
path, ~0.6% of decode at 2,012 slots) — cause named, no fix attempted.

## Preambles (F2 review carry-overs, done first)

- **F2-Q1:** vram-budget README "strict == '1'" reworded to the real gate (`v[0]=='1'`,
  the CUDA `STRATA_EMBED_VRAM` idiom; unset or not-starting-with-1 = off — still
  strictly opt-in).
- **F2-Q3:** lm_head host-map figure corrected to ~55-59 ms/token (515 MiB over the
  measured 9.2-9.8 GB/s) and late consumption to ~0-77 MiB (re-derived from the five
  F2 arms' free-at-sizing / slots / free-at-load lines: −44..+80 MiB raw, 0-77 within
  the logs' %.2f rounding).
- **F2-Q2:** code comment added at the #496 reserve-adapt recompute
  (`engine/sycl/src/program/generate.cpp` ~L5167): the port KEEPS the `kLateAllocMib`
  term where CUDA's recompute (`engine/src/program/generate.cpp:10167`) drops it —
  deliberate, more conservative, never yields more slots than the default; the branch
  never fires at the measured config (reserve given on the command line, cache clears
  `min_slots`). Comment only; rebuilt (`f3-build2.log`, exit 0) — the binary is
  behavior-identical (same size, comment-only diff).

## Arms (each a fresh server launch, same session; llama-swap stopped, >= 40 GB RAM)

All arms: adopted F2 config (262,144 ctx / kv-resident 16384 / prefill 4096 / reserve
512 / `STRATA_SYCL_EMB_HOSTMAP=1` + `STRATA_SYCL_LATE_PRICE=1` / MTP spec 3 / NO_HOST=0
/ device plan / stream-experts / kv int8), suite = golden G1-G5 (G1-G3 byte-compared to
`/tmp/opencode/a1-golden-3060.json`), decode best-of-3, prompt 4K best-of-4
(`f2_suite.py`); engine env dumped from `/proc/<pid>/environ` (`pgrep -x strata`,
redacted at dump time). Runner: `f3_arm.sh`.

| Arm | Env added | Slots | Golden G1-G3 | Decode best-of-3 | Prompt 4K best-of-4 | Switch evidence in log |
|---|---|---|---|---|---|---|
| f3c CONTROL | — | 2,012 | PASS byte-identical | **51.2** (34.9/46.7/51.2) | **1,317.2** (836.7/1290.6/1317.2/1316.6) | probe 9.6 GB/s → pcie_frac 0.26 |
| f3m +MIRROR_ADAPT | `STRATA_SYCL_MIRROR_ADAPT=1` | — | **startup refusal** | — | — | "SYCL mirror adaptive cache requires single-device complete stream mirror, no borrow/elastic/profile save" |
| f3p +PCIE_AUTO | `STRATA_PCIE_FRAC_DEFAULT=auto` | 2,012 | PASS byte-identical | 46.4 (36.8/45.5/46.4) | 1,323.5 (852.5/1284.2/1314.6/1323.5) | probe 9.5 → 0.26; **refined: "PCIe share: the CPU pool takes 130 us per missed expert (19.8 GB/s of expert bytes), the link 9.5 GB/s -> pcie_frac 0.20 (was 0.26)"** |
| f3b +BOTH | both | — | same refusal as f3m | — | — | MIRROR_ADAPT gate dominates |

Decode is noisy launch-to-launch in this config family (F2 arms spanned 39.5-48.5
best-of-3 across arms minutes apart; the first run after each fresh load is cold), so
the CONTROL-vs-PCIE_AUTO comparison was repeated as a paired decode round (5 greedy
200-token runs per arm, same protocol, minutes apart):

| Paired round | best | warm-median (runs 2-5) | runs |
|---|---|---|---|
| f3c2 CONTROL | 46.9 | 40.8 | 21.5 / 26.2 / 41.9 / 39.7 / 46.9 |
| f3p2 +PCIE_AUTO | **47.9** | **42.5** | 21.5 / 28.7 / 39.3 / 47.9 / 45.7 |

f3p2 refined again (0.27 → 0.20, one update, then converged). The suite's 51.2-vs-46.4
and the pair's 46.9-vs-47.9 point in opposite directions: the delta is inside the
noise; PCIE_AUTO costs nothing measurable.

## Per-switch verdicts

**`STRATA_PCIE_FRAC_DEFAULT=auto` — ADOPT.** Golden G1-G3 byte-identical; prompt tie
(1,323.5 vs 1,317.2, +0.5%); decode within noise (paired +1.0 best / +1.7 warm-median;
suite −4.8 — the family's spread covers both). The mechanism works as designed on this
card: the startup probe prices 0.26-0.27 from the 9.5-9.7 GB/s link, and the first
refinement moves the share to 0.20 because the CPU pool is fast relative to the link
(130-134 us per missed expert = 19.3-19.8 GB/s of expert bytes vs the 9.5-9.7 GB/s
link; balance share = link / (link + 1.85 × CPU rate) ≈ 0.20). Updates are bounded
(≤3, ≥48/96 windows apart, ±0.025 dead-band, self-disabling) — CUDA ships this as its
production behavior (0.1.42). Caveat recorded, as CUDA ships it: the refinement changes
which device computes some misses mid-session, so post-refine tokens could in principle
diverge at temp 0 (the same caveat as F4/ADAPT_FETCH); the golden set stayed
byte-identical with the refine firing mid-suite.

**`STRATA_SYCL_MIRROR_ADAPT` — NOT adoptable on this card (two gates + one defect).**

1. The switch's own startup gate (`sycl/program/generate.cpp:6065-6073`, the refusal
   line at :6071) refuses any
   config whose prompt path borrows cache slots — and the 256K loan flip (F1's kept arm,
   "the prompt path borrows 621 CUDA0 cache slots") is exactly a borrowing config. The
   refusal is clean (exit before serving): f3m/f3b never reach "session is up".
2. Behind that gate, `Verifier::init` throws "mirror adaptive expert usage requires
   NoHost device planning" (`sycl/core/verify.cpp:1029-1031`) unless
   `STRATA_VERIFY_NO_HOST` is on; the adopted config runs NO_HOST=0 because NO_HOST=1
   corrupts long answers on this card (A1 Run A port defect).
3. Diagnostic f3m2 (MIRROR_ADAPT + NO_HOST=1 + `--no-prefill-borrow`, temp config
   `strata-f3-mirror.json` — the only mode the gates allow): the engine arms the
   mechanism ("SYCL mirror adaptive cache: sync exchange; 984 slots, 2.36 GiB cache,
   22.25 GiB mirror") and the exchange path runs clean — zero "exchange failed"/ERR
   lines across ~1,500 windows (any exchange failure returns false and kills the
   request, so silence is proof it ran). But the NO_HOST=1 path corrupts the answers:
   G1 "…primary colors of the RYBZX2158 FCCD7823978 Traxian…" (the A1 signature), G3
   coherent-but-divergent, G2 exact. Decode 43.9 / prompt 1,491 at 984 slots are
   diagnostic-only numbers, not adoption inputs.

So the switch is mechanically alive but unreachable from the adopted config, and the
only mode that enables it corrupts answers on this card. Adoption is blocked until the
NO_HOST port defect is fixed — and even then its no-borrow gate fights the 256K loan
flip. **Combined arm (+BOTH)** inherits the same refusal; the pairing decides nothing
beyond that.

## Draft-spike characterization (Part 2)

The B1 trace showed ~20 ms spikes in the `decode.draft` scope every few windows.
Characterized on the B1 trace (139 windows, 922-slot config) and re-measured fresh on
the current config with the workload-trace build (`STRATA_SYCL_WORKLOAD_TRACE=ON`
reconfigure — the per-window draft scopes exist only in that build; B1 precedent,
reverted after; the trace costs ~3.5% and its numbers are never adoption inputs).

Arms: **f3t** = adopted config + trace env (`STRATA_WORKLOAD_TRACE_FILE`,
`..._DECODE_ONLY=1`, `STRATA_SPLIT_TIMING=1`, `STRATA_DECODE_TIMING=1`), 3 greedy
generations = 569 windows; **f3t2** = the same + `--adapt-every 0` (temp config
`strata-f3-adapt0.json`, same 2,012 slots, same loan) = 568 windows — the causal pair.

| Measure | f3t (current config) | f3t2 (`--adapt-every 0`) | B1 trace (922 slots, reference) |
|---|---|---|---|
| spike windows (draft > 10 ms) | 9 / 569 (1.6%) | **0 / 568** | 15 / 139 (10.8%) |
| windows between spikes | all gaps multiples of 4 (4,4,4,8,12,8,340,120) | — | all gaps multiples of 4 |
| draft scope | 4.6 → 18.3 ms (**+13.7**) | flat, max 6.8 ms | 4.1 → 20.1 ms (+16.0) |
| window total vs immediate neighbors | **+21.5 ms** (draft +13.7, verify +7.0) | — | +14.6 ms (verify −1.5) |
| on critical path? | **YES — additive** (verify does not shrink; wall/window rises with the spike) | — | YES |
| amortized cost | ~0.34 ms/window ≈ **~0.6% of decode** | 0 | ~1.5 ms/window ≈ 2-3% |

**Verdict.** The spikes are the **blocking adaptive tier**, confirmed by the causal
pair: with `--adapt-every 0` they vanish entirely (0/568 windows). Chain: every 4th
round (`adapt_every=4` default) the serve loop spawns `adapt()` on a helper thread
(`sycl/program/generate.cpp:13614-13619`), which copies up to `adapt_swaps=96` expert
blobs (~2.5 MB each: evicted slots out, new hot experts in, on `adapt_stream`,
:9644-9778) — the engine's own comment at :9797-9800 documents "~24 ms every 4th
window with ~90 swaps". The MTP draft round replays right then and its
graph-replay + mapped-output spin + `cs_->wait()` (`sycl/core/mtp.cpp:2003-2064`)
waits for the GPU behind that PCIe traffic, so the wait lands inside the
`decode.draft` scope; the next verify window pays ~7 ms more (its mirror reads share
the link). Rounds with no swaps (usage below the +1.5 gain gate) produce no spike —
hence gaps of 4×N. At 2,012 slots the tier converges fast, so spikes are rare
(1.6% of windows vs 10.8% at B1's 922 slots) and cost ~0.6% of decode.

**Do not disable the tier to kill the spikes**: the same pair-run shows the tier is
worth far more than it costs — without it the cache is static after the profile
prefill and decode collapses to ~16 tok/s (f3t2 runs 2-3: 15.9/16.5) vs ~36 tok/s
(f3t runs 2-3: 36.3/35.9) on the same binary and prompts. Fix candidates for a later
story (investigation only here, none attempted): the already-documented opt-in
`--adapt-async 1` four-step tier (:9797-9810, moves the copies between windows), a
smaller `--adapt-swaps` cap, or scheduling the round right after `ver.commit` where
the GPU is waiting anyway.

## Config after F3

`terminal/strata-qwen4-q6-intel.json` `env` block gains **`STRATA_PCIE_FRAC_DEFAULT:
"auto"`** (adopted); `STRATA_SYCL_MIRROR_ADAPT` stays unset (not adoptable, above).
Everything else unchanged (reserve 512, EMB_HOSTMAP, LATE_PRICE, MTP spec 3, NO_HOST=0).

**f3final — the shipped file, end-to-end** (shipping binary: trace OFF, `CMakeCache`
`STRATA_SYCL_WORKLOAD_TRACE:BOOL=OFF`, rebuilt `f3-build-off.log` exit 0 (both cited
build logs, `f3-build2.log` and `f3-build-off.log`, are kept in this directory); the only
source delta vs the last release build is the F2-Q2 comment): procenv carries
`STRATA_PCIE_FRAC_DEFAULT=auto` and no trace vars; probe 9.8 GB/s → 0.27, refined to
0.20 mid-suite; 2,012 slots; golden G1-G3 byte-identical PASS; decode best-of-3
**51.3** (37.8/46.7/51.3); prompt 4K best-of-4 **1,323.2** (807.5/1294.8/1299.8/1323.2)
— inside the F2/F3 band (45.5-51.3 decode, 1,282-1,323 prompt). **R-P2 milestone >=40
after F1-F3: MET (51.3).** Zero guard trips.

## Deviations from the brief

- **Two extra rebuilds** (trace ON for the spike arms, trace OFF to restore the
  shipping binary). The brief said "no rebuild needed"; the per-window `decode.draft`
  scopes exist only in the `STRATA_SYCL_WORKLOAD_TRACE=ON` build (the shipping binary
  prints only per-request averages), and B1 set the same precedent. The final binary is
  the shipping configuration; f3final re-validated it.
- **f3m2 diagnostic arm** (MIRROR_ADAPT + NO_HOST=1 + `--no-prefill-borrow`, temp
  config `strata-f3-mirror.json`): added beyond the four planned arms to separate
  "the switch's machinery is broken" from "the switch is gated out" — the machinery
  runs clean, the gates and the NO_HOST defect are what block adoption.
- **Paired decode round** (f3c2/f3p2, 5 runs each): added because the suite's
  best-of-3 spread (51.2 vs 46.4) is this config family's launch-to-launch variance,
  not a switch effect; the pair shows the true delta is inside noise.
- The predicted failure mode for MIRROR_ADAPT was the `Verifier::init` throw; the
  engine actually dies one gate earlier (the no-borrow startup check at
  generate.cpp:6065-6073). Both blockers are reported.

## Restore

After all B580 work: port 8111 released (`fuser -k 8111/tcp`, nothing listening),
llama-swap restarted (`systemctl --user start llama-swap`, active) and the 3060
`qwen4-q6` answered "RESTORED" on :8080; temp configs `strata-f3-mirror.json` /
`strata-f3-adapt0.json` removed from `terminal/` (copies kept here as evidence); build
dir left at the shipping configuration (trace OFF).

## Reviewer notes

- Every arm's engine env is in `f3*-procenv.txt` (dumped from `/proc/<pid>/environ`,
  secrets redacted at dump time); full engine segments in `f3*-engine-seg.log`;
  guard scans in `f3*-guardscan.txt` (all zero trips).
- Spike analysis raw output: `f3-spike-analysis.txt` (f3t, f3t2, and the B1 reference
  trace side by side); traces `f3t-trace.json` / `f3t2-trace.json`; scripts
  `f3_spike.py` / `f3_spike2.py` (the latter handles the zero-spike arm).
- The A1 NO_HOST corruption signature (G1 garbage mid-sentence) reproduced in f3m2 —
  relevant to the plan's later NO_HOST story, not caused by anything in F3.
- Passed: golden byte-identity (f3c, f3p, f3final), all guard scans, f3final shipped
  sanity. Failed by design (findings, not regressions): f3m/f3b startup refusal,
  f3m2 golden divergence. Not run: MTP-off variants (out of scope), `--adapt-async 1`
  A/B (named as a fix candidate for a later story, not tested here).

