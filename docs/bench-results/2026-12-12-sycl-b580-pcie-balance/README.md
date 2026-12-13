# F5 — SYCL B580: STRATA_SYCL_PCIE_BALANCE (per-window CPU↔PCIe rebalance port)

Date: 2026-12-13. Plan: `.opencode/plan/2026-12-11-sycl-parity.md`, story F5 (rev-2,
R2.4). Implementer: session-model-implementer (retry after the infra incident).
Machine: Ryzen 9 7900X + Intel Arc B580 12 GiB (`ONEAPI_DEVICE_SELECTOR=level_zero:0`),
oneAPI 2025.2, model `Qwen4-35B-A3B-GGUF/UD-Q6_K_XL`, config
`terminal/strata-qwen4-q6-intel.json` (256K ctx, kv-resident 16384, prefill 4096,
reserve 512, MTP spec 3, PcieAuto, NO_HOST=0, device plan). Engine build:
`build-sycl-q4lite` (`f5-build.log`, exit 0).

**Verdict: implemented and verified, NOT adopted — the pre-registered rule failed on
conditions (b) and (c). `STRATA_SYCL_PCIE_BALANCE` stays out of the shipped config;
the default path is byte-identical to the F4b baseline (proven twice before any ON
measurement).**

## What was ported

CUDA's `STRATA_PCIE_BALANCE` (`engine/include/strata/core/expert_source.hpp:441-529`,
`engine/src/core/verify.cpp:5365-5376/:5457`, `engine/src/core/expert_source.cpp:5622-5629`,
`engine/src/program/generate.cpp:6061-6068/:23591`), behind strict opt-in
`STRATA_SYCL_PCIE_BALANCE=1`, `engine/sycl/` only:

- `PcieModel` ported **verbatim** (CPU fit `a + c·n_c + d·n_p` / `p0`, GPU fit
  `g0 + g·n_p`, λ=0.995 forgetting, ridge Gauss-Jordan solve once a window,
  `ready()` = on ∧ ncpu≥8 ∧ ngpu_p≥4, `pick` minimizes max(GPU, CPU) over the PCIe
  count k, explore flips one expert every 64th miss layer).
- Dispatch: template now `<bool FETCH, bool BAL>` (the F4 `if constexpr` pattern —
  the shipping `<false,false>` instantiation's source is the default path's byte for
  byte; a guarded never-taken call site is forbidden per the F4 codegen-drift
  finding). `pick` replaces the static share once ready; the static (PcieAuto-refined)
  share is pick's fallback until then — CUDA's production composition of PcieAuto +
  PCIE_BALANCE. `cpu_jobs` rides the sink (CUDA `expert_source.cpp:6032` analog).
- Verifier: per-step record (CPU jobs, PCIe count, pool ms) and per-window solve in
  the main window loop only (single-stage wiring gate).
- Serve wiring: refuses on `--pcie-frac` / no GPU plan / layer split / batch;
  per-request pause while a request pins its own frac (CUDA `:23591` analog).

**Port deltas (documented in code):** (1) CUDA stamps the GPU's time *inside* the
captured graph (spin-wait GPU clock stamps, `verify.cpp:3846/3861/3898`); the port's
captured segments carry no stamps and adding stamp kernels would change the captured
graph. The port instead closes each step's sample with the **next step's host-measured
doorbell wait** (`b−a`): the GPU's excess over the CPU pool for that layer. The
window's last step has no next doorbell — its sample is dropped. Waits ≥1000 ms are
skipped. (2) Pause condition `req_pcie_frac != o.pcie_frac` (the port has no
`req_pcie_set` bool; PcieAuto moves both together, so the auto-refine never pauses).

## Pre-registered adoption rule (stated in the plan BEFORE measuring)

Adopt into the config ONLY if ALL of:
(a) **genuine adaptation** — ready line fires AND steady pcie/window VARIES with the
    measured costs, clearly beyond the control's near-constant ~7.35/win;
(b) **steady critical per-window term** `pool + wait` ms/window (win 100+, WSTAT,
    same formula both arms) BELOW control — the port's window loop is serial per
    layer (host wall ≈ pool + GPU excess), so pool alone would let a split that only
    moves work to the link look like a win;
(c) **decode win** beyond paired-round noise (best-of-3 medians; paired rounds when
    medians within ~5).
Any condition fails → keep OFF, report honestly.

## Rung results

| Rung | Result |
|---|---|
| 1 Build | PASS (`f5-build.log`) |
| 2 Gate-off byte-identity ×2 | **PASS** — `f5-c1`+`f5-c2`, two launches: golden G1–G3 byte-identical vs the copied 3060 reference, ZERO PCIE_BALANCE/WSTAT/balance lines with env unset, loan config intact (2,105 slots, PcieAuto 0.27→0.20). Done before any ON measurement. |
| 3 Functional ON | **PASS** — `f5-on1`+`f5-on2`: ARMED line, ready line, 0 errors, procenv diff = exactly one env (`f5-d0` vs `f5-d1` likewise). |
| 4 Steady A/B (WSTAT, ≥100 windows) | **FAIL (b)** — see table below. |
| 5 Decode / prompt-4K | **FAIL (c)** — decode median 46.8 vs 49.1 control (−2.3, no win); prompt-4K unchanged (prefill is not the mechanism's path). |
| 6 Golden ON semantic | **PASS** — G1–G3 byte-identical even ON (they finish before the fits are ready); G4/G5 diverge early but stay coherent and correct (below). |
| 7 Adoption | **KEEP OFF** — (a) passed, (b) and (c) failed. |
| 8 Restore | 8111 free, llama-swap active, 3060 answers "RESTORED" on :8080. |

### Steady A/B (decay arms, 4×512-token runs, WSTAT both arms)

| arm | env | n (win≥100) | pool ms/win | wait ms/win | **pool+wait** | pcie/win mean | pcie stdev | pcie=0 wins |
|---|---|---|---|---|---|---|---|---|
| `f5-d0` control | WSTAT | 924 | 13.42 | 19.05 | **32.48** | 7.84 | 9.11 | 136 (14.7%) |
| `f5-d1` balance | WSTAT + PCIE_BALANCE | 903 | 9.75 | 24.00 | **33.75 (+3.9%)** | 50.59 | 52.86 | 12 (1.3%) |

Deeper windows agree: win≥300 32.21 vs 33.27; win≥500 32.55 vs 33.27. The ON arm's
settled means are above control (win≥300/≥500 cumulative, last-200 block 32.33 vs 32.02,
last-300 32.69 vs 32.22); its best 20-window buckets (~27–30) are transient excursions.
One caveat, stated precisely (F5-Q1): the ON arm's final 100-window block reads 32.00 vs
the control's 32.42 — 1.3% below, inside the block-to-block spread both arms show — so
"never settles below control" holds for the cumulative deep means and the 200/300-window
blocks, not for every 100-window block. The verdict does not rest on it: condition (c)
(decode, −2.3 median) fails independently.

### Adaptation evidence (condition (a) — PASS)

The split genuinely adapts: pcie/window moves from the control's near-constant
7.84±9.1 (14.7% of windows take zero PCIe experts) to 50.6±52.9, with 20-window
bucket means swinging 14.5→149.5 as the fits move, and the ready line firing on both
ON launches. The fits themselves vary launch to launch — on1 solved
`CPU 0 + 159 us/expert + 10 us/PCIe, GPU 2127 + 55 us/PCIe`; on2 solved
`CPU 0 + 176 + 176, GPU 2052 + 0` — i.e. the model is live, not a re-derived
constant. Condition (a) passes on its own terms.

### Decode / prompt-4K (condition (c) — FAIL)

| arm | decode runs (tok/s) | median | best | prompt-4K best |
|---|---|---|---|---|
| control (`f5-c1`,`f5-c2`) | 40.1, 50.3, 47.9, 37.2, 52.3, 53.1 | 49.1 | 53.1 | 1038.3 |
| ON (`f5-on1`,`f5-on2`) | 35.9, 47.6, 48.3, 36.5, 46.4, 47.2 | 46.8 | 48.3 | 1037.4 |

Median −2.3 tok/s, best −4.8: no win, so no paired rounds were needed (the rule
calls for them only when medians are within ~5 and a win is claimed). prompt-4K is
unchanged within run-to-run noise, as expected.

### Golden ON semantics (rung 6 — PASS)

`f5-on1` vs `f5-c1`: G4 first differs at char 124 (`"fizzbuzz"` → `"FizzBuzz"` — both
correct FizzBuzz implementations); G5 first differs at char 32 (different opening
phrasing of the same heat-pump explanation; the ON tail is coherent and complete).
Per F4b-Q2, G4/G5 carry run-to-run nondeterminism even at temp 0 — judged for
coherence, not byte-equality. G1–G3 stayed byte-identical in the ON arms.

## Why it lost (interpretation — unconfirmed static analysis, not measured causation)

`pick` minimizes **max(GPU, CPU)** per layer — correct on CUDA, where the CPU pool
and the GPU overlap inside the window. The port's window loop is serial per layer:
the host wall is ≈ **pool + GPU excess**, and the doorbell-wait proxy reports only
the GPU time the host had not already hidden behind the pool — step k's PCIe copy
partly overlaps step k+1's CPU pool, so the GPU side of the fit reads cheap. The
fitted costs (PCIe expert ≈ 10–176 µs to the pool vs a CPU expert ≈ 159–176 µs;
GPU slope 0–55 µs on a 2.1 ms base) make PCIe look cheap on both sides, so `pick`
over-provisions the link (7.8→50.6 experts/window): the pool drops 13.4→9.8 ms but
the wait rises 19.0→24.0 — the serialized loop pays the sum, not the max. The
documented port delta (no in-graph stamps) is exactly what the rule was written to
catch: the mechanism adapts, but on this host it optimizes an objective that does
not match the critical path. Fixing it means stamped waits in the captured segments
(graph-shape change, out of F5's scope) or a serial-aware objective (a different
mechanism than CUDA's — inventing, not porting).

## Decode vs R-P2

R-P2 targets ≥65 tok/s decode after F4–F5. F5 is not adopted; the shipped baseline
stays the F4b state, measured here at best-of-3 **53.1** (band 48–53 across launches).
**R-P2 is not met.** Per the plan, the next step is a fresh trace story on the
window-loop interleave (the same serialization this story's loss points at), not
another split knob.

## Artifacts

- `f5-final.patch` — the F5 diff (pre-F5 tree reconstructed from the F4b snapshot +
  reverse-applied edits; forward-apply verified byte-identical to the shipped tree).
- `post-f5-files/` — the five touched files as shipped.
- `f5-build.log`; harnesses `f5_arm.sh` (hardened: waits for 8111 release),
  `f5_suite.py`, `f5_decay.py`, `f5_decay_analyze.py` (new `wait` column).
- Per arm (`f5-c1`, `f5-c2`, `f5-on1`, `f5-on2`, `f5-d0`, `f5-d1`):
  `*-engine-seg.log`, `*-server.log`, `*-procenv.txt` (redacted at dump time; the
  only cross-arm diff is the story env), `*-guardscan.txt`, `*-vram.txt`,
  `*-golden.json`, `*-decode.json`, `*-prompt4k.json`, `*-decay.json`.
- `f5-d0-analysis.txt`, `f5-d1-analysis.txt` — bucketed WSTAT curves.
- `golden-reference-3060.json`, `prompt-4k.txt` — copied references (md5 verified).

Notes: the first `f5-d0` attempt hit a port-8111 collision with the previous arm's
teardown; the arm script now waits for the port to release and the arm was re-run
clean (all shipped `f5-d0-*` artifacts are from the clean run). The `Killed` line at
the end of suite logs is the harness's own `fuser -k` teardown.
