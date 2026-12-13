# F4b — SYCL fetch-pin analog + settling experiment — implemented, verified, NOT adopted

Story F4b of the rev-2 SYCL-parity plan (`.opencode/plan/2026-12-11-sycl-parity.md`,
F4's named follow-on per F4-Q2), implemented 2026-12-12 in `engine/sycl/` only, same
strict `STRATA_SYCL_ADAPT_FETCH=1` gate, no new env. **Verdict: the settling experiment
is decisive and NEGATIVE for the pin hypothesis — with promotions protected from
eviction by construction, the fetch round still churns (~1.43 promotions/window forever,
no plateau), the pinned set grows linearly (485 by window 1,000), and steady-state pool
(14.0 vs 13.0 ms/window) and PCIe fetches (11.0 vs 7.4/window) are ABOVE control, not
below. The config keeps the gate OFF. The run's core hypothesis — "F4 churned because
the tier re-evicts what the fetch round promotes; a pin table fixes decay" — is CLOSED
in the negative direction: the ADAPT_FETCH ceiling is the PCIe-share size / window
structure, not the missing pin. F5 (PCIE_BALANCE) becomes the priority; F6 states the
honest ceiling.**

## The switch (unchanged from F4 — pin rides the same gate)

| Env | Default | Effect |
| --- | --- | --- |
| `STRATA_SYCL_ADAPT_FETCH=1` | unset | arms the port (strict `v[0]=='1'` gate); F4b adds the fetch-pin table under the SAME gate — no new env |
| `STRATA_SYCL_ADAPT_FETCH_MIN` / `_MARGIN` | `1.0` / `0.5` | unchanged (CUDA's defaults) |
| `STRATA_SYCL_WINDOW_STATS=1` | unset | diagnostic, both arms; the WSTAT line gains a `pinned N` column (cumulative pinned set; 0 with the gate off) |

Gate-off inertness: `fetch_pin` is an empty `std::vector` unless the gate arms
(`assign` happens only in the armed branch); both victim selections check
`fetch_pin.empty() ||` first, so the default path takes one predictable-false branch in
`generate.cpp` (a TU F4's bisect proved golden-innocent — f4b1). Nothing was added to
`expert_source.cpp`/`hpp`, so the `if constexpr (FETCH)` dispatch instantiation is
untouched and the FP-codegen hazard zone is not entered.

## Pin semantics ported (CUDA reference + deltas)

CUDA's fetch-pin (`engine/src/core/expert_source.cpp:5736` victim skip; built at
`engine/src/program/generate.cpp:16215-16239`): `pinned_pair` is set ONCE at startup
from the profile (tiny-cache / `STRATA_CACHE_PIN_FRAC`), covers profile-seeded
residents, and is **never released — neither timed nor usage-decayed**. Both CUDA
victim selections skip pinned experts: the in-dispatch fetch promotion round
(`expert_source.cpp:5736`) and the serve tier's own round
(`generate.cpp:16633/16663/16708`).

The port mirrors those semantics, applied to what the promotion round admits:

1. **Table**: `std::vector<uint8_t> fetch_pin` (one byte per layer×expert, 12 KiB),
   declared next to the ADAPT_FETCH wiring, armed only in the gate's armed branch.
2. **Set**: when the promotion round's swap for expert `e` survives BOTH the tier's
   `adapt_swaps` budget truncation AND `resident_stage_swaps` (which drops what it
   cannot stage), `fetch_pin[lb+e] = 1` — i.e. exactly when the promotion is committed
   to the copy path. A truncated/unstageable admit is NOT pinned (its expert never left
   RAM). Truncation is common: 1,345 promotion attempts produced 485 pins in the decay
   run (the tier's own higher-gain swaps win most of the budget).
3. **Respected by BOTH rounds**: the tier's own round (`generate.cpp` victim loop) and
   the promotion round's victim list both skip `fetch_pin != 0` residents — the same
   shape as CUDA's `pinned_pair.empty() || pinned_pair[...] == 0` guard.
4. **Release**: never (CUDA parity — CUDA's pin is static, not usage-decayed; verified
   by reading both CUDA sites). Paths that take a slot without asking the tier (the
   prompt's 621-slot loan, the VRAM guard's shrink) can leave a stale pin on a
   non-resident expert: inert, since only residents are ever victims, and the loan
   refills its slots after the prompt.
5. **Deltas vs CUDA** (documented): CUDA pins profile experts at startup; the port
   pins fetch admits as they commit (the story's direction). CUDA's pin protects
   against the fetch round; the port protects against both rounds (the story's ask).
   The port's pin count grows at runtime; CUDA's is fixed at startup.

## Pre-registered adoption rule (stated before measuring, per the brief)

Adopt ONLY if **(1)** the promoted-per-bucket curve PLATEAUS (accumulation) instead of
churning linearly, **AND (2)** steady-state pool ms AND pcie/window are BELOW control,
**AND (3)** a decode win beyond launch noise (best-of-3 + medians; paired rounds if the
medians are within ~5). If promotions accumulate but pool/pcie do NOT drop, or drop
without a decode win → keep OFF and report: the ADAPT_FETCH ceiling is the PCIe-share
size / window structure, F5 becomes the priority, F6 states the honest ceiling. Pin
tunables: at most ONE extra arm (e.g. pin duration) — not run, see the verdict.

## Verification ladder

| Rung | Result |
| --- | --- |
| 0 analyze-script fix (F4-Q1) | DONE — `f4b_decay_analyze.py`: `tail = rows[bucket:]` → `rows[1:]` (the F4 "first 20 (after win 1)" was really windows 21-40); adds the `pinned` column + settling-shape verdict. Re-running it on the F4 arms (`f4-reanalysis-fixed-labels.txt`): control first-20 39.54 (was printed 25.13) → last-20 10.30 (−73.9%); ON 40.70 (was 22.13) → 14.76 (−63.7%); steady-state numbers unchanged (12.52 vs 12.96) |
| 1 build | PASS — `cmake --build build-sycl-q4lite` exit 0 (`f4b-build.log`) |
| 2 gate-off identity (MANDATORY, before any ON measurement) | **PASS** — `f4b-c1` suite: golden G1-G3 byte-identical vs the copied reference (`golden-reference-3060.json`); ZERO `ADAPT_FETCH`/`WSTAT`/pin lines in the control log; loan config intact (2,144 slots, 621 borrowed). Repeat launch `f4b-c2` also byte-identical (two independent control launches) |
| 3 functional ON | **PASS** — `f4b-on1`: ARMED line names the pin; **110 promotion events (622 experts)**, 0 exchange/refill failures; procenv diff vs control = exactly `STRATA_SYCL_ADAPT_FETCH=1`. Pinned set grows (decay arm below) |
| 4 settling experiment (centerpiece) | **DECISIVE, NEGATIVE** — see below |
| 5 golden ON | **SEMANTIC PASS** — `f4b-on1` golden G1-G3 byte-identical even armed; G4 differs at char 124 (`"fizzbuzz"`→`"FizzBuzz"` string literal — still-correct code); G5 differs at char 0 (ON adds a markdown heading; both coherent, on-topic). Expected device-of-compute effect; note the control's own G5 wording differs from F4's control run (run-to-run nondeterminism, D1) |
| 6 decode A/B | **NO WIN** — control pooled medians 50.5/48.7 (n=3+3, best 51.1/51.8) vs ON 48.3 (best 48.4): delta −1.3 tok/s on pooled medians, inside the 37-50 launch band and in the WRONG direction for a win. Paired rounds not run: adoption was already dead on (1)+(2), and a win would need ON ABOVE control, not within ~5 of it. Prompt-4K warm best 1,046.5/1,031.0 ctrl vs 1,036.0 ON — no win |
| 7 restore | DONE — 8111 free, llama-swap active, 3060 answers "RESTORED" on :8080, `engine_backend` still `cuda`; procenv dumps redacted at dump time; RAM dance before the arms (llama-swap stopped, no `build-cuda-q4lite` process, 40,834 MB avail) |

## Rung 4 — the settling experiment (same discipline as F4 rung 4)

Same binary, same 4×512-token temp-0 workload, `STRATA_SYCL_WINDOW_STATS=1` BOTH arms,
procenv diff = the one env var (`diff f4b-d0-procenv.txt f4b-d1-procenv.txt` →
`> STRATA_SYCL_ADAPT_FETCH=1`). Control 993 windows, ON 1,001 (≥100 steady each).
Full bucket tables: `f4b-settling-analysis.txt`.

| | windows | first 20 (after win 1) | last 20 | steady (win 100+) pool | cpu/win | pcie/win | promotions | pinned (final) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control (gate off) | 993 | 39.81 ms/win | 13.27 (−66.7%) | **13.00 ms/win** | 120.9 | 7.35 | 0 | 0 |
| ON (ADAPT_FETCH + pin) | 1,001 | 40.70 ms/win | 15.54 (−61.8%) | **14.04 ms/win** | 131.2 | 11.00 | 1,345 (1.43/win) | **485** |

**(1) Plateau? NO.** Steady promotions per bucket:
`[33,20,24,24,19,46,23,49,8,25,47,51,37,38,42,30,34,25,29,42,16,26,24,39,33,38,24,25,20,29,25,20,38,23,19,18,40,25,26,38,15,26,16,8,19,13]`
— still promoting at window ~1,000, the same rate as F4's pin-less churn (1.49/win).
The pinned set DOES accumulate (0→1→13→55→142→276→427→485, ~0.48/window, monotonic —
the pin mechanism works: pins are set at commit and never released), but accumulation
of protected experts does not slow the promotion rate.

**(2) Pool/pcie below control? NO — ABOVE.** Pool +1.04 ms/window (+8%), pcie +3.65/win
(+50%), cpu +10.3/win. The ON arm's pool spikes track its pcie spikes at each new
generation's routing shift (win 241-260: pool 20.3 / pcie 22.3; win 481-500: pool 25.9 /
pcie 32.6): a routing shift makes the share fetch new experts, the fetch round promotes
anything routed >= 1.0 over the coldest UNPINNED resident (usage < 0.5 passes the margin
gate), the evicted resident may be routed later (new CPU miss or new fetch), and the
pinned experts from the previous generation's hot set hold slots they no longer need —
permanently.

**(3) Decode win? NO** (rung 6 above).

### Why the hypothesis closed — reading

F4's "the tier re-evicts what the fetch round promotes" was one cause of churn, but
pinning it away exposes the real ceiling: the promotion round's candidate bar
(`fetch_min` 1.0 — routed ONCE in the fetch window) admits experts with no evidence of
future heat, while the steady PCIe share (~7-11 experts/window) is tiny against the
CPU pool's ~120 misses/window — so even 100% retention of those admits cannot move pool
cost, and every admit pays an eviction of an unknown-future resident. The pin arm IS the
idealized best case for the retention hypothesis (retention is guaranteed by
construction — pins never release), and the pool still did not drop. Therefore a
pin-duration tunable (the allowed one extra arm) cannot produce a win — it can only
weaken retention — so it was NOT run; the pre-registered rule's fallback branch fires
verbatim: **keep OFF; the ADAPT_FETCH ceiling is the PCIe-share size / window
structure; F5 (per-window PCIE_BALANCE rebalance, which sizes the share from measured
pool ms instead of promoting within it) is the priority; F6 states the honest ceiling.**

## Adoption verdict

**Do not adopt.** All three pre-registered conditions fail. The shipped config
(`terminal/strata-qwen4-q6-intel.json`) is unchanged — `STRATA_SYCL_ADAPT_FETCH` stays
OFF (it was never in the config's env). The code stays on the branch as a strict
opt-in; the pin table is the faithful CUDA-semantics version for any future rig where
the share is a bigger fraction of the miss set.

## Deviations

- Arm-runner bug (harness, not engine): `f4b_arm.sh` did not consume a literal `--suite`
  argument, so `export --suite ...` errored and the first "ON" suite ran with NO env —
  it is a pure control repeat, archived as `f4b-c2` (its golden is a third byte-identical
  control confirmation). The script was fixed (`if [ "$1" = "--suite" ]; then shift; fi`)
  and the ON suite re-run as `f4b-on1` (procenv diff verified = one env var before
  trusting it).
- Decode paired rounds not run (adoption already dead on (1)+(2); see rung 6).
- The one allowed extra pin-tunable arm not run (see the reading — it cannot flip (1)
  or (2); the pre-registered fallback covers this outcome).
- F4's `post-f4-files/` snapshot dir no longer exists, so `f4b-final.patch` was produced
  by reverse-applying the seven F4b edits from the current file (reconstruction verified:
  the result contains no `fetch_pin`/`fetch_pinned`/`fetch_admits` text except the
  restored F4 comment). `post-f4b-files/` snapshots the final file.

## References (lineage)

`golden-reference-3060.json` = the reconstructed 3060 golden (F4's
`reconstructed-a1-golden-3060.json`, itself rebuilt from `f3{c,p,final}-golden.json`,
all verified byte-identical to the 3060 for G1-G3 in F3) — copied into THIS dir at
story start per the brief (the /tmp originals were wiped once mid-run; the current
/tmp copies were verified identical to the reconstruction before copying).
`prompt-4k.txt` = the reconstructed 4,303-token prompt (same lineage as F4's; prompt
absolutes are comparable within this session only).

## Artifacts

Code: `f4b-final.patch` (= `f4b-pin-vs-f4.patch`, the 10 F4b diff hunks over the F4
tree), `post-f4b-files/generate.cpp` (the only file F4b touched).
Build: `f4b-build.log`.
Harness: `f4b_arm.sh`, `f4b_suite.py`, `f4b_decay.py`, `f4b_decay_analyze.py` (F4-Q1 fix).
F4 re-analysis: `f4-reanalysis-fixed-labels.txt`.
Arms (each: `-engine-seg.log`, `-procenv.txt` redacted at dump time, `-guardscan.txt`,
`-vram.txt`, `-server.log` + mode JSONs): `f4b-c1`/`f4b-c2` (control suites),
`f4b-on1` (ON suite), `f4b-d0`/`f4b-d1` (settling arms, `-decay.json`).
Analysis: `f4b-settling-analysis.txt`, `f4b-ab-summary.txt`.
Reference: `golden-reference-3060.json`, `prompt-4k.txt`.
