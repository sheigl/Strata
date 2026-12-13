# HANDOFF

## Current position

**REV 2 DELIVERED 2026-12-13 — run complete.** All stories F1-F6 implemented and
quality-approved (F6-Q assembled-feature review: feature PASS; its two findings were
doc staleness in this file, fixed). Shipped B580 state: 256K context, 2,106 slots,
decode 48-53 tok/s (76% of the 3060's p50 65.4; run best 53.1), golden byte-identical,
needle EXACT @128K, tool round-trip PASS, deep decode @128K 34.5, parallel 2x 91.5 agg.
R-P2 >=65 NOT MET — honest ceiling: the gap lives in the 19.05 ms GPU tail; the pool is
not a lever; best candidate ~+2-3 tok/s (unmeasured). Full summary:
`docs/bench-results/2026-12-13-sycl-b580-rev2-final/README.md`. Open items: register the
7 gated SYCL env names in `terminal/data/settings-register.json` at the diff's shipping
commit (the only red rev-2-caused check), tail-kernel story, multi-card split (todo
a46951b7-3315-4879-a338-ff97077646cf), `strata_control` Arc gate (D1), `--pcie-mode dma`
A/B never run, commit the gated `engine/sycl` diff when the user wants it shipped.

**F7 FOLLOW-UP DELIVERED 2026-12-13 (user: "can we benchmark streaming from the ssd?") —
implemented, doc fix pass applied, awaiting re-review.** Three `--ple-io` arms on card 1,
same prompt (400 tokens, all thinking), request 2: direct 36.4 tok/s vs shipped mmap 34.7
(+4.9%, this session; arms back to back, not interleaved, direct starting with 15 GB of
model cache freed — a sign favouring direct), cold request equal (22.4 vs 22.1); 10-request
warm plateau median 45.9 vs 43.2 (+6.3%). PLE `direct` costs nothing and keeps the 21.76 GB
table out of the page cache (0.03-0.17 GiB of 20.27 GiB cached after 10 mmap requests,
0.00 direct). Reads fall from 2.27 GB to 0.05-0.16 GB over 10 requests while rchar stays
3.2-4.5 GB; the warm gain is host memory serving them, attributed to the expert file by
inference (trunk40 8-9.5 GiB during the curves, 13.23 GiB post-bench; no per-file tracer).
The 48-53 band was not reproduced at the same shipped config (F6 median 47.5, best 49.8;
plateau 45.9): cause NOT established — candidates are expert-file page-cache state and VRAM
hit-rate 77.9->85.8% —
and it is not a plain RAM shortage, since this curve ran at MemAvailable 12.9-14.3 GiB,
below the llama-swap session's 15.6 GiB, and was faster (43-47 vs 38-39). The drive is not
the decode limit: 340-350 MB/s sequential, 388 MB/s in 2.58 MB random reads, 24k 4 KiB
IOPS (C helper); warm traffic 4.3-16.6 MB/s, PLE's one-token design cost 64 KiB (~3.0 MB/s
at 46 tok/s; 1,506 tok/s IOPS ceiling). The 19.35 GiB expert mirror remains mandatory:
63-67 misses/token x 2.58 MB = 163-173 MB/token would cap an all-SSD path at 2.2-2.4
tok/s at 388 MB/s; no SATA SSD or this drive serves that, an ~7-8 GB/s NVMe approaches 46
tok/s and is not excluded. No stall report fired (weaker than "no drive wait"); direct
request 2 peaked at 1 thread in D, the warm curve up to 8 at req 9. `--ple-io ram` NOT RUN
(MemAvailable 15.76/15.61 GiB < 25 GB with the engine up). No code/config change;
`dd iflag=direct` failed on this box (uutils dd unaligned buffer) and Python O_DIRECT
replaced it. Evidence + full numbers:
`docs/bench-results/2026-12-13-sycl-b580-ssd-streaming/`. Restore verified: llama-swap
active, `qwen4-q6` answered "OK" on :8080 (92 s load, 74.2 tok/s verify), 8111 free, no
SYCL engine.

**F8 DELIVERED 2026-12-13 (user: "please add vision on cpu") — implemented, awaiting
quality review.** Config-only: the 3060's `vision` block verbatim (component
`strata-vision` 0.1.74 CUDA build, `gpu: false`, 8 threads, 300 image-token clamp) +
`--vision` on all three B580 configs; llama-swap `qwen4-b580-0/1/2` now
`in: [text, image]` (backup `config.yaml.bak-vision-20261213-105033`). Verified on card 1
(:8111): the encoder's own first line is `strata-vision: own tower (qwen3vl_merger, 27
layers, width 1152) loaded in 0.7 s, on the CPU, 8 threads` — the CUDA-linked helper runs
CPU-only because `gpu: false` adds no `--gpu`, so no CUDA is initialised and no B580 VRAM
is touched. Both engines read nearly all of the test screenshot the same way (Strata
Monitor / 8085 / [LIVE] / slots 6/8), with one **shared digit misread**: the fixture says
8095 (the default), and both say 8085. The direct answer has G3 0/2 and r08-r11; the proxy
answer invents r12 and enumerates five tab names for six. A second question answered "four
GPU sensors, 60-63 C". Cost: image prompt 326 tok at 195.4 and 164.2 tok/s cold
(+~644 ms for 288 image tokens over the 38-token text prompt at 37.1 tok/s), decode
32.7-36.1 tok/s (first requests after a load 18.2 and 19.2; interpreted as a cold expert
cache, hit rates 71.4/78.7/70.8, not monotone; the 3060 read 31.8 here and 64.8 only in the
later restore run), encoder 10.6 s CPU / ~1.4 s wall per unique picture (raw /proc capture
not archived) and 0 on repeats (code: server.py:3777), slots 2428 vs 2429 and 685-697 vs
697-698 MiB VRAM free against the no-vision arms — the 12 MiB is not isolated (one vision
run matched 697 exactly; the two vision runs also differ in SYCL_UR_USE_LEVEL_ZERO_V2), no
VRAM instrument; vision costs at most one slot and no GPU compute memory. Text path
unchanged (same answer class, 38 prompt tokens on both, no encoder step). End to end through
the proxy an image to `qwen4-b580-1` returned HTTP 200 with the description right apart from
r12 and the tab names (112.6 s client wall incl. load, not archived). Restore verified:
llama-swap active, `qwen4-q6` loaded and answering on :8080 (text and image, HTTP 200),
8111 free, no SYCL engine or `strata-vision` left. Unmeasured: cards 0 and 2 were never
started with vision (1 of 3 cards measured; configs proven byte-identical), one unique image
only, the picture is a layout fixture with illustrative values (`docs/TERMINAL.md:268`), and
the B580 exposes no sysfs VRAM counter. Evidence:
`docs/bench-results/2026-12-13-sycl-b580-vision-cpu/`.

Run: SYCL engine parity work (goal set 2026-12-11): bring the Intel Arc SYCL port
(`engine/sycl`) to parity with the CUDA engine, measured against this PC's RTX 3060
(Qwen4-35B-A3B UD-Q6_K_XL, ~73 tok/s chat, 256K, MTP, engine 0.1.78 `build-cuda-q4lite`).

Active plan: `.opencode/plan/2026-12-11-sycl-parity.md` (approved rev 1; **delivered
2026-12-12** — all stories complete + quality-PASSed, assembled-feature review PASS).
Rev 2 (256K + speed) approved and running: **F1 COMPLETE** (quality PASS 2026-12-12;
kept arm B `--vram-reserve-mib 1024`: 1,740 slots, golden byte-identical, needle EXACT
@128K, decode best 45.8, prompt 4K 1,303.3 / 32K 1,560.9; see the plan's
`### F1 progress` and `docs/bench-results/2026-12-12-sycl-b580-256k/CLEAN-RUNS.md`).
**F2 COMPLETE (quality PASS 2026-12-12, F2-Q ses_d9483b748ffeuf9D8dgCTkX160)** — both
opt-in envs ADOPTED (`STRATA_SYCL_EMB_HOSTMAP=1` +253 slots no decode cost;
`STRATA_SYCL_LATE_PRICE=1` −104 slots honest-reserve) + reserve 512 ADOPTED: config now
1,950-1,999 slots (clean-baseline ceiling ~2,053 < the 2,400 target, math in evidence),
decode best 45.5-48.5, golden byte-identical all arms, zero guard trips, restore done;
see the plan's `### F2 progress` and `docs/bench-results/2026-12-12-sycl-b580-vram-budget/`.
**F3 implemented 2026-12-12, quality review fixes applied** — `STRATA_PCIE_FRAC_DEFAULT=auto`
ADOPTED into the config (refine fires 0.26->0.20, golden byte-identical, decode/prompt
within noise; f3final shipped sanity 51.3 decode / 1,323 prompt; R-P2 >=40 MET);
`STRATA_SYCL_MIRROR_ADAPT` NOT adoptable (its gate forbids the 256K loan flip +
`Verifier::init` demands NO_HOST=1, whose A1 corruption reproduced in diagnostic f3m2;
exchange machinery itself ran clean). Draft spikes = blocking adaptive tier (every 4
windows, +13.7 ms draft, additive on critical path, ~0.6% decode at 2,012 slots;
`--adapt-every 0` kills them but costs 2.2x decode — fix candidates named, none
attempted). Preambles (F2-Q1/Q2/Q3) done; F3 review carry-overs (F3-Q1/Q2/Q3/Q5) done
2026-12-12 by the F4 session (build logs into the evidence dir, true medians 40.8/42.5,
gate citation 6065-6073 + R-P2 MET line, f3 logs moved). **F4 implemented + verified
2026-12-12, NOT adopted** — `STRATA_SYCL_ADAPT_FETCH=1` (usage-ranked PCIe share +
tier promotion round, CUDA ADAPT_FETCH port; `STRATA_SYCL_WINDOW_STATS=1` per-window
pool diagnostic). All 7 rungs pass; the mechanism fires (114 events / 637 experts in
the suite, 1,435 promotions in the decay run, zero failures) but steady-state pool
cost equals control (12.5 vs 13.0 ms/window) — without a fetch_pin analog the tier
re-evicts what the fetch round promotes, so no differential decay and no decode win
(medians 47.4 vs 48.0): config keeps the gate OFF, code stays as strict opt-in for a
pin-table follow-on. Key hazard found+fixed: a guarded dead call site inside
`expert_pool_dispatch_multi` flips golden G3 via FP-codegen drift — the hooks are now
compiled out of the default instantiation (`expert_pool_dispatch_multi_impl<bool
FETCH>` + `if constexpr`); golden G1-G3 byte-identical again (f4c2). Restore done
(llama-swap up, 3060 answers "RESTORED" :8080). See the plan's `### F4 progress` and
`docs/bench-results/2026-12-12-sycl-b580-adapt-fetch/`.
**F4b implemented + verified 2026-12-12, NOT adopted — settling experiment DECISIVE,
hypothesis CLOSED negative** — fetch-pin analog under the same `STRATA_SYCL_ADAPT_FETCH=1`
gate (no new env; `generate.cpp` only; CUDA semantics ported: pin set at commit, respected
by BOTH rounds' victim choice, never released — CUDA's pin is static, not usage-decayed).
Gate-off golden G1-G3 byte-identical (two launches); ON: promotions protected yet still
churn 1.43/window with no plateau (pinned set accumulates linearly to 485 — the pin works,
churning is not re-eviction), steady pool 14.0 vs 13.0 ms/win and pcie 11.0 vs 7.4 ABOVE
control, decode medians 48.3 vs 49.6 (no win). All three pre-registered adoption
conditions fail -> config keeps the gate OFF; the ADAPT_FETCH ceiling is the PCIe-share
size / window structure, not the missing pin; **F5 is now the priority, F6 states the
honest ceiling**; the allowed extra pin-duration arm was not run (cannot flip the failing
conditions). F4-Q1 label bug fixed in the reused analyze harness (F4's corrected
first-20: 39.5/40.7 ms/win). Restore done (8111 free, llama-swap up, 3060 "RESTORED"
:8080). See the plan's `### F4b progress` and
`docs/bench-results/2026-12-12-sycl-b580-fetch-pin/`.
**F5 implemented + verified 2026-12-13, NOT adopted — pre-registered rule failed (b)+(c),
honest negative** — CUDA's PCIE_BALANCE ported behind strict opt-in
`STRATA_SYCL_PCIE_BALANCE=1` (PcieModel verbatim; dispatch template now `<bool FETCH,
bool BAL>`, shipping `<false,false>` instantiation byte-identical; verifier samples per
step + solves per window; the ONE port delta: no in-graph stamps, so each step's GPU
time is the NEXT step's doorbell wait). Gate-off golden G1-G3 byte-identical x2 launches
with zero switch lines BEFORE any ON measurement. ON: model arms, fits solve (ready line
both launches, fits vary launch to launch), adaptation PROVEN — steady pcie/win
7.84+-9.1 -> 50.6+-52.9, bucket means 14.5->149.5 (condition (a) PASS). But steady
critical term pool+wait 33.75 vs control 32.48 ms/win (+3.9%, never settles below;
condition (b) FAIL) and decode medians 46.8 vs 49.1 (no win; condition (c) FAIL): the
port minimizes max(GPU,CPU) per layer — right for CUDA's overlapped window — while the
port's loop is serial per layer and the doorbell-wait proxy under-reads the link, so the
model over-provisions PCIe (pool 13.4->9.8, wait 19.0->24.0). Config untouched; code
stays strict opt-in. Decode stays 53.1 best-of-3 — **R-P2 (>=65) NOT met**; next step
per plan: fresh trace story on the window-loop interleave, not another split knob.
Restore done (8111 free, llama-swap up, 3060 "RESTORED" :8080). See the plan's
`### F5 progress` and `docs/bench-results/2026-12-12-sycl-b580-pcie-balance/`.
**F5b implemented + verified 2026-12-13 — diagnostic complete, NO adoption, NO behavior
change (finished by a fresh continuation child after 4 transport-glitch deaths of the
original; all measurement inputs were on disk).** Findings (README:
`docs/bench-results/2026-12-13-sycl-b580-interleave/`): (1) STRUCTURAL PROOF
overlap(copy(k), pool(k+1)) = 0 BY CONSTRUCTION (in-order captured queue: copy(k) ->
ring(k+1) -> pool(k+1)) — F5's "copy overlaps the next pool" loss-mechanism REFUTED;
the doorbell proxy under-reads because doorbell waits are floored samples. (2) The
DESIGNED same-layer overlap (plan+flagB published before the CPU work; in-graph
fetch_blobs beside the SAME layer's CPU experts) FIRES at the shipped point within a
capacity: d0 T=3 corr(pcie,wait) -0.015 (link hidden; serial-122us would give ~+0.61),
T=1 +0.944 (short pool leaks), F5-ON +0.906 at +121.9 us/expert (capacity exceeded —
that is why F5 lost). (3) Measured marginal link cost OLS wait +121.9 / wall +125.3
us/pcie-expert (full-link blob ~260 us, ~half absorbed) — CONFIRMS F5-Q's ~116 us,
REFUTES the fitted 0-55; F5-Q points 1/3/4 confirmed (3 as fit artifact), point 2
refuted (mechanism). (4) Shipped window decomposition vs B1: wall 32.48 = pool 13.42
(now hidden under the GPU chain) + wait 19.05 = the GPU TAIL (copy+combine +
attention/router + draft-head replay; PCIe terms ~6% of GPU busy) — the window is no
longer pool-bound or PCIe-bound. Decision input: ranked candidates are tail-stage
kernel efficiency (the only multi-ms lever, ~+2-3 tok/s, BMG codegen spills in the
build log, needs its own profile story), serial-aware pick objective (S, ~0-1 ms/win,
robustness), off-queue staging (M-L risk, ~0.5-1.5), CPU-row uplink streaming (<=1);
**recommendation: none clears the 48-53 decode band — F6 states the ceiling** (R-P2
65 needs ~-11.8 ms/window, which must come from the 19.05 ms GPU tail (62% of it); the
pool is not a lever either way — hidden per waitCPU=0, and independently closed:
compute-bound per B3, PCIe offload closed negative by F4/F5, residency maxed by F1/F2;
no candidate, max ~3.8 ms, approaches it). Shipping rebuild + golden G1-G3
byte-identical on the final binary (f5b-s1: decode best 50.7, prompt 1,042.1);
profiler arm f5b-p1 used for structure only (EVERY=1 inflates ~2.3x); M arm
(--pcie-mode dma A/B) not run — documented deviation. Restore done (8111 free,
llama-swap up, 3060 "RESTORED" :8080). Story status: F5b **quality PASS after
doc-fixes** (F5bQ-1 ceiling-inequality correction applied here and in the READMEs;
analysis independently reproduced).
**F6 implemented + verified 2026-12-13 — rev-2 DELIVERED STATE, no code changes** —
final integration at the shipped config (256K / kv-resident 16384 / prefill 4096 /
reserve 512 / EMB_HOSTMAP + LATE_PRICE + PCIE_FRAC_DEFAULT=auto / MTP spec 3 / NO_HOST=0
/ device plan / stream-experts / kv int8; closed switches absent from the engine
procenv). Fresh clean session (llama-swap stopped, 41 GB free): golden G1-G5 PASS
(G1-G3 byte-identical vs the reconstructed 3060 reference); needle EXACT @128,000
tokens (question RECONSTRUCTED — F1 harness lost with /tmp; provenance in README);
decode session best 49.8 / median 47.5 (n=6: cold triple 37.0/46.6/41.1 + warm paired
round 48.4/49.8/48.9; run band 48-53, best-ever 53.1 F5); prompt 4K best 1,034.6 /
32K best 1,476.3 (reconstructed prompt family); tool round-trip PASS; deep decode at
128K depth 34.5 tok/s (cache_n 128,010; 3060 same-log reference 65.9 @116K); parallel
2x 49.3+42.2 = 91.5 tok/s aggregate (vs warm solo median 48.9: +0.8%/-13.7%); zero
VRAM-guard trips; 2,106 slots, loan 621, mirror 20.05 GiB, KV streaming 20,480/262,144
+ 2.58 GiB pinned, PcieAuto refine 0.26->0.20 fired. R-P scorecard: R-P1 MET; R-P2
>=40 MET / >=65 NOT MET (no interpolation); R-P3 MET (reconstruction provenance noted);
R-P4 MET; R-P5 MET. Honest ceiling (corrected F5b wording): the gap lives in the
19.05 ms GPU tail; pool not a lever; no candidate (max ~3.8 ms) approaches the needed
~11.8 ms/window. No-code tail profile folded in (arm f6-p1): tail = copy+combine 53%
(no spills — fusion/vectorization story) + attention/router 42% (spills: block_scores_xmx
155, gdn_recurrence 106, qsa_decode_attn 62); ranked candidates with file:line in the
README (h); estimated +2-3 tok/s, UNMEASURED. `python tools/check` (whole set,
terminal/.venv python after installing pytest there; bench-results index regenerated
with the tool's own command): cmake-cpu/host-typecheck/host-build/snapshot/app-gate
PASSED; py-serve PASSED clean (2,812/0 — run-2's 103 failures were this session's
STRATA_API_KEY leaking into test servers); FAILED & attributed: settings-register
(docs+py-tools) = the ONLY rev-2-caused failure, the 7 new gated env names are not in
`terminal/data/settings-register.json` (register update belongs to the diff's shipping
commit — orchestrator call); 8 py-tests + 2 host-test + 1 keep_symbols = pre-existing
at HEAD on this machine (clean-env standalone repros; simulated-engine Node tests and
terminal/ Python — the engine/sycl diff cannot reach them); py-optional NOT RUN (no
torch).
Evidence `docs/bench-results/2026-12-13-sycl-b580-rev2-final/` (38 artifacts, secret
sweep clean on both procenv dumps + server/engine logs). Restore
DONE (8111 free, llama-swap up, 3060 answered :8080, engine_backend cuda). Story
status: **rev 2 delivered** — F1-F6 all implemented and quality-approved (F6-Q
assembled-feature review PASS on the feature; its two findings were this document's
stale ceiling sentence and stale story status, both fixed here). **Shipped 2026-12-13:**
committed and pushed to the fork `sheigl/Strata`, branch `sycl-rev2` (four commits on base
`7db50583b`; `git remote add fork git@github.com:sheigl/Strata.git`). Open items for the
user: tail-kernel story (the only multi-ms lever left on this card), multi-card split (todo
a46951b7-3315-4879-a338-ff97077646cf), `strata_control` Arc drafting-gate narrowing (D1),
and rebasing `sycl-rev2` onto upstream `main` (`68d642db`) when convenient — the branch is
based four commits behind it.

## Production state (must keep working)

- 3060 serves `qwen4-q6` through llama-swap on :8080 (`systemctl --user status llama-swap`).
  Config `terminal/strata-qwen4-35b-a3b-ud-q6_k_xl.json`, exe `build-cuda-q4lite/strata`
  (0.1.78, q4_lite, Q6 + Q8 engram PLE + Dec-7 MTP), 256K context. Verified answering.
- `~/.config/strata/settings.json` `engine_backend` must stay `cuda`.
- B580 test server uses port 8111 and `terminal/strata-qwen4-q6-intel.json`.
  B580 tests need ~40 GB free RAM: restart llama-swap first to unload the 3060, and reload it after.
- **llama-swap carries one B580 entry per card** (2026-12-13): `qwen4-b580-0`, `-1`, `-2`, each
  `~/... /terminal/run-qwen4-q6-intel.sh ${PORT} N` on config `strata-qwen4-q6-intel[-N].json`
  (that config pins `ONEAPI_DEVICE_SELECTOR=level_zero:N` and carries EMB_HOSTMAP/LATE_PRICE/
  PCIE_FRAC_DEFAULT=auto). Each entry claims `sycl: 12288` **and `cuda: 12288`**: the cuda
  claim is the eviction lock, because a B580 process needs ~40 GB of the 45 GB host RAM and
  cannot live beside the 3060 model (33 GB). Verified both directions in the journal
  (`capacity: model=... evict=[qwen4-b580-0]`): requesting a B580 entry unloads the 3060
  model, requesting `qwen4-q6` unloads the B580. Warm decode through llama-swap measured
  **38-39 tok/s** on cards 0 and 1 (same 400-token prompt, 22.6/37.7 cold->warm), below the
  dedicated-run 48-53 at the same config — unexplained, needs a warm A/B (llama-swap vs the
  direct 8111 launch, hit rate was still climbing 34->73->83%); the 3060 answered `RESTORED`
  at 82.5 tok/s afterwards, so the box was not memory- or CPU-starved.
  **The entries must also allow the tailnet name** (fixed 2026-12-13): the run script exports
  `STRATA_ALLOWED_HOSTS=${STRATA_ALLOWED_HOSTS:-.tailc63ae8.ts.net}`, the value the 3060 entry
  sets, because llama-swap forwards the client's `Host` and Strata refuses an unknown one (403
  "not a name this server answers to"). Verified: a request carrying
  `Host: desktop-1cosh3m2.tailc63ae8.ts.net:8080` answers 200, and `/proc/<server>/environ`
  shows the variable. A missing value here is silent until someone connects over the tailnet.

## Measured facts (2026-12-11, engine main 7db50583b)

- Switch-combination caution (Q-FINAL F-F3): `STRATA_VERIFY_STEPPED` (B2) and `STRATA_L3_PF`
  (B3) were each measured only against the default path, never together. Both are unadopted
  and default-off; any future adopter that turns one or both on must A/B the combination.

- Story A1 Run A (single B580, documented xe config: `--stream-experts` + `--vram-reserve-mib 1536`
  + device plan + `NO_HOST=1` + MTP spec 3): loads clean (909 experts resident, 9,331 mirrored in
  22.42 GiB pinned host), no engine errors, but golden set FAILS — G2/G3 exact, G1/G4/G5 start
  correct then corrupt mid-generation (e.g. "…primary colors of the RYBZX2158 FCCD7823978 Traxian…").
  Speeds: prompt 1,053.8 tok/s (4,102 tok), decode 18.4 tok/s (drafts ~67% accepted). NO_HOST=1 is
  NOT usable on this card/build even with the device plan + mirror pairing.
- Story A1 note: `NO_HOST=1` without `--stream-experts` is now a hard startup REFUSAL (engine
  #4698 guard), not garbage — the old garbage runs predate the guard.

- Story A1 Run B (same config, `NO_HOST=0`): golden set PASSES (G1-G3 byte-identical to the 3060
  at temp 0; G4 executes; G5 coherent 378 words). Prompt 1,025.8 tok/s (4,102 tok), decode
  33.8 tok/s with MTP spec 3 (drafts ~70% accepted). Fastest-correct mode = NO_HOST=0; the
  config is left there with MTP on. Prompt is below the old 1,264 because the draft head
  (968 MiB) + 1,536 MiB reserve leave 909 cache slots (was 2,323 at reserve 512, no MTP).
  Results: `docs/bench-results/2026-12-11-sycl-b580-baseline/README.md`.
- Single B580 (`build-sycl-q4lite`, host arena, `STRATA_VERIFY_NO_HOST=0`): correct,
  33-39 tok/s with MTP (70% drafts), 1264/1460 tok/s prompt without MTP.
  `NO_HOST=1` alone gave deterministic garbage.
- Per-window profile (STRATA_SPLIT_TIMING, single card, 13% experts resident):
  pool + plan 50.1 ms | GPU wait 11.7 ms | host staging 2.3 ms | commit 0.16 ms.
  The CPU expert pool dominates decode. (Historical: the stage line is cumulative and mixes prompt
  windows in; the "GPU wait 11.7 ms" did not reproduce in the B1 run — superseded by the next item.)
- Story B1 workload trace (2026-12-11, `docs/bench-results/2026-12-11-sycl-b580-trace/`): steady
  decode window 70.59 ms (2.30 tok) = GPU doorbell wait 28.34 + CPU expert pool 26.20 + jobs 3.62 +
  draft 5.69 + staging 1.46 + payload spin 1.48 + commit/plan/actq 0.37 + unaccounted 3.43.
  One thread; steady windows contain ZERO kernel launches (the GPU replays the recorded command
  list; recording happens once per T shape, ~4.4 ms). GPU wait and CPU pool are the same size and
  fully serialized per layer — that serialization is B2's target. Trace costs ~3.5% on steady decode.
- Story B2 overlap experiment (2026-12-12, `docs/bench-results/2026-12-11-sycl-b580-overlap/`):
  `STRATA_VERIFY_STEPPED=1` NEVER RAN on Battlemage — every request failed segment capture
  ("Event dependency from handler::depends_on does not correspond to a node within the graph"),
  identical with `PIPE=0`. Cause: the per-layer join barrier (`sycl/core/verify.cpp:1961`) lacked
  `sh_fork`'s `!g_stepped` term, so it depended on an event never recorded in the captured segment;
  Alchemist's driver tolerated it, BMG's rejects the finalize. Fixed (one condition, default path
  unchanged). With the fix stepped mode runs and answers correctly (golden PASS, G1-G3 byte-identical)
  but is SLOWER: decode best 27.9 tok/s vs the serial loop's 32.1 (A1: 33.8); `PIPE=0` 22.3,
  `SPLIT=0` 23.2. The overlap works (CPU pool 27.3→18.4, jobs 0.6→0.7 ms/window) but 81 graph
  segments/window add ~18 ms of GPU idle (GPU-reach wait 29.5→47.1): per-segment submit+drain costs
  more than the overlap saves on this driver. The 20 % bar (≥40.6 tok/s) was NOT met; the default
  serial mode stays adopted, config unchanged. Pool `ms_multi_*` read/compute split is not printed
  in serve mode (offline `--generate` path only). Default path re-verified on the rebuilt binary:
  golden PASS, decode 32.1 (A1 band), prompt best-of-4 1,016.3 (A1 1,025.8; within both sessions'
  spread 826–1,026).
- Story B3 L3 prefetch (2026-12-12, `docs/bench-results/2026-12-11-sycl-b580-prefetch/`):
   `ExpertPool::prefetch_next` wired into the SYCL `drive_pool_multi` behind `STRATA_L3_PF`
   (strict env gate — CUDA's auto-default would flip it ON for this 12 GB card; not used).
   Wiring in `engine/sycl` only: `Drive` l3 fields + prefetch call + startup block in
   `sycl/program/generate.cpp`; `blob_at` (const, counter-free) ported to the SYCL fork's
   `ArenaExpertSource` so prefetch workers cannot race its read counter. On: "L3 prefetch on:
   the next layer's top 4 non-resident experts, 40 MiB of routers in RAM". Measured A/B same
   session: decode best 33.7 tok/s (PF on) vs 32.3 (default), golden PASS both arms, prompt
   identical (both 1,013.4 best). The 10 % bar was NOT met. Why: the host tier is a warm pinned
   mirror (RAM reads, not disk), the remaining pool time is VNNI compute (CPU 21.7–25.3
   ms/window), and after B2 the reads already sit under the GPU wait (28–31 ms) — nothing to
   hide. Serve-mode `STRATA_DECODE_TIMING` gives the window split (the B2 note about
   `ms_multi_*` stands: those pool-internal counters stay offline-only). Code stays behind the
   switch, default off; config unchanged; default path verified (no switch lines in the log,
   golden PASS, decode 32.3 in band).
- Story C1 sycl-tla rebuild (2026-12-12, `docs/bench-results/2026-12-11-sycl-b580-tla/`):
   `build-sycl-q4lite` reconfigured clean with `engine/third_party/sycl-tla` present and
   rebuilt (exit 0). TLA prompt attention compiles in (217 `tla_prompt_fp32` symbols) but
   is INERT for this model: the kernel requires 24 query heads (`prefill.cpp:1541-1543`,
   `qsa_prompt_attn_tla.dp.cpp:201-202`) and Qwen4-35B-A3B ships 16
   (`qwen4exp.attention.head_count = 16`), so the runtime gate declines every request —
   zero TLA lines in the engine log with `STRATA_SYCL_TLA_ATTN=1`. Measured on/off same
   session: golden PASS both arms; decode 30.2 (on) vs 33.8 (default), prompt 1,034.4 vs
   1,025.3 — all inside the historical bands, and the on-arm ran the same ESIMD int8
   attention path, so the deltas are noise, not effect. TLA expert gate/up: not buildable
   (checkout lacks `cute/arch/mma_xe_legacy.hpp` + `copy_xe_legacy_builtin.hpp`, paths
   sycl-tla never had in history; forced ON reproduces the `CMakeLists.txt:509` error) and
   out of scope anyway — the paired window needs Q2_0 down + IQ2_*/type-29 gate/up and 512
   experts (`prefill.cpp:1429-1436`, `:6516`); this model is Q6_K with 256. NOT adopted;
   config unchanged; default path re-verified at the top of band (33.8 / 1,025.3).
- Story D1 MTP verdict (2026-12-12, `docs/bench-results/2026-12-11-sycl-b580-mtp/`): the setup's
  claim "on Intel Arc that changes the answers" (drafting.py:2052 / qwen4_fit.py:679) does NOT
  reproduce on B580/Linux/0.1.78. MTP ON vs OFF, same config: golden PASS both arms (G1-G3
  byte-identical to the 3060); 5 exactness-gated long prompts (count 1-100, fizzbuzz list 1-50,
  alphabet x5, 20 Fibonacci, 30 capitals) exact in both arms and byte-identical ON vs OFF; zero
  garbage tokens in ~7,000 ON-arm tokens at 76% acceptance. Free-form wording differs between
  arms AND between two OFF runs on the same server — run-to-run nondeterminism, not MTP.
  Decode 32.0 (ON) vs 29.3 (OFF) = +9.2%; prompt 1,031.4 vs 1,055.8 (draft head 968 MiB costs
  398 cache slots, 922 vs 1,320). Verdict: MTP safe on this card+engine; the blanket refusal is
  stale here (the GATE-INTEL origin was B70/Windows/older engine — not re-tested). Config stays
  MTP ON.
- 2-card split (`--layer-split auto`, NO_HOST=0): loads (5,078 experts resident), answers HTTP 200,
  content is 40 `!` (wrong). 3-card split: `UR_RESULT_ERROR_INVALID_MEM_OBJECT` /
  `mtp prefill: no error`, xe GT faults.
- Docs (`docs/INTEL_ARC.md` L130-143, `docs/INTEL.md`) say 2-card B-series split is a supported
  fast path with `--pipeline-windows 2 --spec 2` (auto on 2x B65), require `ZES_ENABLE_SYSMAN=1`
  natively, `STRATA_VERIFY_DEVICE_PLAN=1`, ~1.5 GB spare per card, and `NO_HOST=1` when experts
  are not fully resident (with the device plan). Our failed split runs lacked
  `ZES_ENABLE_SYSMAN=1`, `--pipeline-windows 2`, and the 1.5 GB spare.
- No Intel Qwen4 engine exists in the 0.2.29 release feed ("Mac and Intel Arc: later");
  the source-built `build-sycl-q4lite` is the only Intel Qwen4 path on this PC.

## Builds

- SYCL: `cmake -S engine/sycl -B build-sycl-q4lite -G Ninja -DCMAKE_CXX_COMPILER=icpx
  -DCMAKE_C_COMPILER=icx -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q4S=ON -DSTRATA_Q6K_EXPERTS=ON
  -DSTRATA_SYCL_AOT=bmg-g21` after `source /opt/intel/oneapi/setvars.sh`; build with
  `cmake --build build-sycl-q4lite`.
- CUDA (3060, do not break): `build-cuda-q4lite` from `engine/` with
  `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_Q4S=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=86`.
- Port rule (`engine/sycl/CMakeLists.txt` header): never edit `engine/src` for the port;
  the port is only what is inside `engine/sycl/`.

## Next actions

1. Story A1 COMPLETE + quality PASS (ses_d97ec4568ffetmk3Vo7S4n89WG; review
   ses_d979711c8ffe1XuXEiGkvT6M34): fastest-correct mode = single B580, `--stream-experts`
   + `NO_HOST=0` + device plan + MTP spec 3: golden PASS (G1-G3 byte-identical to the 3060),
   decode 33.8 tok/s, prompt 1,025.8 tok/s. `NO_HOST=1` FAILS even with the documented
   pairing: short answers right, long ones corrupt silently (no engine errors) — a port
   defect. Details: `docs/bench-results/2026-12-11-sycl-b580-baseline/README.md`.
2. Story B1 COMPLETE + quality PASS (implement_session, ses_d9783e154ffenwGyujjjt4oSgW;
   review ses_d9723c96effeeJwmWlECLH4QtT): sub-cost table + ranked fixes in
   `docs/bench-results/2026-12-11-sycl-b580-trace/README.md` (+ `trace-excerpt.log`).
   #1 fix: overlap the CPU expert pool with the GPU doorbell wait (PIPE/stepped path tuned
   for B580); #2 wire `prefetch_next` into `drive_pool_multi`; #3 raise residency (bounded
   by R3). Restore DONE: `build-sycl-q4lite` rebuilt with trace OFF, 8111 stopped, 3060
   reloaded on :8080, `engine_backend` still `cuda`.
3. Story B2 COMPLETE + quality PASS (implement_session, ses_d970fab3dffecPYgh9chZTOk2X;
   review ses_d96d162f7ffeQWzJcY3xrSpuhE): the 20% bar was NOT met — stepped/PIPE overlap
   best 27.9 tok/s vs the serial loop's 32.1 (A1 33.8); `PIPE=0` 22.3, `SPLIT=0` 23.2.
   Stepped mode never captured on Battlemage before: one fix kept (`sycl/core/verify.cpp:1961`
   join barrier needs `sh_fork`'s `!g_stepped` term; reviewer-confirmed ship-safe, default
   path unchanged). Default serial mode stays adopted, config unchanged. Evidence +
   restore DONE: `docs/bench-results/2026-12-11-sycl-b580-overlap/`.
4. Story B3 COMPLETE + quality PASS (implement_session, ses_d96bd66d9ffe0S2P0lMG2iAqNq;
   review ses_d968c2e38ffeTTyA2TuzQ2MzhL): `ExpertPool::prefetch_next` wired into
   `drive_pool_multi` (sycl/generate.cpp) behind `STRATA_L3_PF`, default off, mirroring
   CUDA; +10 lines in the SYCL `expert_source` fork (race-safe `blob_at`). 10 % bar NOT met
   (+4.3 %, inside noise; CPU −3.6 ms cancelled by GPU-wait +3.3 ms) — nothing adopted,
   config unchanged; code stays behind the strict gate (ship-safe, reviewer-confirmed).
   Pool-side levers closed with data: the pool is compute-bound. Evidence:
   `docs/bench-results/2026-12-11-sycl-b580-prefetch/`. Restore DONE: 8111 stopped,
   3060 reloaded on :8080 and answered.
5. Story C1 COMPLETE + quality PASS (implement_session, ses_d967e57c3ffer3shVQDIs3tRIp;
   review ses_d964b1bc2ffe7fRcxE41W0qW2S): rebuild with sycl-tla done — TLA attention
   compiles in but is inert for this 16-head model (kernel needs 24 heads; the runtime
   gate declines, log shows zero TLA activity with the switch on); TLA expert-GU is
   unbuildable with this checkout (missing legacy MMA headers) and out of scope for
   Q6_K/256-experts. On/off measured: golden PASS both arms, decode 30.2 vs 33.8,
   prompt 1,034.4 vs 1,025.3 — noise inside bands, nothing adopted, config unchanged.
   Evidence: `docs/bench-results/2026-12-11-sycl-b580-tla/`. Restore DONE: 8111 stopped,
   3060 reloaded on :8080 and answered.
6. Story D1 COMPLETE + quality PASS (implement_session, child session
   ses_d963bad36ffexwMvwkbdjfdxqv; review ses_d96262ae9ffeoMoS1BY7lAR27s — verdict endorsed,
   control independently re-derived): verdict **MTP safe on B580 + engine 0.1.78** — golden PASS
   both arms (G1-G3 byte-identical to the 3060); all deterministic long prompts (count 1-100,
   fizzbuzz list 1-50, alphabet x5, 20 Fibonacci, 30 capitals) exact in both arms and
   byte-identical ON vs OFF; zero garbage in ~7,000 ON-arm tokens (76% acceptance). Free-form
   ON-vs-OFF wording deltas reproduce with MTP OFF too (run-to-run nondeterminism,
   `d1-repeat-off.json`) — not MTP. Decode 32.0 vs 29.3 (+9.2%), prompt 1,031.4 vs 1,055.8
   (draft head 968 MiB costs 398 cache slots: 922 vs 1,320). The setup's blanket Arc refusal
   (`drafting.py:2052` / `qwen4_fit.py:679`) is stale for this card+engine; the GATE-INTEL
   origin (B70/Windows/older engine) was not re-tested — gate-narrowing in `strata_control` is
   an orchestrator decision, not done here (no code changed). Config left MTP ON (matches the
   A1-adopted state; OFF round-trip reverted — the file is gitignored, no HEAD version). Evidence: `docs/bench-results/2026-12-11-sycl-b580-mtp/`. Restore DONE: 8111 stopped,
   3060 reloaded on :8080 and answered, `engine_backend` still `cuda`.
7. Story E1 COMPLETE + quality PASS via the assembled-feature review (implement_session,
   child session ses_d961a3f78ffeEyY7xIZw4KrQFi; Q-FINAL review ses_d960ac24effedd4tcOAMMJItjb
   — PASS: delivery claim supportable, 4-file diff safe to ship, run complete):
   final integration check of the combined config (A1 mode +
   MTP spec 3 ON; B2/B3/C1 switches all off — the launch env dump proves none set). Fresh
   numbers, one clean session: golden G1-G5 PASS (G1-G3 byte-identical to the 3060), decode
   best 33.3 tok/s (30.2/33.3; acceptance 71-72% bench, 76% segment) = 46% of the 3060's
   ~73; prompt best-of-4 1,034.4 tok/s (warm 1,022.7-1,034.4; cold 834.6) = 65-68% of
   1,520-1,600, above R3 floor 1,025.8; agent tool-call round-trip PASS. No band shifted
   (decode inside 30.1-33.8; prompt best equals C1's warm ceiling 1,034.4). Parity summary +
   levers table + what-is-left (CPU-pool-bound decode; VRAM squeeze 922 slots; multi-card
   deferred to `.opencode/plan/notes-sycl-split-handoff.md`):
   `docs/bench-results/2026-12-11-sycl-b580-final/`. No code changed (`git diff` still the
   4 `engine/sycl` files). Restore DONE: 8111 stopped, 3060 reloaded on :8080 (82 s) and
   answered "OK", `engine_backend` still `cuda`.
8. RUN DELIVERED 2026-12-12: all 7 stories complete + quality-PASSed; assembled-feature
   review PASS (0 blocking findings; F-F1/F-F2 status staleness fixed here; F-F3 recorded
   below). Zero retries, 0/2 replanning passes. Open orchestrator decision for the user:
   narrow the Arc drafting gate in `strata_control` (`QWEN4_SYCL_NOFIT`, `drafting.py:2052`)
   now that D1 proved it stale for B580+0.1.78 — outside the approved engine/sycl-only scope,
   so not done.

## Blockers

- None hard. Multi-card B580 correctness unproven pending S0.
