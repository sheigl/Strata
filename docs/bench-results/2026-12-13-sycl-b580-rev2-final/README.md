# F6 — SYCL B580 rev-2 final integration at 256K + parity summary

Date: 2026-12-13. Plan: `.opencode/plan/2026-12-11-sycl-parity.md`, story F6 (rev-2,
R2.4). Verification story: NO code changes (`git diff engine/src` empty; the six
uncommitted `engine/sycl` files are the gated F2/F4/F4b/F5 changes, all OFF by default;
`ninja -n build-sycl-q4lite` = no work to do — the binary is the F5b shipping rebuild,
mtime 2026-12-13 02:36). Hardware: one Arc B580 12 GiB, i7-11700K, 45 GB RAM. Model:
Qwen4-35B-A3B UD-Q6_K_XL, engine 0.1.78 `build-sycl-q4lite` (AOT bmg-g21).

Served exactly as production: `terminal/.venv/bin/python serve/server.py --engine strata
--config strata-qwen4-q6-intel.json --port 8111` after `source /opt/intel/oneapi/setvars.sh`.
Shipped config (unchanged by this story): 256K context, `--kv-resident 16384`,
`--prefill 4096`, `--vram-reserve-mib 512`, `--stream-experts`, `--kv int8`,
`--ple-io mmap`, MTP `mtp-rt-dec7-stripped` spec 3, env `STRATA_VERIFY_DEVICE_PLAN=1`,
`STRATA_VERIFY_NO_HOST=0`, `STRATA_SYCL_EMB_HOSTMAP=1`, `STRATA_SYCL_LATE_PRICE=1`,
`STRATA_PCIE_FRAC_DEFAULT=auto`, `ZES_ENABLE_SYSMAN=1`. The closed switches
(`STRATA_SYCL_MIRROR_ADAPT`, `STRATA_SYCL_ADAPT_FETCH`, `STRATA_SYCL_PCIE_BALANCE`,
`STRATA_VERIFY_STEPPED`, `STRATA_L3_PF`, `STRATA_SYCL_TLA_ATTN`) are ABSENT — the engine
procenv dumps (`f6-full-procenv.txt`, `f6-p1-procenv.txt`, redacted AT DUMP TIME) prove
it; the only STRATA vars present are the adopted ones plus `STRATA_ROUTE_TAIL_SKIP=0`
(a shipped default, also in F5b's dump).

RAM dance: llama-swap stopped first (3060 verified unloaded, no `build-cuda-q4lite`
process, MemAvailable 41,146 MB); reloaded after the run (3060 answered on :8080).

## References and provenance

- Golden reference: `golden-reference-3060.json` — the reconstructed 3060 lineage
  (md5 77a5b539ffd1a940653073a7388bc62f, identical to
  `../2026-12-12-sycl-b580-pcie-balance/golden-reference-3060.json` and
  `../2026-12-12-sycl-b580-adapt-fetch/reconstructed-a1-golden-3060.json`; the original
  `/tmp/opencode/a1-golden-3060.json` was wiped mid-F4 and rebuilt from F3 evidence).
  G1-G3 byte-identity is checked against THIS copy, in this dir.
- 4K prompt: `prompt-4k.txt` — the reconstructed 4,302-token prompt
  (`reconstructed-a1-prompt-4k.txt` lineage, F4/F5 dirs; md5 matches
  `/tmp/opencode/a1-prompt-4k.txt`). Its absolutes are NOT comparable to the pre-wipe
  ~1,303 tok/s numbers; comparison against the F5/F5b reconstructed-prompt numbers
  (1,034.7-1,042.1) IS valid.
- 32K prompt: the reconstructed 4K prompt repeated 8x (server-measured prompt_n 34,105;
  NOT comparable to F1's pre-wipe 32,593-token 1,560.9).
- Needle: `needle-prompt.txt` — the deterministic F1 corpus
  (`f1b-clean-needle-prompt.txt`, 605,349 bytes, needle paragraph "[P0000] The launch
  code for station Kestrel-5518 is 2947-lyra-cobalt."). The F1 harness script was lost
  with /tmp, so the trailing question is RECONSTRUCTED ("What is the launch code for
  station Kestrel-5518? Answer with only the code."); the server reported 128,000
  prompt_tokens (F1's original question gave 128,026 — the 26-token delta is the
  reconstructed wording, both >=128K). The gate is the exact code in the answer.
- 3060 reference: `terminal/strata-qwen4-35b-a3b-ud-q6_k_xl.log` (same PC, engine 0.1.78
  `build-cuda-q4lite`, 256K, "KV streaming: 16384 of 262144 cells per QSA layer in
  VRAM", 2,466 resident experts): decode p50 65.4 / p90 70.7 tok/s (n=2,203 serve
  lines; independently re-derived here from the same log, generated>=50: n=2,108,
  p50 65.4, p90 70.5 — p50 matches to the digit). Deep-context reference from the same
  log: 541 tokens @ 65.9 tok/s after a 116,773-token prompt (line 1385). Rev-1
  baseline: `../2026-12-11-sycl-b580-final/README.md` (33.3 decode / 1,025.8-1,034.4
  prompt / 32K).

## Arms

| arm | env | what | result |
|---|---|---|---|
| `f6-full` | shipped config env only | suite + tools + needle + deep decode + parallel + extra decode round | all gates PASS |
| `f6-p1` | `STRATA_VERIFY_PROFILE=1` `_EVERY=1` + `STRATA_SYCL_WINDOW_STATS=1` | tail-kernel stage profile (4x512 decay) | structure only (profiler tax ~2.3x, F5b caveat) |

## (a) Correctness gates (arm f6-full, one clean session)

- Golden G1-G5: **PASS**; G1-G3 **byte-identical** vs the reconstructed 3060 reference
  (`f6-full-golden.json`); G4 executes (322 chars), G5 coherent (2,614 chars).
- Needle >=128K: **EXACT** — answer `2947-lyra-cobalt`, server prompt_tokens **128,000**,
  prefill 1,447.3 tok/s (`f6-full-deep.json`).
- Tool round-trip: **PASS** — `tool_calls` emitted (`get_weather`), final answer used
  the fed result (21 C / sunny / Paris) (`f6-full-tools-tools.json`).
- Memory guard: **zero VRAM-guard trips** (grep of the full engine segment: no
  guard/refusal/shrink/OOM lines). Engine lines: expert cache **2,106 slots** (5.06
  GiB), prompt path **borrows 621 slots** (loan flip), mirror **8,344 experts / 20.05
  GiB pinned**, **KV streaming 20,480 of 262,144 cells** per QSA layer in VRAM + 2.58
  GiB pinned RAM, device plan "2,106 resident experts, decided on the device", draft
  layer 964 MiB, PCIe probe 9.5 GB/s -> pcie_frac 0.26, **PcieAuto refine 0.26->0.20
  fired** (132 us/miss vs 9.5 GB/s). KV block-read hits 83.4-99.7% per request;
  decode expert-cache hits 23.0-89.3% (late requests ~80-89%).

## (b) Speed at the shipped config (arm f6-full; temp 0, MTP spec 3 on)

| measure | this run | notes |
|---|---:|---|
| Decode best-of-3 (suite) | **46.6** (37.0 / 46.6 / 41.1) | acceptance 63-70% |
| Decode paired extra round | **49.8** (48.4 / 49.8 / 48.9) | same session, minutes later; warm |
| Decode session n=6 | best **49.8**, median **47.5** | run band across stories 48-53 |
| Prompt 4K best-of-4 | **1,034.6** (714.5 cold / 1,008.9 / 1,017.9) | reconstructed 4,302-tok prompt |
| Prompt 32K best-of-2 | **1,476.3** (1,456.8 / 1,476.3) | 34,105 tok, reconstructed x8 |
| Deep decode at ~128K | **34.5 tok/s** (182 tok) | cache_n 128,010 — KV prefix reused, decode ran AT depth |
| Parallel 2x decode | **49.3 + 42.2 = 91.5 tok/s** aggregate | vs warm solo median 48.9: +0.8% / -13.7% per stream |

Parallel reading (honest): the two streams ran at 49.3 and 42.2 tok/s against a warm
solo median of 48.9 — one stream at solo speed, the second 13.7% slower; aggregate
1.87x solo. The suite triple (median 41.1) was a cold early launch; measured against
that cold median both streams would look "faster" (-20% / -2.7% degradation) — launch
variance, not a real speedup, which is why the warm round is the comparison baseline.

## (c) PARITY TABLE — rev-1 vs rev-2 shipped vs the 3060

| metric | rev-1 (32K) | rev-2 shipped (256K) | 3060 reference | ratio (rev-2/3060) |
|---|---:|---:|---:|---:|
| Context | 32K | **256K** | 256K | **100%** |
| Expert slots (VRAM) | 922 | **2,106** | 2,466 | 85% |
| Decode best (session) | 33.3 | **49.8** | p50 65.4 / p90 70.7 | **76% of p50** (70% of p90) |
| Decode median (session) | ~30-33 band | 47.5 (n=6) | 65.4 | 73% |
| Prompt 4K | 1,034.4 (orig prompt) | 1,034.6 (recon prompt) | 1,520-1,600 | 65-68% |
| Prompt 32K | not measured | 1,476.3 (recon prompt) | not measured | — |
| Golden G1-G3 | byte-identical | **byte-identical** | reference | — |
| Needle >=128K | impossible (32K) | **EXACT @128,000** | (116K prompt served in log) | — |
| Tool round-trip | PASS | **PASS** | PASS (~86 tok/s agent) | — |
| Deep decode | not measured | **34.5 @128K** | 65.9 @116K (same log) | 52% |
| Parallel 2x | not measured | 49.3+42.2 (91.5 agg) | not measured | — |

## (d) ADOPTED in rev 2 (with the measurement behind each)

1. **256K + `--kv-resident 16384` + `--prefill 4096`** (F1): kv_stream_parity BITWISE
   PASS on B580 (hard gate, reviewer re-ran); kept arm B: 1,740 slots, golden
   byte-identical, needle EXACT @128,026, decode 45.8 vs arm A 40.2.
   `../2026-12-12-sycl-b580-256k/CLEAN-RUNS.md`.
2. **`--vram-reserve-mib 512`** (F2): +~220 slots vs 1024, zero guard trips.
   `../2026-12-12-sycl-b580-vram-budget/`.
3. **`STRATA_SYCL_EMB_HOSTMAP=1`** (F2): host-maps the 515 MiB token_embd: +253 slots,
   decode 48.5 vs 44.8 control (no link collapse). Same dir.
4. **`STRATA_SYCL_LATE_PRICE=1`** (F2): CUDA #4474 256 MiB late-alloc term = -104 slots
   exact-math — honest reserve pricing at 512, CUDA's production pairing. Same dir.
5. **`STRATA_PCIE_FRAC_DEFAULT=auto`** (F3): PcieAuto refine fires 0.26->0.20 from
   measured 130 us/miss vs 9.5 GB/s link; paired decode rounds inside noise, slightly
   positive (warm medians 41.9 vs 45.7); shipped sanity 51.3 decode. The refine fires
   again in this F6 run (132 us/miss). `../2026-12-12-sycl-b580-switches/`.
6. (carried from rev 1) **MTP spec 3** (D1: +9.2% decode, golden-safe on this card)
   and the A1 documented single-card mode (`NO_HOST=0` + device plan + stream-experts).

## (e) CLOSED levers and their causes

| lever | cause | evidence |
|---|---|---|
| `STRATA_SYCL_MIRROR_ADAPT` | its startup gate forbids the 256K loan flip (demands no-borrow; the loan borrows 621 slots), and `Verifier::init` demands NO_HOST=1, whose A1 corruption reproduced in diagnostic f3m2 | `../2026-12-12-sycl-b580-switches/` |
| `STRATA_SYCL_ADAPT_FETCH` | mechanism fires (114 events / 637 experts) but steady pool equals control (12.5 vs 13.0 ms/win) — the tier re-evicts promotions; churn 1,435 without settling | `../2026-12-12-sycl-b580-adapt-fetch/` |
| fetch_pin analog (F4b) | pin works (set accumulates to 485) yet churn persists 1.43/win, pool+pcie ABOVE control, decode -1.3 — the ceiling is the PCIe-share/window structure, not the pin | `../2026-12-12-sycl-b580-fetch-pin/` |
| `STRATA_SYCL_PCIE_BALANCE` | adaptation proven (pcie/win 7.8->50.6) but steady pool+wait +3.9% and decode -2.3: pick's max(GPU,CPU) objective fits CUDA's overlapped window; the port's loop is serial per layer | `../2026-12-12-sycl-b580-pcie-balance/` |
| B2 stepped overlap (rev 1) | 81 graph segments/window cost ~18 ms GPU idle on BMG | `../2026-12-11-sycl-b580-overlap/` |
| B3 L3 prefetch (rev 1) | pool is compute-bound; reads already sit under the GPU wait | `../2026-12-11-sycl-b580-prefetch/` |
| C1 TLA (rev 1) | attention kernel needs 24 query heads, model ships 16; expert-GU unbuildable + out of scope for Q6_K/256 | `../2026-12-11-sycl-b580-tla/` |

## (f) The honest ceiling (corrected F5b wording)

The shipped window is 32.48 ms = pool 13.42 (hidden under the GPU chain) + wait 19.05 =
the GPU TAIL (copy+combine + attention/router + draft-head replay; PCIe terms ~6% of
GPU busy). R-P2 (65 tok/s) needs ~-11.8 ms/window; that must come from the 19.05 ms GPU
tail (62% of the window). The pool is not a lever either way — hidden per waitCPU=0,
and independently closed (compute-bound per B3, PCIe offload closed negative by F4/F5,
residency maxed by F1/F2). No interleave candidate (max ~3.8 ms) approaches it.
Source: `../2026-12-13-sycl-b580-interleave/README.md` section (e), as corrected by
F5b-Q (the earlier "> the whole pool" phrasing was wrong and is not used here).

## (g) What would close the gap

- **A B70-class card with full residency**: docs/INTEL.md:189-195 measured 256K int8 at
  55.9 tok/s decode on Arc Pro B70 32 GB (Coder IQ1_M, engine 0.1.32-sycl — a different
  model and quant, cited as residency-class evidence, not a same-model number). The
  B580's 12 GiB + 9.7 GB/s link cannot reach full residency; MAP-DECODE quantified
  slots alone at +2..+5 tok/s.
- **Multi-card split**: deferred (todo a46951b7-3315-4879-a338-ff97077646cf; root-seam
  map in `.opencode/plan/notes-sycl-split-handoff.md`).
- **Tail-kernel work** (profiled in (h)): estimated +2-3 tok/s (F5b candidate 1, ~20%
  of the tail), UNMEASURED — needs its own story with per-kernel gates.

## (h) Tail-kernel profile (no-code, folded in per F5b's recommendation)

Arm `f6-p1` (`STRATA_VERIFY_PROFILE=1` `_EVERY=1` + WSTAT, 4x512 decay; n=698 paired
steady windows, win>=300, T 2.61; `f6-p1-decomposition.txt` + `f6-p1-paired-windows.csv`).
Profiler-tax caveat (F5b): magnitudes inflated ~2.3x — use for STRUCTURE. It reproduces
f5b-p1 within noise: waitCPU **0.00** again (CPU rows never gate the GPU), waitA 19.92,
tail 30.40 = **copy+combine 16.12 (53%) + attention/router 12.73 (42%) + head 1.47
(5%)**; PCIe terms (waitB 2.90 + grp 0.42) = 4.4% of GPU busy.

BMG register-spill inventory from the shipping build log (`f6-bmg-spill-inventory.txt`;
the current binary IS that rebuild — `ninja: no work to do`): 45 kernels with
register-spill warnings, 32 with byte-spill notes. Decode-relevant:

| kernel | spills | stage | file:line |
|---|---:|---|---|
| `native_mmvq_kreg` (KregQ5K) | 261 (SIMD16, RetryManager keeps the OLD version) | attribution unconfirmed — profile in the future story | `engine/sycl/src/kernels/cuda/native_mmvq.dp.cpp:2291` (`launch_kreg` :2348) |
| `block_scores_xmx` | 155 (SIMD16, RetryManager keeps the OLD version) | router scores | `engine/sycl/src/kernels/cuda/qsa_select.dp.cpp:685` |
| `gdn_recurrence_variant` | 106 (SIMD32) | GDN recurrence (Qwen4 hybrid attention) | `engine/sycl/src/prefill/kernels.dp.cpp:2817`; CUDA ref `engine/src/kernels/cuda/fused_gdn.cu:22/:80` |
| `xmx_gemm_iq` | 76 (SIMD16, RetryManager) | IQ GEMM (prefill-side) | — |
| `qsa_decode_attn_batch` | 62 (SIMD32) | decode attention | `engine/sycl/src/kernels/cuda/qsa_decode_attn.dp.cpp:1007` |
| `sample_tokens` | 34 (SIMD32) | sampling | `engine/sycl/src/kernels/cuda/sampler.dp.cpp:1472` |

**copy+combine kernels (`copy_from_mapped` `elementwise.dp.cpp:554`, `moe_hit_add`
`s2_expert_grouped.dp.cpp:1716`; CUDA ref `engine/src/kernels/cuda/s2_expert_grouped.cu:611`)
have ZERO spill warnings** — the biggest tail stage (53%) is not register-bound; it is
the bulk mapped-row copy + hit-add passes (bandwidth/launch-bound; F5b candidates 1+4
merge here).

Ranked kernel candidates for a FUTURE story (no code changed here):

1. **copy+combine passes** (53% of the profiled tail; no spills -> fusion/vectorization
   story): `copy_from_mapped` (`elementwise.dp.cpp:554/:869`) + `moe_hit_add`
   (`s2_expert_grouped.dp.cpp:1716`); CUDA hides the same mapped-row design under an
   overlapped window (`engine/src/core/expert_source.cpp:7395-7396`). Risk M — combine
   FP order can shift the golden; gate per kernel.
2. **attention/router register pressure** (42% of the tail; three spilling kernels):
   `block_scores_xmx` (`qsa_select.dp.cpp:685`, 155 spills + RetryManager rejection),
   `gdn_recurrence_variant` (`prefill/kernels.dp.cpp:2817`, 106), `qsa_decode_attn_batch`
   (`qsa_decode_attn.dp.cpp:1007`, 62). CUDA refs: fused stage kernels
   (`fused_gdn.cu:22/:80`). Register-pressure reduction (SIMD width, sub-tiling) is the
   classic spill fix.
3. **draft replay + sampling tail** (head 1.47 + the -17.33 ms/window identity delta
   outside the verify stages): `sample_tokens` (`sampler.dp.cpp:1472`, 34 spills);
   draft replay loop `engine/sycl/src/core/mtp.cpp:2003-2064`. Smallest known share.

Sizing stays F5b's: 20% of the shipped 19.05 ms tail ~ 3.8 ms/window ~ +2.5-3 tok/s —
UNMEASURED, and does not reach R-P2 (65) alone.

## (i) R-P1..R-P5 scorecard (no interpolation)

- **R-P1 (context): MET.** kv_stream_parity BITWISE PASS on B580 (F1 gate, reviewer
  re-ran); golden PASS every story incl. this one; needle EXACT >=128K (F1 @128,026;
  F6 @128,000 reconstructed question); 256K served in the shipped config.
- **R-P2 (speed): milestone >=40 after F1-F3 MET (45.8 at F1; 51.3 shipped sanity at
  F3). Target >=65 after F4-F5 NOT MET.** This session best 49.8 / median 47.5; the
  run's best measured is 53.1 (F5 control launch). Gap at this session's best: 15.2
  tok/s to 65; the ceiling analysis (f) says the remaining lever (GPU tail) is worth
  ~+2-3 tok/s unmeasured.
- **R-P3 (prompt): MET, with provenance note.** Floor 1,025.8 (original 4,102-tok
  prompt). Reconstructed-prompt family (this run + F5 + F5b): 1,034.6-1,042.1 — above
  the floor; original-prompt numbers from F1/F3: 1,302.6-1,323.2. The 4096-prefill +
  loan effect is recorded (loan borrows 621 slots at 256K; F1 CLEAN-RUNS.md).
- **R-P4 (production): MET.** `git diff engine/src` empty; all rev-2 code opt-in behind
  strict env gates, default path byte-identical (F2/F4/F4b/F5 identity rungs);
  `build-cuda-q4lite` untouched; llama-swap `qwen4-q6` answered on :8080 after this
  story; `engine_backend` still `cuda`.
- **R-P5 (evidence): MET.** Per-story READMEs (F1-F5b + this one), engine procenv dumps
  redacted at dump time, engine timing lines archived per arm, golden gate every story.

## (j) `python tools/check`

Machine: this PC (Linux, python 3.14.4, Node v24.18.0). Steps kept apart per
CONTRIBUTING. Two environment fixes were needed to make the step set runnable, neither
a repo behavior change: (1) `docs/bench-results/README.md` was stale (the tool's own
remedy, `python tools/bench_results_index.py`, was run — the index had not been
regenerated since before this run's first `2026-12-11-sycl-*` evidence folder);
(2) pytest 9.2.0 was installed into `terminal/.venv` (dev-env only; no pytest existed
on any interpreter on this PC, so the py-* steps could not run at all).

Run 2, the authoritative full pass (`terminal/.venv/bin/python tools/check`, log
`tools-check2.log`), with one scoped clean re-run (run 3, py-serve):

| step | status | result | attribution |
|---|---|---|---|
| cmake-cpu | PASSED | 209 pass / 3 skip | — |
| py-tests | FAILED | 10 fail / 6,187 pass / 81 skip | clean-env standalone re-run: 8 reproduce at HEAD (ArcChoice feed-selection x5, telemetry error-string, engine-component detection, import-graph), 2 pass (sigint timing, running-launch discovery — env/timing-sensitive). Code under test is `terminal/` Python, unmodified at HEAD — the engine/sycl diff cannot reach it. PRE-EXISTING on this machine. |
| py-serve | PASSED (clean re-run) | run 2 FAILED 103/2,709 — ALL 401 "missing or wrong API key": this session's `STRATA_API_KEY` leaked into the test servers. Run 3 (`env -u STRATA_API_KEY tools/check --only py-serve`): **2,812 pass / 0 fail / 27 skip** (`tools-check3-pyserve.log`) | ENVIRONMENTAL (session env), not code |
| py-tools | FAILED | 2 fail / 2,739 pass | (a) `test_settings_register` — the rev-2 gap: the 7 new gated env names (EMB_HOSTMAP, LATE_PRICE, ADAPT_FETCH, ADAPT_FETCH_MIN, ADAPT_FETCH_MARGIN, PCIE_BALANCE, WINDOW_STATS) are not in `terminal/data/settings-register.json`; introduced by the uncommitted F2/F4/F5 diff; NOT fixed in F6 — assigning status/owner/note belongs to that diff's shipping commit (orchestrator call). (b) `test_keep_symbols` ParserTests — deterministic standalone failure at HEAD (synthetic-PE parser), unrelated to rev-2. |
| py-optional | NOT RUN | torch not installed in the venv (dflash2 tests) | unverified: dflash2 tests |
| host-typecheck | PASSED | — | — |
| host-test | FAILED | 2 fail / 2,623 pass / 149 skip | request-flow "Serving cancellation..." + runtime-api "HTTP gateway lists all models..." — deterministic at HEAD (app/host clean in `git status`), Node v24.18.0; tests use a simulated engine + temp STRATA_HOME + fake hardware, so the engine/sycl diff cannot reach them. PRE-EXISTING on this machine. |
| host-build | PASSED | — | — |
| snapshot | PASSED | 80 pass | — |
| docs | FAILED | 1 fail / 6 pass | settings register (same rev-2 gap as py-tools (a)); bench-results index PASSES after the regeneration above. |
| app-gate | PASSED | 7 pass | — |

Summary: run 2 as printed: 5 passed, 5 failed, 1 not run. After triage: py-serve
PASSES clean (run 3, environmental key leak); the ONLY failures caused by rev-2's
uncommitted changes are the settings-register entries (docs + py-tools) — a
documentation-data gap in the F2/F4/F5 diff, not a behavior defect, and deliberately
not patched here. Everything else is pre-existing at HEAD on this machine (8 py-tests,
2 host-test, 1 keep_symbols). No failure touches engine/sycl behavior.

## Limits and deviations

- The needle question is RECONSTRUCTED (F1 harness lost with /tmp); the corpus and the
  exact-code gate are F1's, the token count differs by 26 (128,000 vs 128,026).
- 4K/32K prompt absolutes use the reconstructed prompt (provenance above); they are
  comparable to F4/F5/F5b reconstructed-prompt numbers only.
- The decode suite triple ran cold (37.0/46.6/41.1); the paired extra round warm
  (48.4/49.8/48.9). Both are reported; the session median uses all six. This launch
  sits at the low end of the run's 48-53 warm band — reported as measured, no cherry-
  picking of the F5 53.1.
- Deep decode is ONE continuation request at 128K depth (182 tok), not a long steady
  series; streamed-KV reads at that depth are part of the honest number.
- Parallel load is 2 concurrent requests on the single slot-serve path; the server
  interleaves them (aggregate 91.5 tok/s). No queue-depth or batch sweep was run.
- The f6-p1 profiler arm carries the ~2.3x tax and re-picks PcieAuto (pcie 33.5/win);
  used for structure only, exactly as F5b's P arm.
- `--pcie-mode dma` A/B (F5b's unrun M arm) remains not run; nothing here depends on it.

## Restore

8111 free (`fuser` clean, no strata process), llama-swap started, 3060 reloaded and
answered on :8080, `engine_backend` still `cuda`, config untouched, `git diff
engine/src` empty.
