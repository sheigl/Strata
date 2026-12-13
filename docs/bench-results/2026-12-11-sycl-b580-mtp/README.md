# MTP on Arc B580 — correctness and gain, the documented verdict (Story D1)

Date: 2026-12-12. Engine: source `build-sycl-q4lite` (0.1.78 source, `-DSTRATA_SYCL_AOT=bmg-g21`).
Hardware: one Arc B580 12 GB, 45 GB RAM. Model: Qwen4-35B-A3B UD-Q6_K_XL, 32K context, int8 KV.
Config: `terminal/strata-qwen4-q6-intel.json` (the adopted A1 mode: `--stream-experts`,
`--vram-reserve-mib 1536`, `STRATA_VERIFY_DEVICE_PLAN=1`, `STRATA_VERIFY_NO_HOST=0`), served by
`terminal/serve/server.py` on :8111. No engine code changed for this story.

## The claim under test

`terminal/strata_control/drafting.py:2052` (`QWEN4_SYCL_NOFIT`) and
`terminal/strata_control/qwen4_fit.py:679` (`SYCL_NOFIT_NOTE`) state:

> "The draft layer is off for this build on this card: it does not fit in video memory, and on
> Intel Arc that changes the answers."

The note's provenance (the GATE-INTEL comment above `qwen4_fit.py:679`): Arc Pro B70, Windows,
4K context, 64 greedy tokens, UD-Q6_K_XL with partial VRAM — no drafter 64.3 tok/s, `--spec 2`
lookup 139.0 tok/s and 64/64 tokens identical, MTP 136.1 tok/s and only 1/64 identical. So the
claim is: on Intel Arc, when the build spills out of video memory, MTP drafting changes answers.
Story A1 already contradicted the shape of it — MTP spec 3 on this B580 answered the golden set
correctly at 33.8 tok/s with ~70% acceptance — but A1's set was short. This story hunts for
divergence where a wrong draft would show: long, deterministic, exact-count generations.

## Method

Two arms, the same config, one field changed (`qwen4_mtp_mode`):

- **ON** — `qwen4_mtp_mode: "on"`: engine args `--mtp mtp-rt-dec7-stripped --spec 3`. Draft layer
  loaded 968 MiB; expert cache 922 slots. (`engine-segment-on.log`)
- **OFF** — `qwen4_mtp_mode: "off"`: no `--mtp`, base `--spec 2` stays, so the engine's cheap
  suffix drafts remain — exactly the "plain + lookup" mode the setup adopts on Arc. Draft head
  0 MiB; expert cache 1320 slots. (`engine-segment-off.log`)

All requests: temperature 0, reasoning off, on :8111. Each arm: the A1 golden set G1-G5
(semantic gate vs `../2026-12-11-sycl-b580-baseline/golden-3060.json`, checker
`/tmp/opencode/a1_check.py`), a 7-prompt divergence hunt at `max_tokens` 500-800 with exact
machine checks, and the A1/C1 benchmark (4K prompt best-of-4, decode best-of-2). Server env
dumped at each launch (`d1-env-on.txt`, `d1-env-off.txt`; only `STRATA_API_KEY` matched the
`env | grep STRATA_` filter, key redacted — the arm difference is proven instead by the
engine launch command lines in the segments; future stories: dump the full env).
Harness: `/tmp/opencode/d1_harness.py`.

The divergence hunt (the class of task where a dropped or duplicated draft token is visible):

| id | task | exactness gate |
| --- | --- | --- |
| D1-list | name 30 capital cities, numbered 1-30 | 30 lines, order 1..30, no dups |
| D2-count | numbers 1-100 comma-separated | exactly 1..100, no gaps/dups |
| D3-code | fizzbuzz 1-50 as a Python list literal | `ast.literal_eval` == expected 50 items |
| D4-repeat | alphabet repeated 5 times | 5 runs, each exactly a-z |
| D5-fib | first 20 Fibonacci numbers | exact 20-value sequence |
| D6-prose | 400-word bicycle-chain explanation | word count, topic terms, no garbage tokens |
| D7-story | 300-word lighthouse story | word count, topic terms, no garbage tokens |

## Results

### Correctness — both arms

| Check | MTP ON | MTP OFF | ON vs OFF bytes |
| --- | --- | --- | --- |
| G1 colors | PASS | PASS | identical |
| G2 capital | PASS | PASS | identical |
| G3 JSON | PASS | PASS | identical |
| G4 fizzbuzz code | PASS (executes) | PASS (executes) | differ (two correct implementations) |
| G5 400-word prose | PASS (357 words) | PASS (365 words) | differ (wording) |
| D1-list | PASS (30/30, in order) | PASS (30/30, in order) | differ (both valid capitals) |
| D2-count | PASS (1..100 exact) | PASS (1..100 exact) | **identical** |
| D3-code | PASS (50/50 exact) | PASS (50/50 exact) | **identical** |
| D4-repeat | PASS (5 runs) | PASS (5 runs) | **identical** |
| D5-fib | PASS (20/20 exact) | PASS (20/20 exact) | **identical** |
| D6-prose | PASS (426 words) | PASS (405 words) | differ (wording) |
| D7-story | PASS (332 words) | PASS (308 words) | differ (wording) |

Golden G1-G3 came back byte-identical to the 3060 reference in BOTH arms. Every deterministic
prompt (D2, D3, D4, D5) is byte-identical between arms and exactly right. No garbage token
appears anywhere: ~2,700 generated tokens in the ON segment, ~4,300 in the OFF segment, zero
corruption (the A1 Run-A failure mode was mid-answer corruption inside 400-token answers —
G5/D6/D7 are exactly that length and stayed clean).

### The free-form differences are not MTP

G4/G5/D1/D6/D7 differ in wording between arms. Control: re-running D7 twice on the SAME
MTP-OFF server gives three different stories (1,689 / 1,827 / 1,857 chars — `d1-repeat-off.json`),
while D2 re-runs byte-identically. So free-form output on this engine is not byte-reproducible
even with drafting off — run-to-run numeric variation amplified by greedy decoding. The
free-form ON-vs-OFF wording deltas belong to that class, not to MTP. What MTP could not hide is
the deterministic set, and there ON and OFF agree byte-for-byte.

### Speed and acceptance

| | MTP ON | MTP OFF | delta |
| --- | --- | --- | --- |
| Decode best (tok/s) | **32.0** (30.6, 32.0) | 29.3 (26.5, 29.3) | **+9.2%** |
| Draft acceptance, bench decode | 61/87 (70%), 55/80 (69%) | suffix 0/0, 0/0 | — |
| Draft acceptance, whole segment | 1,512 of 1,983 (76%) | 20 of 44 (45%, sparse) | — |
| Prompt best (tok/s, 4,102 tok) | 1,031.4 | 1,055.8 | −2.3% |
| Expert cache slots | 922 | 1,320 | +398 |
| Draft head VRAM | 968 MiB | 0 MiB | — |

MTP buys +2.7 tok/s decode (+9.2%) and costs 2.3% prompt speed: the draft head's 968 MiB come
out of the expert cache (922 vs 1,320 slots). The gain is modest because decode here is
CPU-expert-pool-bound (B1 trace), so token-level speculation helps less than on the 3060. The
OFF arm's prompt (1,055.8) does not reach the old 1,264/1,460 figures — those ran reserve 512
(2,323 slots); at the adopted reserve 1536 the freed draft-head VRAM recovers +398 slots and
+2.4% prompt. ON-arm prompt 1,031.4 sits in the A1 band (R3 floor 1,025.8 met).

## Verdict

**MTP is safe on this B580 with this engine (0.1.78 source build).** Evidence: golden PASS in
both arms with G1-G3 byte-identical to the 3060; all five exactness-gated divergence prompts
(D2-D5 machine-checked byte-exact, D1 30/30 valid) pass in both arms; deterministic prompts
byte-identical ON vs OFF; zero garbage tokens in ~7,000 tokens across both arms (~2,700 ON)
at 76% draft acceptance.
**The setup's blanket refusal (`QWEN4_SYCL_NOFIT` / `SYCL_NOFIT_NOTE`) is stale for this
card + engine + model**: the "changes the answers" observation (GATE-INTEL: Arc Pro B70,
Windows, older engine, 1/64 tokens identical) did not reproduce here. Scope limit: this story
re-tests B580/Linux/0.1.78 only — the B70/Windows case is not re-measured, so the refusal may
still earn its keep there; the fix belongs to the orchestrator as a gate-narrowing decision,
not to this story (no code changed here).

**Adopted state: config stays MTP ON** (`qwen4_mtp_mode: "on"`, spec 3 — matches the
A1-adopted state; the OFF round-trip was reverted, verified against both launch command
lines; the file is gitignored, so there is no HEAD version to diff), for the +9.2% decode
at a 2.3% prompt cost.

## Files

- `d1-golden-{on,off}.json` — golden answers per arm (checker: `/tmp/opencode/a1_check.py`).
- `d1-divergence-{on,off}.json` — divergence-hunt answers + per-prompt exactness results.
- `d1-repeat-off.json` — the OFF-arm reproducibility control (D7 differs run-to-run, D2 does not).
- `d1-bench-{on,off}.json` — prompt/decode runs per arm (API `timings`).
- `d1-env-{on,off}.txt` — server env at launch (API key redacted).
- `timing-lines.log` — engine startup + per-request timing/acceptance lines, both arms;
  `engine-segment-{on,off}.log` — the full log segments (`terminal/strata-qwen4-q6-intel.log`
  lines 2134-2242 and 2243-end).
- Harness: `/tmp/opencode/d1_harness.py`. Checker note: the A1 garbage-token heuristic
  false-positives on hyphenated compounds ("170-millimeter" is a real crank length); the D1
  checker splits compounds on hyphens. Deterministic gates (exact sequences, `literal_eval`)
  unchanged.

## Restore

:8111 stopped (`fuser -k 8111/tcp`); the 3060 reloaded on :8080 (llama-swap on demand) and
answered ("OK.", 2 tokens, reasoning off); `~/.config/strata/settings.json` untouched
(`engine_backend: cuda`); `git diff` still shows only the 4 pre-existing `engine/sycl` files.
