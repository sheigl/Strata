# F2 — VRAM budget: reclaim toward a CUDA-scale expert cache (B580, 2026-12-12)

Story F2 of `.opencode/plan/2026-12-11-sycl-parity.md` rev 2 (R2.4 F2). Outcome
sought: the B580's expert cache approaches CUDA scale (target >= 2,400 slots at the
256K config, or a documented ceiling with math) by reclaiming VRAM. Every change is
opt-in; the default path stays byte-identical.

**Result in one line:** all three levers adopted — expert cache 1,950-1,999 slots as
configured (vs F1's 1,740; ~2,053 on a clean VRAM baseline by the log's own arithmetic),
golden G1-G3 byte-identical in every arm, decode best 45.5 (final config) / 48.5 (best
arm) vs F1's 45.8, zero VRAM-guard trips; the >= 2,400 target is NOT reached — the
ceiling with all F2 levers is ~2,053 slots, arithmetic below.

## The three levers and their gates

| Lever | Switch | What it does |
|---|---|---|
| 1. Embedding host-map | `STRATA_SYCL_EMB_HOSTMAP=1` (`engine/sycl/src/core/native_head.cpp`) | Places the 515 MiB `token_embd` table in mapped pinned host memory (the CUDA engine's default placement; CUDA's own switch `STRATA_EMBED_VRAM=1` opts the other way). The table is only gathered from — one row per token — so device reads stay sparse. Frees ~515 MiB ≈ +209 slots. Pin failure still falls back to VRAM. |
| 2. Late-alloc pricing | `STRATA_SYCL_LATE_PRICE=1` (`engine/sycl/src/program/generate.cpp`) | Prices what the load allocates after the cache and nothing prices (libraries, verify buffers, captured graphs) — CUDA's #4474 `kLateAllocMib` = 256 MiB, via the shared `auto_cache_slots` rule (term taken only when `min_slots` survive; the #496 reserve-adapt recompute keeps the term). Costs ~104 slots; protects the reserve from punching through. |
| 3. Reserve 512 | `--vram-reserve-mib 512` (config, no code) | CUDA's production value (the 3060's live llama-swap line uses it). +208 slots. Adopted only with zero VRAM-guard trips and golden PASS. |

Slot arithmetic (blob = largest expert blob 2.58 MB = 2.46 MiB, from the engine's own
`largest blob 2.58 MB` line): 515 MiB / 2.46 = +209; 256 MiB / 2.46 = −104;
512 MiB / 2.46 = +208.

## Arms

All arms: F1 kept arm-B config (262,144 ctx, `--kv-resident 16384`, `--prefill 4096`,
MTP spec 3, `level_zero:0`), llama-swap STOPPED (3060 verified unloaded, >= 38 GB
RAM), server `terminal/.venv/bin/python serve/server.py --engine strata --config
strata-qwen4-q6-intel.json --port 8111` after `source /opt/intel/oneapi/setvars.sh`
(command + device selector + exit code in each `f2<arm>-runner.log`), suite
`f2_suite.py` (golden G1-G5 with G1-G3 byte-compared against
`/tmp/opencode/a1-golden-3060.json`, decode best-of-3 rev-1 chat temp 0 MTP on,
prompt 4K best-of-4), engine process env dumped from `/proc/<pid>/environ`
(F1 review N2; `pgrep -x strata`).

| Arm | Env | Reserve | Free at sizing | Slots | Golden G1-G3 | Decode best-of-3 | Prompt 4K best-of-4 |
|---|---|---|---|---|---|---|---|
| f2d default | (unset) | 1024 | 4.80 GiB | 1,581 | PASS byte-identical | 44.8 (35.4/42.3/44.8) | 1,309.6 (907.5/1290.8/1306.0/1309.6) |
| f2h | HOSTMAP | 1024 | 5.41 GiB | **1,834** | PASS byte-identical | **48.5** (35.8/44.1/48.5) | 1,312.5 (845.0/1284.0/1312.2/1312.5) |
| f2l | LATE_PRICE | 1024 | 4.94 GiB | 1,533 | PASS byte-identical | 39.5 (37.3/39.5/37.9) | 1,317.6 (930.3/1291.1/1308.3/1317.6) |
| f2r512 | both | 512 | 5.44 GiB | **1,950** | PASS byte-identical | 45.5 (38.9/45.5/44.0) | 1,281.7 (845.9/1251.0/1281.7/1281.5) |
| f2final | both, via config `env` block | 512 | 5.56 GiB | **1,999** | chat "Paris" (greedy) | — (config-state confirmation) | — |

F1 arm-B baseline (clean session, 11:56): 5.19 GiB free at sizing, 1,740 slots,
decode best 45.8, prompt 4K best 1,303.3.

### Baseline drift (read before comparing absolute slot counts)

The default arm (f2d, rebuilt binary, envs unset) saw **4.80 GiB free at sizing vs
F1's 5.19 GiB** while every engine allocation line is identical (draft 964 MiB, head
540,344,320 B, KV pool, PLE, dense — diff in `f2d-engine-seg.log` vs
`../2026-12-12-sycl-b580-256k/f1b-clean-engine-seg.log`). The ~400 MiB delta is
external: `level_zero:0` is also this desktop's GPU (gnome-shell, Xwayland, chrome and
openchamber all hold renderD129; three `ggml-rpc-server`s held it during F1 too).
Desktop/compositor VRAM use moved between 11:56 and 12:53. Consequence: this
session's absolute slot counts run ~160 slots below a clean-baseline run; **the
between-arm deltas (same session, minutes apart) are the valid comparisons**, and the
clean-baseline numbers below are computed from the log's own budget arithmetic.

## Per-lever verdicts

| Lever | Slots delta (measured) | Decode delta | Verdict |
|---|---|---|---|
| 1 `STRATA_SYCL_EMB_HOSTMAP` | **+253** (1,834 vs 1,581 same-session; predicted +209, free rose 0.61 GiB incl. small drift) | best 48.5 vs 44.8 control (+8.3%, no collapse; F1 45.8) | **ADOPT.** The documented UNKNOWN (9.7 GB/s link) did not materialize: the table is gathered one row per token, reads stay sparse; golden byte-identical; prompt tie (1,312.5 vs 1,309.6). |
| 2 `STRATA_SYCL_LATE_PRICE` | **−104** (1,533 at 4.94 GiB; plain sizing at the same free = (5058−1028)/2.46 = 1,638 — the term took exactly 256 MiB / 2.46 MiB) | best 39.5 vs 44.8 control — inside the session's spread (F1 arm B itself spanned 39.1-45.8; acceptance comparable); the same gate with +417 slots (f2r512) decodes 45.5 | **ADOPT.** Math verified against the log; golden PASS; guard-clean; it makes the 512 reserve honest (CUDA ships 512 + this term together). The port's measured late consumption is ~0-77 MiB (free-at-load 696-1,207 MiB vs the priced line), so 256 MiB is conservative insurance costing ~104 slots ≈ ≤1 tok/s by MAP-DECODE's slots-are-second-order measurement. |
| 3 reserve 512 | **+~220** (f2r512 1,950 vs the ~1,730 both-envs-at-1024 sizing implied by f2h 1,834 minus the 104-slot late-price; predicted +208 per 512 MiB, free drift covers the rest) | best 45.5 vs 48.5 best-arm / 44.8 control — at F1's 45.8 | **ADOPT.** Zero VRAM-guard trips (no allocation failures, no elastic shrink, no LOW warnings, no engine restarts in any arm; the guardscan's only hit is the "low-rank SiLU" grep false positive), golden PASS, ends at 696-817 MiB free with everything loaded — above the raw 512 reserve. |

Final config (`terminal/strata-qwen4-q6-intel.json`): reserve 512 + both envs in the
`env` block; the previous 1024 state is kept as `f2-config-1024.bak.json`. The
f2final run proves the shipped file: engine `/proc` env carries both switches, both
gate lines print, 1,999 slots, greedy chat answers.

## Target check: >= 2,400 slots — NOT met; ceiling ~2,053 with all F2 levers

Ceiling arithmetic from the engine's own budget lines (blob 2.46 MiB):

- Clean VRAM baseline (F1's 5.19 GiB free at sizing — its own line implies 5,309 MiB
  at blob 2.4601 MiB — plus the embed reclaim 515.3 MiB) = 5,824 MiB; minus reserve
  512 − draft 4 − late 256 = 5,052 MiB / 2.4601 = **~2,053 slots** (±10 for the
  free-line's %.2f rounding and blob rounding).
- This session measured 1,950-1,999 (desktop contention, above).
- Reaching 2,400 at reserve 512 + late 256 needs 2,400 × 2.46 + 772 MiB ≈ **6.52 GiB
  free at sizing** — ~0.85 GiB more than the clean baseline offers. What holds the
  rest (none of it an F2 lever): the 515 MiB lm_head — read in FULL per token (logits
  GEMV), so host-mapping it would stream 515 MiB/token over the measured 9.2-9.8 GB/s
  link ≈ 55-59 ms/token and collapse decode; CUDA keeps the head in VRAM by default too —
  the 964 MiB MTP draft layer, 1,424 MiB native dense projections, 772 MiB pack
  weights, the KV-resident pool + session buffers, and the driver. All four budget
  faults MAP-KV §5 found (loan flip, embedding, reserve, late-alloc) are now closed;
  the residual gap to CUDA's 2,466 is a different allocation profile on the CUDA side,
  not a pricing bug in the port. Per MAP-DECODE §D, slots are second-order anyway
  (922→2,466 bought only +2..5 tok/s); the first-order parity bet stays F4/F5's
  admission mechanisms.

Decode vs R-P2: final config best 45.5, best arm 48.5 — the after-F1 milestone (>= 40)
holds; 62-66 % of the 3060's ~73. Prompt 4K 1,281.7-1,317.6 — above the R-P3 floor
1,025.8, inside F1's own spread (1,269.2-1,303.3).

## Default-path byte-identity (envs unset, rebuilt binary)

- f2d golden G1-G3 **byte-identical** to `/tmp/opencode/a1-golden-3060.json` (G4/G5
  coherent, as in every prior story).
- Default log shape unchanged: embedding line reads "placed directly in VRAM (515 MiB
  in VRAM)" (the gate line does not print), no `STRATA_SYCL_LATE_PRICE` line, sizing
  formula unchanged (1,581 slots at 4.80 GiB free = (4915−1028)/2.46 ✓).
- Decode 44.8 / prompt 1,309.6 — inside the F1 arm-B bands.
- The slot count differing from F1's 1,740 is the external-VRAM drift documented
  above, not a code change: every allocation line is identical.

## Restore (done 2026-12-12)

8111 stopped (`fuser -k`), `systemctl --user start llama-swap`, 3060 reloaded on
:8080 and answered a greedy chat ("OK"), `engine_backend` still `cuda` (untouched).

## Artifacts

- `f2-build.log` — `cmake --build build-sycl-q4lite` after
  `source /opt/intel/oneapi/setvars.sh`, exit 0, "Build succeeded."
- `f2<arm>-{golden,decode,prompt4k}.json`, `f2<arm>-engine-seg.log` (from the
  "engine started" boundary), `f2<arm>-procenv.txt` (/proc engine env, redacted),
  `f2<arm>-server.log`, `f2<arm>-runner.log` (command + device + exit),
  `f2<arm>-guardscan.txt`
- `f2final-*` — shipped-config confirmation (correct `pgrep -x strata` env dump;
  the first confirmation attempt's dump matched its own `bash -c` wrapper via
  `pgrep -f` and was discarded — engine behavior was unaffected)
- Harnesses: `f2_suite.py`, `f2_arm.sh`, `f2_confirm.sh`; prior config:
  `f2-config-1024.bak.json`

## Notes for the quality reviewer

- Env gates check the value's first character (`v[0] == '1'`, the same idiom CUDA's
  `STRATA_EMBED_VRAM` uses): unset or a value not starting with `1` behaves as off —
  strictly opt-in either way. `engine/src`
  untouched (`git diff --stat engine/` shows only the 5 `engine/sycl` files — 3
  pre-existing from B2/B3, 2 changed here); `build-cuda-q4lite` not rebuilt.
- The guardscan grep pattern matches "low-rank" (GR-reuse line) — a known false
  positive; the real trip signatures (allocation failure, elastic shrink, LOW,
  restarts) are zero in all five runs (each segment has exactly one "engine started").
- Needle at >= 128K was not re-run (F2's verification list does not require it; F1
  proved it on this config family and F6 re-runs the full 256K integration).
- Evidence hygiene: the F1 env dumps in `../2026-12-12-sycl-b580-256k/` carried
  plaintext `OPENCODE_PASSWORD` / `OPENCODE_SERVER_PASSWORD` /
  `OPENCHAMBER_AGENT_TOOL_TOKEN` values the earlier secret scrub missed (the reviewer
  had asked to confirm none remain); redacted during F2. All F2 procenv dumps were
  redacted at dump time and swept.
- Free-VRAM-at-sizing drift between arms (4.80-5.56 GiB) is desktop load on the shared
  display GPU; it moves slot counts ±160 but did not move decode/prompt beyond their
  historical bands.
