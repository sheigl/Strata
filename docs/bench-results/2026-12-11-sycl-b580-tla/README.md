# Story C1 — sycl-tla rebuild and `STRATA_SYCL_TLA_ATTN` on/off (B580, Qwen4 Q6_K)

Date 2026-12-12. Engine: `build-sycl-q4lite` rebuilt from this checkout with
`engine/third_party/sycl-tla` present (sycl-tla main `8da17e5`). Card: single Arc B580,
`level_zero:0`. Serve config `terminal/strata-qwen4-q6-intel.json` unchanged
(`--kv int8`, `--stream-experts`, `--vram-reserve-mib 1536`, `STRATA_VERIFY_NO_HOST=0`,
MTP spec 3). Harness: golden G1–G5 + decode (best of 2) + prompt 4k (best of 4),
same prompts as `docs/bench-results/2026-12-11-sycl-b580-baseline/`.

## What the rebuild found (eligibility audit)

1. **TLA prompt attention: compiled in, but the served model is out of scope.**
   The rebuild configures `Battlemage TLA prompt attention: ON` and the binary carries
   the `tla_prompt_fp32` kernels. But the kernel is written for the Flash-Next shape:
   `prefill.cpp:1541-1543` (`tla_prompt_attn`) and `qsa_prompt_attn_tla.dp.cpp:201-202`
   both require `n_head == 24`, `n_head_kv == 2`, `head_dim == 256`, `page_size == 4`,
   `cap == 2051`, INT8 KV. The served Qwen4-35B-A3B ships
   `qwen4exp.attention.head_count = 16` (trunk40.gguf metadata; geometry `q4_lite`
   is 16:2 heads). The gate declines every request, so `STRATA_SYCL_TLA_ATTN=1`
   changes nothing on this model — the engine never prints
   "SYCL TLA prompt attention kernels built in …" and prefill stays on the batch path.
2. **TLA expert gate/up: not buildable with this checkout, and Q6_K is out of scope anyway.**
   `STRATA_SYCL_TLA_EXPERT_GU` resolves OFF: the checkout lacks two headers the engine's
   CMake requires (`cute/arch/mma_xe_legacy.hpp`, `cute/arch/copy_xe_legacy_builtin.hpp`;
   sycl-tla's git history never contained those paths — its legacy MMA headers live under
   `cute/arch/legacy/`). Forcing `=ON` fails configure with the documented
   `CMakeLists.txt:509` error (probe run, cache discarded). No third_party edits were made.
   Even built, the paired window needs `d_type == 42` (Q2_0) and
   `gu_type ∈ {16, 22, 29}` (IQ2_XXS/IQ2_S/…) for every expert
   (`prefill.cpp:1429-1436` `window_layout`; comment at `prefill.cpp:863`: "The paired
   INT8 path accepts only IQ2_S gate/up and Q2_0 down") and `n_expert == 512`
   (`prefill.cpp:6514`). This model is Q6_K (type 14) with 256 experts → ineligible.
   The small FP16-dequant `bmg_gate_up::run` helper (`prefill.cpp:5474`) is quant-agnostic,
   but on this G21 card it is off by default (`bmg_gate_up.cpp:249-253`) — a third reason
   the expert path cannot engage here.
   The binary therefore keeps the runtime line "TLA expert kernels were not built"
   (`prefill.cpp:6495-6496`), which only prints when the window is explicitly enabled.

## Measurements

| arm | golden | decode best (tok/s) | prompt 4k best (tok/s) |
|---|---|---|---|
| default (no switch) | PASS (G1–G5) | 33.8 (runs 31.0 / 33.8) | 1,025.3 (warm runs 1,012.0 / 1,024.8 / 1,025.3; first run 794.8 cold) |
| `STRATA_SYCL_TLA_ATTN=1` | PASS (G1–G5) | 30.2 (runs 30.0 / 30.2) | 1,034.4 (warm runs 1,022.6 / 1,031.8 / 1,034.4; first run 822.6 cold) |

Both arms: the engine log contains no TLA line at all — no "kernels built in" line, and
prefill prints the same "prompt attention on the int8 DPAS (ESIMD)" path as the default.
The switch is empirically inert on this model, as the eligibility audit predicts: the
deltas (decode −3.6, prompt +8.6) are session spread, not a kernel effect — the +8.6 prompt
cannot be a TLA effect because the kernel never executed (the warm runs sit slightly above
the earlier warm ceiling 1,013–1,026, which only widens the observed session spread).

Context: A1 baseline decode 33.8 (band 30.1–33.8), prompt 1,025.8 (session spread
826–1,026, warm runs 1,013–1,026); B2 default re-verify 32.1 / 1,016.3; B3 default
32.3 / 1,013.4. The default arm here (33.8 / 1,025.3) sits at the top of both bands —
the rebuild shows no default-path regression.

## Decision

**Not adopted; `terminal/strata-qwen4-q6-intel.json` unchanged (it already has no
`STRATA_SYCL_TLA_ATTN`).** There is no gain to adopt: the TLA attention kernel targets
the 24-head Flash-Next shape and declines this 16-head model at runtime, and the TLA
expert gate/up is both unbuildable with this sycl-tla revision and out of scope for a
Q6_K / 256-expert model. The switch may become relevant for a future 24-head model or a
sycl-tla revision that ships the legacy MMA headers with a Q6_K expert path; until then
the flag does nothing here.

## Evidence

- `timing-lines.log` — engine stage/timing lines for both arms (each segment starts at its
  "engine started" line).
- `c1-golden-tla.json` / `c1-bench-tla.json` / `c1-golden-default.json` /
  `c1-bench-default.json` — raw golden outputs and per-run timings (semantic checker:
  the repo's golden pattern; both arms OVERALL PASS).
- Engine log: `terminal/strata-qwen4-q6-intel.log` (appended; both arms after the rebuild).
- Rebuild: clean reconfigure with the checkout present (`Battlemage TLA prompt attention:
  ON`, `Battlemage TLA routed experts: OFF`), 365-edge build, exit 0; rebuilt binary
  carries 217 `tla_prompt_fp32` symbols and the "kernels built in" string, and zero
  `bmg_gate_up`/`bmg_direct_experts` symbols.
- GU probe: separate build dir configure with `-DSTRATA_SYCL_TLA_EXPERT_GU=ON` →
  `CMake Error at CMakeLists.txt:509` (headers missing); probe dir deleted.
- Model shape: `qwen4exp.attention.head_count = 16`, `expert_count = 256` read from
  `trunk40.gguf` metadata.
