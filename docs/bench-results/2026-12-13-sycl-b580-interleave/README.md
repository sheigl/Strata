# F5b — SYCL B580: window-loop interleave trace (diagnostic)

Date: 2026-12-13. Plan: `.opencode/plan/2026-12-11-sycl-parity.md`, story F5b (rev-2,
R2.4; plan-named by R2.5 after F5-Q). Diagnostic only: NO adoption, NO behavior code
change (`git diff engine/src` empty; F5b's own engine/sycl delta is comment-only; the
gated F4/F4b/F5 code from prior stories remains in the tree, OFF by default). Machine/config as F5: one Arc B580 12 GiB, `terminal/strata-qwen4-q6-intel.json`
(256K, kv-resident 16384, reserve 512, MTP spec 3, PcieAuto 0.20, NO_HOST=0, device
plan), `build-sycl-q4lite` (engine 0.1.78).

**Headline: the shipped window is neither pool-bound nor PCIe-bound. The CPU pool
(13.4 ms/win) hides under the GPU's serial chain, the link transfer (~2.6 ms/win) hides
under the pool at T≥2, and the ~19 ms host wait is the GPU's own tail — combine +
attention/router + draft-head replay. The cross-layer overlap F5's model implicitly
assumed is ZERO by construction; the designed same-layer overlap fires, but only within
a bounded capacity — which is exactly what F5's over-provisioning exceeded.**

## Shipping state verified (task: rebuild-to-shipping)

- Cache is the shipping config: `STRATA_SYCL_WORKLOAD_TRACE:BOOL=OFF`,
  `STRATA_SYCL_PARITY:BOOL=ON` (as before), geometry q4_lite, AOT bmg-g21. The
  comment-only preamble rebuild completed: `f5b-build-rebuild.log` (exit 0, binary
  2026-12-13 02:36:57); `f5b-build-shipping-verify.log` (this session: `ninja: no work
  to do`, exit 0).
- Golden G1–G3 **byte-identical to the 3060 reference on the rebuilt binary**: arm
  `f5b-s1` launched 02:37:20 from `build-sycl-q4lite/strata` (server log line), env
  unset (`f5b-s1-procenv.txt`: only the adopted config envs), G1–G3 match
  `../2026-12-12-sycl-b580-pcie-balance/golden-reference-3060.json` byte for byte.
  Sanity: decode 40.3/46.9/**50.7** (band 48–53), prompt-4K best **1,042.1**, 2,106
  slots, PcieAuto refine 0.26→0.20 fired, zero switch lines. (No fresh launch was
  needed: the S arm ran on the final binary 2.5 min after the rebuild; mtime chain +
  server start line + byte-compare above.)

## Arms

| arm | env | what | result |
|---|---|---|---|
| `f5b-s1` | unset | suite on the rebuilt shipping binary | golden G1–G3 byte-identical; decode best 50.7; prompt 1,042.1 |
| `f5b-p1` | `STRATA_VERIFY_PROFILE=1` `_EVERY=1` + `STRATA_SYCL_WINDOW_STATS=1` | in-graph stage profiler + WSTAT, decay 4×512 (f5-d0's workload) | `f5b-p1-decomposition.txt`, `f5b-p1-paired-windows.csv`; decode 14.5–22.7 (profiler tax ~2.2×) |
| re-use | WSTAT only | F5's `f5-d0` (control) / `f5-d1` (PCIE_BALANCE ON) decay arms re-analyzed | `f5-d0-reanalysis.txt`, `f5-d1-reanalysis.txt` |

The planned M arm (`--pcie-mode dma` diagnostic A/B) was **not run** (session
interruptions; the brief for this continuation forbade new GPU experiments beyond the
identity check). It is not needed for the verdicts below — the structural proof and the
WSTAT correlation structure answer the discriminating question directly.

**Profiler-arm caveat (important):** `EVERY=1` stamping inflates the window ~2.3×
(decode 14.5–22.7 vs ~50; pool 32.2 vs 13.4 ms) and re-runs PcieAuto at the inflated
pool (pcie 33.2/win vs the shipped 7.8; the refine line never fires under the profiler).
Use the P arm for **stage structure and which waits fire**, not for shipped-point
magnitudes. Shipped-point magnitudes come from WSTAT (`f5-d0`) and the bench suite.

## (a) Shipped-point window decomposition vs B1's 922-slot table

B1 (`../2026-12-11-sycl-b580-trace/README.md`, 32K, 909–922 slots, pre-F2) vs the
shipped point (256K, 2,106 slots, PcieAuto 0.20; WSTAT win≥100, n=924, T̄ 2.56):

| term | B1 | shipped | what changed |
|---|---:|---:|---|
| expert slots in VRAM | 909–922 | 2,106 | F1 loan flip + F2 host-map/late-price + reserve 512 |
| CPU experts / window | ~260 (5.42/layer-win) | 123.8 | residency 2.3× → fewer misses |
| CPU pool ms/window | 26.20 | **13.42** | ~104 µs/expert both eras |
| host (doorbell) wait ms/window | 28.34 | **19.05** | see (b): the wait's composition changed |
| pool+wait ms/window | 54.54 | **32.48** | −40% |
| PCIe experts / window | ~57 (frac 0.26) | 7.84 ± 9.1 | PcieAuto refine 0.26→0.20 |
| critical path | pool ≈ wait, "fully serialized" | **GPU serial chain**; pool hides under it | the pool is no longer the wall |
| decode (bench best) | 33.8 | 50.7–53.1 | |

Scope note: B1's 70.59 ms/window is the request wall (draft/jobs/staging included);
the comparable pair is its pool+wait 54.54 vs WSTAT's 32.48. B1's era was
pool-co-critical (pool 26.2 ≈ wait 28.3); at the shipped point the pool (13.4) fits
inside the GPU chain and the wait is the GPU's tail.

## (b) The wait split and the ~19 ms accounting

Profiler arm (means over n=705 paired steady windows, win≥300; same ns clock domain —
the stamp kernel reads a live host-clock word, `verify_kernels.dp.cpp:3002-3050`):

- GPU-side waits: **waitA 19.40** (GPU idle for the CPU's plan), **waitCPU 0.00** (the
  CPU's experts never gate the GPU), **waitB 2.72** (flag B + in-graph `fetch_blobs`
  staging + rebase, `verify.cpp:1926-1935`).
- GPU busy 54.88 = expert phase 24.89 (VRAM hits 21.76 + waitB 2.72 + PCIe grp 0.40)
  + tail 29.99 (copy+combine 15.73 + attention/router 12.72 + head 1.50 + gap 0.04).
- Host: pool 32.21, wait 25.74; identity holds: GPU busy − pool = 22.7 ≈ wait 25.7
  (Δ = pick overlap + draft/commit outside the stages).

Per-layer chain (captured graph, replayed with zero launches — B1 facts 1–2):
`ring(k) → pick → [GPU expert phase ∥ CPU experts(k)] → flagM copy → combine →
attention/router(k+1) → ring(k+1)`. Host wall/window = pool + tail, so:

**shipped wait 19.05 ms/window ≈ the GPU tail** (copy+combine + attention/router +
draft-head replay) — the serial GPU work after each layer's expert phase, during which
the host has nothing to do but spin for the next ring. It is **not** PCIe: the PCIe
terms are ~6% of GPU busy, and the shipped link demand (7.84 blobs × ~260 µs ≈ 2.1 ms)
is hidden (see (c)). The profiler arm's tail fraction (29.99/54.88 = 55%) matches the
shipped wait's share of the wall (19.05/32.48 = 59%).

One profiler oddity, reported honestly: the waitB stage does **not** scale with the
per-window fetch count (pcie deciles 11.5→58.7 blobs, waitB flat 1.77–3.62 ms; implied
9–82 GB/s — physically impossible as pure transfer at the 9.5–9.8 GB/s probe). So
waitB is not a clean transfer meter in mode 2; the transfer's marginal cost is visible
instead in the host wait (the WSTAT slopes below: +121.9 µs/pcie-expert, and the P
arm's own wait rises ~150 µs/expert across pcie deciles 21.5→28.7 ms). Per-T
waitB/pcie ratios: T=1 152.0, T=2 125.3, T=3 69.9 µs — the shorter the pool, the more
of the transfer shows up in-stage (the hiding signature again).

Evidence-strength note (F5b-Q): the claim that wait ≈ the GPU tail at the shipped point
rests on waitCPU = 0.000 (CPU rows never gate the GPU) plus the captured-queue structure,
not on a direct shipped-point GPU-side measurement — the profiler arm inflates ~2.3x and
its wait formula does not close.

## (c) The overlap findings

**1. Cross-layer overlap — `overlap(copy(k), pool(k+1)) = 0` BY CONSTRUCTION.**
The steady window replays one captured, in-order command list. Per layer the expert
phase runs `waitA → VRAM hits → waitB/fetch_blobs → PCIe grp → waitCPU → copy →
combine` (`verify.cpp:1917-1958`), the router rings `m_seq_` only after it
(`doorbell_publish_res`, `verify.cpp:1726-1728`), and the CPU can start pool(k+1) only
after that ring. So copy(k) strictly precedes ring(k+1) precedes pool(k+1): step k's
PCIe copy can never overlap step k+1's CPU pool. F5's loss explanation ("step k's PCIe
copy partly overlaps step k+1's CPU pool") is **refuted as a mechanism**; the doorbell
proxy under-reads the link because a doorbell wait is a floored sample — it cannot see
GPU time that lands while the host is busy elsewhere.

**2. Same-layer overlap — the designed one: fires, within a capacity.**
The plan is decided and published FIRST (`expert_source.cpp:2674`), publish→fetch raise
flags A and B before the CPU computes its experts (`:2792-2796`; in pcie_mode 2 — the
shipped auto, `generate.cpp:8726` — fetch passes 0 DMA fetches, so flag B is immediate
and the transfer itself is the in-graph `fetch_blobs` kernel, a strided host-read copy
on the GPU's own queue, `verify_kernels.dp.cpp:1175-1190,1335-1355`). The transfer
therefore runs beside the SAME layer's CPU experts. Whether it stays off the wall is a
capacity question — it hides while `t_expert ≤ t_cpu`:

| regime | link demand / window | corr(pcie, wait) at T=3 | verdict |
|---|---:|---:|---|
| shipped `f5-d0` T=3 (n=644) | ~2.6 ms (10.0 blobs) | **−0.015** (serial-122 µs would give ≈ +0.61) | hidden — overlap FIRES |
| shipped T=1 (n=130) | spikes (2.9 ± 12.7) | **+0.944** | short pool → leaks |
| F5 ON `f5-d1` T=3 (n=643) | ~15.6 ms (58.7 blobs) | **+0.906**, slope +121.9 µs/expert | capacity exceeded → SERIAL |

So the designed overlap is real and working at the shipped point for the dominant T≥2
windows; F5's `pick` (objective max(GPU,CPU), fitted GPU slope 0–55 µs) pushed the link
past the hiding capacity and paid ~122 µs/expert serially — pool −3.7, wait +4.9.

## (d) Measured link cost and the F5-Q points

Blob 2.46 MiB avg (20.06 GiB pinned mirror / 8,345 non-resident experts) at the probed
9.5–9.8 GB/s ⇒ ~260 µs/expert full-link. Measured critical-path marginal cost
(`f5-d1-reanalysis.txt`, OLS over 903 steady windows where pcie varies independently):
**wait = 19.31 − 17.9 µs/cpu + 121.9 µs/pcie**; wall (pool+wait) slope **+125.3
µs/pcie**, pool slope +3.4 (dispatch only); CPU side +103.5 µs/expert wall. So ~half
the nominal link time is absorbed by the same-layer hiding; the rest is serial. The
`f5-d0` OLS is collinear garbage on pcie (share fixed: corr(pcie,pool) +0.944) — use
the correlation table above for the shipped point, the d1 slopes for marginals.

F5-Q's four supporting points for the serial-vs-overlapped hypothesis:

| # | F5-Q point | verdict from this data |
|---|---|---|
| 1 | The port's loop is serial per layer; the loop pays the sum, not the max | **CONFIRMED** — cross-layer overlap 0 by construction; wall = pool + tail identity; ON arm pool −3.7 / wait +4.9 |
| 2 | The doorbell proxy under-reads because copy(k) partly overlaps pool(k+1) | **REFUTED (mechanism)** — that overlap is 0 by construction; the proxy under-reads because doorbell waits are floored samples; the hiding that exists is SAME-layer |
| 3 | The fit reads the GPU slope as 0–55 µs/PCIe (GPU side looks free) | **CONFIRMED as a fit artifact** (ready lines: `GPU 2127+55`, `GPU 2052+0`); **REFUTED as reality** — measured marginal 121.9/125.3 µs/expert |
| 4 | Implied true link cost ~116 µs/expert vs fitted 0–55 | **CONFIRMED** — independent OLS 121.9 (wait) / 125.3 (wall); profiler ratio 81.9–152 µs by T; full-link 260 µs with ~half absorbed by the same-layer overlap |

## (e) Ranked fix candidates

Shipped-point budget: wall 32.48 = pool 13.42 + tail 19.05; bench decode ≈ 20 ms/token
(verify 12.7 + draft/commit/sample ~7.3). R-P2 (65 tok/s) needs ≈ −11.8 ms/window; that
must come from the 19.05 ms GPU tail (62% of it). The pool is not a lever either way —
hidden per waitCPU=0, and independently closed (compute-bound per B3, PCIe offload closed
negative by F4/F5, residency maxed by F1/F2). No candidate here (max ≈3.8 ms) approaches
it.

1. **Tail-stage kernel efficiency (copy+combine + attention/router)** — the only lever
   with multi-ms headroom: the wait IS the tail (19.05 ms/window; profiler split
   copy+combine 15.73 : attention/router+head 14.22). The build log shows untuned BMG
   codegen (SIMD16 128 regs + ~155 spills in `block_scores_xmx`; RetryManager
   recompiles of `xmx_gemm_iq`). CUDA reference: the fused stage kernels
   (`engine/src/kernels/cuda/s2_expert_grouped.cu:611` `moe_hit_grouped_s2`,
   `fused_gdn.cu`); port: `engine/sycl/src/kernels/cuda/verify_kernels.dp.cpp`
   (`moe_hit_add`, `copy_from_mapped`, router stages). Size L. Risk M — kernel FP
   changes can shift the golden; gate per kernel or prove byte-identity. Token impact:
   possible if FP order changes. Expected: unmeasured — needs a kernel-profile pass
   first; 20% of the tail ≈ 3.8 ms/window ≈ +2.5–3 tok/s.
2. **Serial-aware pick objective (fixes F5's port)** — objective = pool + tail-aware
   serial sum with the MEASURED marginals (CPU ≈ 104–121 µs/expert; PCIe = 0 up to the
   hiding capacity, then ≈ 122 µs/expert) instead of max(GPU,CPU) with fitted slopes.
   CUDA reference: `PcieModel`/`pick`
   (`engine/include/strata/core/expert_source.hpp:447/:516`); port:
   `engine/sycl/src/core/expert_source.cpp:2712-2722` (already gated). Size S. Risk L
   (opt-in; placement changes can shift tokens — the F4 caveat). Expected: ~0–1
   ms/window at the shipped point (PcieAuto 0.20 already lands inside the capacity);
   its real value is robustness — it prevents F5-style over-provisioning and recovers
   the T=1 leak (~2 ms in T=1 spike windows).
3. **Take blob staging off the in-order queue** — issue the host→device copy on a
   second queue/copy engine at plan time (the fetch callback already holds `dma_src` at
   publish, `expert_source.cpp:2796`), event-gating only the layer's PCIe grouped
   kernel; drop the in-graph `fetch_blobs` (`verify.cpp:1931-1935`). CUDA reference:
   the per-card-stream `cudaMemcpyAsync` + event cache fill
   (`engine/src/core/expert_source.cpp:7395-7396`). Size M. Risk M–L — B2 proved BMG
   graph capture brittle around event dependencies (`verify.cpp:1961`), though a
   host-side second queue with the existing flag/doorbell pattern avoids in-graph
   segments. Token impact: none (same bytes). Expected: removes the T=1 leak and raises
   the hiding ceiling, but the link is ~2.5× slower per expert than the CPU (260 vs
   ~104 µs), so the balance point barely moves: ~0.5–1.5 ms/window (~1–3% decode).
4. **Stream the CPU-row uplink** — the CPU experts' outputs cross PCIe upstream in one
   bulk `copy_from_mapped` after flag M (`verify.cpp:1949-1957`), ~9.4 MB/window ≈ 1.2
   ms, inside the critical tail. CUDA: same mapped-row design, hidden under CUDA's
   overlapped window. Size M. Risk M. Expected ≤ 1 ms/window, partially hidden today.

Excluded as closed: B2 stepped-capture (overlap via graph segments — slower on BMG,
B2 story) and B3 L3 prefetch (pool is compute-bound, B3 story); F4/F4b ADAPT_FETCH
(pin ceiling documented, F4b story).

## Recommendation

**None of the interleave-side candidates (2, 3, 4) clears the noise at the shipped
point** — each is ≤ 1.5 ms/window ≈ +1–1.5 tok/s against a 48–53 launch band. The
decomposition redirects the remaining headroom to the GPU tail (candidate 1), which is
a kernel-optimization story needing its own profile pass, not an interleave fix — and
even a good result there (+2–3 tok/s) does not reach R-P2. **F6 should state the
ceiling.** If one cheap step is wanted before F6, fold a no-code kernel profile of the
copy+combine and attention/router stages into F6's run to size candidate 1.

## Artifacts

- `f5b-build-rebuild.log` (preamble rebuild, exit 0), `f5b-build-shipping-verify.log`
  (no-op check on the shipping cache).
- Arm `f5b-s1` (shipping suite): `*-engine-seg.log`, `*-server.log`, `*-procenv.txt`
  (redacted at dump time), `*-guardscan.txt`, `*-golden.json`, `*-decode.json`,
  `*-prompt4k.json`, `*-vram.txt`.
- Arm `f5b-p1` (profiler): `*-engine-seg.log`, `*-server.log`, `*-procenv.txt`,
  `*-guardscan.txt`, `*-decay.json`, `f5b-p1-decomposition.txt`,
  `f5b-p1-paired-windows.csv` (705 paired steady windows).
- Re-analyses: `f5-d0-reanalysis.txt`, `f5-d1-reanalysis.txt` (OLS + per-T correlations).
- Harnesses: `f5b_arm.sh`, `f5b_decay.py`, `f5b_prof_analyze.py`, `f5b_wstat_analyze.py`.

## Limits and deviations

- The M arm (`--pcie-mode dma` A/B) was not run (see Arms); the verdicts do not depend
  on it.
- Per-window pairing of profiler↔WSTAT lines is by order (1,020 vs 1,004 lines — the
  16 extras are pre-steady prompt windows); steady means are unaffected, per-window
  correlations carry a small misalignment blur that cannot explain the waitB flatness
  (a 5× slope would survive it).
- The profiler arm's absolute magnitudes are inflated ~2.3× and its PcieAuto re-picks
  (33.2 pcie/win); used for structure only, as stated.
- The ~50% absorption of nominal link time (260 → ~122 µs/expert) is measured, its
  mechanism (same-layer pool slack per the correlation table; possibly aided by
  device-read bandwidth above the write probe) is inspection-based, not directly
  profiled.
- Story status: F5b implemented (diagnostic complete), awaiting independent quality
  review. Restore: 8111 free, llama-swap reloaded, 3060 answers on :8080 (see HANDOFF).
