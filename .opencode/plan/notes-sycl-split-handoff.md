# Reference: SYCL layer-split hand-off defect (deferred scope)

From code map of explore ses_d98044cdcffe7vCTK4Gbx02FWd (2026-12-11, main 7db50583b).
Scope deferred by user decision: single-B580 first (plan 2026-12-11-sycl-parity.md §1).
Symptoms: 2-card split runs but answers all `!`; 3-card split dies with repeated
`UR_RESULT_ERROR_INVALID_MEM_OBJECT` (error 11) / `mtp prefill: no error`.

## Root-cause seam

CUDA mainline hand-off = `cudaHostAlloc(MAPPED|PORTABLE)` (engine/src/program/generate.cpp:14462,
14501, 14538, 14612) — UVA makes it device-accessible from every card/context.
The SYCL port migrated these to plain `sycl::malloc_host` while each `dpct::device_ext`
owns a **separate `sycl::context`** (engine/sycl/include/dpct/device.hpp:476,481,714).
USM validity is per-context. DPCT1048 comments at engine/sycl/src/program/generate.cpp:8345-8353
show MAPPED|PORTABLE were dropped in migration; the comment at :8286 still claims portability.

## Ranked suspects

1. **Cross-context host USM hand-off buffers** — decode hand-off allocated with device 0
   current (engine/sycl/src/program/generate.cpp:8354-8355, no `OnDevice` wrapper at
   :8338-8372; pipeline parity buffer :8426-8427), consumed by stage-1/2 kernels via the
   `copy_from_mapped` **kernel** (engine/sycl/src/kernels/cuda/elementwise.dp.cpp:554;
   read verify.cpp:1139-1144, write :2018-2023). 2-card: silently mis-mapped -> zeros.
   3-card: driver refuses -> error 11 (stage 1 writes hand[1], stage 2 reads it).
2. **No uncached bias on hand-off buffers.** The port proved these cards cache host memory
   GPU-side and fixed window staging with `host_malloc_polled` (ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED,
   engine/sycl/include/strata/sycl_queue.hpp:46-48,79-93; applied at verify.cpp:342-357).
   The split hand-off never gets it -> stale LLC lines -> zero residuals -> token 0 = `!`.
   Closest knob: `STRATA_VERIFY_HOST_UNCACHED` / `STRATA_HOST_UNCACHED`.
3. **Prefill hand-off cross-context memcpy** — allocated in the writing stage's context
   (engine/sycl/src/prefill/prefill.cpp:1590-1593, m.device at :1573), handed via
   `next_->hand_in_` (:6233), read by the later stage's queue memcpy (:3147-3148).
4. MTP cross-device: **cleared** (mtp.load under OnDevice(last_st->dev),
   generate.cpp:4670-4675; mtp.cpp:1093). `mtp prefill: error` is downstream collateral;
   DPCT_CHECK_ERROR + get_error_string_dummy(0) swallow the UR text (mtp.cpp:1871-1883).
5. Error 11 is unmapped by `is_device_lost()` (engine/sycl/include/strata/core/device_lost.hpp:25
   matches only error 20) -> repeats per window instead of failing once.

## Fix candidates (when scope resumes)

- Allocate hand-off buffers with `host_malloc_polled` (uncached bias) AND in each
  consuming stage's context (or one shared context); mirror CUDA's portable semantics.
- Map error 11 in device_lost.hpp so the split fails once, cleanly.
- Port CUDA's chain overlap + hand-off timeout guard (`chain_overlap()`
  engine/src/core/verify.cpp:4893-4900, `handoff_failed()` :4884-4891,
  STRATA_SPLIT_WAIT_MS/STRATA_SPLIT_OVERLAP) — absent from the port; SYCL is host-serial
  (verify.cpp:3060-3070 drain before next_->run :3233-3235).

## Debug hooks for the repro

STRATA_VERIFY_DEBUG (skip[]/d_res dumps, verify.cpp:3133-3153); STRATA_STATE_HASH_FILE /
STRATA_STATE_DUMP (per-window state hashes, :2702-2730); STRATA_VERIFY_EAGER (+PROFILE);
STRATA_VERIFY_HOST_UNCACHED; STRATA_SPLIT_TIMING; STRATA_SYCL_WORKLOAD_TRACE (per-pointer
residency, :3088-3131). Repro config: terminal/strata-qwen4-q6-intel.json with
ONEAPI_DEVICE_SELECTOR=level_zero:0,1 + --layer-split auto (2-card) or 0,1,2 (3-card).
