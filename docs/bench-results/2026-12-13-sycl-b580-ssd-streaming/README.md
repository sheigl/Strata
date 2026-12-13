# F7 — SYCL B580: streaming from the SSD (`--ple-io` direct / mmap / ram)

Date: 2026-12-13. Plan: `.opencode/plan/2026-12-11-sycl-parity.md`, story F7 (follow-up
request: "can we benchmark streaming from the ssd?"). **Diagnostic only: no code change,
no shipped-config change.** One Arc B580 (card 1, Level-Zero 1), engine 0.1.78
`build-sycl-q4lite`, the shipped `terminal/strata-qwen4-q6-intel-1.json` (256K,
`--kv-resident 16384`, MTP spec 3, reserve 512) copied to /tmp with only `--ple-io` and
`log` changed. The work set: 19.35 GiB pinned expert mirror, 2.58 GiB pinned KV,
21.76 GB PLE table on `/dev/sda1` (EDILOCA ES106 500 GB, SATA 6 Gbps, ext4, mq-deadline).

Prompt (same every arm): "Explain in 300 words how expert caching trades VRAM for PCIe
traffic.", `temperature 0`, `max_tokens 400`, two requests; request 1 discarded, request 2
recorded. All 400 tokens landed in `reasoning_content` (`reasoning_tokens: 400`), so
`content` is empty in every arm; the engine's generated-token count and rate are unaffected.
llama-swap was stopped for RAM (it held the 3060's 32.6 GB host) and restored at the end.

**Headline: `--ple-io direct` costs nothing on this drive. In this session it measured 4.9%
faster than the shipped `mmap` at request 2 (36.4 vs 34.7 tok/s) and 6.3% faster at the warm
plateau (median 45.9 vs 43.2; best 47.2 vs 45.1); the cold request was equal (22.4 vs 22.1),
and the arms ran back to back, not interleaved. The page cache does not hold the PLE table:
0.03-0.17 GiB of the 20.27 GiB table (21.76 GB) after 10 mmap requests, while the expert
GGUF fills it instead (trunk40 8-9.5 GiB during the curves, 13.23 GiB after the direct
bench). The SSD is not the decode limit: the drive does 340-350 MB/s sequential (1 GiB,
O_DIRECT) and 388 MB/s in 2.58 MB random reads, and a warm request asks it for 4.3-16.6 MB/s.**

## Protocol

- `systemctl --user stop llama-swap` (frees 32.6 GB), verify no `strata-host`, port 8080
  free. Restored at the end.
- Per arm: evict the PLE file's page cache (`posix_fadvise(DONTNEED)`), launch
  `serve/server.py --engine strata --config /tmp/opencode/f7/config-<arm>.json --port 8111`,
  wait for `/health` 200, warm-up + measured request, `/proc/<engine>/io` and MemAvailable
  around each, stop with `fuser -k 8111/tcp`, wait until 8111 is free and no SYCL engine
  remains. Card 1 is constant.
- The arms ran back to back, not interleaved (`arm-mmap-run.log` 07:47:51,
  `arm-direct-run.log` 07:51:18; curve engines started 08:00:51 and 08:04:49). The direct
  arm began with 15 GB of model-file cache freed by the memory guard (`direct-server.log:6`);
  the mmap arm's server log has no such line. That state favours direct, so the
  "direct is not worse" answer stands; the cold request, equal in both arms, is the anchor.

## Arms (request 2)

| arm | decode (engine, tok/s) | client wall | prefill (engine) | expert hit | expert misses/token | `/proc/io` read_bytes | rchar | bytes/token | MemAvailable after boot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mmap` (shipped) | **34.7** | 11.86 s | 12.4 tok/s (36 reused + 4 read, 322 ms) | 83.7% | 63.1 | 1,168,089,088 | 4,097,803,428 | 2.92 MB | 15.76 GiB |
| `direct` | **36.4** | 11.35 s | 11.7 tok/s (36 reused + 4 read, 342 ms) | 82.9% | 67.0 | 933,564,416 | 4,501,459,167 | 2.33 MB | 15.61 GiB |
| `ram` | **NOT RUN** | — | — | — | — | — | — | — | see below |

Warm-up request 1 (cold): mmap 22.4 tok/s (read 2.20 GB), direct 22.1 tok/s (read 2.48 GB);
the two modes are equal cold, and the 400-token warm-up inherits the same expert-cache cost.
**No stall report fired in any arm's log** — weaker than "no drive wait": the "threads
waiting on the disk" line (`generate.cpp:1406`) is printed by `stall_report`, and
`disk_wait_threads()` runs only inside it (`generate.cpp:1385`, called at `:1452`), so
absence means no stall report, not that no thread waited. The sampler counts threads in D
and discards `wchan`, and the mmap arm was never sampled. What was seen: direct request 2
peaked at 1 thread in D (mean 0.13 of 23 samples; warm-up max 2, mean 0.38), while the
direct warm curve reached 8 threads in D at request 9 (mean 0.89). The `direct` startup
probe read 19,997 rows/s ("fine").

`ram` NOT RUN per the brief's condition: MemAvailable with an engine up was 16,530,296 kB
(15.76 GiB, mmap) and 16,374,956 kB (15.61 GiB, direct), below 25 GB. Arithmetic agrees: the
table is 20.27 GiB; 19.35 GiB mirror + 2.58 GiB KV + 20.27 GiB PLE = 42.2 GiB before the
engine's own working set, against 45.66 GiB total. See `ram-not-run.txt`.

## Warm curve (supplementary; same prompt, 10 requests in one session)

Engine decode, tok/s, request 1 → 10:

| arm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | median 5-10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mmap` | 21.2 | 35.5 | 41.0 | 40.9 | 45.1 | 43.6 | 43.0 | 42.3 | 43.4 | 42.9 | **43.2** |
| `direct` | 21.4 | 35.2 | 41.0 | 42.1 | 46.7 | 45.0 | 44.1 | 47.2 | 45.1 | 46.7 | **45.9** |

- Request 10 `/proc/io` read_bytes: mmap 156,876,800 (16.6 MB/s), direct 46,604,288 (5.4 MB/s)
  — 1.4-4.3% of the measured 388 MB/s random ceiling **at that request**; the cold requests
  were far higher (see Derived). (`warm-curve.csv` has every row.)
- `fincore` PLE table: mmap **0.03 → 0.17 GiB**, direct 0.00 GiB — the 20.27 GiB table is not
  what the page cache holds in either arm. What does change is the drive traffic: `rchar`
  stays ~3.2-4.5 GB on every request after the cold one while `read_bytes` collapses from
  2.27 GB (mmap) / 2.53 GB (direct) at request 1 to 0.05-0.16 GB at requests 5-10 (mmap) /
  0.04-0.09 GB (direct)
  (`arm-summary.json`, `warm-curve.csv`). Host memory is serving those reads, not the PLE
  mode. That memory is attributed to the expert GGUF **by inference**: trunk40 shows 8-9.5
  GiB cached during the curve, but the figure trends down from 9.5 to 8-9 GiB while speed
  rises, and there is no per-file tracer (see Limits), so it is a consistent explanation,
  not proof.
- The post-bench `fincore-after-direct.txt` (copied 08:09:40, after both curves) shows
  trunk40 at **13.23 GiB** — the final, most-warmed direct state. The 8-9.5 GiB figures above
  are the per-request curve values, not that snapshot.

## Raw SSD (the ceiling)

| test | result |
|---|---|
| sequential, 1 GiB, 4 MiB blocks, O_DIRECT | 349.9, 339.5 MB/s (two runs) |
| random 2.58 MB × 200, O_DIRECT | **388.2 MB/s**; mean 6.65 ms, p50 6.42 ms, p95 7.85 ms |
| random 4 KiB, O_DIRECT, C helper, 1 thread (QD1) | 4,581 IOPS (18.8 MB/s) |
| random 4 KiB, O_DIRECT, C helper, 8 threads (QD8) | 19,296 IOPS (79.0 MB/s) |
| random 4 KiB, O_DIRECT, C helper, 32 threads (QD32) | **24,102 IOPS** (98.7 MB/s) |
| random 4 KiB, O_DIRECT, C helper, 64 threads (QD64) | 24,258 IOPS (99.4 MB/s) |
| engine PLE direct probe (startup) | 19,997 rows/s |

The 4 KiB rows are `raw-4k-c.txt` from the C helper `raw4k.c` (one fd per thread; threads
~ queue depth), not the Python probe. The Python probe in `raw-ssd-random.json` reports
2,412 IOPS at QD1 and 7,039 at QD32 — 3.4x below the C helper at the top — because
`raw_ssd.py` emulates queue depth with blocking `os.preadv` calls in QD threads under the
GIL; treat the Python values as a single-process floor and the C values as the drive's
queue-depth ceiling. The IOPS ceiling below uses the C numbers.

`dd iflag=direct bs=4M count=256` failed on this box: `/usr/bin/dd` is uutils coreutils
0.10.0, which does not 4 KiB-align its O_DIRECT buffer (`read(3, 0x...510, 4096) = -1 EINVAL`;
strace in `raw-ssd-seq.txt`). The Python `os.preadv` sequential test above is the equivalent;
there is no GNU dd on this system. The 2.58 MB test uses the expert blob size from the engine
log ("largest blob 2.58 MB"); the 4 KiB tests are the PLE-shaped supplement.

## Derived: bytes per token and the ceiling

- **PLE `direct`, design bound:** 16 rows/token, one 4 KiB read each = **64 KiB/token**
  (row = 136 B; page dedupe can lower it) — the cost of one token, before the MTP 4-token
  verify window and mmap read-ahead are counted. At 46 tok/s that is ~3.0 MB/s. The 4 KiB
  random ceiling of 24,102 IOPS / 16 = **1,506 tok/s**; bandwidth 388 MB/s / 64 KiB =
  6,200 tok/s. PLE is not near either limit.
- **What the drive actually saw:** 2.3-2.9 MB/token of `read_bytes` in the measured arms
  (experts plus PLE; `/proc/io` cannot split them), i.e. 101.3/84.9 MB/s at request 2 —
  22-26% of the 388 MB/s random ceiling — and 123/137 MB/s at request 1; the warm plateau is
  4.3-16.6 MB/s (`warm-curve.csv`). Headroom at the cold request is 2.8-3.2x, not the ~130x the
  one-token bound suggests.
- **Expert misses:** 63.1 / 67.0 per token × 2.58 MB = **163 / 173 MB/token** if every miss
  came from the SSD → **2.4 / 2.2 tok/s at 388 MB/s**. No SATA SSD and not this drive can
  serve the routed misses: holding 46 tok/s would take ~7.5-8 GB/s. A Gen4/Gen5 NVMe at
  ~7-8 GB/s approaches that and is **not excluded** by this evidence; it would still be the
  bottleneck. The 19.35 GiB mirror is mandatory (that is the design, and the failure mode
  when RAM is short).
- **Ceiling from measured reads:** 2.33-2.92 MB/token → 133-166 tok/s if that were the only
  stream. Measured 34.7-36.4 cold, 43-47 warm: the drive is not the limit.

## Verdict

- **"direct costs X% vs mmap": zero, and it is slightly ahead in this session.** +4.9% at
  request 2 (36.4 vs 34.7), +6.3% at the warm median (45.9 vs 43.2), best 47.2 vs 45.1;
  cold request equal (22.4 vs 22.1). The arms ran back to back, not interleaved, and the
  direct arm started with 15 GB of model-file cache freed — a state that favours direct, so
  the conclusion stands. On this SATA drive, `direct` is the safer RAM choice: it keeps the
  21.76 GB table out of the page cache.
- **"mmap is only fast because RAM holds Y": Y is the expert GGUF page cache, not the PLE
  table (0.17 GiB of 20.27 GiB / 21.76 GB).** The expert file reached 13.23 GiB of
  27.5 GiB / 29.5 GB by the end of the direct bench (`fincore-after-direct.txt`) and
  showed 8-9.5 GiB during the curves; the PLE table never entered the cache. The warm
  gain's attribution to the expert file is inferred, not traced (see Limits).
- **"SSD streaming cannot sustain Z tok/s": it can for PLE.** The one-token PLE design cost
  is 64 KiB (~3 MB/s at 46 tok/s); measured warm drive traffic is 4.3-16.6 MB/s, and cold
  requests reached 85-137 MB/s. The drive serves 24k random 4 KiB reads/s (C helper, 1,506
  tok/s of PLE rows), 340-350 MB/s sequential and 388 MB/s in 2.58 MB reads. The decode
  limit is the engine's compute/PCIe path.
  The 48-53 dedicated band was not reproduced at the same shipped config: F6's median was
  47.5 (best 49.8) against this session's plateau median 45.9. **Cause not established.**
  It is not a simple page-cache shortage: F7's own curve ran at MemAvailable 12.9-14.3 GiB
  (`arm-summary.json`), *below* the llama-swap session's ~15.6 GB, and was faster than that
  session (43-47 vs 38-39 tok/s). Request 2 (34.7/36.4) is a cold request and not comparable
  to a warm band — the fair comparison is plateau 43-47 vs F6 47.5. Candidates, not
  separated by this evidence: expert-file page-cache state, and VRAM expert-cache hit-rate
  state (77.9% at request 1 to 85.8% warm). The llama-swap 38-39 tok/s is not explained by
  SSD bandwidth (a warm request reads 4.3-16.6 MB/s); its cause is likewise not established.

## Limits / not run

- One prompt (all-thinking, no answer text), one session per arm; request 2 is still cold —
  the 10-request curves show the warm state. MTP acceptance 68-72%.
- `--ple-io ram` NOT RUN (condition above). No NVMe comparison, no other prompt shapes, no
  llama-swap-entry arm.
- Per-file read attribution comes from `/proc/<pid>/io`, `rchar`, `fincore` and the engine
  counters, not a block-level tracer (no root on this box).
- The 48-53 dedicated band was not reproduced; nothing here changes that evidence, it only
  shows the cold/repeat difference on the same config.
- `dd` failed as described; the Python O_DIRECT test replaces it.

## Restore (verified)

- llama-swap active; `qwen4-q6` answered **"OK"** on :8080 (first load 92 s, then 74.2 tok/s
  decode on the verify; `llama-swap-verify4.json`).
- 8111 free, no SYCL engine (`pgrep -x strata` empty), no code/config changed: `git
  status` shows the pre-existing plan/HANDOFF edits, this new evidence dir and the
  regenerated bench index, and the pre-existing untracked rev-2 dirs; no engine or
  config file is modified.

## Artifacts

`config-*.json` (the temp configs, copied from /tmp; only `--ple-io`/`log` differ),
`bench-mmap.json`, `bench-direct.json`, `bench-mmap-warm.json`, `bench-direct-warm.json`,
`engine-mmap.log`, `engine-direct.log`, `engine-mmap-warm.log`, `engine-direct-warm.log`,
`arm-mmap-run.log`, `arm-direct-run.log`, `curve-run.log`, `curve-direct-run.log`,
`*-server.log`, `mmap-post-up-meminfo.txt`, `direct-post-up-meminfo.txt`, `*-vmstatus-*.txt`,
`*-vram*.txt`, `*-procenv.txt` (redacted at dump time), `launch-env-redacted.txt`,
`fincore-after-direct.txt`, `raw-ssd-seq.txt`, `raw-ssd-run.txt`, `raw-ssd-random.json`,
`raw-4k-c.txt`, `raw4k.c`, `arm-summary.json`, `warm-curve.csv`, `ram-not-run.txt`,
`llama-swap-verify*.json`, and the measurement scripts (`f7_bench.py`, `f7_curve.py`,
`run_arm.sh`, `run_curve.sh`, `raw_ssd.py`, `analyze.py`, `make_configs.py`).
