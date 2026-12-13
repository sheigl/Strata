#!/usr/bin/env python3
"""F4b decay/settling analysis: parse STRATA_SYCL_WINDOW_STATS lines from an engine log
segment and report the per-window CPU pool time across decode windows (bucketed), the
promotion column, and (F4b) the cumulative promoted/pinned accumulation curve.

F4-Q1 fix vs f4_decay_analyze.py: the decay verdict intends "skip the cold window 1,
then compare the first `bucket` windows against the last `bucket`".  The F4 version took
`tail = rows[bucket:]`, which skipped the first `bucket` windows (20) while the label
said "after win 1" - the printed "first 20" was really windows 21-40.  Fixed to
`tail = rows[1:]`.

Usage: f4b_decay_analyze.py <engine-seg.log> [bucket=20]
"""
import re, sys, statistics as st

path = sys.argv[1]
bucket = int(sys.argv[2]) if len(sys.argv) > 2 else 20
pat = re.compile(r"WSTAT win (\d+) T=(\d+) pool ([\d.]+) ms cpu_experts (\d+) pcie (\d+) promoted (\d+)"
                 r"(?: pinned (\d+))?")
rows = []
with open(path, errors="replace") as f:
    for line in f:
        m = pat.search(line)
        if m:
            rows.append((int(m.group(1)), int(m.group(2)), float(m.group(3)),
                         int(m.group(4)), int(m.group(5)), int(m.group(6)),
                         int(m.group(7)) if m.group(7) is not None else None))
if not rows:
    print("no WSTAT lines"); sys.exit(1)
rows.sort()
has_pin = rows[0][6] is not None
pools = [r[2] for r in rows]
proms = sum(r[5] for r in rows)
print(f"windows: {len(rows)}  pool ms: mean {st.mean(pools):.2f} median {st.median(pools):.2f} "
      f"min {min(pools):.2f} max {max(pools):.2f}  total promotions: {proms}"
      + (f"  final pinned: {rows[-1][6]}" if has_pin else ""))
n = len(rows)
nb = n // bucket
print(f"buckets of {bucket} windows: pool ms mean | cpu_experts mean | pcie mean | promoted (sum) | pinned (cum, end of bucket)")
for b in range(nb):
    seg = rows[b * bucket:(b + 1) * bucket]
    line = (f"  win {seg[0][0]:5d}-{seg[-1][0]:5d}: pool {st.mean([r[2] for r in seg]):7.2f} | "
            f"cpu {st.mean([r[3] for r in seg]):6.2f} | pcie {st.mean([r[4] for r in seg]):5.2f} | "
            f"promoted {sum(r[5] for r in seg)}")
    if has_pin:
        line += f" | pinned {seg[-1][6]}"
    print(line)
if n >= 2 * bucket:
    tail = rows[1:]                 # decay verdict skips window 1 only (the cold first window)
    p2 = [r[2] for r in tail]
    first = st.mean(p2[:bucket]); last = st.mean(p2[-bucket:])
    print(f"first {bucket} (after win 1): {first:.2f} ms/window | last {bucket}: {last:.2f} ms/window | "
          f"delta {last - first:+.2f} ({100.0 * (last - first) / first:+.1f}%)")
# settling verdict: steady-state (win 100+) means + accumulation shape
steady = [r for r in rows if r[0] >= 100]
if steady:
    print(f"steady state (win 100+, n={len(steady)}): pool {st.mean([r[2] for r in steady]):.2f} ms/window | "
          f"cpu {st.mean([r[3] for r in steady]):.2f} | pcie {st.mean([r[4] for r in steady]):.2f} | "
          f"promoted/window {st.mean([r[5] for r in steady]):.3f}"
          + (f" | pinned {steady[-1][6]}" if has_pin else ""))
    # accumulation shape: promotions per steady bucket - linear churn vs plateau
    sb = [steady[i:i + bucket] for i in range(0, len(steady), bucket)]
    shape = [sum(r[5] for r in seg) for seg in sb]
    print("steady promotions per bucket (settling shape):", shape,
          "-> PLATEAU" if len(shape) >= 3 and sum(shape[-2:]) <= max(2, 0.25 * max(sum(shape[:2]), 1))
          else "-> still promoting")
