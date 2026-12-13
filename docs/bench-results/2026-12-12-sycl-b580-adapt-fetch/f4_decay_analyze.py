#!/usr/bin/env python3
"""F4 decay analysis: parse STRATA_SYCL_WINDOW_STATS lines from an engine log segment and
report the per-window CPU pool time across decode windows (bucketed), plus the promotion
column. Usage: f4_decay_analyze.py <engine-seg.log> [bucket=20]
"""
import re, sys, statistics as st

path = sys.argv[1]
bucket = int(sys.argv[2]) if len(sys.argv) > 2 else 20
pat = re.compile(r"WSTAT win (\d+) T=(\d+) pool ([\d.]+) ms cpu_experts (\d+) pcie (\d+) promoted (\d+)")
rows = []
with open(path, errors="replace") as f:
    for line in f:
        m = pat.search(line)
        if m:
            rows.append((int(m.group(1)), int(m.group(2)), float(m.group(3)),
                         int(m.group(4)), int(m.group(5)), int(m.group(6))))
if not rows:
    print("no WSTAT lines"); sys.exit(1)
rows.sort()
pools = [r[2] for r in rows]
proms = sum(r[5] for r in rows)
print(f"windows: {len(rows)}  pool ms: mean {st.mean(pools):.2f} median {st.median(pools):.2f} "
      f"min {min(pools):.2f} max {max(pools):.2f}  total promotions: {proms}")
n = len(rows)
nb = n // bucket
print(f"buckets of {bucket} windows: pool ms mean | cpu_experts mean | pcie mean")
for b in range(nb):
    seg = rows[b * bucket:(b + 1) * bucket]
    print(f"  win {seg[0][0]:5d}-{seg[-1][0]:5d}: pool {st.mean([r[2] for r in seg]):7.2f} | "
          f"cpu {st.mean([r[3] for r in seg]):6.2f} | pcie {st.mean([r[4] for r in seg]):5.2f} | "
          f"promoted {sum(r[5] for r in seg)}")
if n >= 2 * bucket:
    tail = rows[bucket:]           # decay verdict skips window 1 (the cold first window)
    p2 = [r[2] for r in tail]
    first = st.mean(p2[:bucket]); last = st.mean(p2[-bucket:])
    print(f"first {bucket} (after win 1): {first:.2f} ms/window | last {bucket}: {last:.2f} ms/window | "
          f"delta {last - first:+.2f} ({100.0 * (last - first) / first:+.1f}%)")
