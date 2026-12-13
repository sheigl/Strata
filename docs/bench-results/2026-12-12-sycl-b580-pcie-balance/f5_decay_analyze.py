#!/usr/bin/env python3
"""F5 decay/balance analysis: parse STRATA_SYCL_WINDOW_STATS lines (F5 format, with the
`wait` column = the window's summed doorbell waits = the GPU's excess over the CPU pool)
from an engine log segment and report per-window pool / wait / pool+wait (the critical
serial term), cpu_experts, and the pcie column - including its VARIATION, which is the
adaptation evidence (a static share yields a near-constant pcie/window; a balancing model
moves it with the measured costs).

Usage: f5_decay_analyze.py <engine-seg.log> [bucket=20]
"""
import re, sys, statistics as st

path = sys.argv[1]
bucket = int(sys.argv[2]) if len(sys.argv) > 2 else 20
pat = re.compile(r"WSTAT win (\d+) T=(\d+) pool ([\d.]+) ms wait ([\d.]+) ms cpu_experts (\d+) pcie (\d+) promoted (\d+)"
                 r"(?: pinned (\d+))?")
rows = []
with open(path, errors="replace") as f:
    for line in f:
        m = pat.search(line)
        if m:
            rows.append((int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4)),
                         int(m.group(5)), int(m.group(6)), int(m.group(7)),
                         int(m.group(8)) if m.group(8) is not None else None))
if not rows:
    print("no WSTAT lines"); sys.exit(1)
rows.sort()
pools = [r[2] for r in rows]
waits = [r[3] for r in rows]
crit = [r[2] + r[3] for r in rows]
pcies = [r[5] for r in rows]
print(f"windows: {len(rows)}  pool ms: mean {st.mean(pools):.2f} | wait ms: mean {st.mean(waits):.2f} | "
      f"pool+wait: mean {st.mean(crit):.2f} | pcie/win: mean {st.mean(pcies):.2f} stdev {st.pstdev(pcies):.2f} "
      f"min {min(pcies)} max {max(pcies)}")
n = len(rows)
nb = n // bucket
print(f"buckets of {bucket} windows: pool | wait | pool+wait | cpu | pcie (mean) | pcie zero-win count")
for b in range(nb):
    seg = rows[b * bucket:(b + 1) * bucket]
    print(f"  win {seg[0][0]:5d}-{seg[-1][0]:5d}: pool {st.mean([r[2] for r in seg]):7.2f} | "
          f"wait {st.mean([r[3] for r in seg]):6.2f} | p+w {st.mean([r[2] + r[3] for r in seg]):7.2f} | "
          f"cpu {st.mean([r[4] for r in seg]):6.2f} | pcie {st.mean([r[5] for r in seg]):5.2f} | "
          f"{sum(1 for r in seg if r[5] == 0)}")
if n >= 2 * bucket:
    tail = rows[1:]                 # verdict skips window 1 only (the cold first window)
    c2 = [r[2] + r[3] for r in tail]
    first = st.mean(c2[:bucket]); last = st.mean(c2[-bucket:])
    print(f"first {bucket} (after win 1): pool+wait {first:.2f} ms/window | last {bucket}: {last:.2f} | "
          f"delta {last - first:+.2f} ({100.0 * (last - first) / first:+.1f}%)")
steady = [r for r in rows if r[0] >= 100]
if steady:
    sp = [r[2] for r in steady]; sw = [r[3] for r in steady]; spc = [r[5] for r in steady]
    print(f"STEADY (win 100+, n={len(steady)}): pool {st.mean(sp):.2f} | wait {st.mean(sw):.2f} | "
          f"pool+wait {st.mean([a + b for a, b in zip(sp, sw)]):.2f} ms/window | "
          f"cpu {st.mean([r[4] for r in steady]):.2f} | pcie {st.mean(spc):.2f}/win "
          f"stdev {st.pstdev(spc):.2f} | pcie==0 windows: {sum(1 for x in spc if x == 0)} "
          f"({100.0 * sum(1 for x in spc if x == 0) / len(spc):.1f}%) | "
          f"pcie>=5 windows: {sum(1 for x in spc if x >= 5)}")
