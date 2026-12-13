#!/usr/bin/env python3
"""F5b: analyze existing STRATA_SYCL_WINDOW_STATS arms at the shipped operating point.

Beyond F5's bucket report this script answers the interleave questions from per-window
natural variation:
  - OLS of pool and wait on (1, cpu_experts, pcie) per window: the marginal cost of a
    PCIe expert to the CPU pool term (d_pool) and to the doorbell-wait term (d_wait),
    and the implied marginal cost to the serial wall (d_pool + d_wait);
  - corr(pool, wait) at fixed T: the serial-vs-overlapped signature (a serial loop with
    a fixed per-window GPU busy time shows pool and wait trading off; fully independent
    drivers show no trade-off);
  - the per-T means (windows carry T=1..4 rows under MTP).

Usage: f5b_wstat_analyze.py <engine-seg.log> [steady_min=100]
"""
import re, sys, statistics as st

path = sys.argv[1]
steady_min = int(sys.argv[2]) if len(sys.argv) > 2 else 100
pat = re.compile(r"WSTAT win (\d+) T=(\d+) pool ([\d.]+) ms wait ([\d.]+) ms cpu_experts (\d+) pcie (\d+)")
rows = []
with open(path, errors="replace") as f:
    for line in f:
        m = pat.search(line)
        if m:
            rows.append((int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4)),
                         int(m.group(5)), int(m.group(6))))
if not rows:
    print("no WSTAT lines"); sys.exit(1)
rows.sort()
steady = [r for r in rows if r[0] >= steady_min]
print(f"windows total {len(rows)}, steady (win>={steady_min}) n={len(steady)}")
pool = [r[2] for r in steady]; wait = [r[3] for r in steady]
cpu = [r[4] for r in steady]; pcie = [r[5] for r in steady]
print(f"means: pool {st.mean(pool):.2f} | wait {st.mean(wait):.2f} | pool+wait {st.mean(pool)+st.mean(wait):.2f} "
      f"| cpu_experts {st.mean(cpu):.2f} | pcie {st.mean(pcie):.2f} (stdev {st.pstdev(pcie):.2f}, "
      f"zero-win {sum(1 for x in pcie if x == 0)} = {100.0*sum(1 for x in pcie if x==0)/len(pcie):.1f}%)")

def ols(y, xs):
    # normal equations with intercept; xs = list of predictor lists
    n = len(y); k = len(xs) + 1
    X = [[1.0] + [float(x[i]) for x in xs] for i in range(n)]
    A = [[sum(X[i][a] * X[i][b] for i in range(n)) for b in range(k)] for a in range(k)]
    b = [sum(X[i][a] * y[i] for i in range(n)) for a in range(k)]
    # Gauss-Jordan
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(A[r][c]))
        A[c], A[p] = A[p], A[c]; b[c], b[p] = b[p], b[c]
        if abs(A[c][c]) < 1e-12: return None
        for r in range(k):
            if r == c: continue
            f = A[r][c] / A[c][c]
            for cc in range(c, k): A[r][cc] -= f * A[c][cc]
            b[r] -= f * b[c]
    return [b[i] / A[i][i] for i in range(k)]

# marginal costs: pool and wait on (cpu_experts, pcie)
for name, y in (("pool", pool), ("wait", wait), ("pool+wait", [a + b for a, b in zip(pool, wait)])):
    c = ols(y, [cpu, pcie])
    if c:
        print(f"OLS {name:9s} = {c[0]:7.2f} + {c[1]*1000:6.1f} us/cpu-expert + {c[2]*1000:6.1f} us/pcie-expert"
              f"   (per window)")

# trade-off signature at fixed T
for T in (1, 2, 3, 4):
    seg = [r for r in steady if r[1] == T]
    if len(seg) < 30: continue
    p = [r[2] for r in seg]; w = [r[3] for r in seg]
    r_pw = st.correlation(p, w)
    pc = [r[5] for r in seg]
    r_cw = st.correlation([float(x) for x in pc], w) if st.pstdev(pc) > 0.5 else float('nan')
    r_cp = st.correlation([float(x) for x in pc], p) if st.pstdev(pc) > 0.5 else float('nan')
    print(f"T={T} n={len(seg):4d}: pool {st.mean(p):6.2f} wait {st.mean(w):6.2f} wall {st.mean(p)+st.mean(w):6.2f} "
          f"| corr(pool,wait) {r_pw:+.3f} | corr(pcie,wait) {r_cw:+.3f} | corr(pcie,pool) {r_cp:+.3f}")

# wall per token: the serial-loop arithmetic check
wall = [a + b for a, b in zip(pool, wait)]
toks = [r[1] for r in steady]
print(f"wall per window {st.mean(wall):.2f} ms | per token {st.mean(wall)/st.mean(toks):.2f} ms "
      f"| tokens/window {st.mean(toks):.2f}")
