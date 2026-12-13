#!/usr/bin/env python3
"""F5b: pair the per-window STRATA_VERIFY_PROFILE stage lines (GPU clock = the port's
live host-clock word, so the same ns domain as the host timers) with the per-window
STRATA_SYCL_WINDOW_STATS host lines, and decompose the window:

  GPU idle waiting on the host : waitA (flag A) + waitCPU (flag M)
  GPU expert phase             : VRAM hits + waitB (flag B + fetch_blobs link transfer
                                 + rebase, pcie_mode 2) + PCIe grp (expert compute)
  GPU tail (between flag M and the next ring): copy+combine + (gap) + the next layer's
                                 attention/router stages
  host                         : pool (dispatch+CPU experts), wait (doorbell spins),
                                 cpu_experts, pcie

  overlap(pool, GPU busy) = pool - (waitA + waitCPU)
  transfer hidden under the same layer's pool (bound):
      hidden = min(waitB, max(0, pool - waitA - VRAM hits))
  identity: pool + wait ~= GPU stage total (+ draft/commit outside the verify window)

Usage: f5b_prof_analyze.py <engine-seg.log> [steady_min=300]
"""
import re, sys, statistics as st

path = sys.argv[1]
steady_min = int(sys.argv[2]) if len(sys.argv) > 2 else 300

NAMES = ["-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
         "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
         "attention", "gate", "", "out-proj", "hc-read1+router", "shared+quant",
         "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
         "(gap)", "head", "  hc0 norm", "  hc0 down", "  hc0 up"]

prof_pat = re.compile(r"verify stages T=(\d+) \(ms/window over \d+, GPU clock\):(.*)$")
wstat_pat = re.compile(r"WSTAT win (\d+) T=(\d+) pool ([\d.]+) ms wait ([\d.]+) ms cpu_experts (\d+) pcie (\d+)")

def parse_section(text):
    out = {}
    for nm in NAMES:
        if not nm: continue
        m = re.search(re.escape(nm) + r" ([\d.]+)", text)
        if m: out[nm.strip()] = float(m.group(1))
    return out

profs, wstats = [], []
with open(path, errors="replace") as f:
    for line in f:
        m = prof_pat.search(line)
        if m:
            t, rest = int(m.group(1)), m.group(2)
            gdn_qsa = rest.split("| QSA layers:")
            gdn = parse_section(gdn_qsa[0])
            qsa = parse_section(gdn_qsa[1]) if len(gdn_qsa) > 1 else {}
            tot = re.search(r"total ([\d.]+) ms/window", rest)
            stages = {k: gdn.get(k, 0.0) + qsa.get(k, 0.0) for k in set(gdn) | set(qsa)}
            profs.append((t, stages, float(tot.group(1)) if tot else sum(stages.values())))
            continue
        m = wstat_pat.search(line)
        if m:
            wstats.append((int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4)),
                           int(m.group(5)), int(m.group(6))))
print(f"profile lines: {len(profs)}   WSTAT lines: {len(wstats)}")
n = min(len(profs), len(wstats))
if len(profs) != len(wstats):
    print(f"WARNING: counts differ - pairing the first {n} of each by order")

rows = []   # (win, T, pool, wait, cpu, pcie, stages, total)
for i in range(n):
    w = wstats[i]
    rows.append((w[0], w[1], w[2], w[3], w[4], w[5], profs[i][1], profs[i][2]))
steady = [r for r in rows if r[0] >= steady_min and r[1] >= 1]
steady = [r for r in steady if r[7] > 0]
print(f"paired steady windows (win>={steady_min}): {len(steady)}")
if not steady: sys.exit(1)

def mean(f): return st.mean([f(r) for r in steady])
g = lambda nm: mean(lambda r: r[6].get(nm, 0.0))

pool = mean(lambda r: r[2]); wait = mean(lambda r: r[3])
cpu = mean(lambda r: r[4]); pcie = mean(lambda r: r[5]); T = mean(lambda r: r[1])
total = mean(lambda r: r[7])
waitA, waitCPU = g("waitA"), g("waitCPU")
vram, waitB, pgrp = g("VRAM hits"), g("waitB"), g("PCIe grp")
comb, gap, head = g("copy+combine"), g("(gap)"), g("head")
attn = total - (waitA + vram + waitB + pgrp + waitCPU + comb + gap + head)

print(f"\n== means per steady window (n={len(steady)}, T {T:.2f}) ==")
print(f"host : pool {pool:6.2f} | wait {wait:6.2f} | pool+wait {pool+wait:6.2f} | cpu {cpu:6.1f} | pcie {pcie:5.2f}")
print(f"GPU  : stage total {total:6.2f} ms/window")
print(f"  GPU idle on host : waitA {waitA:5.2f} + waitCPU {waitCPU:5.2f} = {waitA+waitCPU:5.2f}")
print(f"  expert phase     : VRAM hits {vram:5.2f} + waitB/transfer {waitB:5.2f} + PCIe grp {pgrp:5.2f} = {vram+waitB+pgrp:5.2f}")
print(f"  tail             : copy+combine {comb:5.2f} + gap {gap:5.2f} + head {head:5.2f} + attention/router {attn:5.2f}")
print(f"identity: pool+wait {pool+wait:.2f} vs GPU total {total:.2f} (delta {pool+wait-total:+.2f} = draft/commit/host gaps outside the GPU stages)")
print(f"\noverlap(pool, GPU busy) = pool - (waitA+waitCPU) = {pool - waitA - waitCPU:5.2f} ms/window "
      f"({100.0*(pool-waitA-waitCPU)/pool if pool else 0:.0f}% of pool runs beside GPU work)")
hidden = min(waitB, max(0.0, pool - waitA - vram))
print(f"transfer (waitB) {waitB:.2f} ms/window; hidden under the SAME layer's pool (bound): {hidden:.2f} "
      f"({100.0*hidden/waitB if waitB else 0:.0f}%); unhidden into the next wait: {waitB-hidden:.2f}")
if pcie > 0.05:
    print(f"marginal link cost: waitB/pcie = {1000.0*waitB/pcie:6.1f} us/PCIe expert (transfer only, this mode)")
    print(f"                    (waitB+PCIe grp)/pcie = {1000.0*(waitB+pgrp)/pcie:6.1f} us (transfer + GPU expert compute)")
print(f"wait decomposition: wait {wait:.2f} ~= tail {comb+gap+head+attn:.2f} + expert excess "
      f"{max(0.0, vram+waitB+pgrp-(pool-waitA)+waitCPU):.2f} (expert phase minus pool slack, GPU-side)")

# per-T means of the key terms
print("\nper-T: n | pool wait | waitA waitCPU | VRAM waitB PCIe | tail+attn")
for t in (1, 2, 3, 4, 5):
    seg = [r for r in steady if r[1] == t]
    if len(seg) < 20: continue
    m = lambda f: st.mean([f(r) for r in seg])
    tt = m(lambda r: r[7])
    wa, wc = m(lambda r: r[6].get("waitA", 0)), m(lambda r: r[6].get("waitCPU", 0))
    vv, wb, pp = m(lambda r: r[6].get("VRAM hits", 0)), m(lambda r: r[6].get("waitB", 0)), m(lambda r: r[6].get("PCIe grp", 0))
    rest = tt - wa - wc - vv - wb - pp
    print(f"T={t} n={len(seg):4d} | {m(lambda r: r[2]):6.2f} {m(lambda r: r[3]):6.2f} | {wa:5.2f} {wc:5.2f} | "
          f"{vv:5.2f} {wb:5.2f} {pp:5.2f} | {rest:6.2f} | pcie {m(lambda r: r[5]):5.2f}")

# raw paired table for the evidence dir
import os
csv = os.path.join(os.path.dirname(os.path.abspath(path)),
                   os.path.basename(path).replace("-engine-seg.log", "") + "-paired-windows.csv")
with open(csv, "w") as f:
    f.write("win,T,pool,wait,cpu,pcie,gpu_total,waitA,VRAM,waitB_transfer,PCIe_grp,waitCPU,combine,gap,head\n")
    for r in steady:
        s = r[6]
        f.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]},{r[5]},{r[7]:.2f},"
                f"{s.get('waitA',0):.3f},{s.get('VRAM hits',0):.3f},{s.get('waitB',0):.3f},"
                f"{s.get('PCIe grp',0):.3f},{s.get('waitCPU',0):.3f},{s.get('copy+combine',0):.3f},"
                f"{s.get('(gap)',0):.3f},{s.get('head',0):.3f}\n")
print(f"\nraw paired table: {csv}")
