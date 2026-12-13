#!/usr/bin/env python3
"""F3 Part 2: draft-spike characterization from a chrome-trace JSON.

Groups decode.commit_emit + decode.draft + decode.verify scopes into windows
(they appear in that order per window on the window thread), finds draft spikes,
reports frequency, amplitude, and the critical-path test (window totals with vs
without a spike, and whether verify shrinks on spike windows = overlap).

usage: f3_spike.py <trace.json> [draft-spike-threshold-ms, default 10]
"""
import json, sys, statistics as st

path = sys.argv[1]
thr = (float(sys.argv[2]) if len(sys.argv) > 2 else 10.0) * 1000.0  # us

ev = []
with open(path) as f:
    for line in f:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        if j.get("ph") == "X" and j.get("name", "").startswith("decode."):
            ev.append(j)

ev.sort(key=lambda e: e["ts"])

# group into windows: the loop order is verify_N -> commit_N -> draft_N -> verify_{N+1}...
# a window = verify, then the commit and draft that follow it.
windows = []
cur = {}
for e in ev:
    n = e["name"]
    if n == "decode.verify":
        if cur.get("verify"):
            windows.append(cur)
        cur = {"verify": e["dur"], "ts": e["ts"], "pos": e["args"]["position"], "T": e["args"]["T"]}
    elif n == "decode.commit_emit" and cur and "verify" in cur and "commit" not in cur:
        cur["commit"] = e["dur"]
    elif n == "decode.draft" and cur and "commit" in cur and "draft" not in cur:
        cur["draft"] = e["dur"]
if cur.get("verify"):
    windows.append(cur)

wins = [w for w in windows if all(k in w for k in ("commit", "draft", "verify"))]
print(f"windows with all three scopes: {len(wins)}")
drafts = [w["draft"] / 1000 for w in wins]
verifs = [w["verify"] / 1000 for w in wins]
tots = [(w["commit"] + w["draft"] + w["verify"]) / 1000 for w in wins]
print(f"draft ms: mean {st.mean(drafts):.2f} median {st.median(drafts):.2f} max {max(drafts):.2f}")
print(f"verify ms: mean {st.mean(verifs):.2f} median {st.median(verifs):.2f}")
print(f"window total (c+d+v) ms: mean {st.mean(tots):.2f} median {st.median(tots):.2f}")

sp = [i for i, w in enumerate(wins) if w["draft"] > thr]
ns = [i for i, w in enumerate(wins) if w["draft"] <= thr]
print(f"\nspike windows (draft > {thr/1000:.0f} ms): {len(sp)} of {len(wins)}")
if sp:
    print("spike indices:", sp)
    gaps = [b - a for a, b in zip(sp, sp[1:])]
    print("windows between spikes:", gaps)
    sd = [wins[i]["draft"] / 1000 for i in sp]
    nd = [wins[i]["draft"] / 1000 for i in ns]
    print(f"spike draft ms: {['%.1f' % x for x in sd]}")
    print(f"normal draft ms: mean {st.mean(nd):.2f} (median {st.median(nd):.2f}, p95 {sorted(nd)[int(len(nd)*0.95)]:.2f}, max {max(nd):.2f})")
    print(f"amplitude: spike mean {st.mean(sd):.2f} - normal mean {st.mean(nd):.2f} = +{st.mean(sd)-st.mean(nd):.2f} ms")
    # critical path: window totals and verify on spike vs normal windows
    stot = [tots[i] for i in sp]; ntot = [tots[i] for i in ns]
    sv = [wins[i]["verify"] / 1000 for i in sp]; nv = [wins[i]["verify"] / 1000 for i in ns]
    print(f"\ncritical-path test:")
    print(f"window total: spike mean {st.mean(stot):.2f} vs normal mean {st.mean(ntot):.2f} -> delta {st.mean(stot)-st.mean(ntot):+.2f} ms")
    print(f"verify on spike windows: mean {st.mean(sv):.2f} vs normal {st.mean(nv):.2f} -> delta {st.mean(sv)-st.mean(nv):+.2f} ms")
    print(f"(verify delta ~0 => the spike ADDS to the window (critical path); verify delta ~ -16 => it overlaps)")
    # per-token cost: spike count * amplitude / total tokens
    toks = sum(w["T"] for w in wins)  # rough upper bound (T rows/window); accepted tokens unknown from trace
    print(f"\napprox amortized cost: {len(sp)} spikes x {st.mean(sd)-st.mean(nd):.1f} ms over ~{len(wins)} windows "
          f"= {(len(sp)*(st.mean(sd)-st.mean(nd)))/len(wins):.2f} ms per window")
    # phase: is the spike period tied to rounds%4?
    print("\nspike window idx / position / T:")
    for i in sp:
        print(f"  idx {i:3d} pos {wins[i]['pos']:6d} T {wins[i]['T']} draft {wins[i]['draft']/1000:6.1f} verify {wins[i]['verify']/1000:7.1f}")
