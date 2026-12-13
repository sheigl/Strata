#!/usr/bin/env python3
"""F3: deeper spike analysis — steady-state critical path + what overlaps a spike draft."""
import json, sys, statistics as st

path = sys.argv[1]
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
        if j.get("ph") == "X":
            ev.append(j)
ev.sort(key=lambda e: e["ts"])

# windows: verify -> commit -> draft
windows, cur = [], {}
for e in ev:
    n = e.get("name", "")
    if n == "decode.verify":
        if cur.get("verify"):
            windows.append(cur)
        cur = {"verify": e["dur"], "ts": e["ts"], "pos": e["args"]["position"], "T": e["args"]["T"]}
    elif n == "decode.commit_emit" and cur and "verify" in cur and "commit" not in cur:
        cur["commit"] = e["dur"]
    elif n == "decode.draft" and cur and "commit" in cur and "draft" not in cur:
        cur["draft"] = e["dur"]
        cur["dts"] = e["ts"]
if cur.get("verify"):
    windows.append(cur)
wins = [w for w in windows if all(k in w for k in ("commit", "draft", "verify"))]

thr = 10000.0
# steady = exclude windows whose verify includes a graph recording (verify > 130 ms)
steady = [i for i, w in enumerate(wins) if w["verify"] < 130000]
sp = [i for i in steady if wins[i]["draft"] > thr]
ns = [i for i in steady if wins[i]["draft"] <= thr]
print(f"steady windows: {len(steady)}; spikes: {len(sp)}; normal: {len(ns)}")
sd = [wins[i]["draft"] / 1000 for i in sp]
nd = [wins[i]["draft"] / 1000 for i in ns]
sv = [wins[i]["verify"] / 1000 for i in sp]
nv = [wins[i]["verify"] / 1000 for i in ns]
stt = [(wins[i]["commit"] + wins[i]["draft"] + wins[i]["verify"]) / 1000 for i in sp]
ntt = [(wins[i]["commit"] + wins[i]["draft"] + wins[i]["verify"]) / 1000 for i in ns]
print(f"draft:   spike {st.mean(sd):6.2f}  normal {st.mean(nd):6.2f}  delta {st.mean(sd)-st.mean(nd):+6.2f}")
print(f"verify:  spike {st.mean(sv):6.2f}  normal {st.mean(nv):6.2f}  delta {st.mean(sv)-st.mean(nv):+6.2f}")
print(f"total:   spike {st.mean(stt):6.2f}  normal {st.mean(ntt):6.2f}  delta {st.mean(stt)-st.mean(ntt):+6.2f}")
# neighbor comparison (local control for slow drift)
dl, dv = [], []
for i in sp:
    if i - 1 in ns and i + 1 in ns:
        base = ((wins[i-1]["commit"]+wins[i-1]["draft"]+wins[i-1]["verify"]) +
                (wins[i+1]["commit"]+wins[i+1]["draft"]+wins[i+1]["verify"])) / 2 / 1000
        dl.append((wins[i]["commit"]+wins[i]["draft"]+wins[i]["verify"])/1000 - base)
        dv.append(wins[i]["verify"]/1000 - (wins[i-1]["verify"]+wins[i+1]["verify"])/2/1000)
if dl:
    print(f"vs immediate neighbors: total {st.mean(dl):+6.2f} ms, verify {st.mean(dv):+6.2f} ms (n={len(dl)})")

# what overlaps the spike draft scopes?
print("\nevents overlapping spike draft scopes (excluding the draft itself):")
for i in sp[:6]:
    w = wins[i]
    lo, hi = w["dts"], w["dts"] + w["draft"]
    ov = [e for e in ev if e is not None and e.get("name") != "decode.draft"
          and e["ts"] < hi and e["ts"] + e.get("dur", 0) > lo and e.get("dur", 0) > 0
          and not e.get("name", "").endswith("request.decode")]
    names = {}
    for e in ov:
        names.setdefault(e["name"], [0, 0.0])
        names[e["name"]][0] += 1
        names[e["name"]][1] += e["dur"] / 1000
    print(f" idx {i} pos {w['pos']}: " + ("; ".join(f"{k} x{v[0]} {v[1]:.1f}ms" for k, v in sorted(names.items())) or "none"))

# WALL window: verify_N start -> verify_{N+1} start. This is the true per-window wall time.
# (windows list is grouped commit->draft->verify, so wins[i]["ts"] is verify_{i+1} start;
#  use consecutive verify starts directly.)
vstarts = [(e["ts"], e["args"]["position"]) for e in ev if e.get("name") == "decode.verify"]
vstarts.sort()
# map: the draft that precedes each verify start (the previous window's draft)
drafts_by_vts = {}
for w in windows:
    if "dts" in w and w.get("verify"):
        pass
# simpler: iterate the chronological scope sequence again, pairing draft_N with the wall gap to the NEXT verify
seq = [e for e in ev if e.get("name") in ("decode.verify", "decode.draft")]
walls = []  # (wall_ms, preceding_draft_us, verify_us)
last_v = None
pend_draft = None
for e in seq:
    if e["name"] == "decode.draft":
        pend_draft = e
    elif e["name"] == "decode.verify":
        if last_v is not None and pend_draft is not None:
            walls.append(((e["ts"] - last_v) / 1000, pend_draft["dur"] / 1000, last_v))
        last_v = e["ts"]
        pend_draft = None
steady_w = [w for w in walls if w[2] is not None]
ws = [w for w in steady_w if w[0] < 130 and w[0] > 20]  # exclude recording windows by wall proxy
spw = [w[0] for w in ws if w[1] > 10]
nsw = [w[0] for w in ws if w[1] <= 10]
if spw and nsw:
    print(f"\nWALL per window (verify-start to verify-start), steady: spike-preceded {st.mean(spw):.2f} ms "
          f"(n={len(spw)}) vs normal {st.mean(nsw):.2f} ms (n={len(nsw)}) -> delta {st.mean(spw)-st.mean(nsw):+.2f} ms")
    print(f"(delta ~= +16 => the spike is ON the critical path; delta ~= 0 => it overlaps other work)")
