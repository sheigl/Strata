#!/usr/bin/env python3
"""Story E1 golden checker: the A1 semantic gate (a1_check.py) with the D1
hyphen-split fix (a hyphenated compound like '170-millimeter' is a real word),
plus a byte-identity report for G1-G3 against the 3060 reference."""
import json, re, sys

def strip_code(t):
    m = re.search(r"```(?:python|json)?\s*(.*?)```", t, re.S)
    return m.group(1) if m else t

def mojibake(t):
    """True if text has garbage tokens: long mixed alnum runs or hex-like blobs.
    Hyphenated compounds are split first (D1 checker note)."""
    for w in re.findall(r"\S+", t):
        for p in re.split(r"-", w.strip(".,;:!?\"'()[]{}")):
            if len(p) >= 6 and re.search(r"\d", p) and re.search(r"[A-Za-z]", p):
                return p
            if len(p) >= 10 and re.fullmatch(r"[A-Za-z0-9]+", p) and re.search(r"\d\d", p):
                return p
    return None

def check(path, ref_path=None):
    g = json.load(open(path))
    out = {}
    c1 = g["G1"]["content"]
    low = c1.lower()
    ok1 = all(c in low for c in ("red", "blue", "yellow")) and not mojibake(c1) and len(c1) < 200
    out["G1"] = (ok1, c1[:120])
    c2 = g["G2"]["content"].strip()
    out["G2"] = (c2.lower().startswith("paris") and not mojibake(c2), c2)
    c3 = strip_code(g["G3"]["content"]).strip()
    try:
        j = json.loads(c3)
        ok3 = (isinstance(j.get("name"), str) and isinstance(j.get("age"), int)
               and isinstance(j.get("tags"), list) and len(j["tags"]) == 2
               and all(isinstance(x, str) for x in j["tags"]))
    except Exception as e:
        ok3, c3 = False, f"{type(e).__name__}: {e} :: {c3[:80]}"
    out["G3"] = (ok3, c3[:120])
    code = strip_code(g["G4"]["content"])
    try:
        ns = {}
        exec(compile(code, "<g4>", "exec"), ns)
        fb = [str(x).lower() for x in ns["fizzbuzz"](15)]
        exp = ["1","2","fizz","4","buzz","fizz","7","8","fizz","buzz","11","fizz","13","14","fizzbuzz"]
        ok4 = fb == exp
        detail = f"executes, fizzbuzz(15) {'==' if ok4 else '!='} expected"
    except Exception as e:
        ok4, detail = False, f"{type(e).__name__}: {e}"
    out["G4"] = (ok4, detail)
    c5 = g["G5"]["content"]
    words = len(c5.split())
    topic = sum(k in c5.lower() for k in ("refrigerant", "compressor", "evaporator", "condenser", "heat", "coil", "expansion"))
    m5 = mojibake(c5)
    ok5 = topic >= 3 and 200 <= words <= 800 and not m5
    out["G5"] = (ok5, f"{words} words, {topic} topic terms, garbage={m5}")
    allok = all(v[0] for v in out.values())
    for k in sorted(out):
        print(("PASS" if out[k][0] else "FAIL"), k, "|", out[k][1])
    if ref_path:
        ref = json.load(open(ref_path))
        for k in ("G1", "G2", "G3"):
            same = g[k]["content"] == ref[k]["content"]
            print(f"{'IDENTICAL' if same else 'DIFFERS  '} to-3060 {k}")
    print("OVERALL:", "PASS" if allok else "FAIL")
    return 0 if allok else 1

sys.exit(check(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
