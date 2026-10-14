import glob, json, re, sys
from collections import defaultdict
d = defaultdict(lambda: defaultdict(list))
for dd in sys.argv[1:]:
    for f in glob.glob(dd + "/*.rounds.jsonl"):
        m = re.match(r"(.+)_L3_c(\d+)\.rounds\.jsonl$", f.split("/")[-1])
        for l in open(f):
            if l.strip(): d[m.group(1)][int(m.group(2))].append(json.loads(l)["won"])
ref = "hCtl"
for arm in sorted(d):
    common = [c for c in d[arm] if c in d[ref] and c in d["hRng"]]
    if not common or arm in (ref,): continue
    def rate(a): 
        r = [x for c in common for x in d[a][c]]; return sum(r) / max(len(r), 1), len(r)
    a, na = rate(arm); r, nr = rate("hRng"); c0, nc = rate(ref)
    z = [c for c in common if c in (4, 7, 8, 10)]
    print(f"{arm:<7} cells={len(common):>2} (zoners {len(z)}) arm={a:.2f}(n{na}) hRng={r:.2f} hCtl={c0:.2f}")
