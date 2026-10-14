import glob, json, re, sys
N = ["Reimu","Marisa","Sakuya","Alice","Patchouli","Youmu","Remilia","Yuyuko","Yukari","Suika","Reisen","Aya","Komachi","Iku","Tenshi","Sanae","Cirno","Meiling","Utsuho","Suwako"]
rows = {}
for d in sys.argv[1:]:
    for f in glob.glob(f"{d}/*.rounds.jsonl"):
        c = int(re.search(r"_c(\d+)\.", f).group(1))
        for l in open(f):
            if not l.strip(): continue
            s = json.loads(l).get("agent_stats", {})
            n = s.get("adapt_decisions", 0)
            if not n or "adapt_opp_far" not in s: continue
            r = rows.setdefault(c, [0, 0.0, 0.0, 0.0])
            r[0] += 1; r[1] += s["adapt_opp_proj"] / n; r[2] += s["adapt_opp_far"] / n; r[3] += s["adapt_sep_sum"] / n
for c in sorted(rows):
    k, p, f, s = rows[c]
    z = "ZONER" if c in (4, 7, 8, 10) else ""
    print(f"{N[c]:<10} rounds={k:>2} proj={p/k:.2f} far={f/k:.2f} sep={s/k:.3f} {z}")
