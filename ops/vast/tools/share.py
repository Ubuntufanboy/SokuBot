import glob, json, re, sys
N = ["Reimu","Marisa","Sakuya","Alice","Patchouli","Youmu","Remilia","Yuyuko","Yukari","Suika","Reisen","Aya","Komachi","Iku","Tenshi","Sanae","Cirno","Meiling","Utsuho","Suwako"]
d = sys.argv[1]
for arm in sys.argv[2:]:
    print(arm)
    fs = sorted(glob.glob(f"{d}/{arm}_L3_c*.rounds.jsonl"), key=lambda x: int(re.search(r"_c(\d+)\.", x).group(1)))
    for f in fs:
        c = int(re.search(r"_c(\d+)\.", f).group(1)); R = [json.loads(l) for l in open(f) if l.strip()]
        if not R: continue
        st = [r.get("agent_stats", {}) for r in R]
        sh = sum(s.get("adapt_opp_proj", 0) / max(s.get("adapt_decisions", 1), 1) for s in st) / len(st)
        lo = sum(s.get("adapt_low", 0) / max(s.get("adapt_decisions", 1), 1) for s in st) / len(st)
        won = sum(r["won"] for r in R)
        print(f"  {N[c]:<10} rounds={len(R):>2} won={won:>2} share={sh:.2f} lowfrac={lo:.2f}")
