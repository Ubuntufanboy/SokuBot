"""Analysis for the flicker test (docs/experiments/2026-10-08-flicker-test-prereg.md).

    python -m scripts.flicker_eval --out ~/sokubot-runs/flicker-test \
        --work /scratch/$USER/vscom-eval [--boot 10000]

Tasks are named `<arm>-t<k>` in the eval plan, so their files are `<arm>-t<k>_L3_c<char>.rounds.jsonl`
in --out and captures under `--work/<same tag>/out*/*/inputs.csv`. Everything the pre-registration
reads is computed here and nowhere else:
  outcomes   damage taken and dealt per second of play, round wins; ratios with match-cluster
             bootstrap CIs (matches resampled within each arm)
  captures   the manipulation checks (all-5-away share in decision-aligned ranged-threat windows,
             attack-button onsets per fight-minute), the mechanism (time in blockstun, hits while
             committed, far fraction, bullet-near time, damage per hit sequence, hits per minute of
             the COM's free time) and the dose-response quantities
  verdict    the primary decision rule, verbatim
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ZON, MELEE = (4, 7), (17,)
SPAN = 1200.0
FAR, NEAR_B = 0.3 * SPAN, 0.15 * SPAN
GAP = 60                        # frames without an HP drop that separate two hit sequences
TICKS = 5
BUTTON_ATTACK = ("a", "b", "c", "spell")
CLASSES = ("free", "hitstun", "blockstun", "misc", "dash", "attack", "skill", "spell", "other")
COMMITTED = ("dash", "attack", "skill", "spell")
TAG = re.compile(r"(.+)-t(\d+)_L(\d)_c(\d+)$")


def action_class(a: np.ndarray) -> np.ndarray:
    """SokuLib action id -> index into CLASSES (ranges as in the 2026-10-07 diagnosis)."""
    a = a.astype(int)
    out = np.full(a.shape, len(CLASSES) - 1)
    for k, (lo, hi) in enumerate([(0, 50), (50, 150), (150, 167), (167, 200), (200, 300),
                                  (300, 400), (400, 600), (600, 700)]):
        out[(a >= lo) & (a < hi)] = k
    return out


# ------------------------------------------------------------------------------------ outcomes
def load_matches(out_dir: Path) -> dict:
    """-> {arm: {char: [match, ...]}}, a match = array [rounds, 4] of (taken, dealt, sec, won)."""
    res: dict = defaultdict(lambda: defaultdict(list))
    for f in sorted(out_dir.glob("*.rounds.jsonl")):
        m = TAG.match(f.name[:-len(".rounds.jsonl")])
        if not m:
            continue
        arm, char = m.group(1), int(m.group(4))
        cur: dict = {}
        for ln in f.read_text().splitlines():
            r = json.loads(ln)
            g = r.get("game", 0)
            if r["round"] == 1 or g not in cur:
                cur[g] = []
                res[arm][char].append(cur[g])
            cur[g].append((1 - r["p1_hp"], 1 - r["p2_hp"], r["decisions"] / 12.0, float(r["won"])))
    return {a: {c: [np.array(m) for m in ms] for c, ms in d.items()} for a, d in res.items()}


def pooled(matches: list) -> np.ndarray:
    return np.concatenate(matches) if matches else np.zeros((0, 4))


def rates(rows: np.ndarray) -> dict:
    if not len(rows):
        return {"taken": np.nan, "dealt": np.nan, "won": np.nan, "rounds": 0}
    return {"taken": rows[:, 0].sum() / rows[:, 2].sum(), "dealt": rows[:, 1].sum() / rows[:, 2].sum(),
            "won": rows[:, 3].mean(), "rounds": len(rows)}


def boot_ratio(treat: list, base: list, col: int, B: int, rng) -> tuple:
    """Ratio of per-second rates (column col over seconds), treat / base, and its 95% CI from a
    bootstrap that resamples whole matches within each arm."""
    def stat(ms):
        r = pooled(ms)
        return r[:, col].sum() / r[:, 2].sum()
    point = stat(treat) / stat(base)
    t_sums = np.array([[m[:, col].sum(), m[:, 2].sum()] for m in treat])
    b_sums = np.array([[m[:, col].sum(), m[:, 2].sum()] for m in base])
    ti = rng.integers(0, len(t_sums), (B, len(t_sums)))
    bi = rng.integers(0, len(b_sums), (B, len(b_sums)))
    ts, bs = t_sums[ti].sum(1), b_sums[bi].sum(1)
    draws = (ts[:, 0] / ts[:, 1]) / (bs[:, 0] / bs[:, 1])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, lo, hi


# ------------------------------------------------------------------------------------ captures
def load_capture(f: str) -> dict:
    with open(f) as fh:
        header = fh.readline().strip().split(",")
    col = {c: i for i, c in enumerate(header)}
    want = ["battle_frame", "p1_input", "p1_x", "p1_y", "p2_x", "p1_hp", "p2_hp", "p1_action",
            "p2_action", "p1_left", "p1_right", "p2_proj_n"] + [f"p1_{b}" for b in BUTTON_ATTACK]
    k = 0
    while f"p2_pr{k}_x" in col:
        want += [f"p2_pr{k}_x", f"p2_pr{k}_y", f"p2_pr{k}_hb"]
        k += 1
    X = np.loadtxt(f, delimiter=",", skiprows=1, usecols=[col[c] for c in want], dtype=np.float64,
                   ndmin=2)
    d = {c: X[:, j] for j, c in enumerate(want)}
    bf = d["battle_frame"]
    keep = np.r_[True, bf[1:] != bf[:-1]]            # capture rows are not game frames
    d = {c: v[keep] for c, v in d.items()}
    d["slots"] = k
    return d


def tally_capture(d: dict, acc: dict) -> None:
    n = len(d["p1_hp"])
    if n < 50:
        return
    bf = d["battle_frame"]
    rid = np.r_[0, np.cumsum(bf[1:] < bf[:-1])]
    same = np.r_[False, rid[1:] == rid[:-1]]
    fight = same & (d["p1_hp"] > 0) & (d["p2_hp"] > 0)
    hp = d["p1_hp"]
    drop = np.where(same, np.clip(np.r_[0, hp[:-1] - hp[1:]], 0, None), 0)
    cls = action_class(d["p1_action"])
    com_free = action_class(d["p2_action"]) != CLASSES.index("hitstun")
    sep = np.abs(d["p2_x"] - d["p1_x"])
    far = sep >= FAR
    away = np.where(d["p2_x"] > d["p1_x"], d["p1_left"], d["p1_right"]) > 0
    btn = np.stack([d[f"p1_{b}"] for b in BUTTON_ATTACK], 1) > 0
    onset = (btn & ~np.r_[np.zeros((1, btn.shape[1]), bool), btn[:-1]]).any(1)
    bd = np.full(n, 1e9)
    for k in range(d["slots"]):
        live = (d[f"p2_pr{k}_hb"] > 0) & (d["p2_proj_n"] > k)
        bd = np.where(live, np.minimum(bd, np.hypot(d[f"p2_pr{k}_x"] - d["p1_x"],
                                                     d[f"p2_pr{k}_y"] - d["p1_y"])), bd)
    near = bd < NEAR_B
    acc["frames"] += fight.sum()
    acc["com_free_frames"] += (fight & com_free).sum()
    acc["far"] += (fight & far).sum()
    acc["near"] += (fight & near).sum()
    acc["onsets"] += (fight & onset).sum()
    acc["away_frames"] += (fight & away).sum()
    for k, c in enumerate(CLASSES):
        acc[f"t_{c}"] += (fight & (cls == k)).sum()
    acc["dash_starts"] += (fight & (cls == CLASSES.index("dash"))
                           & np.r_[True, cls[1:] != cls[:-1]]).sum()
    # away-hold runs inside fights
    run = 0
    for v in (fight & away):
        if v:
            run += 1
        elif run:
            acc["runs"] += 1
            acc["run_ticks"] += run
            run = 0
    # decision-aligned windows: per round, the phase where the input word changes most
    word = d["p1_input"]
    change = np.r_[False, word[1:] != word[:-1]] & same
    for r in np.unique(rid):
        idx = np.nonzero((rid == r) & fight)[0]
        if len(idx) < 3 * TICKS:
            continue
        ph = np.argmax([change[idx][(bf[idx] % TICKS) == p].sum() for p in range(TICKS)])
        starts = idx[(bf[idx] % TICKS) == ph]
        starts = starts[starts + TICKS <= idx[-1] + 1]
        w = starts[:, None] + np.arange(TICKS)[None, :]
        threat = near[starts] & far[starts]
        k_away = away[w].sum(1)
        acc["thr_windows"] += threat.sum()
        acc["thr_all5"] += (threat & (k_away == TICKS)).sum()
        acc["thr_none"] += (threat & (k_away == 0)).sum()
        acc["thr_onset"] += (threat & onset[w].any(1)).sum()
    # hit sequences
    hits = np.nonzero(drop > 0)[0]
    i = 0
    while i < len(hits):
        s = hits[i]
        j, dmg, e = i, 0.0, s
        while j < len(hits) and hits[j] - e < GAP and rid[hits[j]] == rid[s]:
            dmg += drop[hits[j]]
            e = hits[j]
            j += 1
        i = j
        if s < 1 or rid[s] != rid[s - 1]:
            continue
        c = CLASSES[cls[s - 1]] if cls[s] != CLASSES.index("blockstun") else "blockstun"
        acc["seqs"] += 1
        acc["seq_dmg"] += dmg / 10000.0
        acc[f"h_{c}"] += 1
        if c in COMMITTED:
            acc["h_committed"] += 1


def load_captures(work: Path, arms: set) -> dict:
    """-> {arm: {"zon": acc, "melee": acc}} over every capture of the arm's tasks."""
    res: dict = {a: {"zon": defaultdict(float), "melee": defaultdict(float)} for a in arms}
    for tagdir in sorted(work.iterdir()) if work.exists() else []:
        m = TAG.match(tagdir.name)
        if not m or m.group(1) not in arms:
            continue
        char = int(m.group(4))
        g = "zon" if char in ZON else ("melee" if char in MELEE else None)
        if g is None:
            continue
        for f in glob.glob(str(tagdir / "out*" / "*" / "inputs.csv")):
            tally_capture(load_capture(f), res[m.group(1)][g])
    return res


def cap_metrics(acc: dict) -> dict:
    fm = acc["frames"] / 3600.0
    if fm == 0:
        return {}
    tw = max(acc["thr_windows"], 1)
    return {
        "fight_min": fm,
        "all5": acc["thr_all5"] / tw, "none5": acc["thr_none"] / tw, "thr_onset": acc["thr_onset"] / tw,
        "thr_windows": acc["thr_windows"],
        "onsets_per_min": acc["onsets"] / fm,
        "p_away": acc["away_frames"] / acc["frames"],
        "away_run": acc["run_ticks"] / max(acc["runs"], 1),
        "blockstun": acc["t_blockstun"] / acc["frames"],
        "free": acc["t_free"] / acc["frames"],
        "committed": sum(acc[f"t_{c}"] for c in COMMITTED) / acc["frames"],
        "dash_starts_per_min": acc["dash_starts"] / fm,
        "far": acc["far"] / acc["frames"], "near": acc["near"] / acc["frames"],
        "hits_per_min": acc["seqs"] / fm,
        "hits_committed_per_min": acc["h_committed"] / fm,
        "dmg_per_seq": acc["seq_dmg"] / max(acc["seqs"], 1),
        "hits_per_com_free_min": acc["seqs"] / max(acc["com_free_frames"] / 3600.0, 1e-9),
    }


# ------------------------------------------------------------------------------------ report
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    M = load_matches(a.out)
    if "bc-ind-a" in M and "bc-ind-b" in M:      # the pre-registered baseline is a and b pooled
        M["bc-ind"] = {c: M["bc-ind-a"].get(c, []) + M["bc-ind-b"].get(c, [])
                       for c in set(M["bc-ind-a"]) | set(M["bc-ind-b"])}
    grp = lambda arm, chars: [m for c in chars for m in M.get(arm, {}).get(c, [])]  # noqa: E731
    out: dict = {"outcomes": {}, "ratios": {}, "captures": {}}

    print("=== outcomes (rounds.jsonl): per second of play; rounds; matches")
    print(f"{'arm':12s} {'group':6s} {'taken/s':>8s} {'dealt/s':>8s} {'won':>5s} {'rounds':>6s} {'matches':>7s}")
    for arm in sorted(M):
        for g, chars in (("zon", ZON), ("melee", MELEE)):
            ms = grp(arm, chars)
            if not ms:
                continue
            r = rates(pooled(ms))
            out["outcomes"][f"{arm}/{g}"] = {**r, "matches": len(ms)}
            print(f"{arm:12s} {g:6s} {r['taken']:8.4f} {r['dealt']:8.4f} {r['won']:5.2f}"
                  f" {r['rounds']:6d} {len(ms):7d}")

    print("\n=== ratios vs baseline (match-cluster bootstrap 95% CI)")
    pairs = [("bc-all", "bc-ind"), ("bc-ind-a", "bc-ind-b"), ("bc-dir", "bc-ind"), ("bc-btn", "bc-ind"),
             ("bc-sticky", "bc-ind"), ("bc-sticky", "bc-all"), ("ppo-all", "ppo-ind"),
             ("turtle", "neutral")]
    for t, b in pairs:
        for g, chars in (("zon", ZON), ("melee", MELEE)):
            tm, bm = grp(t, chars), grp(b, chars)
            if len(tm) < 2 or len(bm) < 2:
                continue
            row = {}
            for name, col in (("taken", 0), ("dealt", 1)):
                row[name] = boot_ratio(tm, bm, col, a.boot, rng)
            out["ratios"][f"{t}/{b}/{g}"] = row
            print(f"{t:10s} / {b:9s} {g:6s} taken {row['taken'][0]:.3f} [{row['taken'][1]:.3f},"
                  f" {row['taken'][2]:.3f}]   dealt {row['dealt'][0]:.3f} [{row['dealt'][1]:.3f},"
                  f" {row['dealt'][2]:.3f}]")

    arms = set(M) | {"bc-ind-a", "bc-ind-b"}
    C = load_captures(a.work, arms)
    if "bc-ind-a" in C and "bc-ind-b" in C:
        C["bc-ind"] = {g: defaultdict(float) for g in ("zon", "melee")}
        for s in ("bc-ind-a", "bc-ind-b"):
            for g in ("zon", "melee"):
                for k, v in C[s][g].items():
                    C["bc-ind"][g][k] += v
    keys = ("fight_min", "thr_windows", "all5", "none5", "thr_onset", "onsets_per_min", "p_away",
            "away_run", "blockstun", "free", "committed", "dash_starts_per_min", "far", "near",
            "hits_per_min", "hits_committed_per_min", "dmg_per_seq", "hits_per_com_free_min")
    print("\n=== captures")
    print(f"{'arm':12s} {'grp':5s} " + " ".join(f"{k[:9]:>9s}" for k in keys))
    for arm in sorted(C):
        for g in ("zon", "melee"):
            cm = cap_metrics(C[arm][g])
            if not cm:
                continue
            out["captures"][f"{arm}/{g}"] = cm
            print(f"{arm:12s} {g:5s} " + " ".join(f"{cm[k]:9.4f}" if cm[k] < 100 else f"{cm[k]:9.1f}"
                                                  for k in keys))

    # ---- the verdict, as pre-registered ----
    print("\n=== verdict (primary: BC, zoners, bc-all vs bc-ind)")
    try:
        cb, ca = out["captures"]["bc-ind/zon"], out["captures"]["bc-all/zon"]
        mc_dir = ca["all5"] >= 3 * cb["all5"]
        mc_btn = ca["onsets_per_min"] <= 0.6 * cb["onsets_per_min"]
        p, lo, hi = out["ratios"]["bc-all/bc-ind/zon"]["taken"]
        aa = out["ratios"]["bc-ind-a/bc-ind-b/zon"]["taken"][0]
        small_aa = abs(np.log(aa)) < 0.5 * abs(np.log(p))
        print(f"MC-dir all5 {ca['all5']:.3f} vs {cb['all5']:.3f} -> {'PASS' if mc_dir else 'FAIL'};"
              f" MC-btn onsets/min {ca['onsets_per_min']:.1f} vs {cb['onsets_per_min']:.1f} ->"
              f" {'PASS' if mc_btn else 'FAIL'}")
        print(f"taken ratio {p:.3f} [{lo:.3f}, {hi:.3f}]; A/A {aa:.3f} (|log| < half the effect's:"
              f" {small_aa})")
        if mc_dir and mc_btn and p <= 0.85 and hi < 0.95 and small_aa:
            verdict = "CONFIRM"
        elif mc_dir and mc_btn and lo > 0.90:
            verdict = "REFUTE (within-chunk flicker)"
        else:
            verdict = "INCONCLUSIVE"
        print("VERDICT:", verdict)
        out["verdict"] = verdict
    except KeyError as e:
        print("verdict not computable yet: missing", e)
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
