"""Where do Cirno's hits come from, and could she have seen them coming?

    python -m scripts.contact_decomp profile --name human --bank /scratch/$USER/bc-bank \
        --captures /scratch/$USER/statecap-soku --opponent 7 --n 300 --json human.json
    python -m scripts.contact_decomp profile --name ppo-com --dirs '/scratch/$USER/vscom-eval/ppo-ind*_c7' \
        --json ppo-com.json
    python -m scripts.contact_decomp verdict --human human.json --bots bc-com.json ppo-com.json ...

Pre-registration: docs/experiments/2026-10-08-contact-decomposition-prereg.md.

A CONTACT is a tick t where Cirno enters hitstun (50-149: a hit) or blockstun (150-166: a block)
from a non-stun action, with both players alive. Each is categorised by what existed at
r = t - LEAD, the latest tick whose information reaches the decision that sets her input on t
whatever the decision's phase on the 5-tick grid:

  visible    an opponent object with a live hitbox in the policy's 8 slots (the capture orders
             them danger-first) on her or passing within HIT_PX of her centre within HORIZON
             ticks (vscom.imminent_bullet's geometry), or a live opponent melee hitbox
  hidden     not visible, but the opponent is in an attack, skill or spell action (300-699):
             only the action's identity, which the observation lacks, tells it apart
  unseeable  neither: the opponent was not yet attacking 5 ticks before the contact

crossed with Cirno's state at r (free / committed / other). `verdict` compares hits per
fight-minute in each cell with humans and reads the pre-registered rules.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np

from scripts.flicker_eval import CLASSES, COMMITTED, action_class
from scripts.matchup_profile import capture_files
from sokubot.data.state import STAGE_SPAN

LEAD = 5
HORIZON = 30.0
POLICY_SLOTS = 8
CENTRE_Y, HIT_PX = 60.0, 80.0            # rl/threat.py
CATS = ("visible", "hidden", "unseeable")
STATES = ("free", "committed", "other")
KINDS = ("melee", "projectile", "both", "unknown")
FREE, HIT, BLK = (CLASSES.index(c) for c in ("free", "hitstun", "blockstun"))
COMMIT = np.isin(np.arange(len(CLASSES)), [CLASSES.index(c) for c in COMMITTED])
ATTACK = np.isin(np.arange(len(CLASSES)), [CLASSES.index(c) for c in ("attack", "skill", "spell")])
PR = re.compile(r"p(\d)_pr(\d+)_x$")


def parse(f: str, dedup: bool = True) -> tuple[dict, np.ndarray]:
    """One capture -> ({column: index}, float32 [rows, cols]), deduplicated on battle_frame (eval
    captures repeat rows; `dedup=False` keeps the raw rows, which a bank's ROW indexes)."""
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt") as fh:
        header = fh.readline().strip().split(",")
        body = fh.read()
    col = {c: i for i, c in enumerate(header)}
    vals = np.fromstring(body.replace("\n", ","), dtype=np.float32, sep=",")
    n = len(vals) // len(header)
    arr = vals[:n * len(header)].reshape(n, len(header))
    if dedup:
        arr = arr[np.r_[True, arr[1:, col["battle_frame"]] != arr[:-1, col["battle_frame"]]]]
    return col, arr


def columns(col: dict, arr: np.ndarray, me: int) -> dict:
    """Parsed capture -> Cirno's (`me`) and the opponent's columns."""
    m, t = f"p{me + 1}_", f"p{2 - me}_"
    K = sum(1 for c in col if (g := PR.match(c)) and g.group(1) == str(2 - me))
    names = {"bf": "battle_frame", "hp": m + "hp", "hp2": t + "hp", "a": m + "action",
             "a2": t + "action", "x": m + "x", "y": m + "y", "vx": m + "vx", "vy": m + "vy",
             "dir": m + "dir", "left": m + "left", "right": m + "right", "up": m + "up",
             "down": m + "down", "dbtn": m + "d", "spirit": m + "spirit", "max_spirit": m + "max_spirit",
             "crushed": m + "crushed", "x2": t + "x",
             "y2": t + "y", "hb2": t + "hitboxes", "pn2": t + "proj_n"}
    slot = {f"pr_{q}": [col[f"{t}pr{k}_{q}"] for k in range(K)]
            for q in ("x", "y", "vx", "vy", "dir", "hb")}
    d = {k: arr[:, col[c]].astype(np.float64) for k, c in names.items()}
    d.update({k: arr[:, ix].astype(np.float64) for k, ix in slot.items()})
    d["K"] = K
    return d


def read(f: str, me: int, dedup: bool = True) -> dict:
    """One capture -> Cirno's (`me`) and the opponent's columns (`parse` then `columns`)."""
    col, arr = parse(f, dedup)
    return columns(col, arr, me)


def _sgn(v: np.ndarray) -> np.ndarray:
    return np.where(v > 0, 1.0, np.where(v < 0, -1.0, 0.0))


def threat_objects(d: dict, ticks: np.ndarray, slots: int,
                   horizon: float = HORIZON) -> tuple[np.ndarray, np.ndarray]:
    """Per tick and object among the first `slots`: (threatening [n, k], time to impact [n, k],
    0 for an object on Cirno now). Threatening = a live opponent hitbox that is on Cirno, or will
    pass within HIT_PX of her centre within `horizon` ticks, at its velocity relative to hers
    (vscom.imminent_bullet, vectorised; the same clamps as data/state._channels)."""
    k = min(slots, d["K"])
    if k == 0 or len(ticks) == 0:
        return np.zeros((len(ticks), max(k, 1)), bool), np.zeros((len(ticks), max(k, 1)))
    g = lambda q: d[q][ticks, :k]
    live = (d["pn2"][ticks, None] > np.arange(k)) & (g("pr_hb") > 0)
    span = 4.0 * STAGE_SPAN
    dx = np.clip(g("pr_x") - d["x"][ticks, None], -span, span)
    dy = np.clip(g("pr_y") - d["y"][ticks, None], -span, span) - CENTRE_Y
    vx = np.clip(g("pr_vx") * _sgn(g("pr_dir")), -120, 120) - (d["vx"] * _sgn(d["dir"]))[ticks, None]
    vy = np.clip(g("pr_vy"), -120, 120) - d["vy"][ticks, None]
    vv, dv = vx * vx + vy * vy, dx * vx + dy * vy
    approaching = (dv < 0) & (vv > 0.25)
    tt = np.where(approaching, -dv / np.maximum(vv, 0.25), 0.0)
    miss = np.hypot(dx + vx * tt, dy + vy * tt)
    on_now = np.hypot(dx, dy) < HIT_PX
    hit = live & ((approaching & (tt <= horizon) & (miss < HIT_PX)) | on_now)
    return hit, np.where(on_now, 0.0, tt)


def threat(d: dict, ticks: np.ndarray, slots: int, horizon: float = HORIZON) -> np.ndarray:
    """bool [len(ticks)]: any object of `threat_objects` is threatening."""
    return threat_objects(d, ticks, slots, horizon)[0].any(1)


def near(d: dict, ticks: np.ndarray) -> np.ndarray:
    """bool: a live opponent object (any capture slot) within HIT_PX of Cirno's centre now."""
    return threat(d, ticks, d["K"], horizon=-1.0)


def rounds(d: dict) -> np.ndarray:
    bf = d["bf"]
    return np.r_[0, np.cumsum(bf[1:] < bf[:-1])]


def contacts(d: dict, idx: np.ndarray, lead: int = LEAD) -> dict:
    """The contacts of one round (`idx`: its rows, in order) -> per contact: its row `t` (an index
    into `idx`), category, Cirno's state at r = t - LEAD, outcome (1 = block), kind, whether away
    was held at t - 1, whether she was free at t - 1, and the category on all capture slots."""
    hp, hp2 = d["hp"][idx], d["hp2"][idx]
    alive = (hp > 0) & (hp2 > 0)
    cls, cls2 = action_class(d["a"][idx]), action_class(d["a2"][idx])
    stun = (cls == HIT) | (cls == BLK)
    t = np.flatnonzero(stun[1:] & ~stun[:-1] & alive[:-1]) + 1
    t = t[t >= lead]
    r = t - lead
    vis = threat(d, idx[r], POLICY_SLOTS) | (d["hb2"][idx[r]] > 0)
    vis_all = threat(d, idx[r], d["K"]) | (d["hb2"][idx[r]] > 0)
    att = ATTACK[cls2[r]]
    melee = (d["hb2"][idx[t - 1]] > 0) | (d["hb2"][idx[t]] > 0)
    proj = near(d, idx[t - 1]) | near(d, idx[t])
    xs, x2 = d["x"][idx[t - 1]], d["x2"][idx[t - 1]]
    return {"t": t, "alive": alive, "cls": cls,
            "cat": np.where(vis, 0, np.where(att, 1, 2)),
            "cat_all": np.where(vis_all, 0, np.where(att, 1, 2)),
            "st": np.where(cls[r] == FREE, 0, np.where(COMMIT[cls[r]], 1, 2)),
            "out": (cls[t] == BLK).astype(int),
            "kind": np.where(melee & proj, 2, np.where(melee, 0, np.where(proj, 1, 3))),
            "away": np.where(x2 > xs, d["left"][idx[t - 1]], d["right"][idx[t - 1]]) > 0,
            "free_before": cls[t - 1] == FREE}


def tally_round(d: dict, idx: np.ndarray, lead: int = LEAD) -> dict:
    """Counts for one round (`idx`: its rows, in order)."""
    c = contacts(d, idx, lead)
    cat, st, out = c["cat"], c["st"], c["out"]
    counts = np.zeros((3, 3, 2), int)
    np.add.at(counts, (cat, st, out), 1)
    kinds = np.zeros((4, 2), int)
    np.add.at(kinds, (c["kind"], out), 1)
    held = np.zeros((3, 3, 2), int)                      # contacts with away held at t - 1
    np.add.at(held, (cat, st, out), c["away"].astype(int))
    # The oracle-slots check, on every 5th fight tick: does the trigger computed on all slots
    # also fire on the policy's 8?
    f = np.flatnonzero(c["alive"])[::5]
    t_all, t_8 = threat(d, idx[f], d["K"]), threat(d, idx[f], POLICY_SLOTS)
    # Post-hoc (2026-10-08 review, not pre-registered): fight time by Cirno's state, and EXPOSURE,
    # the fight time with a visible threat (the category's own test, on every tick) by state.
    alive = c["alive"]
    st_all = np.where(c["cls"] == FREE, 0, np.where(COMMIT[c["cls"]], 1, 2))
    a = np.flatnonzero(alive)
    vis_t = threat(d, idx[a], POLICY_SLOTS) | (d["hb2"][idx[a]] > 0)
    time_st = np.bincount(st_all[a], minlength=3)
    expo = np.bincount(st_all[a][vis_t], minlength=3)
    return {"ticks": int(c["alive"].sum()), "counts": counts.tolist(), "kinds": kinds.tolist(),
            "time_st": time_st.tolist(), "exposure": expo.tolist(),
            "held": held.tolist(), "cat_changed_by_slots": int((c["cat"] != c["cat_all"]).sum()),
            "trig_all": int(t_all.sum()), "trig_both": int((t_all & t_8).sum())}


def profile(a) -> int:
    rng = np.random.default_rng(a.seed)
    files = capture_files(a.dirs, a.bank, a.captures, a.opponent, a.n, False, rng)
    recs = []
    for k, (f, me) in enumerate(files):
        d = read(f, me)
        if len(d["bf"]) < 100:
            continue
        rid = rounds(d)
        for q in np.unique(rid):
            idx = np.flatnonzero(rid == q)
            if len(idx) > a.lead + 1:
                recs.append({"file": k, **tally_round(d, idx, a.lead)})
    out = {"name": a.name, "files": len(files), "lead": a.lead, "rounds": recs}
    a.json.write_text(json.dumps(out))
    tot = summarise(pack(recs))
    print(f"{a.name}: {len(files)} files, {len(recs)} rounds, {tot['minutes']:.1f} fight-min | "
          f"hits/min {tot['hits'].sum():.2f} blocks/min {tot['blocks'].sum():.2f}", flush=True)
    return 0


def pack(recs: list[dict]) -> dict:
    """Per-round records -> arrays, so a bootstrap resample is an index sum."""
    g = lambda k, shape: (np.array([r[k] for r in recs]) if recs else np.zeros((0, *shape)))
    return {"ticks": g("ticks", ()), "counts": g("counts", (3, 3, 2)), "kinds": g("kinds", (4, 2)),
            "held": g("held", (3, 3, 2)), "cat_changed": g("cat_changed_by_slots", ()),
            "trig_all": g("trig_all", ()), "trig_both": g("trig_both", ()),
            **({"time_st": g("time_st", (3,)), "exposure": g("exposure", (3,))}
               if recs and "time_st" in recs[0] else {})}


def summarise(p: dict, ix: np.ndarray | None = None) -> dict:
    """Per fight-minute rates [cat, state] for hits and blocks, and the rest; over rounds `ix`."""
    q = {k: (v if ix is None else v[ix]) for k, v in p.items()}
    c, k = q["counts"].sum(0), q["kinds"].sum(0)
    m = q["ticks"].sum() / 3600.0
    return {"minutes": m, "hits": c[..., 0] / m, "blocks": c[..., 1] / m, "n": c, "kinds": k / m,
            "kind_n": k, "held": q["held"].sum(0), "cat_changed": int(q["cat_changed"].sum()),
            "trig_all": int(q["trig_all"].sum()), "trig_both": int(q["trig_both"].sum()),
            **({"time_st": q["time_st"].sum(0) / 3600.0, "exposure": q["exposure"].sum(0) / 3600.0}
               if "time_st" in q else {})}


def shares(hum: dict, bot: dict) -> np.ndarray:
    """Share of the bot's excess hits per fight-minute in each category."""
    ex = bot["hits"].sum(1) - hum["hits"].sum(1)
    return ex / ex.sum()


def block_frac(s: dict) -> np.ndarray:
    n = s["n"].sum(1)                                     # [cat, outcome]
    return n[:, 1] / np.maximum(n.sum(1), 1)


def block_frac_s(s: dict) -> np.ndarray:
    """Block fraction per category with a +0.5 / +1 pseudo-count (amendment 1): never 0 or 1."""
    n = s["n"].sum(1)
    return (n[:, 1] + 0.5) / (n.sum(1) + 1.0)


def ratio_q(hum: dict, bot: dict) -> np.ndarray:
    """[R_visible, R_hidden, Q = R_visible / R_hidden]; R_c = bot / human block fraction."""
    r = block_frac_s(bot) / block_frac_s(hum)
    return np.array([r[0], r[1], r[0] / r[1]])


def boot(hum: dict, bot: dict, fn, B: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Round-cluster bootstrap of fn(summary(human), summary(bot)) -> (2.5%, 97.5%)."""
    nh, nb = len(hum["ticks"]), len(bot["ticks"])
    v = np.array([fn(summarise(hum, rng.integers(0, nh, nh)), summarise(bot, rng.integers(0, nb, nb)))
                  for _ in range(B)])
    return np.nanpercentile(v, 2.5, 0), np.nanpercentile(v, 97.5, 0)


def verdict(a) -> int:
    rng = np.random.default_rng(0)
    H = json.loads(a.human.read_text())
    H["p"] = pack(H["rounds"])
    hs = summarise(H["p"])
    groups = [json.loads(p.read_text()) for p in a.bots]
    for g in groups:
        g["p"] = pack(g["rounds"])
    print(f"human: {hs['minutes']:.1f} fight-min, {len(H['rounds'])} rounds; bots: " + ", ".join(
        f"{g['name']} {summarise(g['p'])['minutes']:.1f} min / {len(g['rounds'])} rounds" for g in groups))
    hdr = " | ".join(f"{c:>9s}" for c in CATS)
    print(f"\nHITS per fight-minute by category (what existed {H.get('lead', LEAD)} ticks before contact)")
    print(f"{'group':22s} | {hdr} | total | blocks/min")
    for name, s in [("human", hs)] + [(g["name"], summarise(g["p"])) for g in groups]:
        hc = s["hits"].sum(1)
        print(f"{name:22s} | " + " | ".join(f"{v:9.2f}" for v in hc)
              + f" | {hc.sum():5.2f} | {s['blocks'].sum():.2f}")

    print("\nSHARE of the excess hits over humans (round-cluster 95% CI)")
    sh_all, bf_bot = [], []
    for g in groups:
        s = summarise(g["p"])
        sh = shares(hs, s)
        lo, hi = boot(H["p"], g["p"], shares, a.boot, rng)
        sh_all.append(sh)
        bf_bot.append(s["n"].sum(1))
        print(f"{g['name']:22s} | excess {s['hits'].sum() - hs['hits'].sum():+.2f}/min | "
              + " | ".join(f"{c} {v:+.2f} [{l:+.2f},{u:+.2f}]" for c, v, l, u in zip(CATS, sh, lo, hi)))
    sh_all = np.array(sh_all)

    print("\nBy Cirno's state at r: hits per fight-minute [free / committed / other]")
    for name, s in [("human", hs)] + [(g["name"], summarise(g["p"])) for g in groups]:
        print(f"{name:22s} | " + " | ".join(
            f"{c} " + "/".join(f"{v:.2f}" for v in s["hits"][i]) for i, c in enumerate(CATS)))

    print("\nBLOCK FRACTION of contacts, by category [blocks / (hits + blocks)]")
    pooled = np.sum(bf_bot, 0)
    pooled_bf = pooled[:, 1] / np.maximum(pooled.sum(1), 1)
    hbf = block_frac(hs)
    print(f"{'human':22s} | " + " | ".join(f"{c} {v:.3f}" for c, v in zip(CATS, hbf)))
    for g in groups:
        print(f"{g['name']:22s} | " + " | ".join(
            f"{c} {v:.3f}" for c, v in zip(CATS, block_frac(summarise(g['p'])))))
    print(f"{'bots pooled':22s} | " + " | ".join(f"{c} {v:.3f}" for c, v in zip(CATS, pooled_bf)))

    print("\nCONTACT KIND at t, per fight-minute [hits / blocks]")
    for name, s in [("human", hs)] + [(g["name"], summarise(g["p"])) for g in groups]:
        print(f"{name:22s} | " + " | ".join(
            f"{k} {s['kinds'][i, 0]:.2f}/{s['kinds'][i, 1]:.2f}" for i, k in enumerate(KINDS)))

    print("\nCHECKS")
    hb = hs["n"][..., 1].sum()
    held_b = hs["held"][..., 1].sum()
    unk = hs["kind_n"][3].sum() / max(hs["kind_n"].sum(), 1)
    print(f"  human blocks with away held at t-1: {held_b / max(hb, 1):.3f} (need >= 0.80)")
    print(f"  human contacts of unknown kind: {unk:.3f} (flag if >= 0.20)")
    for name, s in [("human", hs)] + [(g["name"], summarise(g["p"])) for g in groups]:
        print(f"  {name:22s} oracle slots: trigger on all 24 also on top 8 in "
              f"{s['trig_both'] / max(s['trig_all'], 1):.3f} of {s['trig_all']} sampled ticks; "
              f"contacts whose category changes with all slots: {s['cat_changed']}")

    lead = H.get("lead", LEAD)
    print(f"\nBLOCK RATIO (amendment 1): R_c = bot / human block fraction (+0.5/+1 pseudo-count), "
          f"Q = R_visible / R_hidden, round-cluster 95% CI; LEAD = {lead}")
    print(f"  {'human':22s} | " + " | ".join(
        f"{c} {int(hs['n'].sum(1)[i, 1])}/{int(hs['n'].sum(1)[i].sum())} blocked"
        for i, c in enumerate(CATS)))
    calls = []
    for g in groups:
        s = summarise(g["p"])
        rv, rh, q = ratio_q(hs, s)
        lo, hi = boot(H["p"], g["p"], ratio_q, a.boot, rng)
        if lo[2] < 1.25 and hi[2] > 2.0:
            call = "INCONCLUSIVE"
        elif rv >= 0.5 and q >= 2.0:
            call = "SUPPORTED"
        elif q <= 1.25:
            call = "REFUTED"
        else:
            call = "PARTIAL"
        calls.append(call)
        n = s["n"].sum(1)
        print(f"  {g['name']:22s} | " + " | ".join(f"{c} {int(n[i, 1])}/{int(n[i].sum())} blocked"
                                                    for i, c in enumerate(CATS))
              + f" | R_vis {rv:.3f} [{lo[0]:.3f},{hi[0]:.3f}] R_hid {rh:.3f} [{lo[1]:.3f},{hi[1]:.3f}]"
              f" Q {q:.2f} [{lo[2]:.2f},{hi[2]:.2f}] -> {call}")

    vote = lambda cond: int(np.sum(cond))
    hid, vis, uns = sh_all[:, 1], sh_all[:, 0], sh_all[:, 2]
    gap_hidden = hbf[1] - pooled_bf[1]
    print("\nREADING (pre-registered; each rule needs >= 3 of 4 bot groups)")
    tally = {c: calls.count(c) for c in ("SUPPORTED", "REFUTED", "INCONCLUSIVE", "PARTIAL")}
    h1a = next((c for c in ("SUPPORTED", "REFUTED", "INCONCLUSIVE") if tally[c] >= 3), "PARTIAL")
    print(f"  H1 hidden identity (amendment 1, block ratio): {h1a}  [per group {calls}]")
    if vote(hid < 0.25) >= 3:
        h1 = "REFUTED as the main cause (hidden share < 0.25)"
    elif vote(hid >= 0.40) >= 3 and gap_hidden >= 0.10:
        h1 = "SUPPORTED as a main cause (hidden share >= 0.40, humans block hidden contacts more)"
    else:
        h1 = "PARTIAL"
    print(f"  H1 (ORIGINAL rule 1/2, superseded: hidden is the base category): {h1}  [hidden shares "
          f"{np.round(hid, 2).tolist()}, human - bot block fraction on hidden {gap_hidden:+.3f}]")
    print(f"  H2 present information unused: {'MATERIAL' if vote(vis >= 0.30) >= 3 else 'not material'}"
          f"  [visible shares {np.round(vis, 2).tolist()}]")
    print(f"  H3 unseeable (descriptive only; untestable at LEAD 5): unseeable shares "
          f"{np.round(uns, 2).tolist()}")
    return 0


def exposure_split(hum: dict, bot: dict) -> np.ndarray:
    """log(bot / human) of visible hits per fight-minute, per state, split exactly into
    log exposure ratio + log conversion ratio: [state, (total, exposure, conversion)]."""
    out = np.zeros((3, 3))
    for k in range(3):
        # rate (visible hits per fight-minute) = exposure share x conversion (hits per exposure-minute)
        eh, eb = hum["exposure"][k] / hum["minutes"], bot["exposure"][k] / bot["minutes"]
        ch, cb = hum["hits"][0, k] / max(eh, 1e-9), bot["hits"][0, k] / max(eb, 1e-9)
        out[k] = [np.log(bot["hits"][0, k] / hum["hits"][0, k]), np.log(eb / eh), np.log(cb / ch)]
    return out


def exposure(a) -> int:
    """POST-HOC (advisor review 2026-10-08, not pre-registered): time and hit hazard by Cirno's
    state, and the visible-threat hits split into exposure (fight time with a visible threat) and
    conversion (visible hits per minute of it)."""
    rng = np.random.default_rng(0)
    H = json.loads(a.human.read_text())
    H["p"] = pack(H["rounds"])
    hs = summarise(H["p"])
    groups = [json.loads(p.read_text()) for p in a.bots]
    rows = [("human", hs, H["p"])]
    for g in groups:
        g["p"] = pack(g["rounds"])
        rows.append((g["name"], summarise(g["p"]), g["p"]))
    print("TIME SHARE of fight time [free / committed / other], and HITS per minute IN that state "
          "(all categories)")
    for name, s, _ in rows:
        sh = s["time_st"] / s["time_st"].sum()
        hz = s["hits"].sum(0) * s["minutes"] / np.maximum(s["time_st"], 1e-9)   # per state-minute
        print(f"  {name:22s} | time " + "/".join(f"{v:.3f}" for v in sh)
              + " | hits per state-minute " + "/".join(f"{v:5.2f}" for v in hz))
    print("\nVISIBLE-threat EXPOSURE (share of fight time with a visible threat, per state) and "
          "CONVERSION (visible-category hits per minute of exposure, per state)")
    for name, s, _ in rows:
        ex = s["exposure"] / s["minutes"]
        cv = s["hits"][0] / np.maximum(ex, 1e-9)                    # hits per exposure-minute
        print(f"  {name:22s} | exposure " + "/".join(f"{v:.3f}" for v in ex)
              + f" (all {ex.sum():.3f}) | conversion " + "/".join(f"{v:5.2f}" for v in cv))
    print("\nSPLIT of log(bot/human visible hits per fight-minute) = log exposure ratio + log "
          "conversion ratio, per state (round-cluster 95% CI)")
    for name, s, p in rows[1:]:
        sp = exposure_split(hs, s)
        lo, hi = boot(H["p"], p, exposure_split, a.boot, rng)
        print(f"  {name:22s} | " + " | ".join(
            f"{st}: total {sp[k, 0]:+.2f} = exposure {sp[k, 1]:+.2f} [{lo[k, 1]:+.2f},{hi[k, 1]:+.2f}]"
            f" + conversion {sp[k, 2]:+.2f} [{lo[k, 2]:+.2f},{hi[k, 2]:+.2f}]"
            for k, st in enumerate(STATES)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile")
    p.add_argument("--name", required=True)
    p.add_argument("--dirs", nargs="*", default=[], help="eval capture dirs (Cirno = P1); globs ok")
    p.add_argument("--bank", type=Path, default=None, help="human replays: the Cirno bank")
    p.add_argument("--captures", type=Path, default=None, help="human replay captures (statecap)")
    p.add_argument("--opponent", type=int, default=7)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lead", type=int, default=LEAD, help="ticks before contact the category is read")
    p.add_argument("--json", type=Path, required=True)
    v = sub.add_parser("verdict")
    v.add_argument("--human", type=Path, required=True)
    v.add_argument("--bots", type=Path, nargs="+", required=True)
    v.add_argument("--boot", type=int, default=2000)
    e = sub.add_parser("exposure", help="post-hoc: time, hazard, exposure x conversion by state")
    e.add_argument("--human", type=Path, required=True)
    e.add_argument("--bots", type=Path, nargs="+", required=True)
    e.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    return {"profile": profile, "verdict": verdict, "exposure": exposure}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
