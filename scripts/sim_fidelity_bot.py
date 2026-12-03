"""World-model fidelity gate: is the learned state simulator accurate enough, on the BOT'S OWN
vs-COM game states, to plan with?

    python -m scripts.sim_fidelity_bot run --out DIR --cache sim_corpus_full.npz \
        --corpus /scratch/$USER/statecap --sim sim_hold.pt \
        --captures-root /scratch/$USER/blocking-mystery/L1b/work

THE QUESTION
------------
`state_dynamics` was trained on ~12k HUMAN replays and is scored on held-out human windows
(`sim_channel_table`). A model-predictive-control agent would roll it forward from the states
the BOT reaches against the game's own COM, which no human ever played. Same rollout, same
sigma, same steps, same flag settings; two populations of windows; REAL logged buttons of both
players as the input (so the only thing under test is the dynamics, not a policy):

  (a) held-out human windows: the reference.
  (b) windows from captured bot-vs-COM matches (Cirno = P1).

THE GATE (fixed here, in code, before any number was seen)
-----------------------------------------------------------
  GATE_CHANNELS at GATE_STEPS (1, 2, 4 chunks): bot error / human error, both in corpus sigmas.
  A cell FAILS when its point ratio exceeds GATE_RATIO (1.5) and the 95% bootstrap lower bound
  (over TASKS for the bot, over REPLAYS for the human reference) exceeds 1.0; it is BORDERLINE
  when only the point ratio exceeds 1.5. The sim-to-persistence error ratio is a DIAGNOSTIC of
  window composition, not a gate; when the two disagree the report says so.

THE TRAPS THIS HANDLES (each cost an earlier session)
-----------------------------------------------------
* Capture rows are not game frames. In bot captures ~10% of rows repeat a `battle_frame` and
  ~10% skip one (the missing frame is, in practice, always battle_frame = 1 mod 5), so stepping
  every 5th ROW is not the simulator's 5-tick step. The grid is built on `battle_frame`: one
  grid per contiguous run (never across a reset), only on a phase whose grid frames are all
  observed, and the buttons of the 5 ticks of a chunk are the buttons AT those battle frames
  (an unobserved tick is forward-filled; a back-filled copy is kept for a sensitivity run).
  `parity` proves the grid reproduces the human-corpus convention on human captures.
* Sigma is the corpus-wide float64 `channel_mean_std`, from the cache's S, never a pooled MSE.
* The held-out split is the trainer's: `rng(0).choice(n_ep, max(1, n_ep // 8), replace=False)`.
* The 29 GB cache is memory-mapped member by member (npz members are stored, not compressed).
  `cached_sequences` is never called: on a key mismatch it re-parses for 8.6 h and OVERWRITES.
* One state-only window filter for BOTH populations (the human cache has no battle_frame):
  no hp rise inside the window (a round boundary), no hp of 0 in the history.
* Denominators are stated with every number; confidence intervals resample TASKS (captures) for
  the bot and REPLAYS for the human reference, never windows.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import struct
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

try:                                    # run as a file from outside the checkout: PYTHONPATH decides
    import sokubot  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sokubot.data.state import CH, STATE_CHANNELS, _channels, n_proj_slots  # noqa: E402

BUTTONS = ("up", "down", "left", "right", "a", "b", "c", "d", "change", "spell")
STEPS = (1, 2, 4, 8)
H = 8                       # history, from the checkpoint (asserted at load)
T = H + max(STEPS)          # a window: H history states, then 8 targets
SLOTS = 8                   # projectile slots the corpus kept
BINARY_FLAGS = ("guarding", "wrongblock", "crushed", "knockdown", "airborne")
HP_EVENT = 0.01             # 'hp drops by more than this within the chunk'
MIN_SEG = 600               # a fight is a battle_frame run of >= 10 s; intros/KO scenes are <= 361
PHASES_EXTRA = (2, 3, 4)    # phase 1 is the one whose frames go missing in the bot captures

# The gate, fixed before looking. Flags enter through the template's sigma error (probability
# against 0/1), exactly as sim_channel_table's SHOW does; their AUC is reported beside it.
GATE_CHANNELS = ("hp", "dx", "dy", "airborne", "guarding", "hitstop", "untech",
                 "hit_count", "combo_hits")
GATE_STEPS = (1, 2, 4)
GATE_RATIO = 1.5
KIN6 = ("x", "y", "vx", "vy", "dx", "dy")


# ---------------------------------------------------------------------------------------------
# small numerics
# ---------------------------------------------------------------------------------------------
def auc_score(score, y) -> float:
    """Rank-sum AUC with ties averaged (the same statistic as sim_channel_table.flag_skill)."""
    y = np.asarray(y).ravel() > 0.5
    score = np.asarray(score, np.float64).ravel()
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv.ravel()]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def corr(a, b) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.size < 3:
        return float("nan")
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return float("nan")
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------------------------------------
# reading a capture and building the battle_frame grid
# ---------------------------------------------------------------------------------------------
def load_matrix(path) -> tuple[list[str], np.ndarray]:
    """CSV (plain or .gz) -> (header, float32 [rows, width]). One vectorised parse; falls back to a
    row-wise parse that drops malformed lines (the extractor is killed mid-write at the end)."""
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as fh:
        header = fh.readline().strip().split(",")
        body = fh.read().strip()
    width = len(header)
    n_lines = body.count("\n") + 1
    flat = np.array([], np.float32)
    try:
        flat = np.fromstring(body.replace("\n", ","), dtype=np.float32, sep=",")
    except (ValueError, DeprecationWarning):
        pass
    if flat.size == n_lines * width:
        return header, flat.reshape(n_lines, width)
    rows = []
    for line in body.split("\n"):
        cells = line.split(",")
        if len(cells) != width:
            continue
        try:
            rows.append(np.array(cells, dtype=np.float32))
        except ValueError:
            continue
    if not rows:
        raise ValueError(f"{path}: no complete rows")
    return header, np.stack(rows)


def segments(bf: np.ndarray, max_gap: int = 2) -> list[tuple[int, int]]:
    """Maximal row runs whose battle_frame never goes backwards or jumps by more than `max_gap`.
    A reset (round start, intro, KO scene) or a long gap ends a run; nothing is bridged."""
    d = np.diff(bf)
    brk = np.flatnonzero((d < 0) | (d > max_gap)) + 1
    st = np.r_[0, brk]
    en = np.r_[brk, len(bf)]
    return list(zip(st.tolist(), en.tolist()))


class Capture:
    """One inputs.csv, deduplicated on battle_frame and cut into fight segments.

    `rows_ff[f]` / `rows_bf[f]` give, for every battle frame f of a segment, the row to read the
    BUTTONS from: the frame's own row when it was observed, else the previous (ff) or next (bf)
    observed one. States are only ever read at observed frames (a grid point that is unobserved
    makes the whole window invalid), so a state is never stale.
    """

    def __init__(self, path, min_seg: int = MIN_SEG):
        self.path = str(path)
        header, M = load_matrix(path)
        self.M = M
        self.idx = {c: i for i, c in enumerate(header)}
        self.slots = n_proj_slots(set(header))
        bf = M[:, self.idx["battle_frame"]].astype(np.int64)
        self.bf = bf
        self.btn = M[:, [self.idx[f"p{p}_{b}"] for p in (1, 2) for b in BUTTONS]]
        segs = segments(bf)
        d = np.diff(bf)
        seg_id = np.zeros(len(bf), np.int64)
        for i, (a, b) in enumerate(segs):
            seg_id[a:b] = i
        same = seg_id[5:] == seg_id[:-5]
        d5 = (bf[5:] - bf[:-5])[same]
        self.fight = []
        absent = np.zeros(5, np.int64)
        chg = np.zeros((2, 5), np.int64)       # button changes by battle_frame mod 5, per player
        fr_total = fr_absent = 0
        for si, (a, b) in enumerate(segs):
            sb = bf[a:b]
            keep = np.r_[sb[1:] != sb[:-1], True]            # the LAST row of a repeated frame
            rows = a + np.flatnonzero(keep)
            f = bf[rows]
            L = int(f[-1] - f[0] + 1)
            if L < min_seg:
                continue
            row_of = np.full(L, -1, np.int64)
            row_of[f - f[0]] = rows
            present = row_of >= 0
            ar = np.arange(L)
            src_ff = np.maximum.accumulate(np.where(present, ar, -1))
            src_bf = np.minimum.accumulate(np.where(present, ar, L)[::-1])[::-1]
            f0 = int(f[0])
            self.fight.append(dict(seg=si, f0=f0, L=L, row_of=row_of, present=present,
                                   rows_ff=row_of[src_ff], rows_bf=row_of[src_bf]))
            absent += np.bincount((f0 + np.flatnonzero(~present)) % 5, minlength=5)
            fr_total += L
            fr_absent += int((~present).sum())
            kb = self.btn[rows]
            adj = np.flatnonzero(np.diff(f) == 1)
            for pl in (0, 1):
                ch = (kb[adj + 1, pl * 10:pl * 10 + 10] != kb[adj, pl * 10:pl * 10 + 10]).any(1)
                chg[pl] += np.bincount(f[adj + 1][ch] % 5, minlength=5)
        self.stats = dict(
            rows=int(len(bf)), segments=len(segs), fight_segments=len(self.fight),
            repeated_rows=int((d == 0).sum()), skipped_frames=int((d == 2).sum()),
            fight_frames=int(fr_total), fight_frames_absent=int(fr_absent),
            absent_by_bf_mod5=absent.tolist(),
            # the trap itself: pairs of rows 5 apart that are exactly 5 battle frames apart
            naive_row_stride5_is_5_ticks=float((d5 == 5).mean()) if d5.size else float("nan"),
            button_changes_by_bf_mod5_p1=chg[0].tolist(), button_changes_by_bf_mod5_p2=chg[1].tolist())

    def candidates(self, phase: int):
        """-> [(fight index, start frames relative to segment start)] for a phase: every start s
        with battle_frame (f0 + s) = phase mod 5 whose T grid frames s, s+5, ... are ALL observed."""
        out = []
        for fi, F in enumerate(self.fight):
            n = F["L"] - 5 * (T - 1)
            if n <= 0:
                continue
            ok = F["present"][:n].copy()
            for k in range(1, T):
                ok &= F["present"][5 * k:5 * k + n]
            s = np.flatnonzero(ok)
            s = s[(F["f0"] + s) % 5 == phase]
            if s.size:
                out.append((fi, s))
        return out

    def assemble(self, picks) -> dict:
        """picks [(fight index, start)] -> window arrays, parsed by the repo's own `_channels`."""
        W = len(picks)
        rows = np.zeros((W, T), np.int64)
        ff = np.zeros((W, T, 5, 20), np.float32)
        bfl = np.zeros((W, T, 5, 20), np.float32)
        nfill = np.zeros(W, np.int32)
        seg = np.zeros(W, np.int32)
        f_abs = np.zeros(W, np.int64)
        for w, (fi, s) in enumerate(picks):
            F = self.fight[fi]
            g = s + 5 * np.arange(T)
            rows[w] = F["row_of"][g]
            fr = np.minimum(g[:, None] + np.arange(5)[None, :], F["L"] - 1)
            ff[w] = self.btn[F["rows_ff"][fr]]
            bfl[w] = self.btn[F["rows_bf"][fr]]
            nfill[w] = int((~F["present"][fr[:T - 1]]).sum())   # chunk T-1 is never consumed
            seg[w] = F["seg"]
            f_abs[w] = F["f0"] + s
        uniq, inv = np.unique(rows, return_inverse=True)
        inv = inv.reshape(W, T)
        st, pr, ac = _channels(lambda n: self.M[uniq, self.idx[n]], len(uniq), self.slots, self.path)
        return dict(s=st[inv], p=pr[inv][:, :, :, :SLOTS], mv=ac[inv], act=ff, act_bf=bfl,
                    rows=rows, n_filled=nfill, seg=seg, start_bf=f_abs)


def pick_windows(cap: Capture, quotas: dict[int, int], rng, sep: int = 5 * T) -> list:
    """Random non-overlapping windows per phase. `sep` frames apart at least, within a segment,
    across phases too, so the sampled windows of one capture are not slices of each other."""
    taken: dict[int, list[int]] = {}
    out = []
    for phase, q in quotas.items():
        if q <= 0:
            continue
        cands = [(fi, int(s)) for fi, arr in cap.candidates(phase) for s in arr]
        got = 0
        for j in rng.permutation(len(cands)):
            fi, s = cands[j]
            a = cap.fight[fi]["f0"] + s
            if any(abs(a - t) < sep for t in taken.get(fi, ())):
                continue
            taken.setdefault(fi, []).append(a)
            out.append((fi, s, phase))
            got += 1
            if got >= q:
                break
    return out


def _bot_task(a):
    """Pool worker: one capture -> its sampled windows and its statistics."""
    path, tag, quotas, seed = a
    try:
        t0 = time.time()
        cap = Capture(path)
        picks = pick_windows(cap, quotas, np.random.default_rng(seed))
        ph = np.array([p for _, _, p in picks], np.int8)
        w = cap.assemble([(fi, s) for fi, s, _ in picks]) if picks else None
        if w is not None:
            w["phase"] = ph
        cap.stats["sec"] = round(time.time() - t0, 1)
        cap.stats["windows"] = len(picks)
        return tag, w, cap.stats, None
    except Exception as e:                                   # one bad capture must not sink the job
        return tag, None, {}, f"{type(e).__name__}: {e}"


def build_bot(root: Path, tag_glob: str, out: Path, per_task: int, extra_per_task: int,
              extra_for: str, workers: int, limit: int | None, seed: int) -> dict:
    import multiprocessing as mp
    tags = sorted(p.name for p in Path(root).glob(tag_glob) if p.is_dir())
    jobs = []
    for tag in tags:
        files = sorted((Path(root) / tag).glob("out0/*/inputs.csv"))
        if not files:
            continue
        q = {0: per_task}
        if tag.startswith(extra_for):
            q.update({p: extra_per_task for p in PHASES_EXTRA})
        jobs.append((files[0], tag, q, seed + len(jobs)))
    if limit:
        jobs = jobs[:limit]
    print(f"  bot captures: {len(jobs)} of {len(tags)} tags", flush=True)
    cols: dict[str, list] = {}
    task, tag_of, stats, errors = [], [], {}, {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for n, (tag, w, st, err) in enumerate(pool.imap_unordered(_bot_task, jobs)):
            if err or w is None:
                errors[tag] = err or "no windows"
                print(f"  [{n + 1}/{len(jobs)}] {tag}: SKIPPED {err}", flush=True)
                continue
            ti = len(tag_of)
            tag_of.append(tag)
            stats[tag] = st
            for k, v in w.items():
                cols.setdefault(k, []).append(v)
            task.append(np.full(len(w["s"]), ti, np.int32))
            print(f"  [{n + 1}/{len(jobs)}] {tag}: {st['windows']} windows, {st['rows']} rows, "
                  f"{st['sec']}s", flush=True)
    arrs = {k: np.concatenate(v) for k, v in cols.items()}
    arrs["task"] = np.concatenate(task)
    arrs["tags"] = np.array(tag_of)
    np.savez(out, **arrs)
    json.dump(dict(stats=stats, errors=errors), open(str(out) + ".stats.json", "w"), indent=1)
    return dict(n_windows=int(len(arrs["s"])), n_tasks=len(tag_of), errors=errors)


# ---------------------------------------------------------------------------------------------
# the human reference: a memory map of the 29 GB cache, never a load
# ---------------------------------------------------------------------------------------------
def mmap_npz(path) -> dict:
    """Read-only memmaps of the arrays in an UNCOMPRESSED .npz (np.savez, not savez_compressed).
    np.load(mmap_mode=) ignores npz, and ['S'] would read 6.8 GB into RAM."""
    out = {}
    with zipfile.ZipFile(path) as z, open(path, "rb") as fh:
        for info in z.infolist():
            if not info.filename.endswith(".npy"):
                continue
            name = info.filename[:-4]
            if info.compress_type != 0:
                raise ValueError(f"{path}:{info.filename} is compressed; cannot memory-map")
            fh.seek(info.header_offset)
            hdr = fh.read(30)
            if hdr[:4] != b"PK\x03\x04":
                raise ValueError(f"{path}:{info.filename}: bad local header")
            n, m = struct.unpack("<HH", hdr[26:30])
            fh.seek(info.header_offset + 30 + n + m)
            ver = np.lib.format.read_magic(fh)
            if ver == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
            elif ver == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
            else:
                raise ValueError(f"{path}:{info.filename}: npy version {ver}")
            if dtype.hasobject or dtype.kind in "US":
                continue
            out[name] = np.memmap(path, dtype=dtype, mode="r", offset=fh.tell(), shape=shape,
                                  order="F" if fortran else "C")
    return out


def val_episodes(E, seed: int = 0) -> np.ndarray:
    """The trainer's held-out split, verbatim (train_state_dynamics: rng(seed).choice(n_ep,
    max(1, n_ep // 8), replace=False))."""
    n_ep = int(E.max()) + 1
    return np.random.default_rng(seed).choice(n_ep, max(1, n_ep // 8), replace=False)


def human_candidates(arrs: dict, n_cand: int, seed: int) -> dict:
    """Random legal held-out windows from the cache, gathered by index (a few thousand tiny reads)."""
    E = np.asarray(arrs["E"])
    val = val_episodes(E)
    inval = np.zeros(int(E.max()) + 1, bool)
    inval[val] = True
    ok = inval[E]
    for k in range(1, T):
        ok[:len(E) - k] &= (E[k:] == E[:len(E) - k])
    ok[len(E) - (T - 1):] = False
    cand = np.flatnonzero(ok)
    pick = np.sort(np.random.default_rng(seed).choice(cand, min(n_cand, len(cand)), replace=False))
    w = pick[:, None] + np.arange(T)[None, :]
    order = np.random.default_rng(seed + 1).permutation(len(pick))      # random, not sorted, order
    out = dict(s=np.asarray(arrs["S"][w]), p=np.asarray(arrs["P"][w])[:, :, :, :SLOTS],
               act=np.asarray(arrs["A"][w]), mv=np.asarray(arrs["M"][w]), unit=E[pick].astype(np.int64))
    out = {k: v[order] for k, v in out.items()}
    out["n_val_episodes"] = len(val)
    out["n_eligible_windows"] = int(len(cand))
    out["n_val_steps"] = int(inval[E].sum())
    return out


def corpus_sigma(S, cache_path: Path, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Corpus-wide float64 mean/std of S (the trainer's `channel_mean_std`), cached beside the run."""
    from scripts.train_state_dynamics import channel_mean_std
    if cache_path.exists():
        d = np.load(cache_path)
        if str(d["key"]) == key and int(d["n"]) == len(S):
            return d["mean"], d["std"]
    mean, std = channel_mean_std(S)
    np.savez(cache_path, mean=mean, std=std, key=key, n=len(S))
    return mean, std


# ---------------------------------------------------------------------------------------------
# window filter, scoring and statistics
# ---------------------------------------------------------------------------------------------
def window_ok(s: np.ndarray) -> np.ndarray:
    """State-only, the same for both populations. A rise in hp inside the window is a round
    boundary (hp never rises within a round); hp 0 anywhere in the history is a finished round."""
    hp = s[..., CH["hp"]]                                    # [n, T, 2]
    rise = (np.diff(hp, axis=1) > 5e-5).any((1, 2))
    dead = (hp[:, :H] <= 0).any((1, 2))
    return ~rise & ~dead


def run_rollout(model, s, p, act, steps, mode, mv=None, batch=512):
    import torch
    from sokubot.model.state_dynamics import rollout
    out = []
    for i in range(0, len(s), batch):
        sl = slice(i, i + batch)
        m = None if mv is None else torch.as_tensor(mv[sl][:, :H])
        out.append(rollout(model, torch.as_tensor(s[sl][:, :H]), torch.as_tensor(p[sl][:, :H]),
                           torch.as_tensor(act[sl]), steps, m, mode).numpy())
    return np.concatenate(out)


def shift_act(act: np.ndarray, k: int) -> np.ndarray:
    """Button stream moved k ticks: new[i] = old[i + k] (edge-clamped). act [n, T, 5, 20]."""
    n = len(act)
    flat = act.reshape(n, T * 5, 20)
    j = np.clip(np.arange(T * 5) + k, 0, T * 5 - 1)
    return flat[:, j].reshape(n, T, 5, 20)


def score_pop(model, meta, pop: dict, sig_eff: np.ndarray, mode: str, act_key: str = "act") -> dict:
    """Roll the simulator on a population and reduce to per-window arrays (everything a statistic
    or a bootstrap needs, so no later step touches the model)."""
    mv = None
    if model.move_dim:
        raise SystemExit("this gate has no move vocabulary path; the checkpoint under test has move_dim 0")
    pred = run_rollout(model, pop["s"], pop["p"], pop[act_key], max(STEPS), mode, mv)
    if not np.isfinite(pred).all():
        raise SystemExit(f"non-finite rollout output ({(~np.isfinite(pred)).sum()} values); refusing to score")
    tgt = pop["s"][:, H:H + max(STEPS)]                       # [n, 8, 2, C]
    sidx = [h - 1 for h in STEPS]
    fl = [STATE_CHANNELS.index(c) for c in BINARY_FLAGS]
    err = (np.abs(pred - tgt) / sig_eff).mean(2)[:, sidx]     # [n, 4, C]  mean over both players
    pers = (np.abs(pop["s"][:, H - 1][:, None] - tgt) / sig_eff).mean(2)[:, sidx]
    q = pred[:, sidx][..., fl]                                 # [n, 4, 2, F] fed-back probability / 0-1
    last = pop["s"][:, H - 1][..., fl]                         # [n, 2, F]
    return dict(err=err.astype(np.float32), pers=pers.astype(np.float32),
                flag_logit=logit(q).astype(np.float32), flag_tgt=tgt[:, sidx][..., fl],
                flag_last=last, hp_pred=pred[..., CH["hp"]], hp_true=pop["s"][..., CH["hp"]],
                unit=pop["unit"])


def hp_stats(hp_pred, hp_true, idx) -> dict:
    """What a planner optimises: the next chunk's hp LOSS of each player. Correlation and AUC of
    the simulator's predicted loss against the true one, beside two baselines that a planner
    could do without a world model (predict this chunk's loss = the last observed chunk's loss).
    `onset`: only windows with no loss in the last history chunk, otherwise combos already in
    progress carry the AUC."""
    hp = hp_true[idx]
    pr = hp_pred[idx]
    obs, prev = hp[:, H - 1], hp[:, H - 2]
    base = np.maximum(prev - obs, 0.0)                         # [n, 2]
    hor = {"c1": (obs - hp[:, H], obs - pr[:, 0]),
           "c2": (hp[:, H] - hp[:, H + 1], pr[:, 0] - pr[:, 1]),
           "cum2": (obs - hp[:, H + 1], obs - pr[:, 1]),
           "cum4": (obs - hp[:, H + 3], obs - pr[:, 3])}
    out = {}
    for hn, (tr, pd) in hor.items():
        for pl in (0, 1):
            t, p_, b = tr[:, pl], pd[:, pl], base[:, pl]
            ev = t > HP_EVENT
            on = b <= 1e-6
            k = f"hp|p{pl + 1}|{hn}|"
            out[k + "rate"] = float(ev.mean())
            out[k + "mean_true"] = float(t.mean())
            out[k + "mean_pred"] = float(p_.mean())
            out[k + "corr"] = corr(p_, t)
            out[k + "auc"] = auc_score(p_, ev)
            out[k + "corr_base"] = corr(b, t)
            out[k + "auc_base"] = auc_score(b, ev)
            out[k + "onset_n"] = float(on.sum())
            out[k + "onset_rate"] = float(ev[on].mean()) if on.any() else float("nan")
            out[k + "onset_corr"] = corr(p_[on], t[on])
            out[k + "onset_auc"] = auc_score(p_[on], ev[on])
        at, ap, ab = tr[:, 1] - tr[:, 0], pd[:, 1] - pd[:, 0], base[:, 1] - base[:, 0]
        on = (base[:, 0] <= 1e-6) & (base[:, 1] <= 1e-6)
        k = f"hp|adv|{hn}|"
        out[k + "corr"] = corr(ap, at)
        out[k + "corr_base"] = corr(ab, at)
        out[k + "onset_corr"] = corr(ap[on], at[on])
    return out


def pop_stats(P: dict, idx: np.ndarray, deep: bool = True) -> dict:
    out = {}
    e = P["err"][idx].mean(0)
    q = P["pers"][idx].mean(0)
    for si, h in enumerate(STEPS):
        for c, ch in enumerate(STATE_CHANNELS):
            out[f"err|{h}|{ch}"] = float(e[si, c])
            out[f"pers|{h}|{ch}"] = float(q[si, c])
    if deep:
        lg, tg = P["flag_logit"][idx], P["flag_tgt"][idx]
        for si, h in enumerate(STEPS):
            for fi, ch in enumerate(BINARY_FLAGS):
                out[f"auc|{h}|{ch}"] = auc_score(lg[:, si, :, fi], tg[:, si, :, fi])
                out[f"true_rate|{h}|{ch}"] = float(tg[:, si, :, fi].mean())
                out[f"pred_rate|{h}|{ch}"] = float((1 / (1 + np.exp(-lg[:, si, :, fi]))).mean())
                # copy-the-last-observed-flag baseline: what AUC does standing still already have?
                out[f"aucp|{h}|{ch}"] = auc_score(
                    np.broadcast_to(P["flag_last"][idx][:, :, fi], tg[:, si, :, fi].shape),
                    tg[:, si, :, fi])
        out.update(hp_stats(P["hp_pred"], P["hp_true"], idx))
    return out


def bootstrap(P: dict, B: int, seed: int, deep: bool = True) -> dict:
    """Resample UNITS (tasks for the bot, replays for the human), never windows.
    -> {stat: array(B + 1)}, element 0 the point estimate. Arrays are kept so that a ratio between
    two independent populations can be bootstrapped pairwise."""
    unit = P["unit"]
    uu, inv = np.unique(unit, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uu))]
    rng = np.random.default_rng(seed)
    runs = [pop_stats(P, np.arange(len(unit)), deep)]
    for _ in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        runs.append(pop_stats(P, np.concatenate([groups[i] for i in pick]), deep))
    return {k: np.array([r[k] for r in runs]) for k in runs[0]}


def sub(P: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in P.items()}


def ci(a: np.ndarray) -> tuple[float, float, float]:
    x = a[1:]
    x = x[np.isfinite(x)]
    if x.size < 10:
        return float(a[0]), float("nan"), float("nan")
    return float(a[0]), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def ratio_ci(bot: np.ndarray, hum: np.ndarray) -> tuple[float, float, float]:
    with np.errstate(all="ignore"):
        r = bot / np.where(hum == 0, np.nan, hum)
    return ci(r)


# ---------------------------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------------------------
def input_check(pb: dict, ph: dict, ch_mean, sig) -> dict:
    """Bot vs human inputs, channel by channel, in corpus sigmas. A difference here that the
    simulator never saw in training would otherwise be read as dynamics error."""
    C = len(STATE_CHANNELS)
    xb, xh = pb["s"].reshape(-1, C), ph["s"].reshape(-1, C)
    rows = []
    for i, ch in enumerate(STATE_CHANNELS):
        sg = max(float(sig[i]), 1e-9)
        r = dict(channel=ch,
                 bot_mean_z=float((xb[:, i].mean() - ch_mean[i]) / sg),
                 hum_mean_z=float((xh[:, i].mean() - ch_mean[i]) / sg),
                 bot_std_z=float(xb[:, i].std() / sg), hum_std_z=float(xh[:, i].std() / sg),
                 bot_zero=float((xb[:, i] == 0).mean()), hum_zero=float((xh[:, i] == 0).mean()),
                 bot_max_abs=float(np.abs(xb[:, i]).max()), hum_max_abs=float(np.abs(xh[:, i]).max()))
        r["flag"] = bool(abs(r["bot_mean_z"] - r["hum_mean_z"]) > 0.25
                         or not (0.67 <= (r["bot_std_z"] + 1e-9) / (r["hum_std_z"] + 1e-9) <= 1.5)
                         or abs(r["bot_zero"] - r["hum_zero"]) > 0.15)
        rows.append(r)
    prj = []
    from sokubot.data.state import PROJ_FEATURES
    for j, f in enumerate(PROJ_FEATURES):
        a, b = pb["p"][..., j].ravel(), ph["p"][..., j].ravel()
        prj.append(dict(feature=f, bot_mean=float(a.mean()), hum_mean=float(b.mean()),
                        bot_std=float(a.std()), hum_std=float(b.std()),
                        bot_zero=float((a == 0).mean()), hum_zero=float((b == 0).mean())))
    return dict(channels=rows, proj=prj)


def shift_scan(model, pops: dict, sig_eff, n: int, shifts=(-2, -1, 0, 1, 2)) -> dict:
    """Step-1 error of the kinematic channels as the button stream is moved by k ticks. If the
    minimum is not at 0 for a population its button/state alignment differs from the training
    convention, and a gate failure there would be an alignment artefact, not the simulator."""
    kin = [STATE_CHANNELS.index(c) for c in KIN6]
    out = {}
    for name, pop in pops.items():
        m = min(n, len(pop["s"]))
        res = {}
        for k in shifts:
            pred = run_rollout(model, pop["s"][:m], pop["p"][:m], shift_act(pop["act"][:m], k), 1, "sigmoid")
            e = (np.abs(pred[:, 0] - pop["s"][:m, H]) / sig_eff).mean(1)       # [m, C]
            res[str(k)] = dict(kin6=float(e[:, kin].mean()),
                               **{c: float(e[:, STATE_CHANNELS.index(c)].mean()) for c in KIN6})
        out[name] = dict(n=int(m), by_shift=res)
    return out


# ---------------------------------------------------------------------------------------------
# checks that must hold before a number is trusted
# ---------------------------------------------------------------------------------------------
def grid_vs_stride_parity(paths, sidecar_is_inputs: bool = True) -> dict:
    """On HUMAN captures, with the production reader as the oracle: the battle_frame grid must
    reproduce the corpus convention (rows 0, 5, 10, ...; chunk d = buttons of rows 5d..5d+4)."""
    from scripts.train_state_dynamics import read_actions
    from sokubot.data.state import read_state
    res = dict(files=0, stride_steps=0, stride_steps_5_ticks=0, stride_windows=0,
               stride_windows_all_5_ticks=0, grid_windows=0,
               grid_windows_on_stride=0, states_equal=0, proj_equal=0, actions_equal=0)
    for p in paths:
        st, pr, mv, valid = read_state(Path(p))
        btn = read_actions(Path(p))
        cap = Capture(p, min_seg=1)
        n = len(st) // 5
        d = cap.bf[5 * np.arange(n)][1:] - cap.bf[5 * np.arange(n)][:-1]
        res["files"] += 1
        res["stride_steps"] += int(d.size)
        res["stride_steps_5_ticks"] += int((d == 5).sum())
        # the corpus' own 16-step windows (stride sequence, same file): all 15 steps exactly 5 ticks?
        good = (d == 5).astype(np.int64)
        run = np.convolve(good, np.ones(T - 1, np.int64), "valid") if len(good) >= T - 1 else np.array([])
        res["stride_windows"] += int(run.size)
        res["stride_windows_all_5_ticks"] += int((run == T - 1).sum())
        picks = [(fi, int(x)) for ph in range(5) for fi, arr in cap.candidates(ph) for x in arr[::3]]
        if not picks:
            continue
        w = cap.assemble(picks)
        for i in range(len(picks)):
            r = w["rows"][i]
            if r[0] % 5 != 0:                 # not a position the row-stride convention would visit
                continue
            res["grid_windows"] += 1
            if not np.array_equal(r, r[0] + 5 * np.arange(T)):
                continue                      # a repeated/skipped frame inside the span: they differ
            res["grid_windows_on_stride"] += 1
            res["states_equal"] += int(np.array_equal(w["s"][i], st[r]))
            res["proj_equal"] += int(np.array_equal(w["p"][i], pr[r][:, :, :SLOTS]))
            chunks = np.stack([btn[x:x + 5] for x in r[:-1]])     # chunk T-1 is never consumed
            res["actions_equal"] += int(np.array_equal(w["act"][i][:-1], chunks))
    return res


def check_cache(cache: Path, corpus: Path, k: int = 3, skip_signature: bool = False) -> dict:
    """The cache is the corpus the checkpoint was trained on, and the memmap reads it right."""
    from scripts.train_state_dynamics import corpus_signature, load_sequences
    out = {}
    key = str(np.load(cache)["key"])
    out["cache_key"] = key
    if not skip_signature:
        sig = corpus_signature(Path(corpus))
        out["corpus_signature"] = sig
        out["key_matches_corpus"] = key == f"0_8_5__{sig}"
        if not out["key_matches_corpus"]:
            raise SystemExit(f"cache key {key!r} does not describe {corpus} ({sig}); refusing")
    arrs = mmap_npz(cache)
    ref = np.load(cache)["E"]
    out["memmap_E_equals_np_load"] = bool(np.array_equal(np.asarray(arrs["E"]), ref))
    out["n_steps"] = int(len(ref))
    out["n_episodes"] = int(ref.max()) + 1
    out["shapes"] = {k_: list(v.shape) for k_, v in arrs.items()}
    if not out["memmap_E_equals_np_load"]:
        raise SystemExit("memory map disagrees with np.load on E; refusing")
    # first k replays through the PRODUCTION loader against the cache's first rows
    S, P, A, E, M = load_sequences(Path(corpus), k, SLOTS, 5)
    n = len(S)
    out["first_replays"] = k
    out["first_rows"] = int(n)
    out["cache_first_rows_equal_production_parse"] = dict(
        S=bool(np.array_equal(S, arrs["S"][:n])), P=bool(np.array_equal(P, arrs["P"][:n])),
        A=bool(np.array_equal(A, arrs["A"][:n])), E=bool(np.array_equal(E, arrs["E"][:n])),
        M=bool(np.array_equal(M, arrs["M"][:n])))
    return out


# ---------------------------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------------------------
def task_fields(tag: str) -> dict:
    m = re.match(r"^(?P<pol>[a-z0-9]+)-(?P<dec>D[0-9a-z]+)-t(?P<seed>\d+)_L3_c(?P<ch>\d+)$", tag)
    return m.groupdict() if m else dict(pol="?", dec="?", seed="?", ch="?")


def evaluate(a, log) -> dict:
    import torch
    from sokubot.model.state_dynamics import load_sim
    torch.set_num_threads(a.threads)
    out_dir = Path(a.out)
    model, meta = load_sim(a.sim, "cpu")
    assert int(meta["history"]) == H and int(meta["ticks"]) == 5 and int(meta["slots"]) == SLOTS, meta
    log(f"sim {a.sim}: history {meta['history']} ticks {meta['ticks']} move_dim {model.move_dim} "
        f"hold {[STATE_CHANNELS[i] for i in model.hold]}")
    d = np.load(out_dir / "corpus_sigma.npz")
    ch_mean, sig = d["mean"], d["std"].clip(1e-6)
    dead = [STATE_CHANNELS[i] for i in range(len(sig)) if d["std"][i] < 1e-6]
    sig_eff = np.where(d["std"] < 1e-6, np.inf, sig)           # a dead channel scores 0, listed apart
    hum = dict(np.load(out_dir / "human_windows.npz"))
    bot = dict(np.load(out_dir / "bot_windows.npz"))
    tags = [str(t) for t in bot["tags"]]
    tf = [task_fields(t) for t in tags]
    bot["unit"] = bot["task"].astype(np.int64)
    shift = int(a.bot_shift)
    if shift:
        bot["act"], bot["act_bf"] = shift_act(bot["act"], shift), shift_act(bot["act_bf"], shift)
        log(f"NOTE: bot buttons shifted by {shift} ticks for the main run (--bot-shift)")

    # one filter for both
    hum_keep = window_ok(hum["s"])
    bot_keep = window_ok(bot["s"])
    res = dict(sigma_dead_channels=dead, human_filter=dict(
        windows_before=int(len(hum_keep)), kept=int(hum_keep.sum())),
        bot_filter=dict(windows_before=int(len(bot_keep)), kept=int(bot_keep.sum())))
    nh = min(a.human_windows, int(hum_keep.sum()))
    hsel = np.flatnonzero(hum_keep)[:nh]                       # windows are in random order already
    H_ = {k: hum[k][hsel] for k in ("s", "p", "act", "mv", "unit")}
    res["human"] = dict(windows=int(nh), replays=int(len(np.unique(H_["unit"]))),
                        val_episodes=int(hum["n_val_episodes"]),
                        eligible_windows=int(hum["n_eligible_windows"]))

    phase = bot["phase"]
    bk = bot_keep & (phase == 0)
    pol = np.array([t["pol"] for t in tf])[bot["task"]]
    dec = np.array([t["dec"] for t in tf])[bot["task"]]
    chr_ = np.array([t["ch"] for t in tf])[bot["task"]]

    def bpop(mask):
        return {k: bot[k][mask] for k in ("s", "p", "act", "act_bf", "mv", "unit")}

    pops = {
        "ppos0": bk & (pol == "ppos0"),
        "ppos0-D1": bk & (pol == "ppos0") & (dec == "D1"),
        "ppos0-D0": bk & (pol == "ppos0") & (dec == "D0"),
        "ppos0-D2": bk & (pol == "ppos0") & (dec == "D2"),
        "ppos0-c4": bk & (pol == "ppos0") & (chr_ == "4"),
        "ppos0-c7": bk & (pol == "ppos0") & (chr_ == "7"),
        "ppos0-c17": bk & (pol == "ppos0") & (chr_ == "17"),
        "allbots": bk,
        "ppos0-ph2": bot_keep & (pol == "ppos0") & (phase == 2),
        "ppos0-ph3": bot_keep & (pol == "ppos0") & (phase == 3),
        "ppos0-ph4": bot_keep & (pol == "ppos0") & (phase == 4),
    }
    res["bot"] = {k: dict(windows=int(m.sum()), tasks=int(len(np.unique(bot["task"][m]))),
                          rounds=int(len(np.unique(bot["task"][m].astype(np.int64) * 10000 + bot["seg"][m]))),
                          filled_tick_frac=float(bot["n_filled"][m].mean() / (5 * (T - 1))) if m.any() else None)
                  for k, m in pops.items()}

    # --- input distribution, bot vs human ---------------------------------------------------
    res["input_check"] = input_check(bpop(pops["ppos0"]), H_, ch_mean, sig)
    log("input check done: flagged channels " + str(
        [r["channel"] for r in res["input_check"]["channels"] if r["flag"]]))

    # --- alignment: where is the step-1 minimum as the buttons are shifted? -----------------
    sp = bpop(pops["ppos0"])
    res["shift_scan"] = shift_scan(model, {"human": H_, "ppos0": sp}, sig_eff, a.shift_windows)
    for nm, v in res["shift_scan"].items():
        log(f"shift scan {nm}: " + " ".join(f"{k}:{x['kin6']:.4f}" for k, x in v["by_shift"].items()))

    # --- scoring ---------------------------------------------------------------------------
    boot: dict[str, dict] = {}
    res["rollouts"] = {}
    for mode in ("sigmoid", "hard"):
        t0 = time.time()
        Ph = score_pop(model, meta, H_, sig_eff, mode)
        boot[f"{mode}|human"] = bootstrap(Ph, a.boot, 11)
        for name, m in pops.items():
            if (mode == "hard" and name not in ("ppos0", "allbots")) or not m.any():
                continue
            pp = bpop(m)
            Pb = score_pop(model, meta, pp, sig_eff, mode)
            boot[f"{mode}|{name}"] = bootstrap(Pb, a.boot, 12 + len(boot), deep=True)
            if mode == "sigmoid" and name == "ppos0":
                # fill sensitivity: the same windows, the unobserved tick back-filled
                Pbf = score_pop(model, meta, pp, sig_eff, mode, act_key="act_bf")
                res["fill_sensitivity"] = {
                    ch: dict(ffill=float(Pb["err"][:, 0, STATE_CHANNELS.index(ch)].mean()),
                             bfill=float(Pbf["err"][:, 0, STATE_CHANNELS.index(ch)].mean()))
                    for ch in ("hp", "dx", "dy", "x", "y", "vx", "vy", "hitstop", "untech")}
        res["rollouts"][mode] = f"{time.time() - t0:.0f}s"
        log(f"{mode}: scored")
    res["boot"] = {k: {s: v.tolist() for s, v in d.items()} for k, d in boot.items()}
    return res


def report(res: dict, log) -> dict:
    """Print the tables and apply the gate. Returns the gate summary."""
    B = {k: {s: np.array(v) for s, v in d.items()} for k, d in res["boot"].items()}
    gate = {}
    for mode in ("sigmoid", "hard"):
        for bp in ("ppos0", "ppos0-D1", "allbots"):
            if f"{mode}|{bp}" not in B:
                continue
            cells = {}
            for ch in GATE_CHANNELS:
                for h in GATE_STEPS:
                    k = f"err|{h}|{ch}"
                    r = ratio_ci(B[f"{mode}|{bp}"][k], B[f"{mode}|human"][k])
                    with np.errstate(all="ignore"):
                        rp = ratio_ci(B[f"{mode}|{bp}"][k] / B[f"{mode}|{bp}"][f"pers|{h}|{ch}"],
                                      B[f"{mode}|human"][k] / B[f"{mode}|human"][f"pers|{h}|{ch}"])
                    status = ("FAIL" if r[0] > GATE_RATIO and r[1] > 1.0
                              else "BORDERLINE" if r[0] > GATE_RATIO else "pass")
                    cells[f"{ch}|{h}"] = dict(bot=float(B[f"{mode}|{bp}"][k][0]),
                                              human=float(B[f"{mode}|human"][k][0]),
                                              ratio=r, status=status, skill_ratio=rp)
            gate[f"{mode}|{bp}"] = cells
    res["gate"] = gate
    return gate


# ---------------------------------------------------------------------------------------------
# does the simulator USE the buttons? (what a planner needs, and a factual-action gate cannot show)
# ---------------------------------------------------------------------------------------------
ABL_KINDS = ("real", "p1_rand", "p1_zero", "p2_rand")
ABL_STEPS = (1, 2, 4)


def load_two(a):
    """Model, effective sigma, and the two primary populations (human reference; the bot's ppos0
    phase-0 windows) after the shared window filter -- the same selection `evaluate` makes."""
    import torch
    from sokubot.model.state_dynamics import load_sim
    torch.set_num_threads(a.threads)
    out_dir = Path(a.out)
    model, meta = load_sim(a.sim, "cpu")
    d = np.load(out_dir / "corpus_sigma.npz")
    sig_eff = np.where(d["std"] < 1e-6, np.inf, d["std"].clip(1e-6))
    hum = dict(np.load(out_dir / "human_windows.npz"))
    bot = dict(np.load(out_dir / "bot_windows.npz"))
    hk = window_ok(hum["s"])
    nh = min(a.human_windows, int(hk.sum()))
    hsel = np.flatnonzero(hk)[:nh]
    H_ = {k: hum[k][hsel] for k in ("s", "p", "act", "mv", "unit")}
    f = [task_fields(str(t)) for t in bot["tags"]]
    pol = np.array([x["pol"] for x in f])[bot["task"]]
    chr_ = np.array([x["ch"] for x in f])[bot["task"]]
    bm = window_ok(bot["s"]) & (bot["phase"] == 0) & (pol == "ppos0")
    P_ = {k: bot[k][bm] for k in ("s", "p", "act", "mv")}
    P_["unit"] = bot["task"][bm].astype(np.int64)
    return model, sig_eff, H_, P_, chr_[bm]


def byplayer(a, log) -> dict:
    """Where does the sigma error sit? Per player slot, on the gate channels, for the human
    reference and for the bot windows (P1 = the bot, Cirno; P2 = the COM), and the bot's windows
    split by the COM's character (c4 Patchouli, c7 Yuyuko, c17 Meiling). The main table averages the
    two players, so a failure that belongs to one of them (Cirno's flight, say) is hidden in it."""
    model, sig_eff, H_, P_, opp = load_two(a)
    gi = [STATE_CHANNELS.index(c) for c in GATE_CHANNELS]
    out = dict(steps=list(GATE_STEPS), channels=list(GATE_CHANNELS), rows={})
    for name, pop, oc in (("human", H_, None), ("ppos0", P_, opp)):
        pred = run_rollout(model, pop["s"], pop["p"], pop["act"], 4, "sigmoid")
        e = (np.abs(pred - pop["s"][:, H:H + 4]) / sig_eff)[:, [0, 1, 3]][..., gi]   # [n, 3, 2, ch]
        uu, inv = np.unique(pop["unit"], return_inverse=True)
        groups = [np.flatnonzero(inv == i) for i in range(len(uu))]
        rng = np.random.default_rng(9)
        picks = [np.arange(len(e))] + [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
                                       for _ in range(a.boot)]
        subsets = {"all": np.ones(len(e), bool)}
        if oc is not None:
            subsets.update({f"opp_c{c}": oc == c for c in ("4", "7", "17")})
        for sn, m in subsets.items():
            for pl in (0, 1):
                arr = np.array([e[ix[m[ix]]][:, :, pl].mean(0) for ix in picks])      # [B+1, 3, ch]
                out["rows"][f"{name}|{sn}|P{pl + 1}"] = dict(
                    windows=int(m.sum()), units=int(len(np.unique(pop["unit"][m]))),
                    err=[[ci(arr[:, si, c]) for c in range(len(gi))] for si in range(3)])
        log(f"byplayer {name}")
    return out


def show_byplayer(path: Path) -> None:
    res = json.load(open(path))
    print("\n=== sigma error PER PLAYER SLOT (gate channels; flags sigmoid) [95% CI over tasks/replays] ===")
    for key, row in res["rows"].items():
        print(f"-- {key}: {row['windows']} windows / {row['units']} units")
        for ci_, ch in enumerate(res["channels"]):
            print(f"     {ch:<11}" + "  ".join(
                f"step {h}: {row['err'][si][ci_][0]:.3f} [{row['err'][si][ci_][1]:.3f},{row['err'][si][ci_][2]:.3f}]"
                for si, h in enumerate(res["steps"])))


def ablate(a, log) -> dict:
    """Counterfactual sensitivity. The gate above feeds the REAL buttons, so it cannot tell a
    simulator that responds to buttons from one that has learned the autonomous dynamics and
    ignores them -- and a planner that queries buttons the bot did not press needs the former.
    From the last history state on (chunks H-1 .. T-1, the ones the rollout consumes as 'what the
    players do next'), replace one player's buttons by another window's (`rand`), or by none
    (`zero`). There is no ground truth for those futures, so two numbers: the error against the
    factual outcome (it should RISE when the factual buttons are removed, if the buttons carry
    information the simulator reads) and the simulator's own response, |pred(cf) - pred(real)| in
    sigmas. A response near the factual error, with no rise in error, means the buttons are
    mostly ignored."""
    model, sig_eff, H_, P_, _ = load_two(a)
    gi = [STATE_CHANNELS.index(c) for c in GATE_CHANNELS]
    sidx = [h - 1 for h in ABL_STEPS]
    res = dict(steps=list(ABL_STEPS), channels=list(GATE_CHANNELS), pops={})
    for name, pop in (("human", H_), ("ppos0", P_)):
        n = len(pop["s"])
        perm = np.random.default_rng(5).permutation(n)
        tgt = pop["s"][:, H:H + 4]
        preds = {}
        for kind in ABL_KINDS:
            act = pop["act"].copy()
            fut = slice(H - 1, T)
            if kind == "p1_rand":
                act[:, fut, :, :10] = pop["act"][perm][:, fut, :, :10]
            elif kind == "p1_zero":
                act[:, fut, :, :10] = 0.0
            elif kind == "p2_rand":
                act[:, fut, :, 10:] = pop["act"][perm][:, fut, :, 10:]
            preds[kind] = run_rollout(model, pop["s"], pop["p"], act, 4, "sigmoid")
            log(f"ablate {name} {kind}")
        err = {k: (np.abs(v - tgt) / sig_eff).mean(2)[:, sidx][..., gi] for k, v in preds.items()}
        resp = {k: (np.abs(preds[k] - preds["real"]) / sig_eff).mean(2)[:, sidx][..., gi] for k in ABL_KINDS}
        hp = {k: v[..., CH["hp"]] for k, v in preds.items()}
        uu, inv = np.unique(pop["unit"], return_inverse=True)
        groups = [np.flatnonzero(inv == i) for i in range(len(uu))]
        rng = np.random.default_rng(3)
        picks = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
                 for _ in range(a.boot)]
        rows = {}
        for kind in ABL_KINDS[1:]:
            ratio = np.array([err[kind][ix].mean(0) / np.maximum(err["real"][ix].mean(0), 1e-12)
                              for ix in [np.arange(n)] + picks])                    # [B+1, steps, ch]
            r = np.array([resp[kind][ix].mean(0) for ix in [np.arange(n)] + picks])
            rows[kind] = dict(
                err_ratio=[[ci(ratio[:, si, ci_]) for ci_ in range(len(gi))] for si in range(len(sidx))],
                response=[[ci(r[:, si, ci_]) for ci_ in range(len(gi))] for si in range(len(sidx))],
                real_err=err["real"].mean(0).tolist(),
                # what the hp channel does: mean predicted hp LOSS of each player in the first chunk
                hp_loss_c1=[float((pop["s"][:, H - 1, :, CH["hp"]] - hp[kind][:, 0]).mean(0)[pl]) for pl in (0, 1)])
        rows["real"] = dict(hp_loss_c1=[float((pop["s"][:, H - 1, :, CH["hp"]] - hp["real"][:, 0]).mean(0)[pl])
                                        for pl in (0, 1)],
                            true_hp_loss_c1=[float((pop["s"][:, H - 1, :, CH["hp"]] - pop["s"][:, H, :, CH["hp"]]).mean(0)[pl])
                                             for pl in (0, 1)])
        res["pops"][name] = dict(windows=int(n), units=int(len(uu)), rows=rows)
    return res


def show_ablate(path: Path) -> None:
    res = json.load(open(path))
    print("\n=== ACTION SENSITIVITY (counterfactual buttons from the last history state on) ===")
    print("err ratio = error vs the FACTUAL outcome with buttons replaced / with the real ones (>1: the sim reads the buttons)")
    print("response = |pred(cf) - pred(real)| in sigmas.  [95% CI over tasks/replays]")
    for name, pop in res["pops"].items():
        print(f"-- {name}: {pop['windows']} windows / {pop['units']} units; hp loss c1 (p1,p2): real-action pred "
              f"{pop['rows']['real']['hp_loss_c1']}, truth {pop['rows']['real']['true_hp_loss_c1']}")
        for kind in ABL_KINDS[1:]:
            row = pop["rows"][kind]
            print(f"   {kind}: predicted hp loss c1 (p1,p2) {[round(x, 5) for x in row['hp_loss_c1']]}")
            for ci_, ch in enumerate(res["channels"]):
                print(f"     {ch:<11}" + "  ".join(
                    f"step {h}: ratio {row['err_ratio'][si][ci_][0]:.2f} [{row['err_ratio'][si][ci_][1]:.2f},"
                    f"{row['err_ratio'][si][ci_][2]:.2f}] resp {row['response'][si][ci_][0]:.3f}"
                    for si, h in enumerate(res["steps"])))


# ---------------------------------------------------------------------------------------------
# reading a result.json
# ---------------------------------------------------------------------------------------------
def _f(x, n=3):
    return "  nan" if x is None or not np.isfinite(x) else f"{x:.{n}f}"


def _cell(arr, n=3):
    v, lo, hi = ci(np.asarray(arr))
    return f"{_f(v, n)} [{_f(lo, n)},{_f(hi, n)}]"


def show(path: Path) -> None:
    res = json.load(open(path))
    B = {k: {s: np.array(v) for s, v in d.items()} for k, d in res["boot"].items()}
    print("DENOMINATORS")
    print(" human:", res["human"], "| filter", res["human_filter"])
    print(" bot filter:", res["bot_filter"])
    for k, v in res["bot"].items():
        print(f"  {k:<11} windows {v['windows']:>6} tasks {v['tasks']:>4} rounds {v['rounds']:>5} "
              f"filled-tick frac {_f(v['filled_tick_frac'])}")
    print("dead channels (sigma ~ 0, not scored):", res["sigma_dead_channels"])
    show_ch = ("hp", "dx", "dy", "x", "y", "vx", "vy", "airborne", "guarding", "hitstop", "untech",
               "hit_count", "combo_hits", "combo_damage", "action_frame", "spirit", "hitboxes",
               "hurtboxes", "knockdown", "crushed", "wrongblock")
    for mode in ("sigmoid", "hard"):
        for bp in ("ppos0", "allbots"):
            if f"{mode}|{bp}" not in B:
                continue
            b, h = B[f"{mode}|{bp}"], B[f"{mode}|human"]
            print(f"\n=== sigma error, flags {mode}: {bp} vs human (mean|err| per sigma [95% CI over tasks/replays]) ===")
            print(f"{'channel':<14}{'step':>4}  {'bot':<22}{'human':<22}{'ratio':<22}{'sim/persist ratio':<22}status")
            for ch in show_ch:
                for hh in (1, 2, 4, 8):
                    k = f"err|{hh}|{ch}"
                    r = ratio_ci(b[k], h[k])
                    with np.errstate(all="ignore"):
                        rp = ratio_ci(b[k] / b[f"pers|{hh}|{ch}"], h[k] / h[f"pers|{hh}|{ch}"])
                    st = ""
                    if ch in GATE_CHANNELS and hh in GATE_STEPS:
                        st = ("FAIL" if r[0] > GATE_RATIO and r[1] > 1.0
                              else "BORDERLINE" if r[0] > GATE_RATIO else "pass")
                    print(f"{ch:<14}{hh:>4}  {_cell(b[k]):<22}{_cell(h[k]):<22}"
                          f"{_f(r[0], 2)} [{_f(r[1], 2)},{_f(r[2], 2)}]   "
                          f"{_f(rp[0], 2)} [{_f(rp[1], 2)},{_f(rp[2], 2)}]   {st}")
        print(f"\n=== flag AUC, flags {mode} (copy-last baseline in brackets), ppos0 vs human ===")
        if f"{mode}|ppos0" in B:
            b, h = B[f"{mode}|ppos0"], B[f"{mode}|human"]
            for ch in BINARY_FLAGS:
                for hh in (1, 2, 4, 8):
                    k = f"auc|{hh}|{ch}"
                    d_ = b[k] - h[k]
                    print(f"{ch:<12}{hh:>3}  bot {_cell(b[k])} (copy {_f(b[f'aucp|{hh}|{ch}'][0])}, "
                          f"pos-rate {_f(b[f'true_rate|{hh}|{ch}'][0], 4)})  human {_cell(h[k])} "
                          f"(copy {_f(h[f'aucp|{hh}|{ch}'][0])}, pos-rate {_f(h[f'true_rate|{hh}|{ch}'][0], 4)})  "
                          f"diff {_cell(d_)}")
    print("\n=== HP LOSS the planner would optimise (flags sigmoid) ===")
    for bp in ("ppos0", "allbots"):
        if f"sigmoid|{bp}" not in B:
            continue
        b, h = B[f"sigmoid|{bp}"], B["sigmoid|human"]
        print(f"-- {bp} vs human; corr / AUC(loss > {HP_EVENT}) of sim, then of 'last chunk's loss' baseline; onset = no loss in last history chunk")
        for pl in ("p1", "p2"):
            for hn in ("c1", "c2", "cum2", "cum4"):
                k = f"hp|{pl}|{hn}|"
                for nm, src in (("bot", b), ("hum", h)):
                    print(f" {pl} {hn:<5}{nm}: event-rate {_f(src[k + 'rate'][0], 4)} mean true/pred loss "
                          f"{_f(src[k + 'mean_true'][0], 4)}/{_f(src[k + 'mean_pred'][0], 4)} | corr {_cell(src[k + 'corr'])} "
                          f"AUC {_cell(src[k + 'auc'])} | base corr {_f(src[k + 'corr_base'][0])} base AUC {_f(src[k + 'auc_base'][0])} "
                          f"| onset n {src[k + 'onset_n'][0]:.0f} rate {_f(src[k + 'onset_rate'][0], 4)} corr {_cell(src[k + 'onset_corr'])} AUC {_cell(src[k + 'onset_auc'])}")
        for hn in ("c1", "c2", "cum2", "cum4"):
            k = f"hp|adv|{hn}|"
            print(f" adv {hn:<5}bot corr {_cell(b[k + 'corr'])} (base {_f(b[k + 'corr_base'][0])}, onset {_cell(b[k + 'onset_corr'])})"
                  f" | human corr {_cell(h[k + 'corr'])} (base {_f(h[k + 'corr_base'][0])}, onset {_cell(h[k + 'onset_corr'])})")
    print("\n=== sub-populations: ratio bot/human of sigma error (sigmoid), steps 1/2/4 ===")
    h = B["sigmoid|human"]
    for name in ("ppos0-D0", "ppos0-D1", "ppos0-D2", "ppos0-c4", "ppos0-c7", "ppos0-c17",
                 "ppos0-ph2", "ppos0-ph3", "ppos0-ph4"):
        if f"sigmoid|{name}" not in B:
            continue
        b = B[f"sigmoid|{name}"]
        print(f"-- {name}: {res['bot'][name]['windows']} windows / {res['bot'][name]['tasks']} tasks")
        for ch in GATE_CHANNELS:
            print(f"   {ch:<12}" + "  ".join(
                f"{hh}: {_f(ratio_ci(b[f'err|{hh}|{ch}'], h[f'err|{hh}|{ch}'])[0], 2)}" for hh in GATE_STEPS))
    print("\n=== alignment: step-1 kinematic error vs button shift (ticks) ===")
    for nm, v in res["shift_scan"].items():
        best = min(v["by_shift"], key=lambda k: v["by_shift"][k]["kin6"])
        print(f" {nm} (n={v['n']}): " + "  ".join(f"{k}:{x['kin6']:.4f}" for k, x in v["by_shift"].items()) + f"   argmin {best}")
    print("\n=== unobserved-tick fill (step-1 error, ppos0): forward-fill vs back-fill ===")
    for ch, v in res.get("fill_sensitivity", {}).items():
        print(f" {ch:<10} ffill {v['ffill']:.4f} bfill {v['bfill']:.4f}")
    print("\n=== input check: channels flagged (bot vs human windows, corpus sigma) ===")
    for r in res["input_check"]["channels"]:
        if r["flag"]:
            print(f" {r['channel']:<14} mean z bot {r['bot_mean_z']:+.2f} hum {r['hum_mean_z']:+.2f} | std z "
                  f"{r['bot_std_z']:.2f}/{r['hum_std_z']:.2f} | zero {r['bot_zero']:.2f}/{r['hum_zero']:.2f}")
    for r in res["input_check"]["proj"]:
        print(f" proj {r['feature']:<8} mean {r['bot_mean']:+.3f}/{r['hum_mean']:+.3f} std {r['bot_std']:.3f}/{r['hum_std']:.3f} "
              f"zero {r['bot_zero']:.3f}/{r['hum_zero']:.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run", help="checks, human windows, bot windows, evaluation (stages)")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--cache", type=Path, required=True)
    r.add_argument("--corpus", type=Path, required=True)
    r.add_argument("--sim", type=Path, required=True)
    r.add_argument("--captures-root", type=Path, required=True)
    r.add_argument("--tags", default="*")
    r.add_argument("--stages", default="checks,human,bots,eval")
    r.add_argument("--human-windows", type=int, default=2048)
    r.add_argument("--per-task", type=int, default=64)
    r.add_argument("--extra-per-task", type=int, default=16)
    r.add_argument("--extra-for", default="ppos0")
    r.add_argument("--limit-captures", type=int, default=None)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--boot", type=int, default=200)
    r.add_argument("--shift-windows", type=int, default=512)
    r.add_argument("--bot-shift", type=int, default=0)
    r.add_argument("--parity-files", type=int, default=12)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--skip-signature", action="store_true")
    sp.add_parser("selftest", help="synthetic checks, no data needed")
    sh = sp.add_parser("show", help="print the tables of a result.json")
    sh.add_argument("result", type=Path)
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "show":
        show(a.result)
        if (a.result.parent / "ablate.json").exists():
            show_ablate(a.result.parent / "ablate.json")
        if (a.result.parent / "byplayer.json").exists():
            show_byplayer(a.result.parent / "byplayer.json")
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    logf = open(a.out / "run.log", "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    stages = a.stages.split(",")
    if "checks" in stages:
        log("stage checks")
        chk = check_cache(a.cache, a.corpus, skip_signature=a.skip_signature)
        from scripts.train_state_dynamics import replay_dirs
        dirs = [d for d in replay_dirs(a.corpus) if (d / "inputs.csv.gz").exists()]
        step = max(1, len(dirs) // a.parity_files)
        files = [d / "inputs.csv.gz" for d in dirs[::step][:a.parity_files]]
        chk["grid_vs_stride_human"] = grid_vs_stride_parity(files)
        chk["bot_naive_stride"] = {}
        for p in sorted(Path(a.captures_root).glob(a.tags))[:3]:
            f = sorted(p.glob("out0/*/inputs.csv"))
            if f:
                c = Capture(f[0])
                chk["bot_naive_stride"][p.name] = {k: c.stats[k] for k in (
                    "naive_row_stride5_is_5_ticks", "repeated_rows", "skipped_frames", "rows",
                    "absent_by_bf_mod5", "button_changes_by_bf_mod5_p1", "button_changes_by_bf_mod5_p2")}
        json.dump(chk, open(a.out / "checks.json", "w"), indent=1)
        log("checks: " + json.dumps(chk)[:1500])
        pr = chk["grid_vs_stride_human"]
        ok = all(chk["cache_first_rows_equal_production_parse"].values())
        log(f"cache == production parse of first replays: {ok}")
        n_on = pr["grid_windows_on_stride"]
        if n_on and not (pr["states_equal"] == n_on and pr["actions_equal"] == n_on and pr["proj_equal"] == n_on):
            log("WARNING: grid windows that sit on the stride do not equal the production parse")
    if "human" in stages:
        log("stage human")
        arrs = mmap_npz(a.cache)
        key = str(np.load(a.cache)["key"])
        t0 = time.time()
        mean, std = corpus_sigma(arrs["S"], a.out / "corpus_sigma.npz", key)
        log(f"corpus mean/std over {len(arrs['S'])} steps in {time.time() - t0:.0f}s")
        hw = human_candidates(arrs, a.human_windows * 3, a.seed + 1234)
        np.savez(a.out / "human_windows.npz", **hw)
        log(f"human candidates {len(hw['s'])} (val episodes {hw['n_val_episodes']}, "
            f"eligible windows {hw['n_eligible_windows']})")
    if "bots" in stages:
        log("stage bots")
        info = build_bot(a.captures_root, a.tags, a.out / "bot_windows.npz", a.per_task,
                         a.extra_per_task, a.extra_for, a.workers, a.limit_captures, a.seed)
        log(f"bot windows: {info}")
    if "ablate" in stages:
        log("stage ablate")
        json.dump(ablate(a, log), open(a.out / "ablate.json", "w"))
        log("wrote ablate.json")
    if "byplayer" in stages:
        log("stage byplayer")
        json.dump(byplayer(a, log), open(a.out / "byplayer.json", "w"))
        log("wrote byplayer.json")
    if "eval" in stages:
        log("stage eval")
        res = evaluate(a, log)
        report(res, log)
        json.dump(res, open(a.out / "result.json", "w"))
        log("wrote result.json")
    return 0


# ---------------------------------------------------------------------------------------------
def selftest() -> int:
    import os
    import tempfile
    rng = np.random.default_rng(0)
    # AUC agrees with the template's, ties included
    import torch
    from scripts.sim_channel_table import flag_skill
    q = rng.random(500).astype(np.float32).round(2)
    y = (rng.random(500) < 0.2 + 0.5 * q).astype(np.float32)
    ref = flag_skill(torch.as_tensor(q), torch.as_tensor(y), 0.3)[1]
    assert abs(auc_score(logit(q), y) - ref) < 1e-9, (auc_score(logit(q), y), ref)
    assert abs(auc_score(np.ones(10), np.r_[np.ones(5), np.zeros(5)]) - 0.5) < 1e-12
    # memmap of an npz agrees with np.load (small arrays, one of them > 2 dims)
    with tempfile.TemporaryDirectory() as d:
        pth = os.path.join(d, "t.npz")
        a_, b_ = rng.random((7, 2, 3)).astype(np.float32), np.arange(11, dtype=np.int32)
        np.savez(pth, S=a_, E=b_, key="k")
        m = mmap_npz(pth)
        assert np.array_equal(m["S"], a_) and np.array_equal(m["E"], b_) and "key" not in m
    # the trainer's split is reproduced (replace=False is part of it)
    E = np.repeat(np.arange(80), 3)
    v = val_episodes(E)
    assert len(v) == 10 and len(set(v.tolist())) == 10
    assert not np.array_equal(np.sort(v), np.sort(np.random.default_rng(0).choice(80, 10)))
    # grid: frames 0..199; frame = 1 mod 5 missing (so a row stride would drift); duplicates kept once
    L = 200
    frames = [f for f in range(L) if f % 5 != 1]
    rows = []
    for f in frames:
        rows.append(f)
        if f % 5 == 0 and (f // 5) % 2 == 0:
            rows.append(f)                                    # a repeated battle_frame (every other cycle)
    cols = ["battle_frame"] + [f"p{p}_{b}" for p in (1, 2) for b in BUTTONS] + ["tick"]
    M = np.zeros((len(rows), len(cols)), np.float32)
    M[:, 0] = rows
    M[:, 1] = (np.array(rows) % 3 == 0)                       # p1_up pattern in battle frames
    M[:, -1] = rows
    cap = Capture.__new__(Capture)
    cap.M, cap.idx, cap.path = M, {c: i for i, c in enumerate(cols)}, "synthetic"
    cap.slots = 1
    cap.bf = M[:, 0].astype(np.int64)
    cap.btn = M[:, 1:21]
    segs = segments(cap.bf)
    assert len(segs) == 1
    cap.fight = []
    sb = cap.bf
    keep = np.r_[sb[1:] != sb[:-1], True]
    rr = np.flatnonzero(keep)
    f = sb[rr]
    Ln = int(f[-1] - f[0] + 1)
    row_of = np.full(Ln, -1, np.int64)
    row_of[f - f[0]] = rr
    pres = row_of >= 0
    ar = np.arange(Ln)
    sff = np.maximum.accumulate(np.where(pres, ar, -1))
    sbf = np.minimum.accumulate(np.where(pres, ar, Ln)[::-1])[::-1]
    cap.fight.append(dict(seg=0, f0=0, L=Ln, row_of=row_of, present=pres,
                          rows_ff=row_of[sff], rows_bf=row_of[sbf]))
    assert [len(x[1]) for x in cap.candidates(1)] == [], "phase 1 frames are missing: no window"
    c0 = cap.candidates(0)
    assert c0 and all(int(s) % 5 == 0 for s in c0[0][1])
    s0 = int(c0[0][1][0])
    g = s0 + 5 * np.arange(T)
    assert np.all(cap.bf[row_of[g]] == g), "grid rows are not 5 battle frames apart"
    naive = cap.bf[np.arange(0, len(cap.bf) - 5, 5)]
    assert (np.diff(naive) != 5).mean() > 0.3, "the trap should be visible on the synthetic capture"
    # fill: tick 1 of each chunk is unobserved; ffill repeats tick 0, bfill takes tick 2
    fr = np.minimum(g[:, None] + np.arange(5)[None, :], Ln - 1)
    a_ff = cap.btn[cap.fight[0]["rows_ff"][fr]]
    a_bf = cap.btn[cap.fight[0]["rows_bf"][fr]]
    assert np.array_equal(a_ff[:, 1], a_ff[:, 0]) and np.array_equal(a_bf[:, 1], a_bf[:, 2])
    # a shift of +1 tick means the simulator sees the buttons one tick LATER than logged
    ax_ = rng.random((2, T, 5, 20)).astype(np.float32)
    fl_, sh_ = ax_.reshape(2, T * 5, 20), shift_act(ax_, 1).reshape(2, T * 5, 20)
    assert np.array_equal(sh_[:, :-1], fl_[:, 1:]) and np.array_equal(shift_act(ax_, 0), ax_)
    # bootstrap resamples units
    n = 60
    Pd = dict(err=rng.random((n, 4, len(STATE_CHANNELS))).astype(np.float32),
              pers=rng.random((n, 4, len(STATE_CHANNELS))).astype(np.float32),
              flag_logit=rng.normal(size=(n, 4, 2, 5)).astype(np.float32),
              flag_tgt=(rng.random((n, 4, 2, 5)) < 0.3).astype(np.float32),
              flag_last=np.zeros((n, 2, 5), np.float32),
              hp_pred=np.cumsum(-rng.random((n, 8, 2)) * 0.01, 1) + 1,
              hp_true=np.cumsum(-rng.random((n, T, 2)) * 0.01, 1) + 1,
              unit=np.repeat(np.arange(12), 5))
    bs = bootstrap(Pd, 20, 0)
    assert all(len(v) == 21 for v in bs.values()) and "hp|p1|c1|auc" in bs
    assert window_ok(np.ones((1, T, 2, len(STATE_CHANNELS)), np.float32)).all()
    print("selftest ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
