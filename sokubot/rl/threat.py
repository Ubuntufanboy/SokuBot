"""How soon will a bullet hit me? Computed threat features for the vs-COM policy.

Added 2026-10-07 after a diagnosis of every trained policy (scripts/archive/blocking_and_defense_analysis/proj_sensitivity, proj_distance,
proj_com, proj_probe):
* the policies react to bullets existing and to their height, but moving them across the screen
  barely changes anything (KL 0.03);
* a linear probe finds "this level, closing bullet arrives within 20 ticks" in the last hidden layer
  at AUC 0.68 -- below the raw inputs (0.72) -- while a small MLP on the bullet features alone gets
  0.90. The network never computes time-to-impact, and PPO (60M decisions) did not change that;
* against the COM zoners 25-36% of the bot's lost HP is bullets fired from range (humans: 3-6%).
So the arithmetic is done here and handed to the policy as inputs.

Per history step, for each object the OPPONENT owns in the first `SLOTS` of the observation's
projectile slots (the policy's own 8, danger-first, so training and live read the same bullets):
the closest point of approach to my hurtbox, in 2-D, at the bullet's velocity RELATIVE to mine --
so rain from above and diagonal shots count, not only bullets crossing the screen.

    soon_k   exp(-t / 20 ticks), t = ticks until it is closest; 0 for a bullet that is not coming
             (moving away, or still, and not already on me)
    missy_k  where it passes vertically at that moment, signed, / 120 px, +-2
    missr_k  how far it passes from my centre, / 120 px, at most 2
    hit_k    soon_k * exp(-(miss / 80 px)^2): arriving soon AND on me
then: max hit, max soon, the number of bullets passing within 80 px in 10 / 20 / 40 ticks (/ 4), and
the live opponent bullets beyond the slots (the COM's storms reach 25), / 8.

My hurtbox centre is 60 px above my position (world y is up): measured on 1,514 ranged hits in the
bot's vs-COM captures (2026-10-07), the hitting bullet sat at median dy +84 px (grounded +100) the
tick before, and its distance from (0, +60) had a smaller spread than from any other height tried
(0..100). Bullets vary a lot in size, hence the generous 80 px. Motion is linear: gravity on arcs is
ignored, which is what the 20-tick scale is for.

Units are the capture's (data/state.py): positions / STAGE_SPAN, velocities / VEL_SCALE, world
frame for both (checked: each object's delta-x follows its vx, delta-y its vy, same sign).
"""
from __future__ import annotations

import numpy as np
import torch

from sokubot.data.state import CH, COUNT_SCALE, PROJ_FEATURES, STAGE_SPAN, VEL_SCALE

SPEC = "threat-v1"
SLOTS = 8
CENTRE_Y = 60.0             # px above my position: where bullets hit
HIT_PX = 80.0               # passing within this of my centre counts as on me
MISS_SCALE = 120.0          # px, the encoding of missy / missr
TTI_SCALE = 20.0            # ticks
T_CAP = 120.0               # ticks: closest approach further away than this is not "coming"
HORIZONS = (10.0, 20.0, 40.0)
PER_SLOT = 4
N_THREAT = PER_SLOT * SLOTS + 2 + len(HORIZONS) + 1
COL_MAX_HIT = PER_SLOT * SLOTS        # the column of max hit
_PF = {f: i for i, f in enumerate(PROJ_FEATURES)}


def threat_features_torch(S: torch.Tensor, P: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
    """S [N, 2, C], P [N, 2, K, F] raw (P1 first), side [N] -> [N, N_THREAT], ego-ordered.

    Columns: soon[SLOTS], missy[SLOTS], missr[SLOTS], hit[SLOTS], max hit, max soon,
    counts[len(HORIZONS)], overflow."""
    N = S.shape[0]
    if P.shape[-2] < SLOTS:
        raise ValueError(f"threat features read {SLOTS} projectile slots, got {P.shape[-2]}")
    rows = torch.arange(N, device=S.device)
    side = side.long().to(S.device)
    them = 1 - side
    p = P[rows, them][:, :SLOTS].float()                            # what the opponent owns
    me_vx = S[rows, side, CH["vx"]].float() * VEL_SCALE             # px / tick, world frame
    me_vy = S[rows, side, CH["vy"]].float() * VEL_SCALE
    live = (p[..., _PF["present"]] > 0) & (p[..., _PF["hb"]] > 0)
    dx = p[..., _PF["dx"]] * STAGE_SPAN                             # bullet - my centre, px
    dy = p[..., _PF["dy"]] * STAGE_SPAN - CENTRE_Y
    vx = p[..., _PF["vx"]] * VEL_SCALE - me_vx[:, None]             # relative to me
    vy = p[..., _PF["vy"]] * VEL_SCALE - me_vy[:, None]
    vv = vx * vx + vy * vy
    dv = dx * vx + dy * vy
    approaching = (dv < 0) & (vv > 0.25)
    t = torch.where(approaching, -dv / vv.clamp(min=0.25), torch.zeros_like(dv))
    mx, my = dx + vx * t, dy + vy * t
    miss = torch.sqrt(mx * mx + my * my)
    on_me_now = torch.sqrt(dx * dx + dy * dy) < HIT_PX
    coming = live & ((approaching & (t < T_CAP)) | on_me_now)
    zero = torch.zeros_like(t)
    soon = torch.where(coming, torch.exp(-t / TTI_SCALE), zero)
    missy = torch.where(coming, (my / MISS_SCALE).clamp(-2.0, 2.0), zero)
    missr = torch.where(coming, (miss / MISS_SCALE).clamp(max=2.0), zero)
    hit = soon * torch.exp(-(miss / HIT_PX) ** 2)
    on = coming & (miss < HIT_PX)
    counts = torch.stack([(on & (t < h)).sum(-1).float() / 4.0 for h in HORIZONS], 1)
    n_live = S[rows, them, CH["proj_hb"]].float() * COUNT_SCALE
    overflow = (n_live - SLOTS).clamp(min=0.0) / 8.0
    return torch.cat([soon, missy, missr, hit, hit.max(-1).values[:, None],
                      soon.max(-1).values[:, None], counts, overflow[:, None]], 1)


def threat_features(S: np.ndarray, P: np.ndarray, side: int = 0) -> np.ndarray:
    """One window: S [T, 2, C], P [T, 2, K, F] raw -> [T, N_THREAT] (the batched function, so
    live and training compute the very same numbers)."""
    S_t = torch.from_numpy(np.asarray(S, dtype=np.float32))
    P_t = torch.from_numpy(np.asarray(P, dtype=np.float32))
    side_t = torch.full((S_t.shape[0],), int(side), dtype=torch.long)
    return threat_features_torch(S_t, P_t, side_t).numpy()
