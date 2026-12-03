"""The policy's per-step extra input block, by spec: ONE place that builds it for live play, the
PPO actors, BC training and the analysis scripts.

    "matchup-v1"              rl/matchup.py: who is playing whom + both card hands  (262)
    "matchup-v1+threat-v1"    the same, then rl/threat.py: how soon bullets hit me   (262 + 38)

The spec travels on the observation (`StateObs.spec`) and in a checkpoint's "obs_spec" beside its
width "obs_extra". A policy with an extra block and no spec is a matchup-v1 policy (every one
trained before 2026-10-07).

Anything that changes the state or projectiles a policy sees -- an ablation, a perturbation --
must rebuild this block from the CHANGED arrays: the threat columns are computed from the bullets,
so a block built once from the originals still reports a bullet that was moved or removed.
"""
from __future__ import annotations

import numpy as np
import torch

from sokubot.rl import matchup, threat

DEFAULT = matchup.SPEC
THREAT = f"{matchup.SPEC}+{threat.SPEC}"
_DIMS = {matchup.SPEC: matchup.N_EXTRA, THREAT: matchup.N_EXTRA + threat.N_THREAT}


def resolve(spec: str | None, n_extra: int) -> str | None:
    """The spec of an observation with an `n_extra`-wide block: None without one, matchup-v1 for an
    unnamed one; refuses a spec that does not have that width."""
    if not n_extra:
        if spec:
            raise ValueError(f"spec {spec!r} names an extra block, but the observation has none")
        return None
    spec = spec or DEFAULT
    if extra_dim(spec) != n_extra:
        raise ValueError(f"spec {spec!r} is {extra_dim(spec)} wide, the observation's block is "
                         f"{n_extra}: a checkpoint and its spec disagree")
    return spec


def extra_dim(spec: str) -> int:
    if spec not in _DIMS:
        raise ValueError(f"unknown observation spec {spec!r}; known: {sorted(_DIMS)}")
    return _DIMS[spec]


def extra_window(spec: str, hand, chars, side: int, S: np.ndarray, P: np.ndarray) -> np.ndarray:
    """One history window, as live play and the actors build it: hand [T, 2, ...] raw, S [T, 2, C],
    P [T, 2, K, F] raw -> [T, extra_dim(spec)]."""
    extra_dim(spec)
    parts = [matchup.matchup_features(hand, chars, side)]
    if spec == THREAT:
        parts.append(threat.threat_features(S, P, side))
    return np.concatenate(parts, 1).astype(np.float32)


ABLATIONS = ("hands", "myhand", "ophand", "chars", "oppchar")


def ablate(x: np.ndarray, mode: str, wrong_char: int | None = None) -> np.ndarray:
    """A COPY of an extra block `x` [T, N_EXTRA] with part of the matchup-v1 inputs removed or lied about,
    to measure how much a policy depends on them (the block is ego-ordered: my hand, their hand, my
    character, their character; rl/matchup.py). The threat columns after it are never touched.
      hands    zero both players' card blocks            myhand / ophand: one of them
      chars    zero both character one-hots              oppchar: their one-hot names `wrong_char`
    """
    if mode not in ABLATIONS:
        raise ValueError(f"ablation must be one of {ABLATIONS}, not {mode!r}")
    pd, nc = matchup.PLAYER_DIM, matchup.N_CHARS
    x = np.array(x, copy=True)
    if mode in ("hands", "myhand"):
        x[:, :pd] = 0.0
    if mode in ("hands", "ophand"):
        x[:, pd:2 * pd] = 0.0
    if mode == "chars":
        x[:, 2 * pd:2 * pd + 2 * nc] = 0.0
    if mode == "oppchar":
        if wrong_char is None:
            raise ValueError("oppchar needs wrong_char")
        x[:, 2 * pd + nc:2 * pd + 2 * nc] = 0.0
        x[:, 2 * pd + nc + int(wrong_char)] = 1.0
    return x


def extra_torch(spec: str, hand: torch.Tensor, chars: torch.Tensor, side: torch.Tensor,
                S: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """Batched, for training and analysis: hand [N, 2, ...], chars [N, 2], side [N], S [N, 2, C],
    P [N, 2, K, F] -> [N, extra_dim(spec)]; row by row the same numbers as `extra_window`."""
    extra_dim(spec)
    parts = [matchup.matchup_features_torch(hand, chars, side)]
    if spec == THREAT:
        parts.append(threat.threat_features_torch(S, P, side).to(parts[0].device))
    return torch.cat(parts, 1)
