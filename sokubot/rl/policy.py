"""The policy GRPO optimises, and the actuation noise that makes it human.

Input is a short history of latents plus which player the agent is; output is
one decision step's worth of buttons for that player -- `frame_skip` ticks of
them, because the world model consumes actions in chunks of that size.

THE ACTION SPACE IS NOT TWENTY INDEPENDENT BITS
-----------------------------------------------
The CSV stores ten booleans per player, but the game does not: `SWRCHARINPUT`
holds `lr` and `ud` as signed integers, and the extractor derives left/right
from the sign of one number (dll/src/session.cpp). Left and right can therefore
never both be set, and neither can up and down -- no such frame exists anywhere
in 200 hours of training data.

A policy over ten independent Bernoullis can emit those frames, and would, early
in training when it is near-uniform. The world model has never seen one, so it
would be rolled forward into a latent that means nothing, the probe would read a
number off it, and GRPO would optimise against that number. Factoring the two
axes as 3-way categoricals makes impossible inputs unrepresentable rather than
merely unlikely, which keeps imagined rollouts on the manifold the predictor was
trained on.

So one tick is: lr in {none, left, right}, ud in {none, up, down}, and six
independent buttons (a, b, c, d, change, spell).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# Positions within a player's ten-button block, matching data/soku.py's order:
# up down left right a b c d change spell
IDX_UP, IDX_DOWN, IDX_LEFT, IDX_RIGHT = 0, 1, 2, 3
FREE_BUTTONS = (4, 5, 6, 7, 8, 9)          # a b c d change spell
N_FREE = len(FREE_BUTTONS)


@dataclass
class PolicyOutput:
    actions: torch.Tensor      # [B, ticks, 10] float 0/1, the agent's own block
    log_prob: torch.Tensor     # [B] summed over ticks and axes
    entropy: torch.Tensor      # [B]


def representable_prior(btn_probs, logit_bound: float, names=None):
    """Floor button rates to what a bounded logit can actually express.

    A corpus where a button is NEVER pressed gives log(p/(1-p)) -> -13.82 after
    the 1e-6 clamp, and `set_action_prior` rightly refuses to represent that at
    logit_bound 6.0 rather than silently shipping a shrunken prior. But
    refusing is not an answer when the corpus legitimately contains zeros: the
    self-play behaviour policy never presses `change` or `spell`, so their rate
    is exactly 0.

    Raising the bound is the wrong repair -- 6.0 is the value that stopped four
    identical policy collapses. Flooring is the right one, and it is honest
    about what it means: "as unlikely as this parameterisation can say". At
    bound 6.0 that floor is p = 1/(1+e^6) = 0.00247.

    This is not a licence to press them. A button the world model has never
    seen pressed has no trustworthy predicted effect, and --button-tolerance
    caps press rates at a multiple of the corpus rate, which for these is
    essentially zero. The floor makes the prior representable; the constraint
    keeps the policy near it.
    """
    import numpy as np
    # Strictly INSIDE the bound. set_action_prior tests `>= L`, so flooring to
    # exactly L trips the same guard this exists to satisfy -- measured: "needs
    # logits up to 6.00 but logit_bound is 6.0".
    lo = 1.0 / (1.0 + float(np.exp(logit_bound - 1e-2)))
    q = np.clip(np.asarray(btn_probs, dtype=np.float64), lo, 1.0 - lo)
    moved = np.flatnonzero(np.abs(q - np.asarray(btn_probs, np.float64)) > 1e-12)
    if len(moved):
        for i in moved:
            nm = names[i] if names is not None and i < len(names) else f"btn{i}"
            print(f"  prior floor: {nm} {float(btn_probs[i]):.6f} -> {q[i]:.6f} "
                  f"(logit bound {logit_bound})", flush=True)
    return q

class SokuPolicy(nn.Module):
    """[B, H, latent] + side -> a distribution over one decision step."""

    def __init__(self, latent_dim: int = 192, history: int = 3, ticks: int = 4,
                 width: int = 512, depth: int = 3, logit_bound: float = 6.0):
        super().__init__()
        self.ticks = ticks
        self.history = history
        # Logits are squashed to (-logit_bound, logit_bound) before any
        # distribution is built. Without it the policy has nothing stopping it
        # from becoming arbitrarily confident, and four GRPO runs did exactly
        # that: entropy to 0.00, press rate 0.53 against a human's 0.097, and a
        # KL from the reference of 1e14 -- a policy whose log-probabilities have
        # run away has left the region the world model was trained on, and every
        # penalty term added to chase it (entropy floor, KL target, LR decay)
        # was arguing with a runaway instead of preventing one.
        #
        # tanh rather than a hard clamp because a clamp has no gradient outside
        # its bounds, which is the same mistake the KL anchor made.
        #
        # 6.0 is set by the corpus, not by taste. The prior needs a logit of
        # -5.33 to represent the rarest button -- pressed 0.48% of the time --
        # and a bound below that cannot express human play at all: the first
        # attempt at 4.0 was rejected by the check in set_action_prior rather
        # than silently distorting the reference the whole evaluation is
        # measured against. The floor this implies is 0.42 nats, well under the
        # entropy floor's working range, but the point of the bound is not the
        # entropy floor: it is that the log-ratio to the reference is now
        # bounded by roughly 64L instead of reaching 1e14.
        self.logit_bound = logit_bound
        # Which player the agent is. The agent needs to know this,
        # and it is load-bearing: the probe's channels are P1-first, so "my
        # health" is a different column depending on the side.
        self.side_emb = nn.Embedding(2, width)
        layers: list[nn.Module] = [nn.Linear(latent_dim * history, width), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.GELU()]
        self.trunk = nn.Sequential(*layers)
        # Per tick: 3 lr logits + 3 ud logits + 6 button logits.
        self.head = nn.Linear(width, ticks * (3 + 3 + N_FREE))
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=0.01)   # bias dominates at init

    def set_action_prior(self, lr_probs, ud_probs, btn_probs) -> None:
        """Start the policy at the button statistics of real play.

        A uniform policy holds about 44% of buttons per tick; people hold 9.85%,
        and are neutral on the vertical axis 82% of the time against a uniform
        33%. Every imagined rollout from a uniform start is therefore a regime
        the world model never saw in 200 hours, where its predictions are
        unconstrained extrapolation -- and optimising against extrapolation is
        what GRPO has been doing.

        The head's weights are initialised near zero so its bias sets the
        distribution at step 0. This only moves the starting point; nothing
        stops the policy from leaving it.
        """
        with torch.no_grad():
            lr = torch.as_tensor(lr_probs, dtype=torch.float32).clamp_min(1e-6).log()
            ud = torch.as_tensor(ud_probs, dtype=torch.float32).clamp_min(1e-6).log()
            p = torch.as_tensor(btn_probs, dtype=torch.float32).clamp(1e-6, 1 - 1e-6)
            btn = torch.log(p / (1 - p))
            per_tick = torch.cat([lr, ud, btn])
            # Pre-invert the squash so the *bounded* logits equal the corpus
            # statistics rather than a shrunken version of them. Without this
            # the prior arrives distorted -- at bound 4.0 a target of -2.41
            # would come out as -2.16 -- and the reference policy the whole
            # evaluation is measured against would not be the corpus prior.
            if self.logit_bound:
                L = self.logit_bound
                if float(per_tick.abs().max()) >= L:
                    raise ValueError(
                        f"action prior needs logits up to "
                        f"{float(per_tick.abs().max()):.2f} but logit_bound is "
                        f"{L}; the bound cannot represent the corpus prior")
                per_tick = L * torch.atanh(per_tick / L)
            self.head.bias.copy_(per_tick.repeat(self.ticks))

    def logits(self, z_hist: torch.Tensor, side: torch.Tensor):
        B = z_hist.shape[0]
        h = self.trunk(z_hist.reshape(B, -1)) + self.side_emb(side)
        o = self.head(h).view(B, self.ticks, 3 + 3 + N_FREE)
        if self.logit_bound:
            L = self.logit_bound
            o = L * torch.tanh(o / L)
        return o[..., :3], o[..., 3:6], o[..., 6:]

    # Evaluation probe, never used in training: every logit is divided by this before the
    # distributions are built, so <1 sharpens the policy and >1 flattens it (vscom_play
    # --temperature). 1.0 changes nothing, bit for bit.
    temperature = 1.0
    temperature_btn = None      # buttons only; None = same as `temperature` (vscom_play --temperature-btn)

    def distributions(self, z_hist: torch.Tensor, side: torch.Tensor, temp=None):
        """`temp` (optional): a temperature for THIS call only, a float or a tensor broadcastable
        to the [B, ticks, K] logits (e.g. [B, 1, 1], one per row); it overrides `self.temperature`
        for the directions and the buttons alike. A per-row tensor in `self.temperature` works the
        same way (temperature-in-the-loop PPO sets it around the learner's forward). A TUPLE
        `(t_dir, t_btn)` gives the directions and the buttons their own temperatures."""
        lr, ud, btn = self.logits(z_hist, side)
        temp_btn = temp
        if isinstance(temp, tuple):
            temp, temp_btn = temp
        t = self.temperature if temp is None else temp
        if torch.is_tensor(t) or t != 1.0:
            lr, ud = lr / t, ud / t
        if temp is not None:
            t_btn = temp_btn
        else:
            t_btn = t if self.temperature_btn is None else self.temperature_btn
        if torch.is_tensor(t_btn) or t_btn != 1.0:
            btn = btn / t_btn
        return (torch.distributions.Categorical(logits=lr),
                torch.distributions.Categorical(logits=ud),
                torch.distributions.Bernoulli(logits=btn))

    @staticmethod
    def _assemble(lr_i: torch.Tensor, ud_i: torch.Tensor,
                  free: torch.Tensor) -> torch.Tensor:
        """Category indices -> the ten-wide button block the game would produce."""
        B, T = lr_i.shape
        a = torch.zeros(B, T, 10, device=lr_i.device, dtype=free.dtype)
        a[..., IDX_LEFT] = (lr_i == 1).to(free.dtype)
        a[..., IDX_RIGHT] = (lr_i == 2).to(free.dtype)
        a[..., IDX_UP] = (ud_i == 1).to(free.dtype)
        a[..., IDX_DOWN] = (ud_i == 2).to(free.dtype)
        a[..., list(FREE_BUTTONS)] = free
        return a

    @staticmethod
    def _inverse_cdf(probs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Categorical draw: probs [..., K], a uniform u [...] -> index [...] by inverse CDF."""
        return (probs.cumsum(-1) < u[..., None]).sum(-1).clamp(max=probs.shape[-1] - 1)

    COUPLE_MODES = ("none", "all", "dir", "btn")

    @torch.no_grad()
    def from_uniforms(self, z_hist: torch.Tensor, side: torch.Tensor, u_lr: torch.Tensor,
                      u_ud: torch.Tensor, u_btn: torch.Tensor) -> torch.Tensor:
        """Actions [B, ticks, 10] from caller-held uniforms (u_lr, u_ud [B, 1]; u_btn [B, 1,
        N_FREE]), shared by every tick: `forward(couple="all")` with the draws exposed, so a
        caller can carry them across chunks (vscom.PolicyAgent's `sticky` probe)."""
        d_lr, d_ud, d_btn = self.distributions(z_hist, side)
        B, T, _ = d_lr.probs.shape
        return self._assemble(self._inverse_cdf(d_lr.probs, u_lr.expand(B, T)),
                              self._inverse_cdf(d_ud.probs, u_ud.expand(B, T)),
                              (u_btn < d_btn.probs).float())

    def forward(self, z_hist: torch.Tensor, side: torch.Tensor,
                sample: bool = True, couple: str = "none") -> PolicyOutput:
        """`couple` (sampling only; an evaluation probe, never used in training): ONE uniform per
        chunk, shared by every tick and drawn by inverse CDF, for the two direction axes ("dir"),
        the six buttons ("btn"), or both ("all"). Each tick keeps exactly its own marginal, but
        the coupled ticks are comonotone instead of independent, so a direction or button the
        policy favours on every tick is held for the whole chunk rather than flickering. The
        log-prob is still the factorized one."""
        if couple not in self.COUPLE_MODES:
            raise ValueError(f"couple must be one of {self.COUPLE_MODES}, not {couple!r}")
        d_lr, d_ud, d_btn = self.distributions(z_hist, side)
        if sample:
            B, T, _ = d_lr.probs.shape
            dev = d_lr.probs.device
            if couple in ("all", "dir"):
                lr_i = self._inverse_cdf(d_lr.probs, torch.rand(B, 1, device=dev).expand(B, T))
                ud_i = self._inverse_cdf(d_ud.probs, torch.rand(B, 1, device=dev).expand(B, T))
            else:
                lr_i, ud_i = d_lr.sample(), d_ud.sample()
            if couple in ("all", "btn"):
                free = (torch.rand(B, 1, N_FREE, device=dev) < d_btn.probs).float()
            else:
                free = d_btn.sample()
        else:
            lr_i, ud_i = d_lr.probs.argmax(-1), d_ud.probs.argmax(-1)
            free = (d_btn.probs > 0.5).float()
        lp = (d_lr.log_prob(lr_i) + d_ud.log_prob(ud_i)).sum(-1) \
            + d_btn.log_prob(free).sum((-1, -2))
        ent = (d_lr.entropy() + d_ud.entropy()).sum(-1) + d_btn.entropy().sum((-1, -2))
        return PolicyOutput(self._assemble(lr_i, ud_i, free), lp, ent)

    def log_prob_of(self, z_hist: torch.Tensor, side: torch.Tensor,
                    actions: torch.Tensor, return_rates: bool = False):
        """Re-score stored actions under current parameters (the GRPO ratio).

        Recovers the categorical index from the stored one-hot pair: this is
        lossless because `_assemble` can never set both bits of an axis.

        `return_rates` adds the EXPECTED press rate per button, [10], which is
        a third return value and off by default so existing callers are
        untouched. It is computed from the distributions rather than from
        sampled actions because a sampled 0/1 carries no gradient, and a
        constraint on press rates has to be able to push back on the
        parameters that produce them.
        """
        d_lr, d_ud, d_btn = self.distributions(z_hist, side)
        lp, ent = self._score((d_lr, d_ud, d_btn), actions)
        if not return_rates:
            return lp, ent
        # Same ten-slot order `_assemble` writes: the direction bits come from
        # the two categoricals (index 1 and 2 of each axis), the rest are the
        # Bernoullis' own probabilities.
        lrp, udp, bp = d_lr.probs, d_ud.probs, d_btn.probs
        rates = torch.stack([udp[..., 1].mean(), udp[..., 2].mean(),
                             lrp[..., 1].mean(), lrp[..., 2].mean()]
                            + [bp[..., i].mean() for i in range(N_FREE)])
        return lp, ent, rates


    @staticmethod
    def _score(dists, actions: torch.Tensor):
        """(log-prob, entropy) of stored ten-wide actions under given distributions."""
        d_lr, d_ud, d_btn = dists
        lr_i = (actions[..., IDX_LEFT] > 0.5).long() + 2 * (actions[..., IDX_RIGHT] > 0.5).long()
        ud_i = (actions[..., IDX_UP] > 0.5).long() + 2 * (actions[..., IDX_DOWN] > 0.5).long()
        free = actions[..., list(FREE_BUTTONS)]
        lp = (d_lr.log_prob(lr_i) + d_ud.log_prob(ud_i)).sum(-1) \
            + d_btn.log_prob(free).sum((-1, -2))
        ent = (d_lr.entropy() + d_ud.entropy()).sum(-1) + d_btn.entropy().sum((-1, -2))
        return lp, ent

    def act_and_score(self, z_hist: torch.Tensor, side: torch.Tensor, sigma_frames: float,
                      generator: torch.Generator | None = None, temp=None):
        """Sample, jitter, and score the EXECUTED chunk, from one forward pass.

        The same three steps as `forward` + `jitter_actions` + `log_prob_of`, which an actor in
        the real game pays per decision under one interpreter lock; the second forward was half
        of it. Returns (executed actions [B, ticks, 10], their log-prob [B]).
        """
        dists = self.distributions(z_hist, side, temp)
        d_lr, d_ud, d_btn = dists
        act = self._assemble(d_lr.sample(), d_ud.sample(), d_btn.sample())
        act = jitter_actions(act, sigma_frames, generator=generator)
        return act, self._score(dists, act)[0]


def jitter_actions(actions: torch.Tensor, sigma_frames: float = 1.0,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """Shift each chunk along the tick axis by a rounded N(0, sigma) frames.

    The intent: the agent presses slightly off from where it meant
    to, so it plays like a person rather than a frame-perfect machine. Shifting
    the whole chunk in time -- rather than flipping individual bits -- is what
    makes it a *timing* error; a button flip would be a different button, which
    is a different mistake.

    Vacated ticks repeat the edge value, so a shift never invents a neutral
    frame in the middle of a held input.
    """
    B, T, _ = actions.shape
    dev = actions.device
    shift = torch.round(
        torch.randn(B, device=dev, generator=generator) * sigma_frames
    ).long().clamp(-(T - 1), T - 1)
    idx = (torch.arange(T, device=dev)[None, :] - shift[:, None]).clamp(0, T - 1)
    return actions.gather(1, idx[:, :, None].expand(B, T, actions.shape[2]))


def to_joint(mine: torch.Tensor, theirs: torch.Tensor,
             side: torch.Tensor) -> torch.Tensor:
    """Two ten-wide blocks -> the twenty-wide vector the world model consumes.

    `side` says which block is the agent's, so the halves land in the order the
    predictor was trained on: P1 first, always.
    """
    B, T, _ = mine.shape
    p1 = torch.where(side[:, None, None] == 0, mine, theirs)
    p2 = torch.where(side[:, None, None] == 0, theirs, mine)
    return torch.cat([p1, p2], dim=-1)
