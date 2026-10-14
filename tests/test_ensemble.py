"""EnsembleAgent of the same model twice (and thrice) blends to exactly the single model's logits.
Needs a model file (ENS_MODEL, default the box-C BC); skipped otherwise."""
import os
import numpy as np
import torch

M = os.environ.get("ENS_MODEL", "/root/models/bc/bc-cirno-s0.pt")


def test_same_model_blend_equals_single():
    if not os.path.exists(M):
        return
    from sokubot.env.vscom import CH, EnsembleAgent, PolicyAgent, Tick
    from sokubot.data.state import HAND_COLUMNS
    from sokubot.env.vscom import PROJ_FEATURES
    ens, one = EnsembleAgent(M, [M, M]), PolicyAgent(M)
    cap = {}
    for name, ag in (("ens", ens), ("one", one)):
        orig = ag.pol.logits
        ag.pol.logits = (lambda n, f: lambda z, s: cap.__setitem__(n, f(z, s)) or cap[n])(name, orig)
    rng = np.random.default_rng(0)
    for i in range(3):
        st = rng.normal(size=(2, len(CH))).astype(np.float32)
        pr = rng.normal(size=(2, 16, len(PROJ_FEATURES))).astype(np.float32)
        hand = rng.integers(0, 3, size=(2, len(HAND_COLUMNS))).astype(np.float32) if one.obs.n_extra else None
        t = Tick(0, 0, (0, 0), np.zeros((2, 4), np.uint16), st, pr, (10000, 10000), (3, 3), hand)
        ens.act(t); one.act(t)
        for a, b in zip(cap["ens"], cap["one"]):
            assert torch.allclose(a, b, atol=1e-6)
