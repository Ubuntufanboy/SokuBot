"""The frozen-policy diagnostics: the gradient-noise estimator recovers a planted signal-to-noise
ratio, and the collector runs end to end on a small policy with a fake batch."""
import json
import numpy as np
import torch

from sokubot.rl.diagnostics import (TERMS, Collector, chunk_rows, fit_noise, gram_of, group_sq,
                                    term_grads)
from sokubot.rl.policy import SokuPolicy
from sokubot.rl.ppo import PPOConfig


def test_fit_noise_recovers_planted_scale():
    rng = np.random.default_rng(0)
    P, C, K = 400, 8, 24
    G = rng.normal(size=P)
    G *= 2.0 / np.linalg.norm(G)              # |G|^2 = 4
    sigma = 3.0                                # per-row noise std per coordinate
    n = 2048                                   # rows per chunk
    S = P * sigma ** 2                         # trace of the per-row covariance
    sizes = {n: [], 4 * n: [], 8 * n: []}
    for _ in range(K):
        g = G[None] + rng.normal(size=(C, P)) * sigma / np.sqrt(n)
        gram = gram_of(torch.from_numpy(g))
        sizes[n].append(group_sq(gram, [[c] for c in range(C)]).mean())
        sizes[4 * n].append(group_sq(gram, [[0, 1, 2, 3], [4, 5, 6, 7]]).mean())
        sizes[8 * n].append(group_sq(gram, [list(range(8))])[0])
    fit = fit_noise(list(sizes), [np.mean(v) for v in sizes.values()], [len(v) for v in sizes.values()])
    assert abs(fit["G2"] - 4.0) < 0.15 * 4.0
    assert abs(fit["B_noise"] - S / 4.0) < 0.2 * (S / 4.0)


def test_group_sq_of_identical_gradients_is_their_norm():
    g = torch.ones(3, 5, dtype=torch.float64)
    gram = gram_of(g)
    assert np.allclose(group_sq(gram, [[0], [0, 1, 2]]), [5.0, 5.0])


def test_chunk_rows_keeps_games_together():
    gids = ["a", "b", "a", "b", "c", "c", "a", "b"]
    ch = chunk_rows(8 * 4, 4, gids, 2)
    assert [len(c) for c in ch] == [16, 16]
    segs = [set((c // 4).tolist()) for c in ch]
    assert segs[0].isdisjoint(segs[1])
    assert {0, 2, 6} <= segs[0] and {1, 3, 7} <= segs[1] | segs[0]      # all of game "a" first


def _fake_batch(n=256, H=3, dim=20, ticks=5, temp=0.3):
    torch.manual_seed(0)
    pol = SokuPolicy(dim, H, ticks)
    obs = torch.randn(n, H, dim)
    side = torch.zeros(n, dtype=torch.long)
    pol.temperature = temp
    with torch.no_grad():
        d = pol.distributions(obs, side)
        act = pol._assemble(d[0].sample(), d[1].sample(), d[2].sample())
        lp, _ = pol.log_prob_of(obs, side, act)
    pol.temperature = 1.0
    adv_raw = torch.randn(n)
    adv = (adv_raw - adv_raw.mean()) / adv_raw.std()
    batch = {"obs": obs, "act": act, "side": side, "ret": torch.randn(n), "adv": adv,
             "adv_raw": adv_raw, "value": torch.randn(n), "logp_old": lp,
             "temp": torch.full((n,), temp), "temp_btn": torch.full((n,), 0.6)}
    # the actor sampled buttons at 0.6: re-score so logp_old matches the learner's scoring
    batch["logp_old"] = _score(pol, batch)
    return pol, batch


def _score(pol, batch):
    pol.temperature = batch["temp"][:, None, None]
    pol.temperature_btn = batch["temp_btn"][:, None, None]
    with torch.no_grad():
        lp, _ = pol.log_prob_of(batch["obs"], batch["side"], batch["act"])
    pol.temperature, pol.temperature_btn = 1.0, None
    return lp


def test_term_grads_have_the_policy_shape_and_ratio_is_one():
    pol, batch = _fake_batch()
    ref = SokuPolicy(20, 3, 5)
    ref.load_state_dict(pol.state_dict())
    cfg = PPOConfig()
    g = term_grads(pol, ref, batch, torch.arange(0, 128), cfg, ent_alpha=0.0183)
    n_params = sum(p.numel() for p in pol.parameters())
    for t in TERMS:
        assert g[t].shape == (n_params,)
    assert g["scalars"]["abs_log_ratio"] < 1e-5
    assert g["anchor"].abs().max() < 1e-6          # policy == reference: the anchor is at its minimum
    assert g["pg"].abs().max() > 0 and g["ent"].abs().max() > 0
    assert pol.temperature == 1.0 and pol.temperature_btn is None      # restored


def test_collector_end_to_end(tmp_path):
    pol, batch = _fake_batch(n=8 * 32)
    ref = SokuPolicy(20, 3, 5)
    ref.load_state_dict(pol.state_dict())
    cfg = PPOConfig()
    seg_len = 32
    fresh = [{"reward": np.zeros(seg_len), "terminal": np.zeros(seg_len, np.float32),
              "tag": np.asarray(["com" if i % 2 else "bc"] * seg_len), "gid": f"g{i % 3}"}
             for i in range(8)]
    col = Collector(tmp_path, cfg, chunks=4, seg_len=seg_len, ent_alpha=0.0183, obs_sample=16)
    for _ in range(3):
        col.add(batch, fresh, pol, ref)
    col.finalize({"note": "test"})
    z = np.load(tmp_path / "gram.npz")
    assert z["within"].shape == (3, 12, 12) and z["cross"].shape == (9, 9)
    assert np.allclose(z["within"], z["within"].transpose(0, 2, 1))
    r = np.load(tmp_path / "rows.npz")
    assert len(r["adv_raw"]) == 3 * 256 and set(np.unique(r["tag"])) == {0, 1}
    s = np.load(tmp_path / "sample.npz")
    assert s["obs"].shape == (48, 3, 20) and s["obs"].dtype == np.float16


def test_collector_saves_whole_batches_and_action_ids(tmp_path):
    pol, batch = _fake_batch(n=4 * 32)
    ref = SokuPolicy(20, 3, 5)
    ref.load_state_dict(pol.state_dict())
    seg_len = 32
    fresh = [{"reward": np.zeros(seg_len), "terminal": np.zeros(seg_len, np.float32),
              "tag": np.asarray(["com" if i % 2 else "bc"] * seg_len), "gid": f"g{i % 2}",
              "aid": np.stack([np.full(seg_len, 10 * i), np.full(seg_len, 200 + i)], 1).astype(np.int16)}
             for i in range(4)]
    col = Collector(tmp_path / "d", PPOConfig(), chunks=2, seg_len=seg_len, ent_alpha=0.0183,
                    obs_sample=8, save_dir=tmp_path / "b", compute=False)
    for _ in range(2):
        assert col.add(batch, fresh, pol, ref) == {}
    col.finalize({"note": "collect only"})
    assert not (tmp_path / "d" / "gram.npz").exists()
    z = np.load(tmp_path / "b" / "batch_001.npz")
    assert z["obs"].shape == (128, 3, 20) and z["obs"].dtype == np.float16
    assert z["aid"].shape == (128, 2) and z["aid"][0, 0] == 0 and z["aid"][33, 1] == 201
    assert len(z["gid"]) == 128 and set(np.unique(z["gid"])) == {0, 1}
    r = np.load(tmp_path / "d" / "rows.npz")
    assert len(r["aid_me"]) == 256 and r["aid_me"][96] == 30
    assert np.load(tmp_path / "d" / "sample.npz")["aid_opp"].shape == (16,)


def test_entropy_rows_mask_removes_the_bonus_gradient_on_masked_rows():
    from sokubot.rl.actclass import action_class, parse_classes
    from sokubot.rl.grpo import grpo_loss
    assert list(action_class(np.array([0, 49, 50, 166, 199, 200, 650, -1]))) == [0, 0, 1, 1, 1, 2, 2, -1]
    assert parse_classes("free,committed") == (0, 2) and parse_classes("") == ()
    pol, batch = _fake_batch(n=64)
    ref = SokuPolicy(20, 3, 5)
    ref.load_state_dict(pol.state_dict())
    cfg = PPOConfig()
    traj = {"obs": batch["obs"][:, None], "side": batch["side"], "mine": batch["act"][:, None],
            "alive": torch.ones(64, 1)}
    adv = torch.zeros(64, 1)                                   # no pg signal: only the bonus can move the policy
    with torch.no_grad():                                      # ratio = 1, so the trust-region KL has no gradient
        old = pol.log_prob_of(batch["obs"], batch["side"], batch["act"])[0][:, None]

    def grad_norm(ent_w):
        t = dict(traj)
        if ent_w is not None:
            t["ent_w"] = ent_w
        pol.zero_grad()
        loss, _ = grpo_loss(pol, t, adv, old, cfg, None, ent_alpha=0.1)
        loss.backward()
        return float(torch.cat([p.grad.reshape(-1) for p in pol.parameters() if p.grad is not None]).norm())

    full, none_, half = grad_norm(None), grad_norm(torch.zeros(64, 1)), grad_norm(torch.cat([torch.ones(32, 1), torch.zeros(32, 1)]))
    assert full > 0 and none_ == 0.0 and 0 < half < full


def test_views_partition_the_full_gradient(tmp_path):
    """Contributions are normalised by the FULL batch, so views that partition the rows must add up
    to the full gradient in every inner product, and the report must run on the result."""
    from sokubot.rl.diag_views import measure
    from scripts.diag_views_report import Views, report
    pol, batch = _fake_batch(n=8 * 32)
    ref = SokuPolicy(20, 3, 5)
    ref.load_state_dict(pol.state_dict())
    for p in ref.parameters():
        p.requires_grad_(False)
    seg_len = 32
    aid = [0, 60, 250, 10, 170, 300, 49, 200]            # free, stunned, committed, ...
    shards = []
    for run in (0, 1):
        col = Collector(tmp_path / f"d{run}", PPOConfig(), chunks=2, seg_len=seg_len, ent_alpha=0.0183,
                        obs_sample=8, save_dir=tmp_path / f"b{run}", compute=False)
        for b in range(3):
            fresh = [{"reward": np.zeros(seg_len), "terminal": np.zeros(seg_len, np.float32),
                      "tag": np.asarray(["com" if i % 2 else "bc"] * seg_len), "gid": f"g{i // 2}",
                      "aid": np.stack([np.full(seg_len, aid[i]), np.zeros(seg_len)], 1).astype(np.int16)}
                     for i in range(8)]
            bb = dict(batch)
            bb["adv"] = (torch.randn(256) * 1.0)
            bb["adv_raw"] = bb["adv"].clone()
            col.add(bb, fresh, pol, ref)
        col.finalize({"x": 1})
        shards += [(run, p) for p in sorted((tmp_path / f"b{run}").glob("batch_*.npz"))]
    views = ["all", "free", "stunned", "committed", "top2.5", "rest97.5", "no_com", "wins97.5", "hit", "normal"]
    out = measure(shards, pol, ref, PPOConfig(), 0.0183, views, seg_len, 2,
                  {0: {"bc": 0, "com": 1}, 1: {"bc": 0, "com": 1}}, log=lambda m: None)
    V = Views(out)
    K, T3 = V.K, 3
    assert K == 6 and out["within"].shape == (6, len(views) * 3 * 2, len(views) * 3 * 2)
    for t in range(T3):                                   # every inner product, every pair of terms
        for t2 in range(T3):
            full = V.X[V.vt("all", "pg") * 0 + t, :, t2, :]                   # (all, term t) x (all, term t2)
            parts = sum(V.X[V.vt(a, ("pg", "anchor", "ent")[t]), :, V.vt(b, ("pg", "anchor", "ent")[t2]), :]
                        for a in ("free", "stunned", "committed") for b in ("free", "stunned", "committed"))
            assert np.allclose(full, parts, rtol=1e-4, atol=1e-6 * (abs(full).max() + 1))
    tops = sum(V.X[V.vt(a, "pg"), :, V.vt(b, "pg"), :] for a in ("top2.5", "rest97.5") for b in ("top2.5", "rest97.5"))
    assert np.allclose(V.X[V.vt("all", "pg"), :, V.vt("all", "pg"), :], tops, rtol=1e-4, atol=1e-5)
    assert abs(V.view_rows[:, V.i("top2.5")].mean() / 256 - 0.025) < 0.02
    res = report(V, 1, None)
    assert set(res["views"]) == set(views)


def test_threat_views_read_only_the_pre_action_observation():
    from sokubot.data.state import CH, PF, STATE_CHANNELS
    from sokubot.rl.diag_views import make_views
    N, slots, n, seg = len(STATE_CHANNELS), 8, 64, 32
    obs = np.zeros((n, 3, 2 * N + 2 * slots * len(PF) + 5), np.float16)
    last = obs[:, -1]
    last[0:10, N + CH["hitboxes"]] = 1.0                               # opponent hitbox live
    for f in ("present", "hb", "closing"):                             # a projectile aimed at me, armed
        last[10:20, 2 * N + PF[f]] = 1.0
    last[5:15, CH["dx"]] = 0.5                                         # far apart; the rest overlap
    sh = {"obs": obs, "adv": np.zeros(n, np.float32), "adv_raw": np.zeros(n, np.float32),
          "aid": np.zeros((n, 2), np.int16), "tag": np.zeros(n, np.int16), "gid": np.zeros(n, np.int32)}
    st = {"s_mu": np.zeros(N), "s_sd": np.ones(N), "p_mu": np.zeros(len(PF)), "p_sd": np.ones(len(PF)), "slots": slots}
    v = make_views(["thr_opp", "thr_proj", "threat", "near", "near_threat"], sh, seg, {}, st)
    assert v["thr_opp"][:10].all() and v["thr_opp"][10:].sum() == 0
    assert v["thr_proj"][10:20].all() and v["thr_proj"][:10].sum() == 0 and v["thr_proj"][20:].sum() == 0
    assert v["threat"].sum() == 20
    assert v["near"][5:15].sum() == 0 and v["near"].sum() == n - 10       # dx 0.5 is not near
    assert v["near_threat"].sum() == 10                                   # rows 0-4 and 15-19


def _write_stream(tmp_path, n_batches, pol, rows=128, seed=0):
    """A fake recorded stream: batches scored under `pol`'s temperature-0.3 sampling."""
    torch.manual_seed(seed)
    col = Collector(tmp_path / "d", PPOConfig(), chunks=2, seg_len=32, ent_alpha=0.0183, obs_sample=4,
                    save_dir=tmp_path / "stream", compute=False)
    for _ in range(n_batches):
        obs = torch.randn(rows, 3, 20)
        side = torch.zeros(rows, dtype=torch.long)
        pol.temperature = 0.3
        with torch.no_grad():
            d = pol.distributions(obs, side)
            act = pol._assemble(d[0].sample(), d[1].sample(), d[2].sample())
            lp, _ = pol.log_prob_of(obs, side, act)
        pol.temperature = 1.0
        adv_raw = torch.randn(rows)
        batch = {"obs": obs, "act": act, "side": side, "ret": torch.randn(rows), "adv_raw": adv_raw,
                 "adv": (adv_raw - adv_raw.mean()) / adv_raw.std(), "value": torch.randn(rows), "logp_old": lp,
                 "temp": torch.full((rows,), 0.3), "temp_btn": torch.full((rows,), 0.3)}
        fresh = [{"reward": np.zeros(32), "terminal": np.zeros(32, np.float32), "gid": f"g{i}"} for i in range(rows // 32)]
        col.add(batch, fresh, pol, pol)
    col.finalize({})
    return tmp_path / "stream"


def test_replay_pools_k_batches_into_one_update_and_matches_a_direct_update(tmp_path):
    from scripts.replay_scale import build_batch, load_shard
    from sokubot.rl.state_critic import StateCritic
    pol = SokuPolicy(20, 3, 5)
    stream = _write_stream(tmp_path, 4, pol)
    shards = [load_shard(p) for p in sorted(stream.glob("batch_*.npz"))]
    b = build_batch(shards[:2])
    assert len(b["adv"]) == 256 and abs(float(b["adv"].mean())) < 1e-5 and abs(float(b["adv"].std()) - 1) < 1e-3
    # the pooled normalisation is over BOTH batches, not each on its own: batch 1 alone is not z-scored
    assert abs(float(b["adv"][:128].mean())) > 1e-4
    # a direct ppo_update on the pooled batch == the replay's update of the same two shards
    from sokubot.rl.ppo import ppo_update
    ref = SokuPolicy(20, 3, 5)
    ref.load_state_dict(pol.state_dict())
    def run():
        p = SokuPolicy(20, 3, 5); p.load_state_dict(pol.state_dict()); p.train()
        c = StateCritic(20, 3)
        cfg = PPOConfig(lr=1e-3)
        ppo_update(p, c, torch.optim.AdamW(p.parameters(), lr=1e-3), torch.optim.AdamW(c.parameters(), lr=1e-3),
                   build_batch(shards[:2]), cfg, ref, np.random.default_rng(0))
        return p
    p1, p2 = run(), run()
    for k, v in p1.state_dict().items():
        assert torch.allclose(v, p2.state_dict()[k], atol=1e-6)          # deterministic given the rng
    assert any(not torch.equal(v, pol.state_dict()[k]) for k, v in p1.state_dict().items())


def test_heldout_surrogate_is_zero_for_the_start_policy_and_positive_for_an_improving_step(tmp_path):
    from scripts.heldout_surrogate import score
    from scripts.replay_scale import load_shard
    pol = SokuPolicy(20, 3, 5)
    stream = _write_stream(tmp_path, 1, pol, rows=256)
    sh = load_shard(next(stream.glob("batch_*.npz")))
    s0 = score(pol, sh)
    assert abs(s0["dL"]) < 1e-3 and s0["kl"] < 1e-5 and s0["ess"] > 0.999
    # one gradient-ascent step on the pg surrogate must raise it on this same batch
    p = SokuPolicy(20, 3, 5); p.load_state_dict(pol.state_dict()); p.train()
    obs = torch.from_numpy(sh["obs"].astype(np.float32)); act = torch.from_numpy(sh["act"].astype(np.float32))
    p.temperature = torch.from_numpy(sh["temp"])[:, None, None]; p.temperature_btn = torch.from_numpy(sh["temp_btn"])[:, None, None]
    lp, _ = p.log_prob_of(obs, torch.zeros(256, dtype=torch.long), act)
    loss = -(torch.exp(lp - torch.from_numpy(sh["logp_old"])) * torch.from_numpy(sh["adv"])).mean()
    opt = torch.optim.SGD(p.parameters(), lr=1e-5)
    loss.backward(); opt.step()
    p.temperature = p.temperature_btn = None
    assert score(p, sh)["dL"] > s0["dL"] + 1e-4


def test_replay_cli_runs_end_to_end_and_logs_stream_kl(tmp_path):
    from scripts.replay_scale import main as replay
    from sokubot.rl.state_critic import StateCritic
    pol = SokuPolicy(20, 3, 5)
    stream = _write_stream(tmp_path, 4, pol)
    critic = StateCritic(20, 3)
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-4)
    copt = torch.optim.AdamW(critic.parameters(), lr=1e-4)
    rates = tmp_path / "rates.json"
    rates.write_text(json.dumps([0.05] * 10))
    torch.save({"policy": pol.state_dict(), "reference": pol.state_dict(), "critic": critic.state_dict(),
                "opt": opt.state_dict(), "critic_opt": copt.state_dict(), "button_rates_path": str(rates)},
               tmp_path / "ck.pt")
    for k in (1, 2):
        out = tmp_path / f"out{k}"
        assert replay(["--stream", str(stream), "--ckpt", str(tmp_path / "ck.pt"), "--k", str(k), "--lr", "1e-4",
                       "--out", str(out), "--snap-every", "2"]) == 0
        recs = [json.loads(l) for l in (out / "log.jsonl").read_text().splitlines()]
        assert len(recs) == 4 // k and recs[-1]["micro_batches"] == 4 and all("stream_kl" in r for r in recs)
        assert (out / "policy_b0004.pt").exists()


def test_privileged_critic_cli_uses_action_ids_the_trunk_cannot_see(tmp_path):
    from scripts.critic_privileged import PrivCritic, kind_of, main as priv
    from sokubot.rl.state_critic import StateCritic
    assert [kind_of(x) for x in ("com", "self_v001", "bc-cirno-s0", "policy_v002442", "x")] == [0, 1, 2, 3, 4]
    rng = np.random.default_rng(0)
    d = tmp_path / "stream"
    d.mkdir()
    n = 1024
    for b in range(10):
        aid = rng.integers(0, 6, size=(n, 2)).astype(np.int16)
        ret = (aid[:, 1] - 2.5) * 0.3 + rng.normal(0, 0.05, n)               # the return depends on the opponent's id only
        np.savez(d / f"batch_{b:03d}.npz", obs=rng.normal(size=(n, 3, 20)).astype(np.float16),
                 ret=ret.astype(np.float32), value=np.zeros(n, np.float32), aid=aid,
                 tag=np.zeros(n, np.int16))
    (d / "meta.json").write_text(json.dumps({"tags": {"com": 0}}))
    critic = StateCritic(20, 3)
    torch.save({"critic": critic.state_dict()}, tmp_path / "ck.pt")
    m = PrivCritic(critic, head=True, kind=True, aid=True)
    o = torch.zeros(4, 3, 20)
    k, a = torch.zeros(4, dtype=torch.long), torch.zeros(4, 2, dtype=torch.long)
    assert torch.allclose(m.value(o, k, a), critic.value(o))                   # zero-init head: epoch 0 is the deployed critic
    out = tmp_path / "o.json"
    assert priv(["--stream", str(d), "--ckpt", str(tmp_path / "ck.pt"), "--variants", "head,aid",
                 "--val-every", "4", "--purge", "0", "--minibatch", "256", "--lr", "3e-4", "--epochs", "10",
                 "--json", str(out)]) == 0
    r = json.loads(out.read_text())["variants"]
    assert r["aid"]["best_ev_heldout"] > r["base"]["best_ev_heldout"] + 0.2    # the id is information the obs lacks


def test_replay_report_picks_the_best_usable_lr_and_counts_updates(tmp_path, capsys):
    from scripts.replay_report import main as report, predicted_relative, updates_to_reach
    assert abs(predicted_relative(1, 282_000) - 1.0) < 1e-9 and 0.54 < predicted_relative(16, 282_000) < 0.56
    assert updates_to_reach([(0, 0.0), (10, 1.0), (20, 3.0)], 2.0) == 15.0
    assert updates_to_reach([(0, 0.0), (10, 1.0)], 2.0) is None
    # synthetic grid: k=1 gains 4 by 128 micro-batches; k=4 at lr 2 gains 3 (the lr that blows up is "outside validity")
    gains = {("k1-lr2e-05", 128): 4.0, ("k1-lr2e-05", 64): 2.0, ("k4-lr4e-05", 128): 3.0, ("k4-lr4e-05", 64): 2.4,
             ("k4-lr0.00016", 128): 9.0}
    held = {}
    for tag in ("a", "b"):
        held[tag] = {}
        for (run, s), g in gains.items():
            (tmp_path / tag / run).mkdir(parents=True, exist_ok=True)
            k = int(run.split("-")[0][1:])
            (tmp_path / tag / run / "log.jsonl").write_text("\n".join(json.dumps(
                {"update": i, "kl": 0.01, "stream_kl": 0.02, "grad_norm": 2.0}) for i in range(4)))
            wild = run == "k4-lr0.00016"
            held[tag][f"{tag}/{run}@{s}"] = {"dL": {"mean": g * 1e-3, "se": 1e-4}, "kl": {"mean": 0.5 if wild else 0.02, "se": 0},
                                             "ess": {"mean": 0.1 if wild else 0.9, "se": 0}}
    (tmp_path / "heldout").mkdir()
    for tag in ("a", "b"):
        for run in {r for r, _ in gains}:
            (tmp_path / "heldout" / f"{tag}-{run}.json").write_text(json.dumps(
                {k: v for k, v in held[tag].items() if f"/{run}@" in k}))
    assert report(["--replay", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "OUTSIDE VALIDITY" in out                       # the 9.0 gain at ESS 0.1 must not win
    line = [l for l in out.splitlines() if l.startswith("  4 ") or l.lstrip().startswith("4 ")][0]
    assert "0.75" in line                                  # 3.0 / 4.0 of the 1x gain, not 9.0 / 4.0


def test_progressive_validation_pairs_each_arm_with_the_frozen_control(tmp_path, capsys):
    from scripts.replay_report import main as report, pre_series, block_se
    rng = np.random.default_rng(0)
    rows = rng.normal(0, 0.5e-3, 64)                    # data noise common to every arm (same rows)

    def write(tag, run, k, drift, ess=0.9):
        d = tmp_path / tag / run
        d.mkdir(parents=True)
        per_mb = rows + drift * np.arange(64)           # this arm gains `drift` per micro-batch over its start
        (d / "log.jsonl").write_text("\n".join(json.dumps(
            {"update": u + 1, "micro_batches": (u + 1) * k, "kl": 0.01, "stream_kl": 0.02, "grad_norm": 1.0,
             "pre_dL_mb": per_mb[u * k:(u + 1) * k].tolist(), "pre_dL": float(per_mb[u * k:(u + 1) * k].mean()),
             "pre_kl": 0.02, "pre_ess": ess}) for u in range(64 // k)))
    for tag in ("a", "b"):
        write(tag, "k1-lr0", 1, -1e-5)                  # the frozen control falls behind the moving stream
        write(tag, "k1-lr2e-05", 1, 0.0)                # 1x tracks the stream: gain over start = +1e-5/micro-batch
        write(tag, "k4-lr4e-05", 4, -0.5e-5)            # a slower arm: gain over the control 0.5e-5 per micro-batch
        write(tag, "k4-lr0.00016", 4, 3e-5, ess=0.1)    # a fast arm that is outside the surrogate's validity
    (tmp_path / "heldout").mkdir()
    assert abs(pre_series({"log": [{"pre_dL_mb": [1.0, 2.0]}, {"pre_dL_mb": [3.0]}]}).sum() - 6.0) < 1e-12
    assert block_se(np.arange(32.0)) > 0
    assert report(["--replay", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "PROGRESSIVE VALIDATION" in out and "OUTSIDE VALIDITY" in out
    best = [l for l in out.splitlines() if l.startswith("  stream a k= 4")][0]
    assert "4e-05" in best and "0.50x of 1x" in best      # the invalid fast arm must not win; ratio = 0.5e-5 / 1e-5


def test_replay_shuffle_adv_control_keeps_scores_on_true_advantages(tmp_path):
    from scripts.replay_scale import main as replay
    from sokubot.rl.state_critic import StateCritic
    pol = SokuPolicy(20, 3, 5)
    stream = _write_stream(tmp_path, 2, pol)
    critic = StateCritic(20, 3)
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-4)
    copt = torch.optim.AdamW(critic.parameters(), lr=1e-4)
    rates = tmp_path / "rates.json"
    rates.write_text(json.dumps([0.05] * 10))
    torch.save({"policy": pol.state_dict(), "reference": pol.state_dict(), "critic": critic.state_dict(),
                "opt": opt.state_dict(), "critic_opt": copt.state_dict(), "button_rates_path": str(rates)}, tmp_path / "ck.pt")
    out = {}
    for name, extra in (("true", []), ("shuf", ["--shuffle-adv"])):
        o = tmp_path / name
        assert replay(["--stream", str(stream), "--ckpt", str(tmp_path / "ck.pt"), "--k", "1", "--lr", "1e-3", "--out", str(o),
                       "--snap-every", "99", *extra]) == 0
        out[name] = [json.loads(l) for l in (o / "log.jsonl").read_text().splitlines()]
    assert out["true"][0]["pre_dL_mb"] == out["shuf"][0]["pre_dL_mb"]      # update 1 is scored before any training
    assert out["true"][1]["pre_dL_mb"] != out["shuf"][1]["pre_dL_mb"]      # the policies diverged: different training signal
