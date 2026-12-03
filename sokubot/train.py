"""LeWorldModel training loop.

    L = L_pred + lambda * SIGReg(Z),    lambda = 0.1

No stop-gradient, no EMA, no target encoder, no auxiliary heads. Gradients flow
through every term and all parameters are optimised jointly (LeWM Sec. 3.1).

Run:
    python -m sokubot.train --preset pusht --data-root data/pusht --device cuda
    python -m sokubot.train --preset soku  --data-root /path/to/dataset --device cuda
    python -m sokubot.train --preset tiny  --data-root data/pusht-tiny --steps 20
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, IterableDataset

from .config import Config
import torch.nn.functional as F

from .losses import prediction_loss, sigreg_stepwise
from .model.world_model import LeWorldModel


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def effective_rank(z: torch.Tensor) -> float:
    """Entropy-based effective rank of the latent covariance.

    DO NOT USE THIS TO DETECT COLLAPSE. It is logged because it is cheap and
    occasionally suggestive, but measured on this codebase it is actively
    misleading in both directions:

        lambda    R^2 (probe)  latent_var   eff_rank
        0.0            0.097       0.000      59.47   <- fully collapsed
        0.03           0.092       0.000      45.18   <- fully collapsed
        0.1            0.242       0.935       3.45   <- best
        1.0            0.179       0.952      12.27   <- over-regularised

    A collapsed latent scores *near the maximum*. Once the projector's output is
    constant, BatchNorm divides it by ~zero and what survives is float noise --
    which is isotropic, so its covariance spectrum is flat and its entropy is
    high. Meanwhile the best model reads 3.45, because PushT genuinely has about
    five degrees of freedom and a good encoder finds them; above that, rank
    climbs with lambda as SIGReg pushes toward isotropy. The number tracks
    lambda, not quality.

    `latent_var` is the reliable cheap signal (0 means collapsed), and
    `probe.py` is the real measure. See README.

    This is a diagnostic and must never be able to crash training, hence float64
    on CPU, diagonal jitter, and a bare except: eigvalsh can fail to converge on
    an ill-conditioned covariance during a transient loss spike, which is
    exactly when the number is most wanted.
    """
    try:
        with torch.autocast(device_type=z.device.type, enabled=False):
            zc = (z - z.mean(0, keepdim=True)).float()
            cov = (zc.T @ zc) / max(1, zc.shape[0] - 1)
            cov = cov.double().cpu()
            cov = cov + 1e-6 * torch.eye(cov.shape[0], dtype=cov.dtype)
            ev = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
            p = ev / ev.sum()
            return float(torch.exp(-(p * p.log()).sum()).item())
    except Exception:
        return float("nan")


def lr_at(step: int, cfg: Config) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    prog = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps))
    return cfg.lr * (0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """AdamW with weight decay switched off for norms, biases and embeddings."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or any(k in name for k in ("pos_embed", "cls_token", "offset")):
            no_decay.append(p)
        else:
            decay.append(p)
    fused = cfg.fused_optimizer and cfg.device.startswith("cuda")
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=cfg.betas,
        fused=fused or None,
    )


def enable_fast_math(cfg: Config) -> None:
    """Backend switches that trade a little precision for throughput."""
    if cfg.tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    # Fixed shapes every step, so let cuDNN pick the best algorithm once.
    torch.backends.cudnn.benchmark = True


_STATE_PW = None


def _state_pos_weight() -> torch.Tensor:
    """Per-channel positive weights for the binary state channels, built once.

    The values come from measured base rates and never change, so constructing
    the tensor on every training step would be a pointless allocation on the
    hot path.
    """
    global _STATE_PW
    if _STATE_PW is None:
        from .model.state_head import default_pos_weight
        _STATE_PW = default_pos_weight()
    return _STATE_PW


def compute_losses(
    model: LeWorldModel, batch: Dict, cfg: Config, want_metrics: bool = True
) -> Tuple[torch.Tensor, Dict[str, float]]:
    device = next(model.parameters()).device
    # obs may arrive as uint8 (cfg.loader_uint8); the encoder normalises it on
    # device, so nothing here needs to know which.
    obs = batch["obs"].to(device, non_blocking=True)          # [B, T, 3, S, S]
    actions = batch["actions"].to(device, non_blocking=True)  # [B, T, ticks, A]

    out = model(obs, actions)
    # STOP-GRADIENT ON THE TARGET, optionally.
    #
    # The encoder receives prediction gradient from BOTH sides of this loss:
    # through `zhat = predictor(encode(obs))`, and through the target `z`
    # itself. The second path is pressure to make future latents EASY TO
    # PREDICT, and the cheapest way to satisfy it is to stop representing
    # whatever moves -- which is exactly the position we need.
    #
    # Measured: a randomly-initialised encoder reads the play-area mirror at
    # probe_play 0.90 on real frames, and 300 steps of training takes it to
    # 0.77 -- identically with SIGReg, the HUD head and the counterfactual term
    # each switched off, and identically with all of them off at once. Nothing
    # in the auxiliary objective is responsible; the next-latent prediction is.
    #
    # Detaching the target is what I-JEPA and BYOL do for the same reason, and
    # it removes that path by construction rather than trying to outweigh it.
    target = out.z.detach() if getattr(cfg, "pred_detach_target", False) else out.z
    l_pred = prediction_loss(out.zhat, target)
    l_sig = sigreg_stepwise(out.z, cfg)
    total = l_pred + cfg.lambda_sigreg * l_sig

    # ---- action discrimination, carried throughout rather than bolted on ----
    # `scripts/archive/pixel_world_model/finetune_action.py` bought this as a 12k-step post-hoc fine-tune:
    # discrimination 1.3869 -> 0.118 nats, at a cost of skill 0.8642 -> 0.7948.
    # Phase 1 then measured that any further predictive fine-tuning erodes it
    # again -- held-out action->return correlation at h=4 fell from +0.2622 to
    # +0.1938 (unrolled loss) and +0.1545 (one-step). A property that decays
    # under ordinary training belongs in the objective, not in a finishing step.
    l_cf = torch.zeros((), device=device)
    if cfg.cf_coef > 0:
        from scripts.archive.pixel_world_model.finetune_action import counterfactual_loss
        l_cf, cf_acc = counterfactual_loss(model, out.z, actions, cfg.cf_negatives)
        total = total + cfg.cf_coef * l_cf
    else:
        cf_acc = torch.zeros((), device=device)

    # ---- supervised HUD readout ----
    # Nothing else in the objective asks the latent to carry the state the reward
    # reads, and the cost is measured: the encoder degrades health to a residual
    # of 0.117 where data/hud.py reads 0.012 from the same pixels. Labels are free
    # and human-validated; see data/hud.read_frame_hud.
    # ---- inverse dynamics: what the representation is FOR ----
    # Prediction shapes the latent toward what is easy to predict, which is how
    # position, spirit and projectiles were lost while health and the KO banner
    # survived (spatial_probe: AUC 0.540 for the characters swapping sides
    # against 0.956 for the HUD swapping sides). Naming the buttons that caused a
    # transition requires keeping what distinguishes them, so this pulls the
    # opposite way, and its gradient reaches the encoder on purpose.
    l_idm = torch.zeros((), device=device)
    idm_metrics: Dict[str, float] = {}
    if getattr(cfg, "idm_coef", 0.0) > 0 and model.idm_head is not None:
        from .model.inverse_dynamics import inverse_dynamics_loss
        l_idm, idm_metrics = inverse_dynamics_loss(
            model.idm_head, out.z, actions,
            pos_weight=getattr(cfg, "idm_pos_weight", 1.0))
        total = total + cfg.idm_coef * l_idm

    l_hud = torch.zeros((), device=device)
    if cfg.hud_coef > 0 and "hud" in batch:
        hud = batch["hud"].to(device, non_blocking=True)       # [B, T, N_HUD]
        l_hud = F.mse_loss(model.predict_hud(out.z), hud)
        total = total + cfg.hud_coef * l_hud

    state_metrics: dict = {}
    if getattr(cfg, "state_coef", 0.0) > 0 and "state" in batch:
        from .model.state_head import state_loss
        st = batch["state"].to(device, non_blocking=True)   # [B, T, 2, C]
        valid = batch.get("state_valid")
        valid = valid.to(device, non_blocking=True) if valid is not None else None
        l_state, state_metrics = state_loss(
            model.predict_state(out.z), st, valid,
            pos_weight=_state_pos_weight().to(out.z.device))
        total = total + cfg.state_coef * l_state

        # The same frames with ONLY the play area mirrored, labelled with the
        # sign of dx and facing flipped. The HUD is byte-identical between the
        # pair, so it carries no information about the answer and the encoder
        # cannot use it -- which is the point, because it currently does:
        # mirroring the whole frame is detectable at AUC 0.958 and mirroring
        # just the play area at 0.620.
        if getattr(cfg, "mirror_coef", 0.0) > 0:
            from .model.state_head import (mirror_play, mirror_projectiles,
                                           mirror_targets)
            obs_m = mirror_play(batch["obs"].to(device, non_blocking=True))
            zm = model.encode(obs_m.reshape(-1, *obs_m.shape[-3:]).float() / 255.0
                              if obs_m.dtype == torch.uint8 else
                              obs_m.reshape(-1, *obs_m.shape[-3:]))
            zm = zm.reshape(*obs_m.shape[:2], -1)
            # `mirror_targets` returns a channel MASK as well as the flipped
            # labels, and the mask is not optional. Absolute `x` has no correct
            # value under an image mirror -- the reflection is about the camera
            # centre and the camera pans with the action -- so training it here
            # would teach a false relationship on every off-centre frame.
            st_m, ch_mask = mirror_targets(st)
            l_mirror, mirror_metrics = state_loss(
                model.predict_state(zm), st_m, valid,
                pos_weight=_state_pos_weight().to(zm.device),
                channel_mask=ch_mask.to(zm.device))
            total = total + cfg.mirror_coef * l_mirror
            state_metrics["mirror_loss"] = mirror_metrics["state_loss"]
            state_metrics["mirror_dx_r2"] = mirror_metrics.get("state_dx_r2", 0.0)

            if getattr(cfg, "proj_coef", 0.0) > 0 and "proj" in batch:
                from .model.state_head import projectile_loss
                pj_m = mirror_projectiles(
                    batch["proj"].to(device, non_blocking=True))
                l_pm, _ = projectile_loss(model.predict_projectiles(zm), pj_m,
                                          valid)
                total = total + cfg.mirror_coef * cfg.proj_coef * l_pm

    # Projectiles. Outside the state block because it is a separate label with
    # its own presence masking, and a corpus can carry one without the other.
    if getattr(cfg, "proj_coef", 0.0) > 0 and "proj" in batch:
        from .model.state_head import projectile_loss
        pj = batch["proj"].to(device, non_blocking=True)     # [B,T,2,slots,F]
        pvalid = batch.get("state_valid")
        pvalid = (pvalid.to(device, non_blocking=True)
                  if pvalid is not None else None)
        l_proj, proj_metrics = projectile_loss(
            model.predict_projectiles(out.z), pj, pvalid)
        total = total + cfg.proj_coef * l_proj
        state_metrics.update(proj_metrics)

    # Every entry below ends in .item(), which synchronises the GPU and drains
    # the pipeline, and effective_rank runs a CPU eigendecomposition on top.
    # Skipping it on non-logging steps is most of what `metrics_every` buys.
    if not want_metrics:
        return total, {}

    with torch.no_grad():
        flat = out.z.reshape(-1, cfg.latent_dim)
        metrics = {
            "loss": float(total.item()),
            "l_pred": float(l_pred.item()),
            "l_sigreg": float(l_sig.item()),
            "l_cf": float(l_cf.item()),
            "l_idm": float(l_idm.item()),
            **idm_metrics,
            **state_metrics,
            "cf_acc": float(cf_acc.item()) if cfg.cf_coef > 0 else 0.0,
            "l_hud": float(l_hud.item()),
            "latent_var": float(flat.var(dim=0).mean().item()),
            "eff_rank": effective_rank(flat.detach()),
        }
    return total, metrics


def make_loader(dataset: Dataset, cfg: Config) -> DataLoader:
    iterable = isinstance(dataset, IterableDataset)
    kw = {}
    if cfg.num_workers > 0:
        kw["persistent_workers"] = True
        kw["prefetch_factor"] = cfg.prefetch_factor
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=not iterable,
        drop_last=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.device.startswith("cuda"),
        **kw,
    )


def train(
    cfg: Config,
    dataset: Dataset,
    steps: Optional[int] = None,
    log_every: int = 10,
    ckpt_dir: Optional[str | Path] = None,
    ckpt_every: int = 1000,
    model: Optional[LeWorldModel] = None,
    verbose: bool = True,
    callback=None,
    callback_every: int = 0,
):
    """Train `model` on `dataset` for `steps` optimiser steps.

    `callback(model, step, history)` runs every `callback_every` steps and at the
    end. Use it for periodic evaluation rather than calling this function in
    chunks: a fresh call rebuilds the optimiser (discarding Adam's moments) and
    restarts `step` at 0, which restarts the warmup and the cosine decay. Chunked
    training therefore does not produce the same model as one continuous run, and
    the difference is not small -- it is a sawtooth learning rate with periodic
    loss of momentum.
    """
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    steps = steps or cfg.total_steps

    enable_fast_math(cfg)
    model = (model or LeWorldModel(cfg)).to(device)
    loader = make_loader(dataset, cfg)
    # Build the optimiser against the eager module: torch.compile returns a
    # wrapper sharing the same parameters, but binding the optimiser to the
    # original keeps checkpointing and the AdaJEPA adapter working on plain
    # module paths.
    opt = build_optimizer(model, cfg)
    step_model = model
    if cfg.compile:
        step_model = torch.compile(model, mode=cfg.compile_mode)

    use_amp = device.type == "cuda" and cfg.amp_dtype in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and cfg.amp_dtype == "fp16"))

    model.train()
    history = []
    it = iter(loader)
    t0 = time.time()
    nonfinite = torch.zeros((), dtype=torch.long, device=device)
    seen_bad = 0

    for step in range(steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        opt.zero_grad(set_to_none=True)

        want = (cfg.metrics_every <= 0 or step % cfg.metrics_every == 0
                or step % log_every == 0 or step == steps - 1
                or (callback_every and (step + 1) % callback_every == 0))
        if use_amp:
            with torch.autocast("cuda", dtype=amp_dtype):
                total, metrics = compute_losses(step_model, batch, cfg, want_metrics=want)
        else:
            total, metrics = compute_losses(step_model, batch, cfg, want_metrics=want)

        # Non-finite detection without a per-step sync. `if not torch.isfinite(x)`
        # reads a GPU scalar on the host and drains the pipeline exactly like the
        # metrics do, so instead the count accumulates on device and is read on
        # metric steps. A bad step still lands in the weights, but bf16 carries
        # fp32's exponent range and gradients are clipped, so this has not fired
        # in any run so far -- and it is reported rather than silently ignored.
        nonfinite += (~torch.isfinite(total.detach())).long()
        if want:
            n_bad = int(nonfinite.item())
            if n_bad > seen_bad:
                print(f"step {step:6d} | WARNING: {n_bad - seen_bad} non-finite "
                      f"loss(es) since last check")
                seen_bad = n_bad

        if use_amp:
            scaler.scale(total).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

        if metrics:
            metrics["step"] = step
            metrics["lr"] = opt.param_groups[0]["lr"]
            history.append(metrics)

        if ckpt_dir and ckpt_every and step > 0 and step % ckpt_every == 0:
            save_checkpoint(model, cfg, ckpt_dir, step)
        if callback and callback_every and (step + 1) % callback_every == 0:
            callback(model, step + 1, history)
        if verbose and metrics and (step % log_every == 0 or step == steps - 1):
            # `idm_acc` is shown only when the term is active, so runs without it
            # keep their existing line format. It is shown *at all* because the
            # first inverse-dynamics run printed loss, pred and sigreg and left
            # the one quantity the run existed to move invisible until the eval.
            extra = (f"| idm {metrics['idm_acc']:5.3f} "
                     if "idm_acc" in metrics else "")
            print(
                f"step {step:6d} | loss {metrics['loss']:8.4f} "
                f"| pred {metrics['l_pred']:7.4f} | sigreg {metrics['l_sigreg']:7.4f} "
                f"{extra}"
                f"| var {metrics['latent_var']:6.3f} | erank {metrics['eff_rank']:7.2f} "
                f"| {(time.time() - t0) / (step + 1):5.2f}s/it"
            )

    if ckpt_dir:
        save_checkpoint(model, cfg, ckpt_dir, steps)
    return model, history


def save_checkpoint(model: LeWorldModel, cfg: Config, ckpt_dir: str | Path, step: int) -> Path:
    d = Path(ckpt_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "sokubot.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg, "step": step}, path)
    return path


def build_dataset(cfg: Config, preset: str, data_root: str):
    if preset == "soku":
        from .data.soku import build_soku_dataset

        return build_soku_dataset(cfg, [data_root])
    from .data.window import EpisodeWindowDataset

    return EpisodeWindowDataset(cfg, data_root)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", choices=["pusht", "soku", "tiny"], default="pusht")
    ap.add_argument("--data-root", required=True,
                    help="dir of .npz episodes (pusht/tiny) or of Soku capture manifests")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--log-json", default=None, help="write per-step metrics here")
    args = ap.parse_args()

    cfg = {"pusht": Config.pusht, "soku": Config.soku, "tiny": Config.tiny}[args.preset]()
    cfg.device = args.device
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers

    model = LeWorldModel(cfg)
    rep = model.param_report()
    print("parameters: " + ", ".join(f"{k} {v/1e6:.3f}M" for k, v in rep.items()))

    dataset = build_dataset(cfg, args.preset, args.data_root)
    _, history = train(cfg, dataset, steps=args.steps, ckpt_dir=args.ckpt_dir, model=model)

    if args.log_json:
        Path(args.log_json).write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
