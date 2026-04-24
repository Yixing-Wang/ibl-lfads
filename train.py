"""
Training pipeline for SingleRegionLFADS on IBL MOs spike data.

Config is the `TrainConfig` dataclass at the top of this file. Values are
anchored to Table S1 (Exp 4) of the MR-LFADS paper where pinned, and flagged
as our choice otherwise. See docstring on `TrainConfig` for details.

Wandb logging:
  Set WANDB_API_KEY or run `wandb login` once before --wandb_mode online.
  Use --wandb_mode disabled for offline iteration.

Usage:
  python train.py                         # uses TrainConfig defaults
  python train.py --wandb_mode disabled   # local sanity run, no wandb
  python train.py --n_epochs 50 --lr 2e-3 # override specific knobs
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

import wandb

from data import IBLMosDataset, TOP_CANDIDATES
from model import (
    SingleRegionLFADS,
    SingleRegionLfadsConfig,
    single_region_lfads_loss,
)


# Anchor relative paths (ckpt_dir, wandb dir) to this script's directory,
# so launching from any working dir (VSCode run button, terminal, etc.) is
# consistent.
SCRIPT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    """Training config for SR-LFADS on IBL MOs spike data.

    Values are anchored to Table S1 (Experiment 4) where the paper pins them,
    and otherwise noted as our choice.

    Table S1 pins:
      - beta_g0 = 1e-4
      - u_dim = 8
      - initial LR = 4e-3, min 1e-5

    Table S1 footer rule (resolved at runtime in main()):
      - generator_hidden_size = 2 * n_neurons   (set to -1 sentinel)
      - factors_dim           = n_neurons       (set to -1 sentinel)

    NOT pinned by Table S1 — our choice:
      - encoder_hidden_size, controller_hidden_size (128)
      - beta_u_max (paper searches this via TPE; 1e-3 is a placeholder)
      - n_epochs, u_start_epoch, u_increase_epoch: scaled down from paper's
        350/50/200 to a 25/4/14 schedule for short iteration. Proportions
        (~16% pure AE, ~56% ramp, ~28% at max) are close to paper's.
    """
    # data
    session: str = 'CSHL046'
    bin_size: float = 0.01
    pre_time: float = 0.10
    post_time: float = 1.50
    rt_cutoff_s: float = 1.0
    val_frac: float = 0.10                # trial-level holdout fraction
    split_seed: int = 0                   # seed for trial split
    held_out_neuron_frac: float = 0.10    # neuron-level holdout fraction (stratified by sub-region)
    neuron_split_seed: int = 0            # seed for neuron split

    # model dims (-1 sentinel resolved in main() from n_neurons)
    encoder_hidden_size: int = 128
    controller_hidden_size: int = 128
    generator_hidden_size: int = -1       # -> 2 * n_neurons
    factors_dim: int = -1                 # -> n_neurons
    u_dim: int = 8                        # Table S1 N_u for Exp 4

    # optim
    lr: float = 4e-3                      # Table S1 initial LR
    lr_min: float = 1e-5                  # Table S1 LR floor
    lr_patience: int = 5
    lr_factor: float = 0.5
    weight_decay: float = 0.0
    batch_size: int = 32
    n_epochs: int = 250                    # scaled from Table S1 350 for short iteration

    # KL schedule (linear ramp on beta_u). Scaled from paper's 50/200 @ 350 epochs.
    beta_g0: float = 1e-4
    beta_u_max: float = 1e-3              # placeholder; paper searches this
    u_start_epoch: int = 4                # ~16% of training, matches paper's ~14%
    u_increase_epoch: int = 14            # ~56% of training, matches paper's ~57%
    prior_var: float = 1.0

    # logging
    wandb_project: str = 'LFADS'
    wandb_entity: str = 'DarwinNeuron'
    wandb_run_name: Optional[str] = None  # None -> wandb auto-name
    wandb_mode: str = 'online'            # online / offline / disabled
    log_every_n_steps: int = 10
    ckpt_every_n_epochs: int = 5
    ckpt_dir: str = 'runs'
    device: str = 'cuda'
    seed: int = 0


# ---------------------------------------------------------------------------
# Schedule helpers
# ---------------------------------------------------------------------------

def linear_warmup(epoch: int, start: int, length: int, max_value: float) -> float:
    """beta_t: 0 until `start`, then linearly ramps to max_value over `length` epochs."""
    if epoch < start:
        return 0.0
    if length <= 0 or epoch >= start + length:
        return max_value
    return max_value * (epoch - start) / length


# ---------------------------------------------------------------------------
# Train / val
# ---------------------------------------------------------------------------

def run_epoch(
    model: SingleRegionLFADS,
    loader: DataLoader,
    cfg: TrainConfig,
    beta_u: float,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    device: torch.device,
):
    """One pass through `loader`. Trains if optimizer is provided, else evals."""
    is_train = optimizer is not None
    model.train(is_train)

    sums = {'loss': 0.0, 'nll': 0.0, 'kl_g0': 0.0, 'kl_u': 0.0}
    n_trials = 0

    desc = f"epoch {epoch} {'train' if is_train else 'val'}"
    pbar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for step, (x_pre, x, _x_held) in enumerate(pbar):
        x_pre = x_pre.to(device).float()
        x = x.to(device).float()

        with torch.set_grad_enabled(is_train):
            out = model(x_pre, x)
            losses = single_region_lfads_loss(
                rates=out['rates'],
                x=x,
                g0_mu=out['g0_mu'],
                g0_logvar=out['g0_logvar'],
                u_mu=out['u_mu'],
                u_logvar=out['u_logvar'],
                beta_g0=cfg.beta_g0,
                beta_u=beta_u,
                prior_var=cfg.prior_var,
            )

        if is_train:
            optimizer.zero_grad()
            losses['loss'].backward()
            optimizer.step()

            if step % cfg.log_every_n_steps == 0:
                wandb.log({
                    'step/loss':   losses['loss'].item(),
                    'step/nll':    losses['nll'].item(),
                    'step/kl_g0':  losses['kl_g0'].item(),
                    'step/kl_u':   losses['kl_u'].item(),
                    'step/beta_u': beta_u,
                    'step/lr':     optimizer.param_groups[0]['lr'],
                    'step/epoch':  epoch,
                })

        bs = x.shape[0]
        n_trials += bs
        for k in sums:
            sums[k] += losses[k].item() * bs

        pbar.set_postfix(nll=f"{losses['nll'].item():.1f}", refresh=False)

    return {k: v / n_trials for k, v in sums.items()}


def baseline_poisson_nll_per_trial(loader: DataLoader, device: torch.device) -> float:
    """NLL of a constant-mean-rate Poisson model on the kept neurons.
    Sanity check for the loss scale.
    """
    total_count = 0.0
    total_bins = 0
    n_trials = 0
    for batch in loader:
        x = batch[1].to(device).float()  # x_kept
        total_count += x.sum().item()
        total_bins += x.numel()
        n_trials += x.shape[0]
    if n_trials == 0:
        return float('nan')
    mean_rate = total_count / total_bins
    nll_per_trial = 0.0
    eps = 1e-12
    for batch in loader:
        x = batch[1].to(device).float()
        rate = torch.full_like(x, mean_rate + eps)
        nll = -torch.distributions.Poisson(rate).log_prob(x).sum(dim=(1, 2)).mean()
        nll_per_trial += nll.item() * x.shape[0]
    return nll_per_trial / n_trials


# ---------------------------------------------------------------------------
# Co-smoothing R² (held-out neurons via post-hoc linear decoder)
# ---------------------------------------------------------------------------

def _collect_factors_and_held(
    model: SingleRegionLFADS,
    loader: DataLoader,
    device: torch.device,
):
    """Run the model in eval mode over `loader`, return factors and x_held
    flattened across (trial, time). Skips the t=0 factor element so factors
    align with the rates produced from t=1..T.
    Returns: F shape (n_samples, n_fac), Y shape (n_samples, n_held)."""
    model.eval()
    fac_chunks, held_chunks = [], []
    with torch.no_grad():
        for x_pre, x_kept, x_held in loader:
            x_pre = x_pre.to(device).float()
            x_kept = x_kept.to(device).float()
            out = model(x_pre, x_kept)
            # factors: [B, T+1, N_fac] including f_0 at index 0; drop t=0 so
            # factors line up with the post-stim window of x_held [B, T, N_held].
            fac = out['factors'][:, 1:, :]
            fac_chunks.append(fac.reshape(-1, fac.shape[-1]).cpu().numpy())
            held_chunks.append(x_held.reshape(-1, x_held.shape[-1]).numpy())
    if not fac_chunks:
        return np.zeros((0, 0)), np.zeros((0, 0))
    return np.concatenate(fac_chunks, axis=0), np.concatenate(held_chunks, axis=0)


def cosmoothing_r2(
    model: SingleRegionLFADS,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    ridge_alpha: float = 1.0,
):
    """Fit a ridge decoder factors -> held-out neuron counts on TRAIN trials,
    evaluate on both TRAIN and VAL trials. The train-set R² is biased upward
    (ridge fit on it) but its gap to val R² is a useful overfit diagnostic.

    Returns NaNs if there are no held-out neurons.
    """
    nan_result = {
        'r2_pooled':          float('nan'),
        'r2_mean_per_neuron': float('nan'),
        'r2_per_neuron':      np.array([]),
        'r2_pooled_train':    float('nan'),
        'r2_mean_per_neuron_train': float('nan'),
    }
    F_tr, Y_tr = _collect_factors_and_held(model, train_loader, device)
    F_val, Y_val = _collect_factors_and_held(model, val_loader, device)
    if Y_tr.shape[1] == 0 or F_tr.shape[0] == 0 or F_val.shape[0] == 0:
        return nan_result

    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    reg = Ridge(alpha=ridge_alpha)
    reg.fit(F_tr, Y_tr)
    Y_pred_tr  = reg.predict(F_tr)
    Y_pred_val = reg.predict(F_val)
    return {
        'r2_pooled':                float(r2_score(Y_val, Y_pred_val, multioutput='variance_weighted')),
        'r2_mean_per_neuron':       float(r2_score(Y_val, Y_pred_val, multioutput='uniform_average')),
        'r2_per_neuron':            r2_score(Y_val, Y_pred_val, multioutput='raw_values'),
        'r2_pooled_train':          float(r2_score(Y_tr,  Y_pred_tr,  multioutput='variance_weighted')),
        'r2_mean_per_neuron_train': float(r2_score(Y_tr,  Y_pred_tr,  multioutput='uniform_average')),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg: TrainConfig):
    # 1. Seed
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = torch.device(cfg.device)

    # 2. Data
    eid, probe_name, sorter, _, _ = TOP_CANDIDATES[cfg.session]
    print(f"[data] loading session={cfg.session} eid={eid} sorter={sorter}")
    dataset = IBLMosDataset(
        eid=eid,
        probe_name=probe_name,
        sorter=sorter,
        bin_size=cfg.bin_size,
        pre_time=cfg.pre_time,
        post_time=cfg.post_time,
        rt_cutoff_s=cfg.rt_cutoff_s,
        held_out_frac=cfg.held_out_neuron_frac,
        neuron_split_seed=cfg.neuron_split_seed,
    )
    print(f"[data] n_trials={dataset.n_trials} "
          f"n_kept={dataset.n_kept} n_held={dataset.n_held} "
          f"pre_bins={dataset.pre_bins} post_bins={dataset.post_bins}")

    # 3. Train/val split (trial-level)
    n_val = max(1, int(round(cfg.val_frac * dataset.n_trials)))
    n_train = dataset.n_trials - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(cfg.split_seed),
    )

    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader   = DataLoader(val_set,   batch_size=cfg.batch_size, shuffle=False, drop_last=False)
    print(f"[data] train={n_train} val={n_val}")

    # 4. Resolve n_neurons-dependent dims (Table S1 footer: N_gen=2*N_neu, N_fac=N_neu)
    if cfg.generator_hidden_size <= 0:
        cfg.generator_hidden_size = 2 * dataset.n_neurons
        print(f"[cfg] generator_hidden_size resolved to {cfg.generator_hidden_size} (2*n_neurons)")
    if cfg.factors_dim <= 0:
        cfg.factors_dim = dataset.n_neurons
        print(f"[cfg] factors_dim resolved to {cfg.factors_dim} (n_neurons)")

    # 5. Model
    model_cfg = SingleRegionLfadsConfig(
        nb_neurons=dataset.n_neurons,
        encoder_hidden_size=cfg.encoder_hidden_size,
        controller_hidden_size=cfg.controller_hidden_size,
        generator_hidden_size=cfg.generator_hidden_size,
        factors_dim=cfg.factors_dim,
        u_dim=cfg.u_dim,
    )
    model = SingleRegionLFADS(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] params={n_params:,}")

    # 5. Optim + scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=cfg.lr_factor, patience=cfg.lr_patience, min_lr=cfg.lr_min,
    )

    # 6. Wandb — caller (__main__ block or sweep agent) is responsible for
    # wandb.init() BEFORE calling main(). We just add dataset info to the
    # already-initialized run's config.
    if wandb.run is not None:
        wandb.config.update(
            {'n_kept': dataset.n_kept, 'n_held': dataset.n_held,
             'n_trials': dataset.n_trials, 'n_params': n_params},
            allow_val_change=True,
        )

    run_id = wandb.run.id if wandb.run is not None and wandb.run.id else f"local-{int(time.time())}"
    ckpt_base = Path(cfg.ckpt_dir)
    if not ckpt_base.is_absolute():
        ckpt_base = SCRIPT_DIR / ckpt_base
    ckpt_root = ckpt_base / run_id
    ckpt_root.mkdir(parents=True, exist_ok=True)
    print(f"[ckpt] dir={ckpt_root}")

    # 7. Sanity baseline
    baseline_nll = baseline_poisson_nll_per_trial(val_loader, device)
    print(f"[sanity] constant-mean-rate Poisson NLL per trial (val) = {baseline_nll:.2f}")
    wandb.log({'sanity/baseline_val_nll_per_trial': baseline_nll})

    # 8. Train
    best_val = math.inf
    epoch_bar = tqdm(range(cfg.n_epochs), desc='epochs', dynamic_ncols=True)
    for epoch in epoch_bar:
        beta_u = linear_warmup(epoch, cfg.u_start_epoch, cfg.u_increase_epoch, cfg.beta_u_max)

        t0 = time.time()
        train_metrics = run_epoch(model, train_loader, cfg, beta_u, optimizer, epoch, device)
        val_metrics   = run_epoch(model, val_loader,   cfg, beta_u, optimizer=None,
                                  epoch=epoch, device=device)
        cosmo = cosmoothing_r2(model, train_loader, val_loader, device)
        dt = time.time() - t0

        # Skip the scheduler during KL warmup (beta_u is still rising). Val NLL
        # can legitimately plateau/rise here as the regularizer fights
        # reconstruction; feeding it to ReduceLROnPlateau would spuriously halve
        # the LR. Resume once beta_u has reached its max.
        warmup_end = cfg.u_start_epoch + cfg.u_increase_epoch
        if epoch >= warmup_end:
            scheduler.step(val_metrics['nll'])

        log_payload = {
            **{f'train/{k}': v for k, v in train_metrics.items()},
            **{f'val/{k}':   v for k, v in val_metrics.items()},
            'train/cosmo_r2_pooled':          cosmo['r2_pooled_train'],
            'train/cosmo_r2_mean_per_neuron': cosmo['r2_mean_per_neuron_train'],
            'val/cosmo_r2_pooled':            cosmo['r2_pooled'],
            'val/cosmo_r2_mean_per_neuron':   cosmo['r2_mean_per_neuron'],
            'epoch': epoch,
            'epoch_time_s': dt,
            'lr_after_step': optimizer.param_groups[0]['lr'],
            'beta_u_epoch':  beta_u,
        }
        wandb.log(log_payload)
        epoch_bar.write(
            f"[epoch {epoch:3d}] "
            f"train_nll={train_metrics['nll']:.2f} val_nll={val_metrics['nll']:.2f} "
            f"cosmo_r2 tr/val={cosmo['r2_pooled_train']:.3f}/{cosmo['r2_pooled']:.3f} "
            f"kl_g0={val_metrics['kl_g0']:.3f} kl_u={val_metrics['kl_u']:.3f} "
            f"beta_u={beta_u:.2e} lr={optimizer.param_groups[0]['lr']:.2e} "
            f"({dt:.1f}s)"
        )
        epoch_bar.set_postfix(
            train_nll=f"{train_metrics['nll']:.1f}",
            val_nll=f"{val_metrics['nll']:.1f}",
            refresh=False,
        )

        # Checkpoint
        if (epoch + 1) % cfg.ckpt_every_n_epochs == 0 or epoch == cfg.n_epochs - 1:
            ckpt_path = ckpt_root / f'epoch_{epoch:04d}.pt'
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optim_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'cfg': asdict(cfg),
                'val_metrics': val_metrics,
            }, ckpt_path)
            wandb.save(str(ckpt_path), base_path=str(ckpt_root.parent))

        if val_metrics['nll'] < best_val:
            best_val = val_metrics['nll']
            best_path = ckpt_root / 'best.pt'
            torch.save({
                'epoch': epoch, 'model_state': model.state_dict(),
                'cfg': asdict(cfg), 'val_metrics': val_metrics,
            }, best_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument('--session', default=None, help='Key into data.TOP_CANDIDATES')
    p.add_argument('--n_epochs', type=int, default=None)
    p.add_argument('--batch_size', type=int, default=None)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--beta_u_max', type=float, default=None)
    p.add_argument('--wandb_mode', choices=['online', 'offline', 'disabled'], default=None)
    p.add_argument('--wandb_project', default=None)
    p.add_argument('--wandb_entity', default=None)
    p.add_argument('--wandb_run_name', default=None, help='Human-readable wandb run name; None -> auto')
    p.add_argument('--device', default=None)
    p.add_argument('--seed', type=int, default=None)
    args = p.parse_args()

    cfg = TrainConfig()
    for k, v in vars(args).items():
        if v is not None:
            setattr(cfg, k, v)
    return cfg


def run_training(cfg: TrainConfig):
    """Init wandb from cfg, run main, cleanly finish wandb.

    Used for standalone training. Sweep agents should NOT call this — they
    create their own wandb context and call main(cfg) directly.
    """
    wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        name=cfg.wandb_run_name,
        mode=cfg.wandb_mode,
        dir=str(SCRIPT_DIR),
        config=asdict(cfg),
    )
    try:
        main(cfg)
    finally:
        wandb.finish()


if __name__ == '__main__':
    cfg = parse_args()
    print('[cfg]', asdict(cfg))
    run_training(cfg)