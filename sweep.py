"""
Wandb random-search sweep over KL weights and learning rate.

Creates a sweep on wandb, runs N trials locally (one at a time on the local GPU).

Usage:
  python sweep.py                  # create a new sweep, run 40 trials
  python sweep.py --count 10       # fewer trials
  python sweep.py --sweep_id XXXX  # attach to an existing sweep and run trials

Design choices (see MEMORY.md / earlier plan discussion for rationale):
  - method='random' (not bayes) — we want to see how multiple metrics behave
    across a landscape, not just find a maximizer.
  - Three HPs swept: beta_u_max, beta_g0, lr. Log-uniform distributions.
  - u_dim NOT swept: previous run showed only 5/8 u-dims active, so u_dim=8
    is already generous. Searching would waste trials.
  - Hidden sizes NOT swept in this round; consider a follow-up sweep.
  - n_epochs set to 25 in the sweep config to keep each trial ~2-3 minutes.
  - Primary target: val/cosmo_r2_pooled (maximize). Other metrics remain in
    wandb for post-hoc comparison.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import wandb

from train import TrainConfig, main, SCRIPT_DIR


# ---------------------------------------------------------------------------
# Sweep configuration
# ---------------------------------------------------------------------------

SWEEP_CONFIG = {
    'name':    'srlfads-regularization-bayes',
    'method':  'bayes',
    'metric':  {'name': 'val/cosmo_r2_pooled', 'goal': 'maximize'},
    'parameters': {
        # Swept: KL coefficients, LR, weight decay. All log-uniform.
        # - beta_g0 upper widened to 1e-1 because the prior run with
        #   beta_g0=1e-4 gave effectively zero regularization on g_0
        #   (the main suspected overfitting pathway).
        # - weight_decay added: paper mentions light L2 on GRU recurrent
        #   weights; we globalize to all params for simplicity. Lower
        #   bound 1e-7 approximates "effectively off".
        'beta_u_max':   {'distribution': 'log_uniform_values', 'min': 1e-6, 'max': 1e-2},
        'beta_g0':      {'distribution': 'log_uniform_values', 'min': 1e-6, 'max': 1e-1},
        'lr':           {'distribution': 'log_uniform_values', 'min': 1e-4, 'max': 1e-2},
        'weight_decay': {'distribution': 'log_uniform_values', 'min': 1e-7, 'max': 1e-3},

        # Fixed per-sweep so trials are comparable and fast.
        'n_epochs':           {'value': 30},
        'u_start_epoch':      {'value': 4},
        'u_increase_epoch':   {'value': 14},
    },
}


# ---------------------------------------------------------------------------
# One sweep iteration
# ---------------------------------------------------------------------------

def sweep_iteration():
    """Runs a single sweep trial.

    The sweep agent calls this. `wandb.init()` picks up the sweep context
    (project, entity, sampled hyperparameters). We copy the sampled values
    onto a TrainConfig and call `train.main(cfg)`.
    """
    wandb.init(dir=str(SCRIPT_DIR))

    cfg = TrainConfig()
    valid_fields = set(asdict(cfg).keys())
    for k, v in dict(wandb.config).items():
        if k in valid_fields:
            setattr(cfg, k, v)

    # Name the run from the sampled HPs so the wandb list is scannable.
    wandb.run.name = (
        f"bu{cfg.beta_u_max:.0e}_bg{cfg.beta_g0:.0e}"
        f"_lr{cfg.lr:.0e}_wd{cfg.weight_decay:.0e}"
    )

    try:
        main(cfg)
    finally:
        wandb.finish()


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--count', type=int, default=40, help='Number of trials')
    p.add_argument('--sweep_id', default=None,
                   help='Attach to an existing sweep id instead of creating one')
    p.add_argument('--project', default='LFADS')
    p.add_argument('--entity',  default='DarwinNeuron')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.sweep_id is None:
        sweep_id = wandb.sweep(SWEEP_CONFIG, project=args.project, entity=args.entity)
        print(f'[sweep] created sweep id={sweep_id}')
    else:
        sweep_id = args.sweep_id
        print(f'[sweep] attaching to sweep id={sweep_id}')

    wandb.agent(sweep_id, function=sweep_iteration, count=args.count,
                project=args.project, entity=args.entity)
