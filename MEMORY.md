# MR-LFADS Project Notes

## Goal
Implement **MR-LFADS** (Multi-Region Latent Factor Analysis via Dynamical Systems) from Liu, Sacks & Golub 2025 (arXiv:2506.19094) and apply it to **IBL electrophysiology (sorted spike) data** for multi-region communication inference.

## Paper
`papers/Accurate identification of communication between multiple interacting neural populations.pdf`

MR-LFADS is a sequential VAE that disentangles inter-regional communication, inputs from unobserved regions, and local neural dynamics. Each region is modeled as an SR-LFADS module; messages flow between them as latent variables.

## Build Strategy (user-led, not one-shot)
User is implementing by hand, asking Claude for guidance on each piece. Use concise hints, not full rewrites. User has Python/ML experience but this is first RNN implementation in PyTorch.

## Current Status (as of 2026-04-23)

### Model (`model.py`)
Building SR-LFADS first, then generalise to MR-LFADS. Output is Poisson (Eq. 6) for IBL spike data.

Done:
- `SingleRegionLfadsConfig` dataclass
- Bidirectional encoder on `x_pre` → `g0_gaussian_head` (Eqs. 14, 15)
- Unidirectional `x_encoder` for causal input inference (Eq. 12a)
- Time loop with controller `GRUCell` + u_head (Eqs. 12b, 13)
- Generator `GRUCell` + factor readout + rate readout (Eqs. 2, 3, 6)
- Records lists for g, g_mean, g_logvar, u, u_mean, u_logvar, factors, controller_state, r
- `GaussianHead` helper (keeps module stateless)

TODO (model side):
- Generalize to MR-LFADS: multiple regions, rate-based messages via `GaussianHead` (Eqs. 7, 8), structured KL with β_u = 10·β_m
- Add `beta_m` warmup once messages are in
- L2 regularization on GRU recurrent weights (paper Appendix A.1) — currently skipped

### Training pipeline (`train.py`)
**Smoke-test pipeline added (2026-04-23).**
- `TrainConfig` dataclass with `smoke` (default) and `paper` presets. CLI overrides for the most-tweaked knobs.
- Trial-level 90/10 train/val split with fixed seed.
- ReduceLROnPlateau on val NLL (patience 5, floor 1e-5).
- Linear `beta_u` warmup (epoch start/length controlled by config; smoke = 5/10, paper = 50/200).
- wandb logging per step (training metrics) and per epoch (val metrics + epoch summary).
- Checkpoints every N epochs + `best.pt` tracked by val NLL.

**wandb setup**: install once via `pip install wandb` in ephys env (done). User must `wandb login` interactively or `export WANDB_API_KEY=...` before first online run. Use `--wandb_mode disabled` for offline iteration.

**Sample dry-run (CSHL046, batch 8, 2 epochs, CPU)**:
```
python train.py --wandb_mode disabled --n_epochs 2 --batch_size 8
```
Result on 2026-04-23 dry run:
- n_trials=449, n_neurons=81, model params=152k
- Constant-rate Poisson baseline NLL/trial = 1978
- Epoch 0 train_nll=3186 → val_nll=1748
- Epoch 1 train_nll=1729, val_nll=1733
- ~12 s/epoch on CPU
This verifies the pipeline runs and loss decreases below the constant-rate baseline. NOT a fitness claim — proper evaluation requires more epochs, tuned `beta_u_max`, and held-out reconstruction R² (paper's metric).

### Data pipeline (`data.py`, `data.ipynb`)
**Done.** `IBLMosDataset(Dataset)` class in `data.py`:
- Takes `eid` + probe + sorter config; constructor does all ONE loading, filtering, and binning.
- `__getitem__(i)` returns `(x_pre, x)` long tensors ready for `SingleRegionLFADS.forward`.
- Step-by-step version in `data.ipynb` (cells 1–9) for interactive debugging + sanity-check viz (cells 10–11).
- Uses `brainbox.singlecell.calculate_peths` with `smoothing=0, return_fr=False` (Poisson-clean integer counts).

## Data design decisions

### Session choice
Switched away from MFD_09 (the rslds session). CSHL046 (churchlandlab, eid `ba7fc4d0-...`, pid `c7b21911-...`) is the primary choice for first runs:
- 81 good-QC MOs clusters (strict `label >= 1.0`), 5-layer coverage
- 581 raw trials → 449 after RT ≤ 1 s filter
- Tighter RT distribution than MFD_09 (median 182 ms, 75th pct 278 ms)

Top 5 candidates documented in `data.py` module docstring + `TOP_CANDIDATES` dict. Survey + verification scripts in `claude_scripts/`.

### Region: MOs (secondary motor cortex)
Chosen as the mouse analog of ALM used in the paper's Experiment 4 (Chen et al. 2024 data). Supports direct hyperparameter porting. Rationale sources: Pandarinath 2018 (LFADS in motor cortex), MR-LFADS Appendix F, Steinmetz 2019, IBL brain-wide map.

MOs region IDs (Allen CCF 2017): 993 (MOs), 656 (MOs1), 962 (MOs2/3), 767 (MOs5), 1021 (MOs6a), 1085 (MOs6b). No layer 4 (motor cortex is agranular).

### Bin / window / filter constants
- `bin_size = 0.01` (10 ms) — honors paper Appendix F.
- `pre_time = 0.10` → τ = 10 bins pre-stim for g_0 inference (paper Table S1).
- `post_time = 1.50` → captures ~89% of feedback on CSHL046 RT distribution.
- `rt_cutoff_s = 1.0` (current user setting; 75th pct ≈ 0.278 s on CSHL046 would be stricter).
- Trial filter: drop NaN `stimOn_times`/`firstMovement_times`/`feedback_times`, drop anticipatory movement (`firstMov <= stimOn`), then RT cap.

### Paper vs. IBL: inherent mismatch
Paper uses a 5 s fixed window on Chen et al. 2024 (which has a task-imposed fixed schedule: sample + delay + response ≈ 3 s). IBL's task has no fixed delay and RTs range 150 ms – 60 s, so a 5 s window is not meaningful. We commit to a fixed stimOn-aligned window and accept RT-tail truncation. This IS a deviation from paper methodology.

## Gotchas found while building the pipeline

1. **Opto-enabled sessions leak through `ephysChoiceWorld` protocol filter.** First session chosen (ZFM-03331) had protocol `_iblrig_tasks_opto_ephysChoiceWorld6.5.3` with 58% laser-on trials and only 137 trials total. Survey filter now excludes `opto`, `bandit`, `passive`, `laser`.

2. **Sorter path differs by lab.** churchlandlab uses `alf/probeXX/iblsorter/`, most others use `alf/probeXX/pykilosort/`. `verify_top_pids.py` tries both; `IBLMosDataset.__init__` accepts `sorter=` arg.

3. **`SpikeSortingLoader.load_spike_sorting(dataset_types=...)` ignores the filter** and downloads full spike data (~170 MB per pid). Surveys should use pure Alyx REST (`one.alyx.rest('channels', 'list', probe_insertion=pid, ...)`) to avoid accidental bulk downloads.

4. **ONE cache re-validates on every call.** Even with cached files on disk, `load_dataset` does a server round-trip (0.5–1.6 s). Not a re-download. Use `mode='local'` after `one.refresh_cache()` to avoid, or accept the overhead.

5. **`calculate_peths` returns trial-averaged PETH AND per-trial `binned` tensor.** The name is misleading — MR-LFADS consumes the `binned` tensor (second return value), not `peths`.

6. **`firstMovement_times` can be NaN or < `stimOn_times`.** NaN on no-go trials; < stim on ~5% of trials on CSHL046 (pre-stim anticipatory wheel movement). We drop both.

## Known Paper Ambiguities
- Alignment event for Exp 4 **training** trials not stated. Only the photoinhibition **analysis** is said to be aligned to photoinhibition onset. We use `stimOn_times` for IBL.
- τ/T split for Exp 4 not explicitly given; inferred from τ=10 (Table S1) → T=490 for 500-bin trials.
- Eq. 15's σ vs Σ notation ambiguous from OCR — we assume logvar (covariance matrix with variances on diagonal).
- Exact prior variance κ² not stated — default κ²=1 unless Table S1 implies otherwise.

## Hyperparameters (Table S1, paper)
- `β_{g0} = 1e-4`
- `β_u` searched; `β_u = 10 · β_m` (structured bottleneck)
- For IBL-like data (Experiment 4): `N_u = 8`, `N_m = 8`
- Total epochs: 350, KL warmup at epochs 50/150

## Key model-side design decisions (unchanged)
- Store `(sample, mu, logvar)` in parallel lists, not inside `GaussianHead` (keep module stateless)
- `f_0 = W_f(g_0)` (not zeros) — principled choice, paper doesn't specify
- Controller state at t=0 initialized to zeros (paper doesn't specify, standard choice)
- `logvar` parameterization (not logstd) — VAE convention, matches `diag(exp(W(·)))` with Σ interpretation from Eq. 9

## Data Context
- IBL OpenAlyx spike data, ONE API + brainbox
- Primary session for MR-LFADS: **CSHL046** (churchlandlab), EID `ba7fc4d0-0486-4415-9b12-3f13b1cff710`, pid `c7b21911-7699-402c-badc-670f723a7e42`
- Old rslds session (not used for MR-LFADS): MFD_09, EID `ebce500b-c530-47de-8cb1-963c552703ea`
- Runs on NYU Greene HPC when scaled up
