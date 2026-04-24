# ibl-lfads

PyTorch implementation of **MR-LFADS** (Liu, Sacks & Golub, 2025, [arXiv:2506.19094](https://arxiv.org/abs/2506.19094)) applied to IBL electrophysiology (sorted spike) data.

## Status

**Partial implementation.** Currently:

- **Single-region LFADS (SR-LFADS)** — implemented. Training pipeline, dataset, and sweep scaffolding are in place.
- **Multi-region extension** — not yet built. Message passing between regions (paper Eqs. 7–8), structured KL (β_u = 10·β_m), and L2 on GRU recurrent weights are TODO.

No claim of reproduction yet. Current results establish only that the SR-LFADS loss decreases below a constant-mean-rate Poisson baseline on a smoke-test run. See [MEMORY.md](MEMORY.md) for day-to-day status and `papers/` for the reference PDFs.

## Repo layout

| File | Purpose |
|---|---|
| `model.py` | `SingleRegionLFADS` (nn.Module), `single_region_lfads_loss`, `GaussianHead`. |
| `data.py` | `IBLMosDataset` — loads an IBL session via ONE, filters to good-QC MOs neurons, bins spikes, stratified held-out neuron split. `TOP_CANDIDATES` dict lists the five highest-yield sessions. |
| `train.py` | Training loop, KL warmup, ReduceLROnPlateau, checkpointing, wandb logging, co-smoothing R² on held-out neurons. |
| `sweep.py` | wandb sweep over `beta_u_max`, `beta_g0`, `lr`, `weight_decay`. |
| `visualizations.ipynb` | Plots of factors / rates from trained checkpoints. |
| `papers/` | Reference PDFs (MR-LFADS, LFADS). |
| `claude_scripts/` | Exploratory scripts used to pick the MOs session set. Includes `data.ipynb` (step-through of the `IBLMosDataset` pipeline with PCA viz cells), `survey_mos_pids.py` (REST-only Alyx survey), `verify_top_pids.py` (cluster-QC check), and `mos_pid_survey.json` (ranked output). |

## Data

The repo does **not** ship any data. Spike data is pulled on-the-fly from IBL OpenAlyx with anonymous credentials. The primary session is `CSHL046` (churchlandlab):

- EID `ba7fc4d0-0486-4415-9b12-3f13b1cff710`, probe00, `iblsorter` collection
- 81 good-QC MOs clusters across layers 1 / 2/3 / 5 / 6a / 6b
- 449 trials after filters (581 raw)

**Filter stack applied in `IBLMosDataset.__init__`:**
- Cluster: `metrics.label >= 1.0` (passes all 3 IBL QC criteria) AND channel in MOs (any layer).
- Trial: non-NaN `stimOn_times`/`firstMovement_times`/`feedback_times`, `firstMov > stimOn` (drop ~5% anticipatory), `RT <= 1.0 s`.
- Window: 100 ms pre-stim + 1.5 s post-stim at 10 ms bins (→ 10 + 150 = 160 bins).

### Why MOs?

1. **Direct alignment with the paper.** MR-LFADS's real-data experiment (paper Appendix F, p. 23) applies the model to **ALM** in mouse decision-task data (Chen et al. 2024, *Cell*). ALM ≡ MOs in Allen CCF (MOs2/3, MOs5, MOs6a). Using MOs on IBL means the paper's hyperparameters port most directly and the region's dynamics are the kind MR-LFADS was demonstrated on.
2. **LFADS precedent.** Pandarinath et al. 2018 (*Nature Methods*) applied the original LFADS to monkey M1 / PMd with strong single-trial results — LFADS-family models are known to do well on motor-cortex data.
3. **Task-relevant signals.** Steinmetz et al. 2019 (*Nature*) identified MOs as prominent in choice / action coding brain-wide in mouse; IBL brain-wide map paper (IBL et al. 2023 bioRxiv / *Nature*) reports reliable decoding of task variables in MOs.
4. **Enough IBL coverage.** The Alyx survey found 75 non-opto `ephysChoiceWorld` PASS-qc insertions intersecting MOs — large candidate pool, not a thin selection.

**Honest caveats** (not papering over):
- Decision criterion was *"region the paper applied LFADS to + has IBL coverage"*, **not** *"region with the highest IBL decoding R²"*. Those could diverge. Exact per-region decoding numbers from the IBL brain-wide map paper were not pulled into this decision.
- No prior published LFADS application to IBL specifically (absence-of-evidence, not evidence-of-absence).

### Session-selection process

Top-5 candidates were ranked by good-QC MOs cluster count across all PASS-qc IBL insertions on the standard (non-opto) `ephysChoiceWorld` task — full survey code in `claude_scripts/survey_mos_pids.py` (pure Alyx REST queries, no spike-data downloads) and `verify_top_pids.py` (loads only `clusters.metrics.pqt` + channel atlas to count good-QC clusters). First run downloads ~240 MB into `data/ONE/`. See `data.py` module docstring for the `TOP_CANDIDATES` dict and [MEMORY.md](MEMORY.md) for gotchas encountered while building the pipeline (opto-task leaks, sorter path differences, ONE cache behavior, etc.).

## Setup

```bash
pip install torch numpy pandas scikit-learn tqdm wandb
pip install ONE-api iblenv brainbox        # IBL data access
```

No `requirements.txt` or lockfile is pinned yet. Python 3.10+ assumed.

Before any online run, either `wandb login` or `export WANDB_API_KEY=…`. Use `--wandb_mode disabled` for offline iteration. The hardcoded wandb entity (`DarwinNeuron`) in `train.py` / `sweep.py` is this project's wandb workspace — change it if you fork.

## Running

```bash
# Smoke test (no wandb, 2 epochs, small batch)
python train.py --wandb_mode disabled --n_epochs 2 --batch_size 8

# Full run with defaults (wandb online, 250 epochs, CSHL046)
python train.py

# Random / Bayes sweep
python sweep.py --count 40
```

See `TrainConfig` in [train.py](train.py) for all knobs and which are anchored to paper Table S1 vs. chosen by us.

## Known deviations from the paper

- **Alignment event.** Paper's Exp 4 alignment for training trials is unspecified; we use `stimOn_times`.
- **Window.** Paper uses a 5 s fixed window on a task with fixed delay; IBL has no fixed delay, so we use `pre_time=0.10`, `post_time=1.50` and accept RT-tail truncation.
- **Hyperparameter search.** Paper uses TPE over a larger HP space; we currently use random/bayes search on a smaller subset.
- **L2 on recurrent weights** (paper Appendix A.1) not yet implemented.

## License

Not yet specified. Treat as all rights reserved until a license is added.
