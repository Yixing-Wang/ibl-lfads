"""
IBL MOs dataset for MR-LFADS / SR-LFADS.

Loads IBL spike-sorted data for one session via ONE, filters trials + clusters,
bins spikes with brainbox.singlecell.calculate_peths, and exposes the per-trial
(x_pre, x) spike-count tuple expected by SingleRegionLFADS.forward.

------------------------------------------------------------------------------
Top candidate sessions for SR-LFADS on MOs (as of 2026-04-23)
------------------------------------------------------------------------------

Ranked by number of good-QC MOs clusters (label >= 1.0) after excluding the
opto-enabled task protocols. Source: `claude_scripts/mos_pid_survey.json` +
`claude_scripts/verify_top_pids.py`. See TOP_CANDIDATES below for programmatic
access.

Filters used during the survey:
  - Task protocol contains "ephysChoiceWorld" AND NOT "bandit"/"passive"/"opto".
  - Alyx insertion qc == "PASS".
  - Channel brain_region in {MOs, MOs1, MOs2/3, MOs5, MOs6a, MOs6b}.

  rank  subject    lab             pid                                       eid                                       sorter       good_MOs  n_trials  notes
  ----  ---------  --------------  ----------------------------------------  ----------------------------------------  -----------  --------  --------  -------------------------------------------------
   1    CSHL046    churchlandlab   c7b21911-7699-402c-badc-670f723a7e42      ba7fc4d0-0486-4415-9b12-3f13b1cff710      iblsorter           81       581  5-layer coverage (MOs1/2/3/5/6a/6b); recommended
   2    CSHL058    churchlandlab   acf04c3f-650a-4de0-b0d0-edf695dd2025      fb70ebf7-8175-42b0-9b7a-7c6e8612226e      iblsorter           66       649  multi-layer coverage
   3    CSHL065    churchlandlab   278ce01a-2383-4a09-b74a-b8571ccbabad      804bc680-976b-4e3e-9a47-a7e94847bd06      iblsorter           57       702  multi-layer coverage
   4    NR_0027    steinmetzlab    eb7e9f3f-b79d-4cdd-bc24-b13a4008c1b5      0f77ca5d-73c2-45bd-aa4c-4c5ed275dbde      pykilosort          49      1191  MOs6a-only; most trials; different sorter
   5    CSHL062    churchlandlab   383e12dc-4825-46f4-ac1d-8f3f6a6a1381      107249ca-0d03-4e56-a7eb-6fe6210550ae      iblsorter           32       442  multi-layer coverage

Caveats to not paper over:
  - good_MOs counts were measured at QC_LABEL_MIN=1.0; relaxing to >=0.67 gains
    more units but with weaker isolation.
  - n_trials is the session's raw trial count BEFORE our RT / NaN filtering.
    Expect 60-80% retention after the default filters.
  - CSHL sessions use iblsorter (newer re-sort); NR_0027 uses pykilosort.
  - Rankings may shift over time as IBL re-sorts / re-uploads data; re-run
    claude_scripts/verify_top_pids.py to confirm before committing long runs.
"""
import numpy as np
import torch
from torch.utils.data import Dataset
from one.api import ONE
from brainbox.singlecell import calculate_peths


# Programmatic access to the top-ranked sessions (see module docstring for
# provenance and caveats). Each value: (eid, probe_name, sorter, subject, lab).
TOP_CANDIDATES = {
    'CSHL046': ('ba7fc4d0-0486-4415-9b12-3f13b1cff710', 'probe00', 'iblsorter',  'CSHL046', 'churchlandlab'),
    'CSHL058': ('fb70ebf7-8175-42b0-9b7a-7c6e8612226e', 'probe00', 'iblsorter',  'CSHL058', 'churchlandlab'),
    'CSHL065': ('804bc680-976b-4e3e-9a47-a7e94847bd06', 'probe01', 'iblsorter',  'CSHL065', 'churchlandlab'),
    'NR_0027': ('0f77ca5d-73c2-45bd-aa4c-4c5ed275dbde', 'probe01', 'pykilosort', 'NR_0027', 'steinmetzlab'),
    'CSHL062': ('107249ca-0d03-4e56-a7eb-6fe6210550ae', 'probe00', 'iblsorter',  'CSHL062', 'churchlandlab'),
}


class IBLMosDataset(Dataset):
    """
    Per-trial spike-count dataset for good-QC MOs neurons on an IBL session.

    __getitem__(i) returns a 3-tuple of long tensors for trial i:
        x_pre   : (pre_bins,  n_kept)   pre-stim counts, KEPT neurons only
        x_kept  : (post_bins, n_kept)   post-stim counts, KEPT neurons
        x_held  : (post_bins, n_held)   post-stim counts, HELD-OUT neurons

    Neurons are split into KEPT / HELD before training. The HELD set is
    intended to be used only for post-hoc evaluation (e.g. co-smoothing R²),
    never fed into the model. The split is STRATIFIED by Allen CCF sub-region
    so each sub-region contributes its proportional share of held-out neurons
    (largest-remainder rounding).

    Set held_out_frac=0 to disable the split; then x_kept==x and x_held has
    shape (post_bins, 0).

    All ONE loading, filtering, and binning happens once in __init__.
    After construction, __getitem__ is O(1) on pre-computed tensors.
    """

    # Allen CCF region IDs: MOs (parent) + all cortical layers
    MOS_REGION_IDS = {993, 656, 962, 767, 1021, 1085}

    def __init__(
        self,
        eid,
        probe_name          = 'probe00',
        sorter              = 'iblsorter',
        bin_size            = 0.01,
        pre_time            = 0.10,
        post_time           = 1.50,
        rt_cutoff_s         = 1.0,
        qc_label_min        = 1,
        held_out_frac       = 0.10,
        neuron_split_seed   = 0,
        one                 = None,
        cache_dir           = 'data/ONE',
    ):
        if one is None:
            one = ONE(base_url='https://openalyx.internationalbrainlab.org',
                      password='international', cache_dir=cache_dir, silent=True)

        # --- 1. Trials: load + filter (nan-clean, post-stim movement, RT cap)
        tr       = one.load_dataset(eid, '_ibl_trials.table.pqt', collection='alf')
        stim_on  = tr['stimOn_times'].values
        first_mv = tr['firstMovement_times'].values
        fb_t     = tr['feedback_times'].values
        nan_ok       = ~np.isnan(stim_on) & ~np.isnan(first_mv) & ~np.isnan(fb_t)
        post_stim_mv = first_mv > stim_on
        rt_ok        = (first_mv - stim_on) <= rt_cutoff_s
        trial_mask   = nan_ok & post_stim_mv & rt_ok
        align_times  = stim_on[trial_mask]

        # --- 2. Clusters: load metadata, filter to good-QC MOs
        coll    = f'alf/{probe_name}/{sorter}'
        metrics = one.load_dataset(eid, 'clusters.metrics.pqt',                   collection=coll)
        cl_ch   = one.load_dataset(eid, 'clusters.channels.npy',                  collection=coll)
        ch_reg  = one.load_dataset(eid, 'channels.brainLocationIds_ccf_2017.npy', collection=coll)
        cl_reg       = ch_reg[cl_ch]
        qc_pass      = metrics['label'].values >= qc_label_min
        in_mos       = np.isin(cl_reg, list(self.MOS_REGION_IDS))
        cluster_mask = qc_pass & in_mos
        cluster_ids  = metrics.index[cluster_mask].values
        cluster_regs = cl_reg[cluster_mask]   # sub-region id per kept cluster

        # --- 3. Spikes: load + bin
        spike_t  = one.load_dataset(eid, 'spikes.times.npy',    collection=coll)
        spike_cl = one.load_dataset(eid, 'spikes.clusters.npy', collection=coll)

        n_bins_expected = int(round((pre_time + post_time) / bin_size))
        assert np.isclose(pre_time + post_time, n_bins_expected * bin_size), \
            'pre_time + post_time must be an integer multiple of bin_size'

        _, binned = calculate_peths(
            spike_times=spike_t, spike_clusters=spike_cl,
            cluster_ids=cluster_ids, align_times=align_times,
            pre_time=pre_time, post_time=post_time, bin_size=bin_size,
            smoothing=0, return_fr=False,
        )
        # binned: (n_trials, n_clusters, n_bins) -> (n_trials, n_bins, n_neurons)
        counts = binned.transpose(0, 2, 1).astype(np.int64)

        # --- 4. Split at stim-onset bin into pre- and post-stim arrays
        pre_bins = int(round(pre_time / bin_size))
        counts_pre  = counts[:, :pre_bins, :]          # (n_trials, pre_bins, n_neurons)
        counts_post = counts[:, pre_bins:, :]          # (n_trials, post_bins, n_neurons)

        # --- 5. Stratified kept / held-out neuron split (by sub-region)
        kept_idx, held_idx = self._stratified_neuron_split(
            cluster_regs, held_out_frac, neuron_split_seed,
        )

        self.x_pre  = torch.from_numpy(counts_pre [:, :, kept_idx].copy())
        self.x_kept = torch.from_numpy(counts_post[:, :, kept_idx].copy())
        self.x_held = torch.from_numpy(counts_post[:, :, held_idx].copy())

        # --- 6. Expose config + filter outputs for inspection
        self.eid                = eid
        self.bin_size           = bin_size
        self.pre_time           = pre_time
        self.post_time          = post_time
        self.cluster_ids_all    = cluster_ids
        self.cluster_regs_all   = cluster_regs
        self.kept_neuron_idx    = kept_idx        # indices into cluster_ids_all
        self.held_neuron_idx    = held_idx
        self.kept_cluster_ids   = cluster_ids[kept_idx]
        self.held_cluster_ids   = cluster_ids[held_idx]
        self.kept_cluster_regs  = cluster_regs[kept_idx]
        self.held_cluster_regs  = cluster_regs[held_idx]
        self.align_times        = align_times
        self.n_trials           = int(self.x_pre.shape[0])
        self.n_neurons_all      = int(cluster_regs.shape[0])
        self.n_kept             = int(self.x_kept.shape[2])
        self.n_held             = int(self.x_held.shape[2])
        self.n_neurons          = self.n_kept   # what the model sees
        self.pre_bins           = pre_bins
        self.post_bins          = int(self.x_kept.shape[1])

    @staticmethod
    def _stratified_neuron_split(cluster_regs, held_out_frac, seed):
        """Split neuron indices into (kept, held) stratified by sub-region.

        Rounds with the largest-remainder (Hamilton) method so the total held
        count equals `round(held_out_frac * n_neurons)` even when per-region
        targets are fractional. Returns sorted index arrays.
        """
        n_total = cluster_regs.shape[0]
        target_held = int(round(held_out_frac * n_total))
        if held_out_frac <= 0 or target_held == 0:
            return np.arange(n_total), np.array([], dtype=np.int64)

        rng = np.random.default_rng(seed)
        region_ids = np.unique(cluster_regs)

        # Integer + fractional parts of the desired held counts per region.
        counts_per_region = np.array([(cluster_regs == r).sum() for r in region_ids])
        target_per_region = counts_per_region * held_out_frac
        base = np.floor(target_per_region).astype(int)
        frac = target_per_region - base
        # Distribute leftover picks by descending fractional part (Hamilton).
        leftover = target_held - base.sum()
        if leftover > 0:
            order = np.argsort(-frac)
            for i in order:
                if leftover == 0:
                    break
                if base[i] < counts_per_region[i]:
                    base[i] += 1
                    leftover -= 1
        elif leftover < 0:
            # Shouldn't happen under sensible fractions, but guard.
            order = np.argsort(frac)
            for i in order:
                if leftover == 0:
                    break
                if base[i] > 0:
                    base[i] -= 1
                    leftover += 1

        held_mask = np.zeros(n_total, dtype=bool)
        for r, n_hold in zip(region_ids, base):
            if n_hold == 0:
                continue
            region_positions = np.where(cluster_regs == r)[0]
            chosen = rng.choice(region_positions, size=int(n_hold), replace=False)
            held_mask[chosen] = True

        held_idx = np.sort(np.where(held_mask)[0])
        kept_idx = np.sort(np.where(~held_mask)[0])
        return kept_idx, held_idx

    def __len__(self):
        return self.n_trials

    def __getitem__(self, idx):
        return self.x_pre[idx], self.x_kept[idx], self.x_held[idx]
