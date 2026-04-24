"""
For the top-N pids from the channel-count survey, download ONLY the tiny
cluster-level metadata files (metrics + channels + brain-region labels) and
count good-QC MOs clusters. No spike-time downloads.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from one.api import ONE

one = ONE(base_url='https://openalyx.internationalbrainlab.org',
          password='international', cache_dir='data/ONE', silent=True)

MOS_IDS = {993, 656, 962, 767, 1021, 1085}

# Top N from survey
survey = json.loads(Path('mr-lfads/mos_pid_survey.json').read_text())
top_n = survey[:10]

def check_pid(pid, eid, probe_name):
    """Load minimal metadata, count good-QC MOs clusters."""
    # Try pykilosort first, then iblsorter (churchlandlab uses the latter).
    sorter_used = None
    files = {}
    for sorter in ['pykilosort', 'iblsorter']:
        coll = f'alf/{probe_name}/{sorter}'
        try:
            files['cluster_metrics']  = one.load_dataset(eid, 'clusters.metrics.pqt', collection=coll)
            files['cluster_channels'] = one.load_dataset(eid, 'clusters.channels.npy', collection=coll)
            files['channel_regions']  = one.load_dataset(eid, 'channels.brainLocationIds_ccf_2017.npy', collection=coll)
            sorter_used = sorter
            break
        except Exception:
            continue
    if sorter_used is None:
        return 'err: no clusters.metrics.pqt in pykilosort or iblsorter collection'

    metrics = files['cluster_metrics']  # DataFrame
    cl_ch = np.asarray(files['cluster_channels'])
    ch_region = np.asarray(files['channel_regions'])

    if 'label' not in metrics.columns:
        return f'err: metrics missing label column (cols={list(metrics.columns)[:6]})'

    cl_region = ch_region[cl_ch]          # region id per cluster
    in_mos = np.isin(cl_region, list(MOS_IDS))
    qc_pass = metrics['label'].values >= 1.0

    n_total_cl = len(metrics)
    n_mos_cl = int(in_mos.sum())
    n_good_mos = int((in_mos & qc_pass).sum())

    # Also fetch trial count — tiny download
    try:
        stim_on = one.load_dataset(eid, '_ibl_trials.table.pqt', collection='alf')
        n_trials = len(stim_on)
    except Exception:
        try:
            stim_on = one.load_dataset(eid, '_ibl_trials.stimOn_times.npy', collection='alf')
            n_trials = len(stim_on)
        except Exception as e:
            n_trials = f'?  ({e!r})'

    # Break down good-MOs by subregion
    from collections import Counter
    sub = Counter(int(r) for r, ok in zip(cl_region, in_mos & qc_pass) if ok)
    return {
        'n_total_cl': n_total_cl,
        'n_mos_cl': n_mos_cl,
        'n_good_mos_cl': n_good_mos,
        'n_trials': n_trials,
        'sorter': sorter_used,
        'good_subregion_breakdown': dict(sub),
    }


# Need probe name (probe00 / probe01) per pid — fetch from insertion
print(f'Checking top {len(top_n)} pids...\n')
rows = []
for r in top_n:
    pid = r['pid']
    eid = r['eid']
    # Look up probe name from insertion record
    ins = one.alyx.rest('insertions', 'read', id=pid)
    probe_name = ins['name']

    res = check_pid(pid, eid, probe_name)
    rows.append((r, probe_name, res))
    print(f'{pid}  {probe_name}  {r["lab"]:<16} {r["subject"]:<10}')
    if isinstance(res, dict):
        print(f'   clusters total: {res["n_total_cl"]}   in MOs: {res["n_mos_cl"]}   '
              f'good-QC MOs: {res["n_good_mos_cl"]}   n_trials: {res["n_trials"]}')
    else:
        print(f'   {res}')
    print(f'   [surv: n_mos_channels={r["n_mos_channels"]}]')
    print()

# Sort by n_good_mos_cl (when available) and save
def score(r_tuple):
    r, pn, res = r_tuple
    return res['n_good_mos_cl'] if isinstance(res, dict) else -1
rows.sort(key=score, reverse=True)

print('Ranked by n_good_mos_cl:')
print(f'{"pid":<38} {"probe":<8} {"subject":<10} {"n_good_mos":>11} {"n_mos_ch":>9} {"n_trials":>9}')
for r, pn, res in rows:
    if isinstance(res, dict):
        print(f'{r["pid"]:<38} {pn:<8} {r["subject"]:<10} '
              f'{res["n_good_mos_cl"]:>11} {r["n_mos_channels"]:>9} {res["n_trials"]:>9}')
