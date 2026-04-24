"""
Rank IBL pids by the number of MOs channels via pure Alyx REST queries.
NO file downloads — only HTTP queries to the Alyx API.

Output: mr-lfads/mos_pid_survey.json (ranked list)
"""
import json
from pathlib import Path
from collections import Counter

from one.api import ONE

one = ONE(base_url='https://openalyx.internationalbrainlab.org',
          password='international', cache_dir='data/ONE', silent=True)

# MOs parent + all cortical-layer subregions (Allen CCF brain_region IDs)
MOS_IDS = {993, 656, 962, 767, 1021, 1085}
# acronyms aligned with IDs (for display only)
MOS_ID2ACR = {
    993: 'MOs', 656: 'MOs1', 962: 'MOs2/3',
    767: 'MOs5', 1021: 'MOs6a', 1085: 'MOs6b',
}


def is_standard_choice_task(proto):
    # Must be the pure IBL choiceworld task — exclude opto, bandit, passive, laser variants.
    return (
        ('ephysChoiceWorld' in proto)
        and ('bandit' not in proto)
        and ('passive' not in proto)
        and ('opto' not in proto)
        and ('laser' not in proto.lower())
    )


# ---------------------------------------------------------------
# Step 1 — Candidate insertions (already narrows by task + QC)
# ---------------------------------------------------------------
print('Querying insertions with any MOs channel...')
insertions = one.alyx.rest('insertions', 'list', atlas_acronym='MOs', no_cache=False)
candidates = [
    ins for ins in insertions
    if is_standard_choice_task(ins['session_info']['task_protocol'])
    and ins.get('json', {}).get('qc') == 'PASS'
]
print(f'PASS + standard task: {len(candidates)} candidates')

# ---------------------------------------------------------------
# Step 2 — REST-only per-pid MOs channel count
# ---------------------------------------------------------------
rows = []
for i, ins in enumerate(candidates):
    pid = ins['id']
    # Single REST call, no downloads. Request up to 1000 channels (probes have ~384).
    try:
        ch = one.alyx.rest('channels', 'list',
                           probe_insertion=pid, limit=1000, no_cache=False)
    except Exception as e:
        rows.append({'pid': pid, 'err': repr(e)[:120]})
        continue

    region_ids = [c['brain_region'] for c in ch]
    mos_hits = Counter(r for r in region_ids if r in MOS_IDS)
    n_mos_ch = sum(mos_hits.values())
    info = ins['session_info']
    rows.append({
        'pid': pid,
        'eid': info['id'],
        'lab': info['lab'],
        'subject': info['subject'],
        'task_protocol': info['task_protocol'],
        'n_total_channels': len(ch),
        'n_mos_channels': n_mos_ch,
        'mos_breakdown': {MOS_ID2ACR[k]: v for k, v in mos_hits.items()},
    })
    if (i + 1) % 20 == 0:
        print(f'  {i+1}/{len(candidates)} queried')

# ---------------------------------------------------------------
# Step 3 — Rank + report
# ---------------------------------------------------------------
good = [r for r in rows if 'err' not in r]
good.sort(key=lambda r: -r['n_mos_channels'])

print(f'\nRanked top 20 by n_mos_channels:')
print(f'{"pid":<38} {"lab":<18} {"subject":<10} {"n_MOs":>6} {"breakdown"}')
for r in good[:20]:
    br = ', '.join(f'{k}={v}' for k, v in r['mos_breakdown'].items())
    print(f'{r["pid"]:<38} {r["lab"]:<18} {r["subject"]:<10} {r["n_mos_channels"]:>6}  {br}')

# Distribution context
ns = [r['n_mos_channels'] for r in good]
import numpy as np
print(f'\nDistribution of n_mos_channels across {len(good)} pids:')
print(f'  min = {min(ns)}, median = {int(np.median(ns))}, max = {max(ns)}')
print(f'  n with >= 50 MOs ch: {sum(n >= 50 for n in ns)}')
print(f'  n with >= 100 MOs ch: {sum(n >= 100 for n in ns)}')

Path('mr-lfads/mos_pid_survey.json').write_text(json.dumps(good, indent=2))
print(f'\nSaved ranked list to mr-lfads/mos_pid_survey.json')
