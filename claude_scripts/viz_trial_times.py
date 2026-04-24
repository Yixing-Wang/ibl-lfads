"""
Visualize trial-time distributions for the pid/EID configured below.
Loads trials directly via ONE (tiny download — just behavioral timestamps).

Purpose: inform the x_pre / x window choice for MR-LFADS.
For each candidate post-stim window W, report the fraction of trials where
feedback_times lands inside [stimOn, stimOn + W].
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from one.api import ONE

# --- Target session (edit to retarget) --------------------------------
PID = 'c7b21911-7699-402c-badc-670f723a7e42'
EID = 'ba7fc4d0-0486-4415-9b12-3f13b1cff710'
LAB = 'churchlandlab'
SUBJECT = 'CSHL046'

# --- Load trials from ONE ---------------------------------------------
one = ONE(base_url='https://openalyx.internationalbrainlab.org',
          password='international', cache_dir='data/ONE', silent=True)

# Load the consolidated trials parquet (tens of kB)
trials_df = one.load_dataset(EID, '_ibl_trials.table.pqt', collection='alf')

stim_on = trials_df['stimOn_times'].values
first_mv = trials_df['firstMovement_times'].values
fb_t = trials_df['feedback_times'].values

# Match the filter used by rslds/ibl_data/extract_trials.py:
# drop trials with NaN in stimOn OR firstMovement OR feedback
valid = ~np.isnan(stim_on) & ~np.isnan(first_mv) & ~np.isnan(fb_t)
rt = first_mv[valid] - stim_on[valid]           # stimOn -> firstMovement
fb_lat = fb_t[valid] - stim_on[valid]           # stimOn -> feedback
n_total = len(stim_on)
n = len(rt)
print(f'Session: {LAB} / {SUBJECT}   pid={PID}   eid={EID}')
print(f'Raw trials: {n_total}')
print(f'After filter (non-NaN stimOn+firstMovement+feedback): {n}')


def pct_summary(x, name):
    x = x[~np.isnan(x)]
    p = np.percentile(x, [5, 25, 50, 75, 90, 95, 99])
    print(f'\n{name}:  (n={len(x)})')
    print(f'  percentiles  5 / 25 / 50 / 75 / 90 / 95 / 99  (s)')
    print(f'               ' + ' / '.join(f'{v:.3f}' for v in p))
    print(f'  mean = {np.mean(x):.3f} s,  max = {np.max(x):.3f} s')


pct_summary(rt,     'stimOn -> firstMovement (RT)')
pct_summary(fb_lat, 'stimOn -> feedback')

print('\nFraction of trials with feedback_times INSIDE [stimOn, stimOn + W]:')
for W in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
    frac = np.mean(fb_lat <= W)
    print(f'  W = {W:.1f} s  ->  {frac*100:.1f}%   ({int(frac*n)}/{n})')

print('\nRT percentile cutoffs (keep trials with RT <= threshold):')
for p in [50, 75, 80, 90]:
    thr = np.percentile(rt, p)
    keep = int(np.sum(rt <= thr))
    print(f'  {p}%ile  RT<={thr:.3f}s  -> kept {keep} / {n}')


# --- Figures -----------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 8.8))

# 1. RT histogram (0-2 s zoom)
ax = axes[0, 0]
ax.hist(rt * 1000, bins=np.arange(0, 2020, 40), color='C0', edgecolor='white')
ax.axvline(np.median(rt) * 1000, color='k', ls='--',
           label=f'median = {np.median(rt)*1000:.0f} ms')
frac_in = np.mean(rt <= 2.0) * 100
ax.set_xlabel('stimOn -> firstMovement (ms)')
ax.set_ylabel('trials')
ax.set_title(f'Reaction time (0-2 s view; {frac_in:.0f}% of trials)')
ax.set_xlim(0, 2000)
ax.legend(fontsize=9)

# 2. Feedback latency 0-3 s (window-decision range)
ax = axes[0, 1]
fb_clean = fb_lat[~np.isnan(fb_lat)]
ax.hist(fb_clean, bins=np.arange(0, 3.05, 0.1), color='C3', edgecolor='white')
for W, ls in [(1.0, ':'), (1.5, '--'), (2.0, '-.')]:
    frac = np.mean(fb_lat <= W) * 100
    ax.axvline(W, color='k', ls=ls, alpha=0.8,
               label=f'W={W:.1f}s -> {frac:.0f}%')
ax.set_xlabel('stimOn -> feedback (s)')
ax.set_ylabel('trials')
ax.set_title(f'Feedback latency (0-3 s view; {np.mean(fb_lat<=3.0)*100:.0f}% of trials)')
ax.set_xlim(0, 3)
ax.legend(fontsize=8, loc='upper right')

# 3. CDF of feedback latency, 0-6 s
ax = axes[1, 0]
sorted_fb = np.sort(fb_clean)
cdf = np.arange(1, len(sorted_fb) + 1) / len(sorted_fb)
ax.plot(sorted_fb, cdf * 100, color='C3', linewidth=2)
for W in [1.0, 1.5, 2.0]:
    frac = np.mean(fb_lat <= W) * 100
    ax.axvline(W, color='k', ls='--', alpha=0.5)
    ax.text(W + 0.05, 10, f'{W}s\n{frac:.0f}%', fontsize=9)
ax.set_xlabel('stimOn -> feedback (s)')
ax.set_ylabel('Cumulative % of trials')
ax.set_title('Feedback CDF (% inside window W)')
ax.set_xlim(0, 6)
ax.set_ylim(0, 102)
ax.grid(alpha=0.3)

# 4. Survival on log x — makes the long tail honest
ax = axes[1, 1]
surv = 100 - cdf * 100
ax.plot(sorted_fb, surv, color='C3', linewidth=2)
ax.set_xscale('log')
ax.set_xlabel('stimOn -> feedback (s, log scale)')
ax.set_ylabel('% of trials with feedback > x')
ax.set_title(f'Survival function (max = {np.max(fb_clean):.0f} s)')
ax.set_xlim(0.1, max(100, np.max(fb_clean) * 1.1))
ax.set_ylim(0, 102)
ax.grid(which='both', alpha=0.3)
for W in [1.0, 1.5, 2.0, 5.0]:
    frac = np.mean(fb_lat > W) * 100
    ax.axvline(W, color='k', ls=':', alpha=0.4)
    ax.text(W * 1.05, 85, f'{W}s\n({frac:.0f}%>)', fontsize=8)

# Figure-level title with session identity
fig.suptitle(
    f'Trial-time distribution   |   {LAB} / {SUBJECT}   |   '
    f'pid={PID[:8]}...   |   n={n} (of {n_total} raw)',
    fontsize=11, fontweight='bold', y=0.995,
)
fig.tight_layout(rect=(0, 0, 1, 0.97))

out = Path('mr-lfads/fig_trial_times.png')
fig.savefig(out, dpi=150, bbox_inches='tight')
print(f'\nSaved {out}')
