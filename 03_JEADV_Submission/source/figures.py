"""Figures 2-4 for the JEADV manuscript, from aggregate tables only (vector PDF with embedded TrueType text + 600-dpi PNG preview)."""
from pathlib import Path
import re, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; SUB = HERE.parent; OUT = SUB/'figures'
M19 = SUB.parent/'02_Experiment_Workspace/BP_M19_LOCO_SimpleLR_20261214/tables'
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'Arial', 'font.size': 7.5, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 8, 'axes.titleweight': 'bold', 'legend.frameon': False})
BLUE, ORANGE, INK, MUTED, GRID = '#257de0', '#f47230', '#191919', '#666666', '#d9d9d9'
PAIRS = ['Pemphigus', 'Eczema', 'Urticaria', 'Prurigo']; TITLE = {p: f'({l}) BP vs {p.lower()}' for l, p in zip('abcd', PAIRS)}
pooled = pd.read_csv(M19/'LOCO_pooled.csv'); diffs = pd.read_csv(M19/'Paired_differences.csv'); cal = pd.read_csv(SUB/'numbers/Calibration_bins.csv')
def ci(s): a, b = re.findall(r'-?\d+\.\d+', s); return float(a), float(b)
def save(fig, name):
    fig.savefig(OUT/f'{name}.pdf'); fig.savefig(OUT/f'{name}.eps'); fig.savefig(OUT/f'{name}.png', dpi=600)
    fig.savefig(OUT/f'{name}.tif', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); plt.close(fig)

# Figure 2: cluster-averaged AUC by model
MODELS = [('Age', 'Age alone'), ('A', 'Basic model'), ('B', 'Eosinophil model'), ('C', 'Blood-count model'), ('D', 'Test-ordering model'), ('M2', 'Machine-learning pipeline')]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True)
main = pooled[(pooled.population == 'closest') & (~pooled.adults_only)]
for ax, pair in zip(axes, PAIRS):
    q = main[main.pair == pair].set_index('model')
    for i, (m, lab) in enumerate(MODELS):
        y = len(MODELS) - 1 - i; v = q.loc[m, 'AUC_cluster_mean']; lo, hi = ci(q.loc[m, 'AUC_cluster_mean_CI']); col = BLUE if m == 'C' else MUTED
        ax.plot([lo, hi], [y, y], color=col, lw=1.4, solid_capstyle='round'); ax.plot(v, y, 'o', ms=4.5, color=col, mec='white', mew=0.8, zorder=3)
        if m == 'C': ax.text(hi + 0.008, y, f'{v:.3f}', va='center', ha='left', color=INK, fontsize=7)
    ax.set_xlim(0.6, 1.0); ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_title(TITLE[pair], loc='left'); ax.grid(axis='x', color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel('Cluster-averaged AUC')
axes[0].set_yticks(range(len(MODELS))); axes[0].set_yticklabels([lab for m, lab in MODELS][::-1])
fig.tight_layout(w_pad=0.8); save(fig, 'Figure2_discrimination')

# Figure 3: AUC differences across analyses
ROWS = [('closest', False, 'C-A', 'AUC_cluster_mean', 'Main analysis'), ('strict', False, 'C-A', 'AUC_cluster_mean', 'Counts before report'),
        ('closest', True, 'C-A', 'AUC_cluster_mean', 'Adults only'), ('closest', False, 'C-A', 'AUC_age_ge65', 'Aged ≥65 years*'),
        ('closest', False, 'D-A', 'AUC_cluster_mean', 'Main analysis'), ('closest', False, 'D-A', 'AUC_age_ge65', 'Aged ≥65 years*')]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.5), sharey=True)
for ax, pair in zip(axes, PAIRS):
    for i, (pop, adult, con, met, lab) in enumerate(ROWS):
        r = diffs[(diffs.population == pop) & (diffs.adults_only == adult) & (diffs.pair == pair) & (diffs.contrast == con) & (diffs.metric == met)].iloc[0]
        y = len(ROWS) - 1 - i + (0 if con == 'C-A' else -0.6); col = BLUE if con == 'C-A' else ORANGE; mk = 'o' if con == 'C-A' else 's'
        ax.plot([r.CI_low, r.CI_high], [y, y], color=col, lw=1.4, solid_capstyle='round'); ax.plot(r.estimate, y, mk, ms=4.3, color=col, mec='white', mew=0.8, zorder=3)
    ax.axvline(0, color=INK, lw=0.6); ax.set_xlim(-0.2, 0.25); ax.set_xticks([-0.2, -0.1, 0, 0.1, 0.2]); ax.grid(axis='x', color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_title(TITLE[pair], loc='left'); ax.set_xlabel('Difference in AUC')
ys = [len(ROWS) - 1 - i + (0 if r[2] == 'C-A' else -0.6) for i, r in enumerate(ROWS)]
axes[0].set_yticks(ys); axes[0].set_yticklabels([r[4] for r in ROWS])
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=BLUE, marker='o', lw=1.4, mec='white'), Line2D([], [], color=ORANGE, marker='s', lw=1.4, mec='white')],
           ['Blood-count − basic model', 'Test-ordering − basic model'], loc='lower center', ncol=2, bbox_to_anchor=(0.55, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.8); save(fig, 'Figure3_increments')

# Figure 4: calibration (deciles of pooled held-out predictions). Most predictions exceed 0.9, so both axes use a logit scale (on which
# the calibration intercept and slope are defined); a decile in which every patient had BP is drawn open at (n - 0.5)/n.
from matplotlib.ticker import NullLocator, NullFormatter, FixedLocator, FixedFormatter
LIM = (0.2, 0.9999); TICKS = [0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 0.9999]
assert cal.mean_pred.between(*LIM).all() and (cal.observed > LIM[0]).all()
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.6), sharey=True)
for ax, pair in zip(axes, PAIRS):
    ax.set_xscale('logit'); ax.set_yscale('logit')
    ax.plot(LIM, LIM, ls='--', color=MUTED, lw=0.7)
    for mod, col, mk, lab in [('M2', ORANGE, 's', 'Machine-learning pipeline'), ('C', BLUE, 'o', 'Blood-count model')]:
        q = cal[(cal.pair == pair) & (cal.model == mod)].sort_values('mean_pred')
        allbp = q.observed >= 1; yv = np.where(allbp, (q.n - 0.5) / q.n, q.observed)
        ax.plot(q.mean_pred, yv, '-', color=col, lw=1.0)
        ax.plot(q.mean_pred[~allbp], yv[~allbp], mk, ms=3.6, color=col, mec='white', mew=0.6, label=lab, zorder=3)
        ax.plot(q.mean_pred[allbp], yv[allbp], mk, ms=3.6, mfc='white', mec=col, mew=0.9, zorder=3)
    ax.set_xlim(*LIM); ax.set_ylim(*LIM); ax.set_aspect('equal'); ax.set_title(TITLE[pair], loc='left'); ax.set_xlabel('Mean predicted\nprobability of BP')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(TICKS)); axis.set_major_formatter(FixedFormatter([f'{t:g}' for t in TICKS]))
        axis.set_minor_locator(NullLocator()); axis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis='x', labelrotation=90, labelsize=6.5); ax.tick_params(axis='y', labelsize=6.5)
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel('Observed proportion with BP')
h, l = axes[0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.6); save(fig, 'Figure4_calibration')
print('ok')
