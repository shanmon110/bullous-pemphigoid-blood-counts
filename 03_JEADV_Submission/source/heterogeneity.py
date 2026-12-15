"""Writes numbers/Cluster_heterogeneity.csv: between-cluster heterogeneity of the AUC (aggregate data only).

For each population, comparison and model, the held-out cluster AUCs (numbers/Cluster_AUCs.csv) are pooled by a random-effects
meta-analysis on the logit scale. Within-cluster standard errors use the Hanley-McNeil formula with the numbers of patients with BP
and with the comparator disease in the cluster; tau^2 is estimated by restricted maximum likelihood. The 95% prediction interval for
the AUC in a new cluster is mean +/- t(k-2) * sqrt(tau^2 + SE(mean)^2) on the logit scale, back-transformed (Riley et al., BMJ 2011).
Run:  ../../.venv/bin/bp-python heterogeneity.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import optimize, stats

NUM = Path(__file__).resolve().parents[1]/'numbers'
clu = pd.read_csv(NUM/'Cluster_AUCs.csv')
MODELS = ['A', 'B', 'C', 'D', 'M0LR', 'M2', 'Age']


def hanley_mcneil_var(a, n1, n0):
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)


def reml(yi, vi):
    def negll(t2):
        w = 1 / (vi + t2); mu = (w * yi).sum() / w.sum()
        return 0.5 * (np.log(vi + t2).sum() + np.log(w.sum()) + (w * (yi - mu) ** 2).sum())
    t2 = optimize.minimize_scalar(negll, bounds=(0, 50), method='bounded', options={'xatol': 1e-10}).x
    t2 = 0.0 if negll(0.0) <= negll(t2) else t2
    w = 1 / (vi + t2); mu = (w * yi).sum() / w.sum(); return mu, np.sqrt(1 / w.sum()), t2


expit = lambda x: 1 / (1 + np.exp(-x))
out = []
for (pop, pair), g in clu.groupby(['population', 'pair'], sort=False):
    for m in MODELS:
        h = g[g[m].notna()]
        if len(h) < len(g): continue  # pooled only when every held-out cluster is estimable, as for the other pooled measures
        a = h[m].to_numpy(float); n1 = h['BP'].to_numpy(float); n0 = h['comparator'].to_numpy(float)
        a_c = np.clip(a, 1 / (2 * n1 * n0), 1 - 1 / (2 * n1 * n0))          # keep logit finite if a cluster AUC is 0 or 1
        yi = np.log(a_c / (1 - a_c)); vi = hanley_mcneil_var(a_c, n1, n0) / (a_c * (1 - a_c)) ** 2
        mu, se, t2 = reml(yi, vi); k = len(h); tq = stats.t.ppf(0.975, k - 2); half = tq * np.sqrt(t2 + se ** 2)
        out.append(dict(population=pop, pair=pair, model=m, clusters=k, clipped=int((a_c != a).sum()), re_mean_AUC=expit(mu),
                        re_CI_low=expit(mu - 1.96 * se), re_CI_high=expit(mu + 1.96 * se), tau2_logit=t2,
                        PI_low=expit(mu - half), PI_high=expit(mu + half)))
res = pd.DataFrame(out); res.to_csv(NUM/'Cluster_heterogeneity.csv', index=False, encoding='utf-8-sig')
print(res[res.model.isin(['A', 'C', 'M2'])].round(3).to_string(index=False))
