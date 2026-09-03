"""R5 statistical re-analysis (pure re-analysis of committed final_results_csvs/).

Addresses the reviewer's R5 items that need NO new training:
 (i)  per-arm variances + bootstrap ratio CIs for the large-|g| headline rows;
 (ii) effective-n + seed-block bootstrap CI for the reported correlations;
 (iv) DECOUPLE the n=10->n=5 de-duplication from the oracle->budget-matched
      Direct-SINDy baseline swap, reporting each p-value separately.

Run from repo root:  python3 scripts/r5_reanalysis.py
"""
import os, sys, glob, csv, warnings
warnings.filterwarnings('ignore')
import numpy as np
from scipy import stats

DIR = 'final_results_csvs'
RNG = np.random.default_rng(0)


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def col_min(rows, c):
    vals = [float(r[c]) for r in rows if r.get(c) not in (None, '', 'nan')]
    return min(vals) if vals else np.nan


def col_first(rows, *cands):
    for c in cands:
        for r in rows:
            v = r.get(c)
            if v not in (None, '', 'nan'):
                return float(v)
    return np.nan


def per_seed_clean(system, wd='0.1', dedup=True):
    """Return dict seed-> {probe, output, direct_budget, direct_oracle}."""
    if system == 'lorenz':
        noise_tagged = sorted(glob.glob(f'{DIR}/{system}_wd{wd}_seed*_noise0.0_control_fd.csv'))
        legacy = sorted(glob.glob(f'{DIR}/{system}_wd{wd}_seed*_control_fd.csv'))
        legacy = [f for f in legacy if 'noise' not in os.path.basename(f)]
        files = noise_tagged + ([] if dedup else legacy)
    else:
        files = sorted(glob.glob(f'{DIR}/{system}_wd{wd}_seed*_noise0.0_control_fd.csv'))
    out = []
    for f in files:
        rows = read_rows(f)
        out.append({
            'file': os.path.basename(f),
            'probe': col_min(rows, 'probe_fd_coeff_nmse'),
            'output': col_min(rows, 'output_coeff_nmse'),
            'direct_budget': col_first(rows, 'direct_train_coeff_nmse', 'direct_coeff_nmse'),
            'direct_oracle': col_first(rows, 'direct_coeff_nmse'),
        })
    return out


def paired_log_t(base, probe):
    a, b = np.log10(np.asarray(base)), np.log10(np.asarray(probe))
    if np.allclose(a, b):
        return np.nan, 1.0
    t, p = stats.ttest_rel(a, b)
    return float(t), float(p)


def boot_ratio_ci(base, probe, n=10000):
    base, probe = np.asarray(base), np.asarray(probe)
    idx = np.arange(len(base))
    ratios = []
    for _ in range(n):
        s = RNG.choice(idx, size=len(idx), replace=True)
        ratios.append(base[s].mean() / probe[s].mean())
    return float(np.mean(base) / np.mean(probe)), np.percentile(ratios, [2.5, 97.5])


def cv(x):
    x = np.asarray(x)
    return float(x.std(ddof=1) / abs(x.mean())) if x.mean() != 0 else np.nan


print("=" * 78)
print("R5 (i) + (iv): per-arm spread and provenance decoupling — Lorenz/Duffing clean")
print("=" * 78)

lor5 = per_seed_clean('lorenz', dedup=True)
lor10 = per_seed_clean('lorenz', dedup=False)
duf5 = per_seed_clean('duffing', dedup=True)

pr = np.array([d['probe'] for d in lor5]); ou = np.array([d['output'] for d in lor5])
db = np.array([d['direct_budget'] for d in lor5]); do = np.array([d['direct_oracle'] for d in lor5])

print(f"\nLorenz clean, dedup n={len(lor5)} (per-seed min-over-checkpoints NMSE):")
print(f"  probe_fd     : mean {pr.mean():.3e}  std {pr.std(ddof=1):.2e}  CV {cv(pr):.2f}")
print(f"  output       : mean {ou.mean():.3e}  std {ou.std(ddof=1):.2e}  CV {cv(ou):.2f}")
print(f"  direct(budget): mean {db.mean():.3e}  std {db.std(ddof=1):.2e}  CV {cv(db):.2f}")
print(f"  direct(oracle): mean {do.mean():.3e}  std {do.std(ddof=1):.2e}  CV {cv(do):.2f}")

r, ci = boot_ratio_ci(ou, pr)
print(f"\n(i) Probe-vs-Output ratio = {r:.1f}x, 95% bootstrap CI [{ci[0]:.1f}, {ci[1]:.1f}]  (paper: 12.7x, |g|=11)")
print(f"    NOTE: the huge |g| is denominator-driven — near-zero paired variance vs a near-deterministic arm.")

r, ci = boot_ratio_ci(db, pr)
print(f"(i) Probe-vs-Direct(budget) ratio = {r:.2f}x, 95% bootstrap CI [{ci[0]:.2f}, {ci[1]:.2f}]  (paper: 1.2x)")

prd = np.array([d['probe'] for d in duf5]); oud = np.array([d['output'] for d in duf5])
dbd = np.array([d['direct_budget'] for d in duf5])
r, ci = boot_ratio_ci(oud, prd)
print(f"(i) Duffing Probe-vs-Output ratio = {r:.1f}x, 95% bootstrap CI [{ci[0]:.1f}, {ci[1]:.1f}]  (paper: 56.5x)")
print(f"    Duffing probe CV {cv(prd):.2f}, direct(budget) CV {cv(dbd):.2f}")

print("\n" + "-" * 78)
print("(iv) Provenance decoupling of Lorenz-clean 'Probe vs Direct SINDy' p-value")
print("-" * 78)
# 4 cells: {n=5 dedup, n=10 non-dedup} x {budget-matched, oracle} direct baseline
pr10 = np.array([d['probe'] for d in lor10]); db10 = np.array([d['direct_budget'] for d in lor10])
do10 = np.array([d['direct_oracle'] for d in lor10])
combos = [
    ('n=5 dedup   + budget-matched direct  (= paper headline)', db, pr),
    ('n=5 dedup   + oracle direct', do, pr),
    ('n=10 non-dedup + budget-matched direct (legacy->oracle fallback)', db10, pr10),
    ('n=10 non-dedup + oracle direct        (= "earlier pipeline")', do10, pr10),
]
print(f"{'configuration':<60}{'n':>4}{'ratio':>9}{'p_raw':>10}")
for label, base, probe in combos:
    t, p = paired_log_t(base, probe)
    ratio = base.mean() / probe.mean()
    print(f"{label:<60}{len(probe):>4}{ratio:>8.2f}x{p:>10.4f}")
print("Reading: the significance the paper attributes to 'budget-matched' partly")
print("reflects the n=10->n=5 change; the two moves should be reported separately.")

print("\n" + "=" * 78)
print("R5 (ii): correlation effective-n + seed-block bootstrap CI")
print("=" * 78)
# Pearson(probe_r2, log10 probe_nmse) and Spearman(h_tilde, probe_r2) from extraction CSVs
ex_files = sorted(glob.glob(f'{DIR}/lorenz_wd0.1_seed*_extraction.csv'))
ex_files = [f for f in ex_files if 'noise' not in os.path.basename(f) or 'noise0.0' in os.path.basename(f)]
per_seed = []
for f in ex_files:
    rows = read_rows(f)
    h = np.array([float(r['h_tilde']) for r in rows if r.get('h_tilde') not in (None, '', 'nan')])
    r2 = np.array([float(r['probe_r2']) for r in rows if r.get('probe_r2') not in (None, '', 'nan')])
    nm = np.array([float(r['probe_coeff_nmse']) for r in rows if r.get('probe_coeff_nmse') not in (None, '', 'nan')])
    n = min(len(h), len(r2), len(nm))
    if n >= 3:
        per_seed.append((h[:n], r2[:n], nm[:n]))

# pooled correlations (naive, treats all checkpoints as independent)
H = np.concatenate([s[0] for s in per_seed]); R2 = np.concatenate([s[1] for s in per_seed])
NM = np.concatenate([s[2] for s in per_seed])
mask = np.isfinite(NM) & (NM > 0)
pear = stats.pearsonr(R2[mask], np.log10(NM[mask]))[0]
spear = stats.spearmanr(H, R2)[0]
n_ckpt = len(H); n_seed = len(per_seed)
print(f"pooled Pearson(probe_R2, log10 NMSE) = {pear:+.3f}  (naive n={mask.sum()} checkpoints)")
print(f"pooled Spearman(H_tilde, probe_R2)   = {spear:+.3f}  (naive n={n_ckpt} checkpoints)")
print(f"effective n = {n_seed} independent runs (checkpoints within a run are autocorrelated)")

# seed-block bootstrap: resample whole seeds
def seedblock_ci(fn, n=5000):
    vals = []
    for _ in range(n):
        pick = RNG.choice(len(per_seed), size=len(per_seed), replace=True)
        hs = np.concatenate([per_seed[i][0] for i in pick])
        r2s = np.concatenate([per_seed[i][1] for i in pick])
        nms = np.concatenate([per_seed[i][2] for i in pick])
        vals.append(fn(hs, r2s, nms))
    return np.nanpercentile(vals, [2.5, 97.5])

ci_p = seedblock_ci(lambda h, r2, nm: stats.pearsonr(r2[np.isfinite(nm) & (nm > 0)],
                                                     np.log10(nm[np.isfinite(nm) & (nm > 0)]))[0])
ci_s = seedblock_ci(lambda h, r2, nm: stats.spearmanr(h, r2)[0])
print(f"Pearson  seed-block 95% CI: [{ci_p[0]:+.2f}, {ci_p[1]:+.2f}]")
print(f"Spearman seed-block 95% CI: [{ci_s[0]:+.2f}, {ci_s[1]:+.2f}]")
print("=> wide CIs at effective-n=5: the correlations are descriptive, not tightly estimated.")
