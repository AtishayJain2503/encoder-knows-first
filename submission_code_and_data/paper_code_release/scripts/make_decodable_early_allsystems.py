"""Cross-system decodable-early curves (companion to the Lorenz-only fig4/fig11).
For each of the 4 systems, plots probe vs output derivative R^2 over training
(mean +/- sd across seeds) from the committed *_extraction.csv. CSV-only, no
checkpoints. Run: python scripts/make_decodable_early_allsystems.py
"""
import glob, csv, re, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = "submission 3/figures/fig15_decodable_early"
SYS = [('lorenz', 'Lorenz'), ('duffing', 'Duffing'),
       ('van_der_pol', 'Van der Pol'), ('sho', 'SHO')]


def series(system):
    files = glob.glob(f"final_results_csvs/{system}_wd0.1_seed*_extraction.csv")
    files = sorted(files, key=lambda p: (0 if 'noise0.0' in p else 1, p))
    seen, bystep_p, bystep_o = set(), {}, {}
    for f in files:
        if re.search(r'noise0\.(01|05|1)', f):
            continue
        sd = re.search(r'seed(\d+)', f).group(1)
        if sd in seen:
            continue
        seen.add(sd)
        for r in csv.DictReader(open(f)):
            try:
                s = int(r['step']); p = float(r['probe_r2']); o = float(r['output_r2'])
            except (KeyError, ValueError):
                continue
            bystep_p.setdefault(s, []).append(p)
            bystep_o.setdefault(s, []).append(o)
    steps = sorted(bystep_p)
    if not steps:
        return None
    frac = np.array(steps) / steps[-1] * 100
    # median + IQR (robust to single-seed R^2 crashes); clip display floor at 0
    def med_iqr(d):
        m = np.clip(np.array([np.median(d[s]) for s in steps]), 0, 1)
        lo = np.clip(np.array([np.percentile(d[s], 25) for s in steps]), 0, 1)
        hi = np.clip(np.array([np.percentile(d[s], 75) for s in steps]), 0, 1)
        return m, lo, hi
    pm, plo, phi = med_iqr(bystep_p)
    om, olo, ohi = med_iqr(bystep_o)
    return frac, pm, plo, phi, om, olo, ohi, len(seen)


def main():
    plt.rcParams.update({'font.size': 11})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True)
    for ax, (sysname, disp) in zip(axes.ravel(), SYS):
        r = series(sysname)
        if r is None:
            ax.set_title(f"{disp} (no data)"); continue
        frac, pm, plo, phi, om, olo, ohi, n = r
        ax.plot(frac, om, '-', color='#888888', lw=2, label='output $R^2$', zorder=1)
        ax.plot(frac, pm, '-o', color='#F58518', lw=2, ms=3, label='probe $R^2$', zorder=3)
        ax.axhline(0.99, ls='--', c='gray', lw=1)
        ax.set_title(f"{disp} ($n{{=}}{n}$)")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("% of training")
    for ax in axes[:, 0]:
        ax.set_ylabel("derivative $R^2$")
    axes[0, 0].legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + ".pdf", bbox_inches='tight')
    fig.savefig(OUT + ".png", dpi=150, bbox_inches='tight')
    print(f"wrote {OUT}.pdf and .png")


if __name__ == '__main__':
    main()
