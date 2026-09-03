"""Revision fixes C + E (CSV-only; no retraining).

Fix C  -- Per-seed transparency behind the g=11 Lorenz-clean cell.
          Emits the 5 per-seed probe/output coefficient-NMSE pairs, the paired
          t-test AND a rank-based Wilcoxon signed-rank test (so a huge Hedges'
          g on n=5 is not the only evidence), and Hedges' g reproduced with the
          exact small-sample correction used in stat_significance_corrected.py.

Fix E  -- Reconcile the two "converged Lorenz output" numbers:
            * App E clean output  = 5.2e-3  = min_over_steps(output_coeff_nmse)  (oracle)
            * Table 4 output@conv = 6.4e-3  = output_coeff_nmse at the FINAL step
          This script prints both, per seed and averaged, so the paper can state
          one definition consistently.

De-duplication matches stat_significance_corrected.py: prefer the noise0.0-tagged
file, keep exactly ONE file per seed (guards the old n=10 pseudo-replication bug).

Run:  python scripts/rev_persheed_stats.py
Out:  results/revision/persheed_stats.{md,csv}
"""
import glob, csv, re, os, numpy as np
from scipy import stats

DIR = "final_results_csvs"
OUT = "results/revision"
SYS = {'lorenz': 3, 'duffing': 2, 'van_der_pol': 2, 'sho': 2}
NOISE = {'lorenz': ['0.0', '0.01', '0.05', '0.1'],
         'duffing': ['0.0'], 'van_der_pol': ['0.0'], 'sho': ['0.0']}
COND = {'0.0': 'clean', '0.01': '1%', '0.05': '5%', '0.1': '10%'}


def seed_files(sys, noise):
    """One CSV per seed, de-duplicated exactly like stat_significance_corrected.py."""
    files = glob.glob(f"{DIR}/{sys}_wd0.1_seed*_control_fd.csv")
    files = sorted(files, key=lambda p: (0 if 'noise0.0' in p else 1, p))
    picked = {}
    for f in files:
        if noise == '0.0':
            if re.search(r'noise0\.(01|05|1)', f):
                continue
        else:
            if f"noise{noise}" not in f:
                continue
        sd = re.search(r'seed(\d+)', f).group(1)
        if sd in picked:
            continue
        picked[sd] = f
    return dict(sorted(picked.items(), key=lambda kv: int(kv[0])))


def per_seed_values(sys, noise):
    """Return per-seed dict of the metrics we need for C and E."""
    out = {}
    for sd, f in seed_files(sys, noise).items():
        rows = list(csv.DictReader(open(f)))
        steps = [int(r['step']) for r in rows]
        probe = [float(r['probe_fd_coeff_nmse']) for r in rows]
        output = [float(r['output_coeff_nmse']) for r in rows]
        final_idx = int(np.argmax(steps))
        out[sd] = dict(
            file=os.path.basename(f),
            probe_oracle=min(probe),                 # min-over-steps (headline defn)
            output_oracle=min(output),               # App E defn (5.2e-3)
            output_final=output[final_idx],          # Table 4 output@conv defn (6.4e-3)
            final_step=steps[final_idx],
        )
    return out


def hedges_g(a, b):
    """Paired Hedges' |g| with small-sample correction (matches committed script)."""
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    if np.std(d, ddof=1) == 0:
        return 0.0
    return abs(np.mean(d) / np.std(d, ddof=1)) * (1 - 3 / (4 * n - 5))


def main():
    os.makedirs(OUT, exist_ok=True)
    md = ["# Revision fixes C & E -- per-seed transparency + output-number reconciliation\n"]
    csv_rows = []

    # ---- Fix C: per-seed table + t-test + Wilcoxon, focus systems where it matters ----
    md.append("## Fix C -- per-seed probe vs output (oracle / min-over-steps checkpoint)\n")
    for sys in SYS:
        for nz in NOISE[sys]:
            d = per_seed_values(sys, nz)
            if not d:
                continue
            seeds = list(d.keys())
            probe = np.array([d[s]['probe_oracle'] for s in seeds])
            output = np.array([d[s]['output_oracle'] for s in seeds])
            lp, lo = np.log10(probe), np.log10(output)
            g = hedges_g(lo, lp)
            t_p = stats.ttest_rel(lo, lp).pvalue if not np.allclose(lo, lp) else 1.0
            # Wilcoxon signed-rank (rank-based; robust to the g-inflation concern)
            try:
                w_p = stats.wilcoxon(lo, lp).pvalue
            except ValueError:
                w_p = float('nan')
            ratio = output.mean() / probe.mean()
            tag = f"{sys} {COND[nz]}"
            md.append(f"### {tag}  (n={len(seeds)})")
            md.append("| seed | probe NMSE | output NMSE | output/probe |")
            md.append("|---|---|---|---|")
            for s in seeds:
                md.append(f"| {s} | {d[s]['probe_oracle']:.3e} | {d[s]['output_oracle']:.3e} | "
                          f"{d[s]['output_oracle']/d[s]['probe_oracle']:.1f}x |")
            md.append(f"\n**mean ratio {ratio:.1f}x** · Hedges |g|={g:.2f} · "
                      f"paired t p={t_p:.4f} · Wilcoxon p={w_p:.4f}\n")
            csv_rows.append([sys, COND[nz], len(seeds), ratio, g, t_p, w_p])

    # ---- Fix E: the two Lorenz-clean output definitions ----
    md.append("## Fix E -- reconciling the two 'converged Lorenz output' numbers\n")
    d = per_seed_values('lorenz', '0.0')
    seeds = list(d.keys())
    out_oracle = np.array([d[s]['output_oracle'] for s in seeds])
    out_final = np.array([d[s]['output_final'] for s in seeds])
    md.append("| seed | output (min-over-steps = App E defn) | output@final-step (Table 4 defn) | final step |")
    md.append("|---|---|---|---|")
    for s in seeds:
        md.append(f"| {s} | {d[s]['output_oracle']:.3e} | {d[s]['output_final']:.3e} | {d[s]['final_step']} |")
    md.append(f"\n**mean output (min-over-steps) = {out_oracle.mean():.3e}**  ->  App E's ~5.2e-3")
    md.append(f"\n**mean output@final-step   = {out_final.mean():.3e}**  ->  Table 4's ~6.4e-3")
    md.append("\n> The gap is purely the checkpoint definition, not two conflicting results. "
              "Pick ONE definition and use it in both App E and Table 4 (recommend: state that "
              "App E/Table 2 use the oracle min-over-steps output, and Table 4's `output@conv.` "
              "is the final step -- or switch Table 4 to the same min-over-steps output).\n")

    with open(f"{OUT}/persheed_stats.md", "w") as fh:
        fh.write("\n".join(md))
    with open(f"{OUT}/persheed_stats.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "condition", "n", "mean_ratio", "hedges_g", "ttest_p", "wilcoxon_p"])
        w.writerows(csv_rows)

    print("\n".join(md))
    print(f"\n[wrote {OUT}/persheed_stats.md and .csv]")


if __name__ == "__main__":
    main()
