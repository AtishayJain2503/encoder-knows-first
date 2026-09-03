"""Revision fix B -- Htilde stopping-threshold provenance, sensitivity, and
leave-one-system-out (LOSO) validation.

Answers the reviewer's "where did 0.15 come from / is it tuned on the eval
systems?" by (1) sweeping the relative-drop threshold and reporting how the
oracle-regret of the H-tilde stopping rule varies, and (2) doing LOSO: for each
held-out system, pick the threshold that minimises mean regret on the OTHER
systems and report the held-out system's regret at that threshold. If the LOSO
thresholds cluster and the held-out regret stays low, 0.15 is a robust default,
not a per-system fit.

It DRIVES the existing scripts/stopping_criterion_benchmark.py (no new stopping
logic), so results stay consistent with the paper's pipeline. It needs the
per-step H-tilde traces the benchmark already consumes, present for every system
(they live wherever the runs were trained/logged).

Run:
    python scripts/rev_threshold_sweep.py --thresholds 0.05 0.10 0.15 0.20 0.25 0.30
Out: results/revision/threshold_sweep.{md,csv}  (+ per-threshold regret CSVs)
"""
import os, sys, csv, glob, subprocess, argparse
from collections import defaultdict

BENCH = os.path.join(os.path.dirname(__file__), 'stopping_criterion_benchmark.py')
SWEEP_DIR = 'results/revision/sweep'
CRITERION = 'h_tilde_relative_drop'


def run_benchmark(threshold, out_csv):
    cmd = [sys.executable, BENCH, '--system', 'all',
           '--threshold_rel_h', str(threshold), '--output_csv', out_csv]
    print("  $", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("  [benchmark stderr]\n" + (r.stderr or "")[-1500:])
    return os.path.exists(out_csv)


def regret_by_system(csv_path):
    """MEDIAN oracle_regret_ratio for the H-tilde relative-drop criterion, per system.
    Median (not mean) because regret has heavy tails -- a single premature-stop seed
    (e.g. Van der Pol) otherwise dominates and hides the typical behaviour."""
    import statistics
    agg = defaultdict(list)
    for row in csv.DictReader(open(csv_path)):
        if row.get('criterion') != CRITERION:
            continue
        try:
            agg[row['system']].append(float(row['oracle_regret_ratio']))
        except (KeyError, ValueError):
            continue
    return {s: statistics.median(v) for s, v in agg.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--thresholds', type=float, nargs='+',
                    default=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    args = ap.parse_args()
    os.makedirs(SWEEP_DIR, exist_ok=True)

    # 1) sweep
    table = {}   # threshold -> {system: mean_regret}
    for t in args.thresholds:
        out = os.path.join(SWEEP_DIR, f'regret_t{t:.2f}.csv')
        if run_benchmark(t, out):
            table[t] = regret_by_system(out)
        else:
            print(f"  [skip] no output for threshold {t} (traces missing?)")

    if not table:
        print("No benchmark output produced. This needs the per-step H-tilde traces "
              "for each system (run where the training logs live).")
        return

    systems = sorted({s for r in table.values() for s in r})
    thr = sorted(table)

    # 2) LOSO
    loso = {}
    for held in systems:
        best_t, best_train = None, float('inf')
        for t in thr:
            others = [table[t][s] for s in systems if s != held and s in table[t]]
            if not others:
                continue
            m = sum(others) / len(others)
            if m < best_train:
                best_train, best_t = m, t
        held_regret = table.get(best_t, {}).get(held)
        loso[held] = (best_t, held_regret)

    # robust global threshold
    glob_best_t = min(thr, key=lambda t: (sum(table[t].values()) / len(table[t])) if table[t] else 9e9)

    # 3) write
    md = ["# Fix B -- H-tilde stopping threshold: sensitivity + LOSO\n",
          "## Sensitivity: MEDIAN oracle-regret (probe NMSE / oracle NMSE) by threshold\n",
          "(median across seeds; heavy-tailed, so median not mean. Last col = mean across systems.)\n",
          "| threshold | " + " | ".join(systems) + " | across-sys mean |",
          "|---|" + "---|" * (len(systems) + 1)]
    for t in thr:
        cells = [f"{table[t].get(s, float('nan')):.2f}" for s in systems]
        mean = sum(table[t].values()) / len(table[t]) if table[t] else float('nan')
        star = " **<- default 0.15**" if abs(t - 0.15) < 1e-9 else ""
        md.append(f"| {t:.2f}{star} | " + " | ".join(cells) + f" | {mean:.2f} |")
    md.append(f"\n**Robust global threshold** (min mean regret) = {glob_best_t:.2f}\n")
    md.append("## LOSO: threshold chosen on the OTHER systems, regret on the held-out one\n")
    md.append("| held-out system | threshold picked (on others) | held-out regret |")
    md.append("|---|---|---|")
    for s in systems:
        bt, rg = loso[s]
        bt_s = f"{bt:.2f}" if bt is not None else "--"
        rg_s = f"{rg:.2f}" if rg is not None else "--"
        md.append(f"| {s} | {bt_s} | {rg_s} |")
    md.append("\n> If the LOSO-picked thresholds cluster near 0.15 and held-out regret stays "
              "low, 0.15 is a robust default rather than a per-system fit -- state that in App B.\n")

    with open('results/revision/threshold_sweep.md', 'w') as fh:
        fh.write("\n".join(md))
    with open('results/revision/threshold_sweep.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['threshold'] + systems + ['mean'])
        for t in thr:
            row = [t] + [table[t].get(s, '') for s in systems]
            row.append(sum(table[t].values()) / len(table[t]) if table[t] else '')
            w.writerow(row)
    print("\n".join(md))
    print("\n[wrote results/revision/threshold_sweep.md and .csv]")


if __name__ == '__main__':
    main()
