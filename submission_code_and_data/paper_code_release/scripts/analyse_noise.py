import csv, os, glob, numpy as np

def read_control_fd(path):
    with open(path, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    min_out        = min(float(r['output_coeff_nmse'])       for r in rows)
    min_probe      = min(float(r['probe_fd_coeff_nmse'])      for r in rows)
    direct_100     = float(rows[0]['direct_coeff_nmse'])          # fixed across steps
    # Budget-matched may not exist in old CSVs — handle gracefully
    direct_train   = float(rows[0]['direct_train_coeff_nmse']) if 'direct_train_coeff_nmse' in rows[0] else None
    best_probe_f1  = max(float(r['probe_fd_support_f1'])  for r in rows)
    best_out_f1    = max(float(r['output_support_f1'])    for r in rows)
    return min_out, min_probe, direct_100, direct_train, best_out_f1, best_probe_f1

results = {}

# Clean runs — now written to results/lorenz/noise_0.0/ by updated control_finite_diff.py
co, cp, cd, cdt, cfo, cfp = [], [], [], [], [], []
for seed in range(5):
    # Try new path first, fall back to old flat path
    p_new = f'results/lorenz/noise_0.0/lorenz_wd0.1_seed{seed}_noise0.0_control_fd.csv'
    p_old = f'results/lorenz_wd0.1_seed{seed}_control_fd.csv'
    p = p_new if os.path.exists(p_new) else (p_old if os.path.exists(p_old) else None)
    if p:
        v = read_control_fd(p)
        if v:
            co.append(v[0]); cp.append(v[1]); cd.append(v[2])
            if v[3] is not None: cdt.append(v[3])
            cfo.append(v[4]); cfp.append(v[5])
results['0pct_clean'] = (co, cp, cd, cdt, cfo, cfp)

# Noisy runs
for label, noise_str in [('1pct_noise', '0.01'), ('5pct_noise', '0.05'), ('10pct_noise', '0.1')]:
    folder = f'results/lorenz/noise_{noise_str}'
    o, pr, d, dt_, fo, fp = [], [], [], [], [], []
    for seed in range(3):
        p = os.path.join(folder, f'lorenz_wd0.1_seed{seed}_noise{noise_str}_control_fd.csv')
        if os.path.exists(p):
            v = read_control_fd(p)
            if v:
                o.append(v[0]); pr.append(v[1]); d.append(v[2])
                if v[3] is not None: dt_.append(v[3])
                fo.append(v[4]); fp.append(v[5])
    results[label] = (o, pr, d, dt_, fo, fp)

print()
print("=" * 120)
print("TABLE 1 — COEFFICIENT NMSE  (lower is better)")
print("=" * 120)
hdr = f"{'Noise':<14} | {'N':>3} | {'Output NMSE':>22} | {'FD Probe NMSE':>22} | {'Direct(100 eval)':>22} | {'Direct(train bdgt)':>22} | Probe vs train-Direct"
print(hdr)
print("-" * len(hdr))
for lbl, (o, pr, d, dt_, fo, fp) in results.items():
    n = len(o)
    if n == 0:
        print(f"{lbl:<14} | {0:>3} | NO DATA")
        continue
    om, os_ = np.mean(o),  np.std(o)
    pm, ps  = np.mean(pr), np.std(pr)
    dm, ds  = np.mean(d),  np.std(d)
    if dt_:
        dtm, dts = np.mean(dt_), np.std(dt_)
        winner = "PROBE WINS" if pm < dtm else "direct wins"
        train_col = f"{dtm:.3e} +/- {dts:.2e}"
        verdict   = f"Probe {dtm/pm:.2f}x {'better' if pm < dtm else 'worse'} ({winner})"
    else:
        train_col = "N/A (rerun needed)"
        verdict   = "—"
    print(f"{lbl:<14} | {n:>3} | {om:.3e} +/- {os_:.2e} | {pm:.3e} +/- {ps:.2e} | {dm:.3e} +/- {ds:.2e} | {train_col:<22} | {verdict}")

print()
print("=" * 80)
print("TABLE 2 — SUPPORT F1  (higher is better)")
print("=" * 80)
hdr2 = f"{'Noise':<14} | {'N':>3} | {'Output F1':>18} | {'FD Probe F1':>18}"
print(hdr2)
print("-" * len(hdr2))
for lbl, (_, _, _, _, fo, fp) in results.items():
    n = len(fo)
    if n == 0: continue
    print(f"{lbl:<14} | {n:>3} | {np.mean(fo):.4f} +/- {np.std(fo):.4f} | {np.mean(fp):.4f} +/- {np.std(fp):.4f}")

print()
print("=" * 80)
print("TABLE 3 — PROBE ADVANTAGE SUMMARY")
print("=" * 80)
for lbl, (o, pr, d, dt_, _, _) in results.items():
    if not o: continue
    om, pm, dm = np.mean(o), np.mean(pr), np.mean(d)
    r_vs_out = om / pm if pm > 0 else float('inf')
    if dt_:
        dtm = np.mean(dt_)
        r_vs_train = dtm / pm
        tag = "PROBE BEATS budget-matched Direct!" if r_vs_train > 1 else f"direct still wins by {pm/dtm:.2f}x"
    else:
        tag = "budget-matched data not yet available — rerun control_finite_diff.py"
    print(f"  {lbl:<14}: Probe {r_vs_out:.1f}x better than Output  |  vs train-budget Direct: {tag}")
