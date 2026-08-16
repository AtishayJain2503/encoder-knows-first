"""
Cross-system aggregated results for the NeurIPS paper.
Reads control_fd.csv files for all systems and produces:
  - Per-system table (best wd row by probe NMSE)
  - Full wd sweep table per system
  - Cross-system summary table
"""
import csv, os, glob, numpy as np

SYSTEMS = {
    'lorenz':      {'seeds': [0,1,2,3,4], 'wds': ['0.0001','0.001','0.01','0.1'], 'old_flat': True},
    'duffing':     {'seeds': [0,1,2,3,4], 'wds': ['0.0001','0.001','0.01','0.1'], 'old_flat': False},
    'van_der_pol': {'seeds': [0,1,2],     'wds': ['0.0001','0.001','0.01','0.1'], 'old_flat': False},
    'sho':         {'seeds': [0,1,2],     'wds': ['0.0001','0.001','0.01','0.1'], 'old_flat': False},
}

def find_csv(system, wd_str, seed, old_flat):
    """Locate the control_fd CSV regardless of old/new path layout."""
    # New layout: results/<system>/noise_0.0/<system>_wd<wd>_seed<seed>_noise0.0_control_fd.csv
    p_new = os.path.join('results', system, 'noise_0.0',
                         f'{system}_wd{wd_str}_seed{seed}_noise0.0_control_fd.csv')
    # Old flat layout (Lorenz pre-refactor): results/<system>_wd<wd>_seed<seed>_control_fd.csv
    p_old = os.path.join('results', f'{system}_wd{wd_str}_seed{seed}_control_fd.csv')
    if os.path.exists(p_new): return p_new
    if old_flat and os.path.exists(p_old): return p_old
    return None

def read_fd(path):
    """Return (min_out, min_probe, direct_100, direct_train, best_out_f1, best_probe_f1)."""
    with open(path, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows: return None
    min_out   = min(float(r['output_coeff_nmse'])   for r in rows)
    min_probe = min(float(r['probe_fd_coeff_nmse'])  for r in rows)
    d100      = float(rows[0]['direct_coeff_nmse'])
    dtrain    = float(rows[0]['direct_train_coeff_nmse']) if 'direct_train_coeff_nmse' in rows[0] else None
    f1_out    = max(float(r['output_support_f1'])    for r in rows)
    f1_probe  = max(float(r['probe_fd_support_f1'])  for r in rows)
    return min_out, min_probe, d100, dtrain, f1_out, f1_probe

def collect(system, cfg):
    """Collect stats per WD for a system. Returns dict wd -> (out, probe, d100, dtrain, f1o, f1p) lists."""
    by_wd = {}
    for wd in cfg['wds']:
        out_l, probe_l, d100_l, dtrain_l, f1o_l, f1p_l = [], [], [], [], [], []
        for seed in cfg['seeds']:
            p = find_csv(system, wd, seed, cfg['old_flat'])
            if p is None: continue
            v = read_fd(p)
            if v is None: continue
            out_l.append(v[0]); probe_l.append(v[1])
            d100_l.append(v[2])
            if v[3] is not None: dtrain_l.append(v[3])
            f1o_l.append(v[4]); f1p_l.append(v[5])
        by_wd[wd] = (out_l, probe_l, d100_l, dtrain_l, f1o_l, f1p_l)
    return by_wd

def fmt(vals, decimals=3):
    if not vals: return 'N/A'
    return f'{np.mean(vals):.{decimals}e} ± {np.std(vals):.2e}'

# ── Main ──────────────────────────────────────────────────────────────────────
print()
print('=' * 130)
print('FULL CROSS-SYSTEM RESULTS — Probe vs Output vs Direct SINDy (wd sweep)')
print('=' * 130)

summary_rows = []  # for the final cross-system table (best wd per system)

for system, cfg in SYSTEMS.items():
    by_wd = collect(system, cfg)

    print(f'\n{"─"*130}')
    print(f'  System: {system.upper()}  |  seeds: {cfg["seeds"]}')
    print(f'{"─"*130}')
    hdr = f'  {"WD":<8} | {"N":>3} | {"Output NMSE":>22} | {"FD Probe NMSE":>22} | {"Direct(train bdgt)":>22} | {"Probe F1":>10} | Probe vs train-Direct'
    print(hdr)
    print(f'  {"-"*125}')

    best_row = None  # best by probe NMSE
    for wd in cfg['wds']:
        o, pr, d100, dtrain, f1o, f1p = by_wd[wd]
        n = len(o)
        if n == 0:
            print(f'  {wd:<8} | {0:>3} | NO DATA')
            continue
        pm = np.mean(pr)
        dtm = np.mean(dtrain) if dtrain else None
        verdict = ''
        if dtm:
            verdict = f'{"PROBE WINS" if pm < dtm else "direct wins"} ({dtm/pm:.2f}x)'
        print(f'  {wd:<8} | {n:>3} | {fmt(o)} | {fmt(pr)} | {fmt(dtrain) if dtrain else "N/A":>22} | {np.mean(f1p):.4f}±{np.std(f1p):.4f} | {verdict}')

        if best_row is None or (pr and np.mean(pr) < np.mean(best_row[2])):
            best_row = (wd, n, pr, o, dtrain, f1p, verdict)

    if best_row:
        wd_b, n_b, pr_b, o_b, dt_b, f1p_b, v_b = best_row
        summary_rows.append({
            'system': system,
            'best_wd': wd_b,
            'n': n_b,
            'out_nmse': np.mean(o_b),
            'probe_nmse': np.mean(pr_b),
            'dtrain_nmse': np.mean(dt_b) if dt_b else None,
            'probe_f1': np.mean(f1p_b),
            'ratio_out': np.mean(o_b)/np.mean(pr_b),
            'ratio_dtrain': np.mean(dt_b)/np.mean(pr_b) if dt_b else None,
            'verdict': v_b,
        })

# ── Cross-system summary table ────────────────────────────────────────────────
print()
print('=' * 130)
print('CROSS-SYSTEM SUMMARY (best WD per system)')
print('=' * 130)
hdr2 = f'  {"System":<15} | {"Best WD":>8} | {"N":>3} | {"Output NMSE":>14} | {"Probe NMSE":>14} | {"Direct(budget)":>16} | {"Probe F1":>9} | {"Probe/Output":>13} | Probe vs budget-Direct'
print(hdr2)
print(f'  {"-"*125}')
for r in summary_rows:
    dt_str  = f'{r["dtrain_nmse"]:.3e}' if r['dtrain_nmse'] else 'N/A'
    rat_str = f'{r["ratio_dtrain"]:.2f}x {"✅" if r["ratio_dtrain"] and r["ratio_dtrain"] > 1 else "❌"}' if r['ratio_dtrain'] else 'N/A'
    print(f'  {r["system"]:<15} | {r["best_wd"]:>8} | {r["n"]:>3} | '
          f'{r["out_nmse"]:.3e}      | {r["probe_nmse"]:.3e}    | '
          f'{dt_str:>16} | {r["probe_f1"]:.4f}   | '
          f'{r["ratio_out"]:.1f}x           | {rat_str}')
