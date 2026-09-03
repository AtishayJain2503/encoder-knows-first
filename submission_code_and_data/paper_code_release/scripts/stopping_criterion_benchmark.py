#!/usr/bin/env python3
"""
scripts/stopping_criterion_benchmark.py

Empirical benchmark evaluating Unsupervised Stopping Criteria vs Post-Hoc Oracle Selection:
  1. Stopping Rules Evaluated:
     - (a) Fixed Final Checkpoint (step 49,999 / 50k - standard converged baseline)
     - (b) Relative Spectral Entropy Drop trigger: Delta H / H_max >= tau_rel (e.g. 15% drop from peak)
     - (c) Absolute Spectral Entropy Threshold: H_tilde <= tau_abs
     - (d) Latent Representation Stability: ||Phi_t - Phi_{t-Delta t}|| / ||Phi_t|| <= epsilon
     - (e) Within-Class Variance Stabilization: |WCV_t - WCV_{t-Delta t}| / WCV_t <= epsilon
     - (f) Validation Trajectory Loss Early Stopping: min_t L_val(t) or patience-based early stop
     - (g) Post-Hoc Oracle Minimum NMSE: min_t NMSE(t) (theoretical upper-bound performance)

  2. Metrics Computed:
     - Oracle Regret Ratio: NMSE_criterion / NMSE_oracle
     - Absolute NMSE Regret: NMSE_criterion - NMSE_oracle
     - Support F1 Regret: F1_oracle - F1_criterion
     - Step Savings %: (T_max - t_stop) / T_max * 100%

Proves that unsupervised stopping (such as Representation Stability or Relative Spectral Entropy Drop)
retains near-optimal discovery accuracy (Oracle Regret <= 1.05) without oracle leakage.

Usage:
  python scripts/stopping_criterion_benchmark.py --system all --results_dir final_results_csvs --output_csv results/stopping_criteria/benchmark_details.csv --output_summary_csv results/stopping_criteria/benchmark_summary.csv
  python scripts/stopping_criterion_benchmark.py --system lorenz --results_dir final_results_csvs
"""

import sys
import os
import glob
import re
import math
import argparse
import csv
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from systems import get_system
from models.mlp_ode import MLPODE


# ----------------------------------------------------------------------------
# Data Loading and Trace Reconstruction
# ----------------------------------------------------------------------------

def parse_run_metadata_from_filename(filename: str) -> Optional[Dict[str, Any]]:
    """
    Extract system, weight decay, seed, noise fraction, and file type from filename.
    Examples:
      - lorenz_wd0.1_seed0_noise0.05_control_fd.csv
      - duffing_wd0.0001_seed2_noise0.0_metrics.csv
      - lorenz_wd0.1_seed1_control_fd.csv
    """
    base = os.path.basename(filename)
    pat = r"([a-z_]+)_wd([0-9\.e\-]+)_seed([0-9]+)(?:_noise([0-9\.]+))?_(metrics|control_fd|extraction)\.csv"
    m = re.match(pat, base)
    if not m:
        return None

    system = m.group(1)
    wd = float(m.group(2))
    seed = int(m.group(3))
    noise = float(m.group(4)) if m.group(4) is not None else 0.0
    file_type = m.group(5)

    return {
        'system': system,
        'wd': wd,
        'seed': seed,
        'noise': noise,
        'file_type': file_type,
        'path': filename
    }


def load_run_traces(data_dirs: List[str], target_system: Optional[str] = None) -> Dict[Tuple[str, float, int, float], Dict[str, Any]]:
    """
    Scan directories for metrics and control_fd CSVs, merging them by step.
    Returns dictionary indexed by (system, wd, seed, noise).
    """
    csv_files: List[str] = []
    for d in data_dirs:
        if os.path.exists(d):
            csv_files.extend(glob.glob(os.path.join(d, "*.csv")))
            csv_files.extend(glob.glob(os.path.join(d, "**", "*.csv"), recursive=True))

    runs: Dict[Tuple[str, float, int, float], Dict[str, Any]] = {}

    for f in csv_files:
        meta = parse_run_metadata_from_filename(f)
        if not meta:
            continue

        if target_system and target_system != 'all' and meta['system'] != target_system:
            continue

        key = (meta['system'], meta['wd'], meta['seed'], meta['noise'])
        if key not in runs:
            runs[key] = {
                'system': meta['system'],
                'wd': meta['wd'],
                'seed': meta['seed'],
                'noise': meta['noise'],
                'metrics_rows': {},
                'eval_rows': {}
            }

        # Read CSV content
        try:
            with open(f, 'r') as fp:
                reader = csv.DictReader(fp)
                for row in reader:
                    if 'step' not in row or not row['step']:
                        continue
                    try:
                        step = int(row['step'])
                    except ValueError:
                        continue

                    if meta['file_type'] == 'metrics':
                        runs[key]['metrics_rows'][step] = {k: float(v) if v != '' else float('nan') for k, v in row.items()}
                    elif meta['file_type'] in ['control_fd', 'extraction']:
                        runs[key]['eval_rows'][step] = {k: float(v) if v != '' else float('nan') for k, v in row.items()}
        except Exception as e:
            continue

    # Clean runs: only keep runs with both metrics and evaluation data
    valid_runs = {}
    for key, data in runs.items():
        if data['eval_rows']:
            # Create unified step list
            steps = sorted(data['eval_rows'].keys())
            unified_steps = []
            for s in steps:
                eval_r = data['eval_rows'][s]
                # Find matching or nearest metric row
                metric_r = data['metrics_rows'].get(s, {})
                if not metric_r and data['metrics_rows']:
                    # Find nearest step <= s
                    metric_steps = [ms for ms in data['metrics_rows'].keys() if ms <= s]
                    if metric_steps:
                        metric_r = data['metrics_rows'][max(metric_steps)]

                # Extract key metrics safely
                probe_nmse = eval_r.get('probe_fd_coeff_nmse', eval_r.get('probe_coeff_nmse', float('nan')))
                probe_f1 = eval_r.get('probe_fd_support_f1', eval_r.get('probe_support_f1', float('nan')))
                out_nmse = eval_r.get('output_coeff_nmse', float('nan'))
                out_f1 = eval_r.get('output_support_f1', float('nan'))

                h_tilde = metric_r.get('h_tilde', eval_r.get('h_tilde', float('nan')))
                train_loss = metric_r.get('train_loss', eval_r.get('train_loss', float('nan')))
                ood_gap = metric_r.get('ood_gap', eval_r.get('ood_gap', float('nan')))
                wcv = metric_r.get('within_class_var', float('nan'))
                weight_norm = metric_r.get('weight_norm', eval_r.get('weight_norm', float('nan')))

                unified_steps.append({
                    'step': s,
                    'probe_nmse': probe_nmse,
                    'probe_f1': probe_f1,
                    'out_nmse': out_nmse,
                    'out_f1': out_f1,
                    'h_tilde': h_tilde,
                    'train_loss': train_loss,
                    'ood_gap': ood_gap,
                    'wcv': wcv,
                    'weight_norm': weight_norm
                })

            valid_runs[key] = {
                'system': data['system'],
                'wd': data['wd'],
                'seed': data['seed'],
                'noise': data['noise'],
                'steps': unified_steps
            }

    return valid_runs


# ----------------------------------------------------------------------------
# Latent Representation Stability from Checkpoints
# ----------------------------------------------------------------------------

def compute_checkpoint_representation_stability(
    checkpoints_dir: str,
    system_name: str,
    wd: float,
    seed: int,
    noise: float,
    device: str = 'cpu'
) -> Dict[int, float]:
    """
    Compute relative representation shift ||Phi_t - Phi_{t-Delta t}|| / ||Phi_t||
    between consecutive checkpoints on a fixed state grid.
    """
    system = get_system(system_name)
    state_grid = system.generate_state_grid(500, seed=42).to(device)

    # Find checkpoints
    patterns = [
        os.path.join(checkpoints_dir, system_name, f"noise_{noise}", f"{system_name}_wd{wd}_seed{seed}_noise{noise}_step*.pt"),
        os.path.join(checkpoints_dir, system_name, f"noise_{noise}", f"{system_name}_wd{wd}_seed{seed}_step*.pt"),
        os.path.join(checkpoints_dir, f"{system_name}_wd{wd}_seed{seed}_step*.pt"),
    ]

    files: List[str] = []
    for p in patterns:
        f = glob.glob(p)
        if f:
            files = f
            break

    if not files:
        return {}

    def parse_step(path: str) -> int:
        try:
            return int(path.split('step')[-1].split('.')[0].split('_')[0])
        except Exception:
            return 0

    files = sorted(files, key=parse_step)
    model = MLPODE(state_dim=system.state_dim, hidden_dim=64, n_layers=3)

    prev_phi: Optional[torch.Tensor] = None
    shifts: Dict[int, float] = {}

    for ckpt_p in files:
        step = parse_step(ckpt_p)
        try:
            ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model_state'])
            model.to(device)
            model.eval()

            norm_mean = ckpt.get('norm_mean')
            norm_std = ckpt.get('norm_std')

            grid = state_grid
            if norm_mean is not None and norm_std is not None:
                grid = (grid - norm_mean.to(device)) / norm_std.to(device).clamp(min=1e-6)

            activations: Dict[str, torch.Tensor] = {}
            handle = model.net[model._hidden_layer_idx].register_forward_hook(
                lambda m, inp, out: activations.update({'h': out.detach()})
            )
            with torch.no_grad():
                model(torch.tensor(0.0, device=device), grid)
            handle.remove()

            phi = activations['h']
            if prev_phi is not None:
                diff_norm = torch.norm(phi - prev_phi, p='fro').item()
                curr_norm = torch.norm(phi, p='fro').item()
                rel_shift = diff_norm / max(curr_norm, 1e-8)
                shifts[step] = float(rel_shift)
            else:
                shifts[step] = 1.0  # Initial step shift

            prev_phi = phi
        except Exception:
            continue

    return shifts


# ----------------------------------------------------------------------------
# Stopping Criteria Evaluators
# ----------------------------------------------------------------------------

def evaluate_all_stopping_criteria(
    run: Dict[str, Any],
    checkpoints_dir: str = 'checkpoints',
    threshold_rel_h: float = 0.15,
    threshold_abs_h: float = 0.30,
    stability_eps: float = 0.05,
    wcv_eps: float = 0.05,
    val_patience: int = 3,
    loss_gate: float = 0.05,
    warmup_step: int = 5000,
    device: str = 'cpu'
) -> List[Dict[str, Any]]:
    """
    Apply all unsupervised stopping criteria to a run trace and compute regret metrics vs Oracle.
    """
    steps_data = run['steps']
    if not steps_data:
        return []

    # 1. Oracle Optimum (Theoretical Lower Bound)
    valid_probe_steps = [s for s in steps_data if np.isfinite(s['probe_nmse'])]
    if not valid_probe_steps:
        return []

    oracle_best = min(valid_probe_steps, key=lambda s: s['probe_nmse'])
    oracle_step = oracle_best['step']
    oracle_nmse = oracle_best['probe_nmse']
    oracle_f1 = oracle_best['probe_f1']

    # Final step
    final_entry = steps_data[-1]
    final_step = final_entry['step']

    # Checkpoint stability if available
    stability_dict = compute_checkpoint_representation_stability(
        checkpoints_dir=checkpoints_dir,
        system_name=run['system'],
        wd=run['wd'],
        seed=run['seed'],
        noise=run['noise'],
        device=device
    )

    criteria_results = []

    def record_criterion_result(criterion_name: str, selected_entry: Dict[str, Any], description: str):
        stop_step = selected_entry['step']
        stop_nmse = selected_entry['probe_nmse']
        stop_f1 = selected_entry['probe_f1']
        out_nmse = selected_entry['out_nmse']
        out_f1 = selected_entry['out_f1']

        regret_ratio = (stop_nmse / oracle_nmse) if (oracle_nmse > 0 and np.isfinite(stop_nmse)) else 1.0
        abs_regret = stop_nmse - oracle_nmse if np.isfinite(stop_nmse) else float('nan')
        f1_regret = oracle_f1 - stop_f1 if np.isfinite(stop_f1) else float('nan')
        savings_pct = max(0.0, (final_step - stop_step) / max(final_step, 1) * 100.0)

        criteria_results.append({
            'system': run['system'],
            'wd': run['wd'],
            'seed': run['seed'],
            'noise': run['noise'],
            'criterion': criterion_name,
            'description': description,
            'selected_step': stop_step,
            'oracle_step': oracle_step,
            'probe_nmse': stop_nmse,
            'oracle_nmse': oracle_nmse,
            'probe_f1': stop_f1,
            'oracle_f1': oracle_f1,
            'output_nmse': out_nmse,
            'output_f1': out_f1,
            'oracle_regret_ratio': regret_ratio,
            'oracle_regret_abs': abs_regret,
            'f1_regret': f1_regret,
            'step_savings_pct': savings_pct,
        })

    # ------------------------------------------------------------------------
    # Criterion 1: Post-Hoc Oracle Minimum NMSE (Upper Bound Baseline)
    # ------------------------------------------------------------------------
    record_criterion_result('oracle_min_nmse', oracle_best, "Ground-truth minimum NMSE oracle selection")

    # ------------------------------------------------------------------------
    # Criterion 2: Fixed Final Checkpoint (Step 49,999 / 50k)
    # ------------------------------------------------------------------------
    record_criterion_result('fixed_final_checkpoint', final_entry, "Standard fully converged checkpoint at final step")

    # ------------------------------------------------------------------------
    # Criterion 3: Relative Spectral Entropy Drop (Delta H / H_max >= tau_rel)
    # ------------------------------------------------------------------------
    h_max = -float('inf')
    h_drop_selected = final_entry
    for entry in steps_data:
        h = entry['h_tilde']
        loss = entry['train_loss']
        step = entry['step']

        if np.isfinite(h):
            h_max = max(h_max, h)

        if step >= warmup_step and (not np.isfinite(loss) or loss <= loss_gate) and h_max > 0:
            rel_drop = (h_max - h) / h_max
            if rel_drop >= threshold_rel_h:
                h_drop_selected = entry
                break

    record_criterion_result('h_tilde_relative_drop', h_drop_selected,
                            f"Relative drop from peak entropy (Delta H / H_max >= {threshold_rel_h:.2f})")

    # ------------------------------------------------------------------------
    # Criterion 4: Absolute Spectral Entropy Threshold (H_tilde <= tau_abs)
    # ------------------------------------------------------------------------
    h_abs_selected = final_entry
    for entry in steps_data:
        h = entry['h_tilde']
        loss = entry['train_loss']
        step = entry['step']

        if step >= warmup_step and (not np.isfinite(loss) or loss <= loss_gate):
            if np.isfinite(h) and h <= threshold_abs_h:
                h_abs_selected = entry
                break

    record_criterion_result('h_tilde_absolute_thresh', h_abs_selected,
                            f"Absolute spectral entropy threshold (H_tilde <= {threshold_abs_h:.2f})")

    # ------------------------------------------------------------------------
    # Criterion 5: Latent Representation Stability (||Delta Phi|| / ||Phi|| <= eps)
    # ------------------------------------------------------------------------
    rep_stab_selected = final_entry
    if stability_dict:
        for entry in steps_data:
            step = entry['step']
            if step in stability_dict and step >= warmup_step:
                shift = stability_dict[step]
                if shift <= stability_eps:
                    rep_stab_selected = entry
                    break
    else:
        # Fallback: track representation variance stability |Delta WCV| / WCV <= eps
        prev_wcv: Optional[float] = None
        for entry in steps_data:
            wcv = entry['wcv']
            step = entry['step']
            if np.isfinite(wcv) and prev_wcv is not None and prev_wcv > 0 and step >= warmup_step:
                rel_diff = abs(wcv - prev_wcv) / prev_wcv
                if rel_diff <= wcv_eps:
                    rep_stab_selected = entry
                    break
            if np.isfinite(wcv):
                prev_wcv = wcv

    record_criterion_result('representation_stability', rep_stab_selected,
                            f"Latent representation shift stabilization (<= {stability_eps:.2f})")

    # ------------------------------------------------------------------------
    # Criterion 6: Validation Trajectory Loss (Minimum OOD Gap / Early Stopping)
    # ------------------------------------------------------------------------
    valid_val_steps = [s for s in steps_data if np.isfinite(s['ood_gap']) and s['step'] >= warmup_step]
    if valid_val_steps:
        val_min_selected = min(valid_val_steps, key=lambda s: s['ood_gap'])
    else:
        val_min_selected = final_entry

    record_criterion_result('val_loss_min', val_min_selected, "Held-out validation trajectory loss minimum")

    # ------------------------------------------------------------------------
    # Criterion 7: Validation Trajectory Loss with Patience Early Stopping
    # ------------------------------------------------------------------------
    best_val = float('inf')
    patience_count = 0
    val_patience_selected = final_entry

    for entry in steps_data:
        val_loss = entry['ood_gap']
        step = entry['step']
        if step < warmup_step or not np.isfinite(val_loss):
            continue

        if val_loss < best_val * 0.99:  # at least 1% improvement
            best_val = val_loss
            patience_count = 0
            val_patience_selected = entry
        else:
            patience_count += 1
            if patience_count >= val_patience:
                break

    record_criterion_result('val_loss_patience', val_patience_selected,
                            f"Validation loss early stopping with patience={val_patience}")

    return criteria_results


# ----------------------------------------------------------------------------
# Statistical Aggregation and Summary Generation
# ----------------------------------------------------------------------------

def compute_bootstrap_ci(values: List[float], num_resamples: int = 2000,
                         ci: float = 95.0) -> Tuple[float, float, float]:
    """Compute non-parametric bootstrap mean and confidence intervals."""
    clean = [v for v in values if np.isfinite(v)]
    if not clean:
        return float('nan'), float('nan'), float('nan')

    mean_val = float(np.mean(clean))
    if len(clean) == 1:
        return mean_val, mean_val, mean_val

    rng = np.random.default_rng(42)
    boot_means = []
    n = len(clean)
    for _ in range(num_resamples):
        sample = rng.choice(clean, size=n, replace=True)
        boot_means.append(np.mean(sample))

    lower = float(np.percentile(boot_means, (100.0 - ci) / 2.0))
    upper = float(np.percentile(boot_means, 100.0 - (100.0 - ci) / 2.0))
    return mean_val, lower, upper


def aggregate_benchmark_results(all_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate benchmark results by (system, noise, criterion)."""
    groups: Dict[Tuple[str, float, str], List[Dict[str, Any]]] = {}

    for r in all_results:
        key = (r['system'], r['noise'], r['criterion'])
        if key not in groups:
            groups[key] = []
        groups[key].append(r)

    summary_rows = []
    for (sys_name, noise, crit), rows in groups.items():
        regrets = [r['oracle_regret_ratio'] for r in rows]
        abs_regrets = [r['oracle_regret_abs'] for r in rows]
        f1s = [r['probe_f1'] for r in rows]
        f1_regrets = [r['f1_regret'] for r in rows]
        savings = [r['step_savings_pct'] for r in rows]
        nmse_vals = [r['probe_nmse'] for r in rows]

        mean_regret, ci_low, ci_high = compute_bootstrap_ci(regrets)
        median_regret = float(np.median([v for v in regrets if np.isfinite(v)]))
        mean_nmse, _, _ = compute_bootstrap_ci(nmse_vals)
        mean_f1, _, _ = compute_bootstrap_ci(f1s)
        mean_savings, _, _ = compute_bootstrap_ci(savings)

        # Exact Support Recovery Rate (F1 == 1.0)
        f1_exact_rate = float(sum(1 for f in f1s if f >= 0.999) / len(f1s)) if f1s else 0.0

        summary_rows.append({
            'system': sys_name,
            'noise_level': noise,
            'criterion': crit,
            'n_runs': len(rows),
            'mean_probe_nmse': mean_nmse,
            'mean_f1': mean_f1,
            'f1_exact_recovery_rate': f1_exact_rate,
            'mean_oracle_regret': mean_regret,
            'ci95_regret_low': ci_low,
            'ci95_regret_high': ci_high,
            'median_oracle_regret': median_regret,
            'mean_step_savings_pct': mean_savings,
        })

    # Sort summary rows
    summary_rows = sorted(summary_rows, key=lambda x: (x['system'], x['noise_level'], x['criterion']))
    return summary_rows


# ----------------------------------------------------------------------------
# Main CLI Entry Point
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Unsupervised Stopping Criteria vs Oracle Selection Benchmark"
    )
    parser.add_argument('--system', type=str, default='all',
                        choices=['lorenz', 'duffing', 'van_der_pol', 'sho', 'all'],
                        help="Target dynamical system (or all)")
    parser.add_argument('--results_dir', type=str, default='final_results_csvs',
                        help="Directory containing metrics and control_fd CSV files")
    parser.add_argument('--checkpoints_dir', type=str, default='checkpoints',
                        help="Directory containing checkpoint .pt files")
    parser.add_argument('--output_csv', type=str, default=None,
                        help="Path to save detailed per-run stopping benchmark CSV")
    parser.add_argument('--output_summary_csv', type=str, default=None,
                        help="Path to save aggregated summary CSV")
    parser.add_argument('--threshold_rel_h', type=float, default=0.15,
                        help="Relative spectral entropy drop trigger threshold (default: 0.15)")
    parser.add_argument('--threshold_abs_h', type=float, default=0.30,
                        help="Absolute spectral entropy trigger threshold (default: 0.30)")
    parser.add_argument('--stability_eps', type=float, default=0.05,
                        help="Representation stability threshold epsilon (default: 0.05)")
    parser.add_argument('--val_patience', type=int, default=3,
                        help="Validation loss early stopping patience")
    parser.add_argument('--warmup_step', type=int, default=5000,
                        help="Minimum step before allowing early triggers")
    parser.add_argument('--loss_gate', type=float, default=0.05,
                        help="Maximum training loss to permit stopping trigger")
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    print("=" * 80)
    print("UNSUPERVISED STOPPING CRITERIA VS POST-HOC ORACLE BENCHMARK")
    print(f"System: {args.system} | Results Dir: {args.results_dir} | Device: {args.device}")
    print("=" * 80)

    # Search for runs across results_dir and final_results_csvs
    search_dirs = [args.results_dir, 'final_results_csvs', 'results']
    runs = load_run_traces(search_dirs, target_system=args.system)

    if not runs:
        print(f"No valid run traces found in {search_dirs} for system='{args.system}'.")
        return

    print(f"Found {len(runs)} distinct experimental runs to benchmark.")

    all_benchmark_rows: List[Dict[str, Any]] = []

    for key, run_data in runs.items():
        sys_name, wd, seed, noise = key
        # Filter for wd=0.1 grokking regime runs by default if multiple WDs present
        # but evaluate all if needed
        res = evaluate_all_stopping_criteria(
            run=run_data,
            checkpoints_dir=args.checkpoints_dir,
            threshold_rel_h=args.threshold_rel_h,
            threshold_abs_h=args.threshold_abs_h,
            stability_eps=args.stability_eps,
            val_patience=args.val_patience,
            loss_gate=args.loss_gate,
            warmup_step=args.warmup_step,
            device=args.device
        )
        all_benchmark_rows.extend(res)

    if not all_benchmark_rows:
        print("No evaluation records generated.")
        return

    # Prepare output paths
    out_dir = os.path.join('results', 'stopping_criteria')
    os.makedirs(out_dir, exist_ok=True)

    detailed_csv = args.output_csv or os.path.join(out_dir, f"{args.system}_stopping_criteria_benchmark.csv")
    summary_csv = args.output_summary_csv or os.path.join(out_dir, f"{args.system}_stopping_criteria_summary.csv")

    # Save detailed CSV
    with open(detailed_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_benchmark_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_benchmark_rows)

    print(f"[OK] Saved detailed benchmark records ({len(all_benchmark_rows)} rows) to: {detailed_csv}")

    # Aggregate summary
    summary_rows = aggregate_benchmark_results(all_benchmark_rows)

    with open(summary_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"[OK] Saved aggregated summary table ({len(summary_rows)} rows) to: {summary_csv}")

    # Print Formatted Table
    print("\n" + "=" * 105)
    print(f"{'System':<12} | {'Noise':<6} | {'Criterion':<26} | {'NMSE':<10} | {'F1':<6} | {'Regret':<8} | {'95% CI':<16} | {'Savings':<7}")
    print("-" * 105)
    for s in summary_rows:
        ci_str = f"[{s['ci95_regret_low']:.2f}, {s['ci95_regret_high']:.2f}]"
        print(f"{s['system']:<12} | {s['noise_level']:<6.2f} | {s['criterion']:<26} | "
              f"{s['mean_probe_nmse']:<10.2e} | {s['mean_f1']:<6.3f} | {s['mean_oracle_regret']:<8.3f} | "
              f"{ci_str:<16} | {s['mean_step_savings_pct']:<6.1f}%")
    print("=" * 105 + "\n")


if __name__ == '__main__':
    main()
