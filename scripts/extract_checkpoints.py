import sys
import os
import argparse
import glob
import re
import csv
import torch
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from systems import get_system
from models.mlp_ode import MLPODE
from extraction.sindy_extract import extract_with_probe, manual_sindy, try_pysindy, format_equation
from evaluation.coefficient_error import evaluate_coefficients
from evaluation.trajectory_error import evaluate_trajectory


def main():
    parser = argparse.ArgumentParser(description='Extract symbolic equations from checkpoints')
    parser.add_argument('--system', type=str, required=True,
                        choices=['lorenz', 'duffing', 'van_der_pol', 'sho'])
    parser.add_argument('--wd', type=float, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--degree', type=int, default=3)
    parser.add_argument('--threshold', type=float, default=0.1)
    parser.add_argument('--noise_frac', type=float, default=0.0,
                        help='Fraction of data std to add as Gaussian noise to eval trajectories')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    args.results_dir = os.path.join(args.results_dir, args.system, f"noise_{args.noise_frac}")
    args.checkpoint_dir = os.path.join(args.checkpoint_dir, args.system, f"noise_{args.noise_frac}")

    os.makedirs(args.results_dir, exist_ok=True)

    # Load system and data
    system = get_system(args.system)
    data_path = os.path.join(args.data_dir, args.system)

    # Load the individual data files produced by base.save_data()
    state_grid = torch.load(os.path.join(data_path, 'state_grid.pt'), weights_only=True)
    eval_data = torch.load(os.path.join(data_path, 'eval.pt'), weights_only=True)
    t_eval = torch.load(os.path.join(data_path, 't_eval.pt'), weights_only=True)
    dt = float((t_eval[1] - t_eval[0]).item())

    eval_ics = eval_data['ics']      # (n_eval, state_dim)
    eval_trajs = eval_data['trajs']  # (n_eval, T, state_dim)

    # Add noise to eval trajectories
    if args.noise_frac > 0:
        torch.manual_seed(int(args.seed) + 7777)  # different noise seed from training
        raw_std = eval_trajs.reshape(-1, system.state_dim).std(dim=0).clamp(min=1e-6)
        eval_trajs = eval_trajs + args.noise_frac * raw_std * torch.randn_like(eval_trajs)
        eval_ics = eval_trajs[:, 0, :]
        print(f"Added {args.noise_frac*100:.0f}% noise to eval trajectories")

    # Get ground truth coefficients
    Xi_true = system.ground_truth_coefficients(poly_degree=args.degree)

    # Find checkpoint files
    pattern = os.path.join(
        args.checkpoint_dir,
        f'{args.system}_wd{args.wd}_seed{args.seed}_noise{args.noise_frac}_step*.pt'
    )
    ckpt_files = glob.glob(pattern)

    if not ckpt_files:
        print(f"No checkpoints found matching: {pattern}")
        return

    def extract_step(path):
        m = re.search(r'_step(\d+)\.pt$', path)
        return int(m.group(1)) if m else -1

    def nearest_row(target_step, rows):
        return min(rows, key=lambda row: abs(row['step'] - target_step))

    def unique_rows(rows):
        seen_steps = set()
        deduped = []
        for row in rows:
            if row['step'] in seen_steps:
                continue
            seen_steps.add(row['step'])
            deduped.append(row)
        return deduped

    ckpt_files.sort(key=extract_step)
    print(f"Found {len(ckpt_files)} checkpoints for {args.system} "
          f"(wd={args.wd}, seed={args.seed})")
    results = []

    for ckpt_file in ckpt_files:
        step = extract_step(ckpt_file)

        # Extract both the network output and a linear probe from this checkpoint
        X_grid, f_output_grid, f_probe_grid, probe_r2, output_r2 = extract_with_probe(
            checkpoint_path=ckpt_file,
            model_class=MLPODE,
            state_dim=system.state_dim,
            extraction_grid=state_grid,
            true_rhs_fn=system.rhs,
            device=args.device
        )

        # Run SINDy on the network output (baseline)
        Xi_output, feature_names = try_pysindy(
            X_grid, f_output_grid,
            feature_names=system.state_names,
            degree=args.degree,
            threshold=args.threshold
        )

        # Run SINDy on the probe output (representation-only test)
        Xi_probe, _ = try_pysindy(
            X_grid, f_probe_grid,
            feature_names=system.state_names,
            degree=args.degree,
            threshold=args.threshold
        )

        # Evaluate coefficients
        coeff_output = evaluate_coefficients(Xi_output, Xi_true)
        coeff_probe = evaluate_coefficients(Xi_probe, Xi_true)

        # Evaluate trajectory prediction on full held-out set (100 trajs) for output SINDy
        traj_metrics = evaluate_trajectory(
            Xi_output, eval_ics, eval_trajs, t_eval,
            degree=args.degree
        )

        # Get H̃ from checkpoint metadata
        ckpt = torch.load(ckpt_file, map_location='cpu', weights_only=True)
        saved_metrics = ckpt.get('metrics', {})
        h_tilde = saved_metrics.get('h_tilde', float('nan'))

        # Format discovered equations
        output_eq = format_equation(
            Xi_output, feature_names, system.state_names
        )
        probe_eq = format_equation(
            Xi_probe, feature_names, system.state_names
        )

        # Compile results
        row = {
            'step': step,
            'h_tilde': h_tilde,
            'output_coeff_nmse': coeff_output['coeff_nmse'],
            'output_support_f1': coeff_output['support_f1'],
            'output_support_precision': coeff_output['support_precision'],
            'output_support_recall': coeff_output['support_recall'],
            'output_complexity': coeff_output['complexity'],
            'output_true_n_terms': coeff_output['true_n_terms'],
            'output_traj_nmse': traj_metrics['traj_nmse'],
            'output_traj_nmse_std': traj_metrics['traj_nmse_std'],
            'output_n_diverged': traj_metrics['n_diverged'],
            'probe_coeff_nmse': coeff_probe['coeff_nmse'],
            'probe_support_f1': coeff_probe['support_f1'],
            'probe_support_precision': coeff_probe['support_precision'],
            'probe_support_recall': coeff_probe['support_recall'],
            'probe_complexity': coeff_probe['complexity'],
            'probe_true_n_terms': coeff_probe['true_n_terms'],
            'output_r2': output_r2,
            'probe_r2': probe_r2,
            'r2_gap': probe_r2 - output_r2,
            'output_equation': output_eq.replace('\n', ' | '),
            'probe_equation': probe_eq.replace('\n', ' | '),
        }
        results.append(row)

    if results:
        max_step = max(row['step'] for row in results)
        milestone_targets = [0, int(round(max_step * 0.10)), int(round(max_step * 0.25)),
                             int(round(max_step * 0.50)), int(round(max_step * 0.75)),
                             max_step]
        selected_rows = [nearest_row(target, results) for target in milestone_targets]
        selected_rows.extend([
            min(results, key=lambda row: row['output_coeff_nmse']),
            min(results, key=lambda row: row['probe_coeff_nmse']),
            min(results, key=lambda row: row['output_traj_nmse']),
        ])
        selected_rows = unique_rows(selected_rows)
        selected_rows.sort(key=lambda row: row['step'])

        print("\n" + "=" * 120)
        print("SELECTED CHECKPOINTS")
        print("=" * 120)
        print(f"{'Step':<10} | {'H_tilde':<8} | {'Out NMSE':<12} | {'Probe NMSE':<12} | "
              f"{'Out R2':<8} | {'Probe R2':<8} | {'R2 gap':<8}")
        print("-" * 120)
        for row in selected_rows:
            print(
                f"{row['step']:<10} | "
                f"{row['h_tilde']:<8.4f} | "
                f"{row['output_coeff_nmse']:<12.4e} | "
                f"{row['probe_coeff_nmse']:<12.4e} | "
                f"{row['output_r2']:<8.4f} | "
                f"{row['probe_r2']:<8.4f} | "
                f"{row['r2_gap']:<8.4f}"
            )

        print("\n" + "=" * 120)
        print("SELECTED EQUATIONS")
        print("=" * 120)
        for row in selected_rows:
            print(f"\n--- Step {row['step']} (H_tilde={row['h_tilde']:.4f}) ---")
            print("  Output:")
            for line in row['output_equation'].split(' | '):
                print(f"    {line}")
            print("  Probe:")
            for line in row['probe_equation'].split(' | '):
                print(f"    {line}")

        print("\n" + "=" * 120)
        print("BEST CHECKPOINTS BY METRIC")
        print("=" * 120)
        best_output = min(results, key=lambda row: row['output_coeff_nmse'])
        best_probe = min(results, key=lambda row: row['probe_coeff_nmse'])
        best_gap = max(results, key=lambda row: row['r2_gap'])
        print(f"Best output coeff NMSE: step {best_output['step']} -> {best_output['output_coeff_nmse']:.4e}")
        print(f"Best probe coeff NMSE:  step {best_probe['step']} -> {best_probe['probe_coeff_nmse']:.4e}")
        print(f"Best R2 gap:            step {best_gap['step']} -> {best_gap['r2_gap']:+.4f}")

    # Print ground truth
    print(f"\n--- Ground Truth ---")
    from sklearn.preprocessing import PolynomialFeatures
    poly = PolynomialFeatures(degree=args.degree, include_bias=True)
    poly.fit(np.zeros((1, system.state_dim)))
    gt_names = list(poly.get_feature_names_out(system.state_names))
    gt_eq = format_equation(Xi_true, gt_names, system.state_names)
    for line in gt_eq.split('\n'):
        print(f"  {line}")

    os.makedirs(args.results_dir, exist_ok=True)
    out_path = os.path.join(
        args.results_dir,
        f'{args.system}_wd{args.wd}_seed{args.seed}_noise{args.noise_frac}_extraction.csv'
    )
    if results:
        with open(out_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nExtraction results saved to {out_path}")


if __name__ == '__main__':
    main()
