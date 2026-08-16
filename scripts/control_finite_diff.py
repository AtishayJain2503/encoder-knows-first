import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from systems import get_system
from models.mlp_ode import MLPODE
from extraction.sindy_extract import extract_with_probe_finite_diff, try_pysindy
from evaluation.coefficient_error import evaluate_coefficients


def _extract_step(path: str) -> int:
    match = re.search(r'_step(\d+)', os.path.basename(path))
    if not match:
        raise ValueError(f'Could not parse step from {path}')
    return int(match.group(1))


def main():
    parser = argparse.ArgumentParser(
        description='Control experiment with finite-difference probe fitting'
    )
    parser.add_argument('--system', required=True, choices=['lorenz', 'duffing', 'van_der_pol', 'sho'])
    parser.add_argument('--wd', required=True, type=float)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--degree', type=int, default=3)
    parser.add_argument('--threshold', type=float, default=0.1)
    parser.add_argument('--noise_frac', type=float, default=0.0,
                        help='Fraction of data std to add as Gaussian noise to eval trajectories')
    parser.add_argument('--n_train_budget', type=int, default=10,
                        help='Number of training trajectories to use for the budget-matched Direct SINDy control')
    parser.add_argument('--data_dir', default='data')
    parser.add_argument('--checkpoint_dir', default='checkpoints')
    parser.add_argument('--results_dir', default='results')
    args = parser.parse_args()

    # Path logic:
    #   noise>0  → new subfolder: checkpoints/<system>/noise_<frac>/
    #   noise==0 → try new subfolder first (Duffing/VdP/SHO trained after refactor);
    #              fall back to old flat checkpoints/ (Lorenz trained before refactor)
    if args.noise_frac > 0:
        args.results_dir    = os.path.join(args.results_dir,    args.system, f"noise_{args.noise_frac}")
        args.checkpoint_dir = os.path.join(args.checkpoint_dir, args.system, f"noise_{args.noise_frac}")
        ckpt_name_pattern   = f'{args.system}_wd{args.wd}_seed{args.seed}_noise{args.noise_frac}_step*.pt'
        out_csv_name        = f'{args.system}_wd{args.wd}_seed{args.seed}_noise{args.noise_frac}_control_fd.csv'
    else:
        out_csv_name = f'{args.system}_wd{args.wd}_seed{args.seed}_noise0.0_control_fd.csv'
        args.results_dir = os.path.join(args.results_dir, args.system, 'noise_0.0')
        # Check new subfolder layout first (systems trained after the path refactor)
        new_ckpt_dir     = os.path.join(args.checkpoint_dir, args.system, 'noise_0.0')
        new_pattern      = f'{args.system}_wd{args.wd}_seed{args.seed}_noise0.0_step*.pt'
        if glob.glob(os.path.join(new_ckpt_dir, new_pattern)):
            args.checkpoint_dir = new_ckpt_dir
            ckpt_name_pattern   = new_pattern
        else:
            # Fall back to old flat layout (Lorenz pre-refactor checkpoints)
            ckpt_name_pattern = f'{args.system}_wd{args.wd}_seed{args.seed}_step*.pt'

    system = get_system(args.system)
    data_path = os.path.join(args.data_dir, args.system)

    eval_data  = torch.load(os.path.join(data_path, 'eval.pt'),  weights_only=True)
    train_data = torch.load(os.path.join(data_path, 'train.pt'), weights_only=True)
    eval_trajs  = eval_data['trajs']                              # (100, T, D)
    train_trajs = train_data['trajs'][:args.n_train_budget]       # (n_train_budget, T, D)
    t_eval = torch.load(os.path.join(data_path, 't_eval.pt'), weights_only=True)
    dt = float((t_eval[1] - t_eval[0]).item())

    # Add SAME noise level to both eval and train trajectories
    if args.noise_frac > 0:
        # Eval noise (seed 7777) — must match extract_checkpoints.py
        torch.manual_seed(int(args.seed) + 7777)
        raw_std_eval = eval_trajs.reshape(-1, system.state_dim).std(dim=0).clamp(min=1e-6)
        eval_trajs = eval_trajs + args.noise_frac * raw_std_eval * torch.randn_like(eval_trajs)
        # Train noise (seed 9999) — must match train_and_monitor.py
        torch.manual_seed(int(args.seed) + 9999)
        raw_std_train = train_trajs.reshape(-1, system.state_dim).std(dim=0).clamp(min=1e-6)
        train_trajs = train_trajs + args.noise_frac * raw_std_train * torch.randn_like(train_trajs)
        print(f"Added {args.noise_frac*100:.0f}% noise to eval and train trajectories")

    # Pre-compute FD derivatives on train trajectories for budget-matched Direct SINDy
    # Shape: (n_train_budget*(T-2), D) — interior points only (central differences)
    X_train_fd    = train_trajs[:, 1:-1, :].reshape(-1, system.state_dim).numpy()
    f_train_fd    = ((train_trajs[:, 2:, :] - train_trajs[:, :-2, :]) / (2.0 * dt)).reshape(-1, system.state_dim).numpy()
    print(f"Budget-matched Direct SINDy: {X_train_fd.shape[0]} points from {args.n_train_budget} train trajectories")

    xi_true = system.ground_truth_coefficients(poly_degree=args.degree)

    pattern    = os.path.join(args.checkpoint_dir, ckpt_name_pattern)
    ckpt_files = sorted(glob.glob(pattern), key=_extract_step)
    if not ckpt_files:
        raise FileNotFoundError(f'No checkpoints matched {pattern}')

    print(f'dt={dt}, {len(ckpt_files)} checkpoints, eval trajs={tuple(eval_trajs.shape)}')
    print()
    print('Step   | OutputNMSE | ProbeFD_NMSE | DirectSINDy(100) | DirectSINDy(train) | FD-vs-Output')
    print('-------|-----------|--------------|-----------------|--------------------|--------------')

    rows = []
    for ckpt_file in ckpt_files:
        step = _extract_step(ckpt_file)
        result = extract_with_probe_finite_diff(
            ckpt_file,
            MLPODE,
            system.state_dim,
            eval_trajs,
            dt,
            system.rhs,
            device=args.device,
        )

        xi_output, _ = try_pysindy(
            result['X_fd'], result['f_output_fd'],
            feature_names=system.state_names,
            degree=args.degree,
            threshold=args.threshold,
        )
        xi_probe_fd, _ = try_pysindy(
            result['X_fd'], result['f_probe_fd'],
            feature_names=system.state_names,
            degree=args.degree,
            threshold=args.threshold,
        )
        xi_probe_analytic, _ = try_pysindy(
            result['X_fd'], result['f_probe_analytic'],
            feature_names=system.state_names,
            degree=args.degree,
            threshold=args.threshold,
        )

        # Budget-matched Direct SINDy: same number of trajectories as training
        xi_direct_train, _ = try_pysindy(
            X_train_fd, f_train_fd,
            feature_names=system.state_names,
            degree=args.degree,
            threshold=args.threshold,
        )

        # Full Direct SINDy: all 100 eval trajectories (oracle upper bound)
        xi_direct, _ = try_pysindy(
            result['X_fd'], result['f_true_fd'],
            feature_names=system.state_names,
            degree=args.degree,
            threshold=args.threshold,
        )

        metrics_output        = evaluate_coefficients(xi_output,       xi_true)
        metrics_probe_fd      = evaluate_coefficients(xi_probe_fd,     xi_true)
        metrics_probe_analytic= evaluate_coefficients(xi_probe_analytic, xi_true)
        metrics_direct        = evaluate_coefficients(xi_direct,       xi_true)
        metrics_direct_train  = evaluate_coefficients(xi_direct_train, xi_true)

        ratio = metrics_output['coeff_nmse'] / metrics_probe_fd['coeff_nmse'] if metrics_probe_fd['coeff_nmse'] > 0 else float('inf')
        print(
            f"{step:6d} | {metrics_output['coeff_nmse']:.4f}    | "
            f"{metrics_probe_fd['coeff_nmse']:.5f}     | {metrics_direct['coeff_nmse']:.5f}          | "
            f"{metrics_direct_train['coeff_nmse']:.5f}           | {ratio:.1f}x"
        )

        rows.append({
            'step': step,
            'output_coeff_nmse': metrics_output['coeff_nmse'],
            'output_support_f1': metrics_output['support_f1'],
            'output_support_precision': metrics_output['support_precision'],
            'output_support_recall': metrics_output['support_recall'],
            'output_complexity': metrics_output['complexity'],
            'probe_fd_coeff_nmse': metrics_probe_fd['coeff_nmse'],
            'probe_fd_support_f1': metrics_probe_fd['support_f1'],
            'probe_fd_support_precision': metrics_probe_fd['support_precision'],
            'probe_fd_support_recall': metrics_probe_fd['support_recall'],
            'probe_fd_complexity': metrics_probe_fd['complexity'],
            'probe_analytic_coeff_nmse': metrics_probe_analytic['coeff_nmse'],
            'probe_analytic_support_f1': metrics_probe_analytic['support_f1'],
            'probe_analytic_support_precision': metrics_probe_analytic['support_precision'],
            'probe_analytic_support_recall': metrics_probe_analytic['support_recall'],
            'probe_analytic_complexity': metrics_probe_analytic['complexity'],
            'direct_coeff_nmse':         metrics_direct['coeff_nmse'],
            'direct_support_f1':          metrics_direct['support_f1'],
            'direct_support_precision':   metrics_direct['support_precision'],
            'direct_support_recall':      metrics_direct['support_recall'],
            'direct_complexity':          metrics_direct['complexity'],
            # Budget-matched: same number of trajectories as training set
            'direct_train_coeff_nmse':       metrics_direct_train['coeff_nmse'],
            'direct_train_support_f1':       metrics_direct_train['support_f1'],
            'direct_train_support_precision': metrics_direct_train['support_precision'],
            'direct_train_support_recall':   metrics_direct_train['support_recall'],
            'direct_train_complexity':       metrics_direct_train['complexity'],
            'fd_vs_output_ratio': ratio,
        })

    os.makedirs(args.results_dir, exist_ok=True)
    out_path = os.path.join(args.results_dir, out_csv_name)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f'\nSaved to {out_path}')


if __name__ == '__main__':
    main()