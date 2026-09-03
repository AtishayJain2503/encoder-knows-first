"""
Fortified Memorization vs. Invariant Law Discovery Across State-Space Boundaries.

Dissects representation learning into 3 concentric spatial zones:
  - Zone 1 (Interpolation Core): [0.0, 0.8 * IC_max]
  - Zone 2 (Boundary Transition Shell): [0.8 * IC_max, 1.2 * IC_max]
  - Zone 3 (Deep Extrapolation Zone): [1.2 * IC_max, 3.0 * IC_max]

Evaluates:
1. Probe extraction vs. Output layer derivative errors in each zone independently
   across grokking training checkpoints (0 -> 50k steps) and weight decays (1e-4, 1e-3, 1e-2, 0.1).
2. Effective rank and spectral dimensionality of hidden representations across zones.
3. Quantitative metrics for memorization-to-generalization phase transitions:
   - Generalization-to-Memorization Ratio (GMR = NMSE(Zone 3) / NMSE(Zone 1))
   - Probe vs Output Advantage Ratio (POAR = NMSE_out / NMSE_probe)
   - Grokking Extrapolation Gap (Delta_grok = log10(NMSE_out(Z3)) - log10(NMSE_probe(Z3)))
   - Symbolic SINDy recovery metrics (Coefficient NMSE, Support F1)
"""

import sys
import os
import argparse
import glob
import re
import csv
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import torch
from sklearn.preprocessing import PolynomialFeatures

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from systems import get_system, DynamicalSystem
from models.mlp_ode import MLPODE
from extraction.sindy_extract import try_pysindy, manual_sindy, format_equation
from evaluation.coefficient_error import evaluate_coefficients


def generate_zone_points(system: DynamicalSystem, zone: int, n_points: int = 1000,
                         seed: int = 42) -> np.ndarray:
    """
    Generate points uniformly within one of the 3 spatial zones:
      - Zone 1 (Interpolation Core): rho in [0.0, 0.8]
      - Zone 2 (Boundary Transition Shell): rho in [0.8, 1.2]
      - Zone 3 (Deep Extrapolation Zone): rho in [1.2, 3.0]
    where rho(x) is the max-norm distance relative to the training bounding box half-width.
    """
    rng = np.random.default_rng(seed + zone * 1000)
    state_dim = system.state_dim
    ic_ranges = np.array(system.ic_ranges, dtype=np.float64)
    centers = (ic_ranges[:, 0] + ic_ranges[:, 1]) / 2.0
    half_widths = (ic_ranges[:, 1] - ic_ranges[:, 0]) / 2.0

    if zone == 1:
        r_min, r_max = 0.0, 0.8
    elif zone == 2:
        r_min, r_max = 0.8, 1.2
    elif zone == 3:
        r_min, r_max = 1.2, 3.0
    else:
        raise ValueError(f"Unknown zone index: {zone}. Must be 1, 2, or 3.")

    points = np.zeros((n_points, state_dim), dtype=np.float64)
    for i in range(n_points):
        u = rng.uniform(-1.0, 1.0, size=state_dim)
        max_u = np.max(np.abs(u))
        if max_u > 1e-7:
            u = u / max_u  # direction on unit hypercube boundary
        scale = rng.uniform(r_min, r_max)
        # Add random coordinate variation within shell
        jitter = rng.uniform(0.0, 1.0, size=state_dim)
        scaled_u = u * scale * jitter
        # Ensure at least one coordinate hits the shell radius scale
        dom_idx = rng.integers(0, state_dim)
        scaled_u[dom_idx] = (1.0 if u[dom_idx] >= 0 else -1.0) * scale

        points[i] = centers + scaled_u * half_widths

    return points


def compute_effective_rank(phi: np.ndarray) -> float:
    """
    Compute effective rank (stable rank) of representation matrix Phi:
    r_eff = sum(sigma_i^2) / sigma_1^2 = ||Phi||_F^2 / ||Phi||_2^2
    """
    if phi.shape[0] < 2 or phi.shape[1] < 2:
        return 1.0
    try:
        s = np.linalg.svd(phi, compute_uv=False)
        s1 = s[0]
        if s1 < 1e-9:
            return 1.0
        eff_rank = float(np.sum(s**2) / (s1**2))
        return eff_rank
    except Exception:
        return 1.0


def evaluate_checkpoint_across_zones(system: DynamicalSystem,
                                     ckpt_path: str,
                                     step: int,
                                     wd: float,
                                     seed: int,
                                     data_path: str,
                                     n_points_per_zone: int = 1000,
                                     poly_degree: int = 3,
                                     threshold: float = 0.1,
                                     alpha: float = 1e-5,
                                     device: str = 'cpu') -> List[Dict[str, Any]]:
    """
    Evaluate representation probe, network output, and SINDy models across Zone 1, 2, and 3.
    """
    model = MLPODE(state_dim=system.state_dim).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()

    norm_mean = ckpt.get('norm_mean')
    norm_std = ckpt.get('norm_std')
    if norm_mean is not None:
        norm_mean = norm_mean.to(device)
        norm_std = norm_std.to(device).clamp(min=1e-6)

    # 1. Fit Probe on in-distribution training/eval data
    eval_file = os.path.join(data_path, 'eval.pt')
    if os.path.exists(eval_file):
        eval_data = torch.load(eval_file, map_location='cpu', weights_only=False)
        eval_trajs = eval_data['trajs'].to(device)
    else:
        _, eval_trajs = system.generate_dataset(n_trajs=50, seed=2000)
        eval_trajs = eval_trajs.to(device)

    dt = system.dt
    X_fit = eval_trajs[:, 1:-1, :].reshape(-1, system.state_dim)
    f_fit = ((eval_trajs[:, 2:, :] - eval_trajs[:, :-2, :]) / (2.0 * dt)).reshape(-1, system.state_dim)

    # Extract hidden features on fitting data
    fit_acts = {}
    def hook_fit(m, inp, out): fit_acts['h'] = out.detach()
    handle_fit = model.net[model._hidden_layer_idx].register_forward_hook(hook_fit)

    X_fit_norm = (X_fit - norm_mean) / norm_std if norm_mean is not None else X_fit
    with torch.no_grad():
        _ = model(torch.tensor(0.0, device=device), X_fit_norm)
    handle_fit.remove()

    Phi_fit = fit_acts['h'].cpu().numpy()
    f_fit_np = f_fit.cpu().numpy()
    X_fit_np = X_fit.cpu().numpy()

    # Fit probe matrix W_probe
    PtP = Phi_fit.T @ Phi_fit + 1e-5 * np.eye(Phi_fit.shape[1])
    W_probe = np.linalg.solve(PtP, Phi_fit.T @ f_fit_np)
    f_probe_fit = Phi_fit @ W_probe

    # Fit SINDy model on probe-decoded derivatives
    Xi_sindy, feat_names = try_pysindy(
        X_fit_np, f_probe_fit, system.state_names,
        degree=poly_degree, threshold=threshold, alpha=alpha
    )
    Xi_true = system.ground_truth_coefficients(poly_degree=poly_degree)
    coeff_metrics = evaluate_coefficients(Xi_sindy, Xi_true)

    # 2. Evaluate in each zone
    zones_def = [
        (1, 'Zone 1 (Core [0, 0.8])', 0.0, 0.8),
        (2, 'Zone 2 (Shell [0.8, 1.2])', 0.8, 1.2),
        (3, 'Zone 3 (Extrap [1.2, 3.0])', 1.2, 3.0),
    ]

    zone_stats = {}
    zone_rows = []

    for z_idx, z_name, r_lo, r_hi in zones_def:
        pts_np = generate_zone_points(system, zone=z_idx, n_points=n_points_per_zone, seed=42 + seed)
        pts_torch = torch.tensor(pts_np, dtype=torch.float32, device=device)

        # Ground truth analytic derivatives
        with torch.no_grad():
            f_true_torch = system.rhs(torch.tensor(0.0, device=device), pts_torch)
            f_true_np = f_true_torch.cpu().numpy()

        # Neural ODE output & hidden representations
        pts_norm = (pts_torch - norm_mean) / norm_std if norm_mean is not None else pts_torch
        z_acts = {}
        def hook_z(m, inp, out): z_acts['h'] = out.detach()
        h_z = model.net[model._hidden_layer_idx].register_forward_hook(hook_z)

        with torch.no_grad():
            f_out_norm = model(torch.tensor(0.0, device=device), pts_norm)
        h_z.remove()

        f_out_np = (f_out_norm * norm_std).cpu().numpy() if norm_mean is not None else f_out_norm.cpu().numpy()
        Phi_z = z_acts['h'].cpu().numpy()

        # Probe derivative predictions on this zone
        f_probe_np = Phi_z @ W_probe

        # SINDy model derivative predictions on this zone
        poly_transformer = PolynomialFeatures(degree=poly_degree, include_bias=True)
        Theta_z = poly_transformer.fit_transform(pts_np)
        f_sindy_np = Theta_z @ Xi_sindy

        # Effective rank of representation
        eff_rank = compute_effective_rank(Phi_z)

        # Total variance in this zone
        ss_tot = np.sum((f_true_np - f_true_np.mean(axis=0))**2)
        norm_tot = np.mean(f_true_np**2)

        # Output error
        mse_out = np.mean((f_out_np - f_true_np)**2)
        nmse_out = float(mse_out / norm_tot if norm_tot > 1e-10 else mse_out)
        r2_out = float(1.0 - np.sum((f_out_np - f_true_np)**2) / ss_tot if ss_tot > 0 else 0.0)

        # Probe error
        mse_probe = np.mean((f_probe_np - f_true_np)**2)
        nmse_probe = float(mse_probe / norm_tot if norm_tot > 1e-10 else mse_probe)
        r2_probe = float(1.0 - np.sum((f_probe_np - f_true_np)**2) / ss_tot if ss_tot > 0 else 0.0)

        # SINDy error
        mse_sindy = np.mean((f_sindy_np - f_true_np)**2)
        nmse_sindy = float(mse_sindy / norm_tot if norm_tot > 1e-10 else mse_sindy)
        r2_sindy = float(1.0 - np.sum((f_sindy_np - f_true_np)**2) / ss_tot if ss_tot > 0 else 0.0)

        # Probe vs Output Advantage Ratio (POAR): POAR > 1 means Probe is superior
        poar = float(nmse_out / nmse_probe if nmse_probe > 1e-12 else 1e6)

        zone_stats[z_idx] = {
            'nmse_out': nmse_out,
            'nmse_probe': nmse_probe,
            'nmse_sindy': nmse_sindy,
            'r2_out': r2_out,
            'r2_probe': r2_probe,
            'r2_sindy': r2_sindy,
            'poar': poar,
            'eff_rank': eff_rank
        }

        row = {
            'system': system.name,
            'seed': seed,
            'wd': wd,
            'step': step,
            'zone': z_idx,
            'zone_name': z_name,
            'radius_min': r_lo,
            'radius_max': r_hi,
            'output_nmse': nmse_out,
            'probe_nmse': nmse_probe,
            'sindy_nmse': nmse_sindy,
            'output_r2': r2_out,
            'probe_r2': r2_probe,
            'sindy_r2': r2_sindy,
            'poar_advantage': poar,
            'gmr_out_ratio': float('nan'),  # filled below
            'gmr_probe_ratio': float('nan'), # filled below
            'effective_rank': eff_rank,
            'coeff_nmse': coeff_metrics['coeff_nmse'],
            'support_f1': coeff_metrics['support_f1'],
            'n_points': n_points_per_zone
        }
        zone_rows.append(row)

    # Compute Generalization-to-Memorization Ratio (GMR = Zone 3 / Zone 1)
    gmr_out = zone_stats[3]['nmse_out'] / (zone_stats[1]['nmse_out'] + 1e-12)
    gmr_probe = zone_stats[3]['nmse_probe'] / (zone_stats[1]['nmse_probe'] + 1e-12)

    for r in zone_rows:
        r['gmr_out_ratio'] = float(gmr_out)
        r['gmr_probe_ratio'] = float(gmr_probe)

    return zone_rows


def run_memorization_boundary_benchmark(system_name: str,
                                        checkpoint_dir: str,
                                        data_dir: str,
                                        weight_decays: List[float],
                                        seeds: List[int],
                                        poly_degree: int = 3,
                                        device: str = 'cpu') -> List[Dict[str, Any]]:
    """
    Run 3-zone spatial boundary benchmark across checkpoints for a dynamical system.
    """
    system = get_system(system_name)
    data_path = os.path.join(data_dir, system_name)

    print(f"\n=======================================================")
    print(f" Fortified Memorization Boundaries Benchmark: {system_name.upper()}")
    print(f" Weight Decays: {weight_decays}")
    print(f" Seeds: {seeds}")
    print(f"=======================================================")

    all_rows = []

    for wd in weight_decays:
        for seed in seeds:
            # Look for checkpoints matching this (wd, seed)
            patterns = [
                os.path.join(checkpoint_dir, system_name, 'noise_0.0',
                             f"{system_name}_wd{wd}_seed{seed}_noise0.0_step*.pt"),
                os.path.join(checkpoint_dir, system_name, 'noise_0.0',
                             f"{system_name}_wd{wd}_seed{seed}_*.pt"),
                os.path.join(checkpoint_dir, f"{system_name}_wd{wd}_seed{seed}_step*.pt"),
                os.path.join(checkpoint_dir, f"{system_name}_wd{wd}_seed{seed}_*.pt"),
            ]
            ckpt_files = []
            for pat in patterns:
                found = glob.glob(pat)
                if found:
                    ckpt_files = found
                    break

            if not ckpt_files:
                continue

            def extract_step(p):
                m = re.search(r'_step(\d+)', p)
                return int(m.group(1)) if m else 0

            ckpt_files.sort(key=extract_step)

            # Subsample checkpoints evenly if there are many to maintain high efficiency
            if len(ckpt_files) > 10:
                indices = np.linspace(0, len(ckpt_files) - 1, 10, dtype=int)
                ckpt_files = [ckpt_files[i] for i in indices]

            for ckpt_path in ckpt_files:
                step = extract_step(ckpt_path)
                try:
                    rows = evaluate_checkpoint_across_zones(
                        system=system,
                        ckpt_path=ckpt_path,
                        step=step,
                        wd=wd,
                        seed=seed,
                        data_path=data_path,
                        poly_degree=poly_degree,
                        device=device
                    )
                    all_rows.extend(rows)

                    z1 = [r for r in rows if r['zone'] == 1][0]
                    z3 = [r for r in rows if r['zone'] == 3][0]
                    print(f"  [wd={wd:6.4f} | s={seed} | step={step:5d}] "
                          f"Z1 (Core) Probe NMSE: {z1['probe_nmse']:9.3e} | "
                          f"Z3 (Extrap) Out NMSE: {z3['output_nmse']:9.3e} vs Probe: {z3['probe_nmse']:9.3e} "
                          f"(Advantage: {z3['poar_advantage']:6.1f}x)")
                except Exception as e:
                    print(f"  [wd={wd} | s={seed} | step={step}] Error: {e}")

    return all_rows


def save_results_csv(results: List[Dict[str, Any]], output_path: str):
    """Save results rows to CSV."""
    if not results:
        return
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fieldnames = list(results[0].keys())
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[OUTPUT] Memorization boundaries benchmark saved successfully to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Fortified Memorization vs Generalization Boundaries Benchmark'
    )
    parser.add_argument('--system', type=str, default='all',
                        choices=['sho', 'duffing', 'van_der_pol', 'lorenz', 'all'],
                        help='Dynamical system to evaluate')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory containing model checkpoints')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Directory containing system datasets')
    parser.add_argument('--weight_decays', type=str, default='0.0001,0.001,0.01,0.1',
                        help='Comma-separated weight decay values to sweep')
    parser.add_argument('--seeds', type=str, default='0,1,2,3,4',
                        help='Comma-separated random seeds')
    parser.add_argument('--poly_degree', type=int, default=3,
                        help='Polynomial degree for SINDy evaluation')
    parser.add_argument('--output_csv', type=str,
                        default='results/fortify_memorization_boundaries.csv',
                        help='Path to save output CSV')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='PyTorch compute device')
    args = parser.parse_args()

    weight_decays = [float(w.strip()) for w in args.weight_decays.split(',') if w.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]

    target_systems = ['sho', 'duffing', 'van_der_pol', 'lorenz'] if args.system == 'all' else [args.system]

    all_results = []
    for sys_name in target_systems:
        res = run_memorization_boundary_benchmark(
            system_name=sys_name,
            checkpoint_dir=args.checkpoint_dir,
            data_dir=args.data_dir,
            weight_decays=weight_decays,
            seeds=seeds,
            poly_degree=args.poly_degree,
            device=args.device
        )
        all_results.extend(res)

    save_results_csv(all_results, args.output_csv)


if __name__ == '__main__':
    main()
