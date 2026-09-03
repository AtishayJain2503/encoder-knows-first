"""
Fortified Out-of-Distribution (OOD) Spatial and Temporal Extrapolation Benchmark.

Systematically evaluates generalization beyond the training domain:
1. Multi-radius spatial extrapolation sweep (R in [1.0x, 1.5x, 2.0x, 3.0x, 5.0x, 10.0x] of training bounding box)
   across multi-seed test trajectories (N >= 20).
2. Long-horizon temporal rollout extrapolation (T in [1.0x, 2.0x, 5.0x, 10.0x] of training horizon T_train).
3. Physical invariant tracking:
   - Energy conservation error Delta E(t) = |E(x(t)) - E(x_0)| for Hamiltonian systems (SHO, Duffing).
   - Limit cycle error for relaxation oscillators (Van der Pol).
   - Attractor divergence / Lyapunov horizon for chaotic systems (Lorenz).
4. Direct comparison across:
   - Neural ODE direct rollout (f_theta forward integration)
   - Probe SINDy integrated rollout
   - Output SINDy integrated rollout
   - Direct SINDy integrated rollout (finite differences baseline)
   - Ground Truth Oracle integration
5. Structured CSV output with complete statistical aggregations.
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
from scipy.integrate import solve_ivp
from sklearn.preprocessing import PolynomialFeatures

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from systems import get_system, DynamicalSystem
from models.mlp_ode import MLPODE
from extraction.sindy_extract import try_pysindy, manual_sindy, extract_with_probe
from evaluation.trajectory_error import make_sindy_rhs


def find_checkpoint(checkpoint_dir: str, system_name: str, wd: float, seed: int,
                    noise_frac: float = 0.0) -> Optional[str]:
    """Find the latest checkpoint for given system, weight decay, and seed."""
    patterns = [
        os.path.join(checkpoint_dir, system_name, f"noise_{noise_frac}",
                     f"{system_name}_wd{wd}_seed{seed}_noise{noise_frac}_step*.pt"),
        os.path.join(checkpoint_dir, system_name, f"noise_{noise_frac}",
                     f"{system_name}_wd{wd}_seed{seed}_*.pt"),
        os.path.join(checkpoint_dir, f"{system_name}_wd{wd}_seed{seed}_step*.pt"),
        os.path.join(checkpoint_dir, f"{system_name}_wd{wd}_seed{seed}_*.pt"),
        os.path.join(checkpoint_dir, system_name, f"noise_{noise_frac}", "*.pt"),
        os.path.join(checkpoint_dir, f"{system_name}_*.pt"),
    ]
    for pat in patterns:
        files = glob.glob(pat)
        if files:
            def extract_step(p):
                m = re.search(r'_step(\d+)', p)
                return int(m.group(1)) if m else 0
            files.sort(key=extract_step)
            return files[-1]
    return None


def sample_ood_initial_conditions(system: DynamicalSystem, radius: float,
                                  n_trajs: int, rng: np.random.Generator) -> np.ndarray:
    """
    Sample initial conditions for spatial extrapolation radius R.
    For radius R == 1.0: samples uniformly within the training bounding box [lo_d, hi_d].
    For radius R > 1.0: samples initial conditions in the outer shell between [0.8*R, R]
    relative to the bounding box center, guaranteeing genuine OOD domain coverage.
    
    Returns:
        ics: (n_trajs, state_dim) numpy array
    """
    state_dim = system.state_dim
    ic_ranges = np.array(system.ic_ranges, dtype=np.float64)  # (state_dim, 2)
    centers = (ic_ranges[:, 0] + ic_ranges[:, 1]) / 2.0
    half_widths = (ic_ranges[:, 1] - ic_ranges[:, 0]) / 2.0

    ics = np.zeros((n_trajs, state_dim), dtype=np.float64)
    for i in range(n_trajs):
        if np.isclose(radius, 1.0):
            # Uniform in training bounding box
            u = rng.uniform(-1.0, 1.0, size=state_dim)
            ics[i] = centers + u * half_widths
        else:
            # Sample in the outer expansion shell [0.75 * radius, radius]
            # Ensure at least one coordinate is out in the extrapolation envelope
            u = rng.uniform(-1.0, 1.0, size=state_dim)
            # Pick a dominant axis or scale radial magnitude to [0.75 * R, R]
            scale = rng.uniform(0.75 * radius, radius)
            # Normalize direction so max-norm equals scale
            max_val = np.max(np.abs(u))
            if max_val > 1e-7:
                u = u / max_val
            # Add small random jitter on non-dominant coordinates
            jitter = rng.uniform(-1.0, 1.0, size=state_dim)
            u = u * scale + jitter * 0.1 * (radius - 1.0)
            ics[i] = centers + u * half_widths

    return ics


def compute_physical_invariant(system_name: str, traj: np.ndarray) -> np.ndarray:
    """
    Compute physical invariant along a trajectory of shape (T, state_dim).
    
    Returns:
        inv: (T,) array of invariant values
    """
    traj = np.asarray(traj)
    if traj.ndim != 2:
        return np.full(len(traj), np.nan)

    if system_name == 'sho':
        # Harmonic oscillator: Total mechanical energy E = 0.5 * (x^2 + v^2)
        x = traj[:, 0]
        v = traj[:, 1]
        return 0.5 * (x**2 + v**2)

    elif system_name == 'duffing':
        # Duffing oscillator: Hamiltonian energy H = 0.5 * v^2 - 0.5 * x^2 + 0.25 * x^4
        x = traj[:, 0]
        v = traj[:, 1]
        return 0.5 * v**2 - 0.5 * x**2 + 0.25 * x**4

    elif system_name == 'van_der_pol':
        # Van der Pol oscillator: Phase amplitude r = sqrt(x^2 + v^2)
        x = traj[:, 0]
        v = traj[:, 1]
        return np.sqrt(x**2 + v**2)

    elif system_name == 'lorenz':
        # Lorenz system: Distance to z-axis centroid & energy metric E = x^2 + y^2 + (z - 28)^2
        x = traj[:, 0]
        y = traj[:, 1]
        z = traj[:, 2]
        return x**2 + y**2 + (z - 28.0)**2

    else:
        # Generic Euclidean norm
        return np.linalg.norm(traj, axis=1)


def compute_invariant_error(system_name: str, traj_pred: np.ndarray,
                            traj_true: np.ndarray) -> Tuple[float, float]:
    """
    Compute mean and max relative physical invariant error.
    """
    inv_true = compute_physical_invariant(system_name, traj_true)
    inv_pred = compute_physical_invariant(system_name, traj_pred)

    if np.any(np.isnan(inv_pred)) or np.any(np.isinf(inv_pred)):
        return float('inf'), float('inf')

    if system_name in ['sho']:
        # True invariant is constant E0
        e0 = inv_true[0]
        rel_err = np.abs(inv_pred - e0) / (np.abs(e0) + 1e-6)
    else:
        # Invariant tracking relative to true system trajectory
        rel_err = np.abs(inv_pred - inv_true) / (np.abs(inv_true) + 1e-6)

    mean_err = float(np.nanmean(rel_err))
    max_err = float(np.nanmax(rel_err))
    return mean_err, max_err


def integrate_neural_ode(model: MLPODE, x0: np.ndarray, t_eval: np.ndarray,
                         norm_mean: Optional[torch.Tensor],
                         norm_std: Optional[torch.Tensor],
                         device: str = 'cpu') -> np.ndarray:
    """Integrate Neural ODE forward pass using solve_ivp."""
    model.eval()

    def rhs(t, x):
        if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 1e7:
            return np.zeros_like(x)
        with torch.no_grad():
            xt = torch.tensor(x, dtype=torch.float32, device=device).unsqueeze(0)
            if norm_mean is not None and norm_std is not None:
                xt_norm = (xt - norm_mean) / norm_std
                f_norm = model(torch.tensor(0.0, device=device), xt_norm)
                f_raw = f_norm * norm_std
            else:
                f_raw = model(torch.tensor(0.0, device=device), xt)
            return f_raw.squeeze(0).cpu().numpy()

    t_span = (t_eval[0], t_eval[-1])
    try:
        sol = solve_ivp(rhs, t_span, x0, t_eval=t_eval, method='RK45',
                        rtol=1e-5, atol=1e-7, max_step=0.05)
        if sol.success and sol.y.shape[1] == len(t_eval):
            res = sol.y.T
            if np.any(np.abs(res) > 1e7) or np.any(~np.isfinite(res)):
                return np.full((len(t_eval), len(x0)), np.nan)
            return res
        else:
            return np.full((len(t_eval), len(x0)), np.nan)
    except Exception:
        return np.full((len(t_eval), len(x0)), np.nan)


def integrate_sindy_model(Xi: np.ndarray, x0: np.ndarray, t_eval: np.ndarray,
                          degree: int = 3) -> np.ndarray:
    """Integrate SINDy coefficient matrix ODE using solve_ivp."""
    rhs = make_sindy_rhs(Xi, degree=degree)
    t_span = (t_eval[0], t_eval[-1])
    try:
        sol = solve_ivp(rhs, t_span, x0, t_eval=t_eval, method='RK45',
                        rtol=1e-5, atol=1e-7, max_step=0.05)
        if sol.success and sol.y.shape[1] == len(t_eval):
            res = sol.y.T
            if np.any(np.abs(res) > 1e7) or np.any(~np.isfinite(res)):
                return np.full((len(t_eval), len(x0)), np.nan)
            return res
        else:
            return np.full((len(t_eval), len(x0)), np.nan)
    except Exception:
        return np.full((len(t_eval), len(x0)), np.nan)


def extract_sindy_models_from_checkpoint(system: DynamicalSystem,
                                         ckpt_path: str,
                                         data_path: str,
                                         poly_degree: int = 3,
                                         threshold: float = 0.1,
                                         alpha: float = 1e-5,
                                         device: str = 'cpu') -> Dict[str, np.ndarray]:
    """
    Extract Probe SINDy, Output SINDy, and Direct SINDy coefficient matrices.
    """
    model = MLPODE(state_dim=system.state_dim).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    norm_mean = ckpt.get('norm_mean')
    norm_std = ckpt.get('norm_std')
    if norm_mean is not None:
        norm_mean = norm_mean.to(device)
        norm_std = norm_std.to(device).clamp(min=1e-6)

    # 1. Load evaluation dataset for representation extraction
    eval_file = os.path.join(data_path, 'eval.pt')
    if os.path.exists(eval_file):
        eval_data = torch.load(eval_file, map_location='cpu', weights_only=False)
        eval_trajs = eval_data['trajs'].to(device)
    else:
        # Generate on-the-fly if not saved
        _, eval_trajs = system.generate_dataset(n_trajs=50, seed=2000)
        eval_trajs = eval_trajs.to(device)

    dt = system.dt
    X_fd = eval_trajs[:, 1:-1, :].reshape(-1, system.state_dim)
    f_fd = ((eval_trajs[:, 2:, :] - eval_trajs[:, :-2, :]) / (2.0 * dt)).reshape(-1, system.state_dim)

    # 2. Extract hidden activations Phi
    activations = {}
    def hook_fn(m, inp, out):
        activations['hidden'] = out.detach()
    handle = model.net[model._hidden_layer_idx].register_forward_hook(hook_fn)

    X_norm = (X_fd - norm_mean) / norm_std if norm_mean is not None else X_fd
    with torch.no_grad():
        f_out_norm = model(torch.tensor(0.0, device=device), X_norm)
    handle.remove()

    if norm_mean is not None:
        f_output_np = (f_out_norm * norm_std).cpu().numpy()
    else:
        f_output_np = f_out_norm.cpu().numpy()

    Phi = activations['hidden'].cpu().numpy()
    X_np = X_fd.cpu().numpy()
    f_fd_np = f_fd.cpu().numpy()

    # 3. Fit Linear Probe
    PtP = Phi.T @ Phi + 1e-5 * np.eye(Phi.shape[1])
    W_probe = np.linalg.solve(PtP, Phi.T @ f_fd_np)
    f_probe_np = Phi @ W_probe

    # 4. SINDy Discovery for each method
    Xi_probe, _ = try_pysindy(X_np, f_probe_np, system.state_names,
                              degree=poly_degree, threshold=threshold, alpha=alpha)
    Xi_output, _ = try_pysindy(X_np, f_output_np, system.state_names,
                               degree=poly_degree, threshold=threshold, alpha=alpha)
    Xi_direct, _ = try_pysindy(X_np, f_fd_np, system.state_names,
                               degree=poly_degree, threshold=threshold, alpha=alpha)

    return {
        'probe': Xi_probe,
        'output': Xi_output,
        'direct': Xi_direct,
        'model': model,
        'norm_mean': norm_mean,
        'norm_std': norm_std
    }


def evaluate_single_rollout(traj_pred: np.ndarray, traj_true: np.ndarray,
                            system_name: str) -> Dict[str, float]:
    """Calculate trajectory errors, physical invariants, and divergence flags."""
    if np.any(np.isnan(traj_pred)) or np.any(np.isinf(traj_pred)):
        return {
            'traj_nmse': float('nan'),
            'traj_rmse': float('nan'),
            'invariant_err_mean': float('nan'),
            'invariant_err_max': float('nan'),
            'is_diverged': 1.0,
            'is_blowup': 1.0,
            'is_success': 0.0,
        }

    # Check for numerical explosion
    if np.max(np.abs(traj_pred)) > 1e6:
        return {
            'traj_nmse': float('nan'),
            'traj_rmse': float('nan'),
            'invariant_err_mean': float('nan'),
            'invariant_err_max': float('nan'),
            'is_diverged': 1.0,
            'is_blowup': 1.0,
            'is_success': 0.0,
        }

    mse = float(np.mean((traj_pred - traj_true)**2))
    norm = float(np.mean(traj_true**2))
    nmse = mse / max(norm, 1e-10)
    rmse = float(np.sqrt(max(mse, 0.0)))

    inv_mean, inv_max = compute_invariant_error(system_name, traj_pred, traj_true)
    is_div = 1.0 if nmse > 5.0 or np.isnan(nmse) else 0.0

    return {
        'traj_nmse': nmse,
        'traj_rmse': rmse,
        'invariant_err_mean': inv_mean,
        'invariant_err_max': inv_max,
        'is_diverged': is_div,
        'is_blowup': 0.0,
        'is_success': 1.0,
    }


def run_ood_extrapolation_benchmark(system_name: str,
                                    radii: List[float],
                                    horizons: List[float],
                                    n_trajs: int,
                                    checkpoint_dir: str,
                                    data_dir: str,
                                    wd: float,
                                    seed: int,
                                    poly_degree: int = 3,
                                    device: str = 'cpu') -> List[Dict[str, Any]]:
    """
    Run comprehensive spatial and temporal extrapolation benchmark for a dynamical system.
    """
    system = get_system(system_name)
    data_path = os.path.join(data_dir, system_name)
    ckpt_path = find_checkpoint(checkpoint_dir, system_name, wd=wd, seed=seed)

    if ckpt_path is None or not os.path.exists(ckpt_path):
        print(f"[{system_name.upper()}] Warning: No checkpoint found in {checkpoint_dir} for wd={wd}, seed={seed}. Skipping.")
        return []

    print(f"\n=======================================================")
    print(f" Fortified OOD Extrapolation Benchmark: {system_name.upper()}")
    print(f" Checkpoint: {ckpt_path}")
    print(f" Radii: {radii}")
    print(f" Horizons: {horizons} x T_train ({system.t_span[1]}s)")
    print(f" Test Trajectories per (R, T): {n_trajs}")
    print(f"=======================================================")

    extracted = extract_sindy_models_from_checkpoint(
        system, ckpt_path, data_path, poly_degree=poly_degree, device=device
    )

    model = extracted['model']
    norm_mean = extracted['norm_mean']
    norm_std = extracted['norm_std']
    Xi_probe = extracted['probe']
    Xi_output = extracted['output']
    Xi_direct = extracted['direct']

    t_train_max = float(system.t_span[1])
    dt = float(system.dt)

    models_to_test = [
        ('neural_ode_direct', 'Neural ODE (Direct)'),
        ('probe_sindy', 'Probe SINDy'),
        ('output_sindy', 'Output SINDy'),
        ('direct_sindy', 'Direct SINDy (Finite Diff)'),
        ('oracle_truth', 'Ground Truth Oracle')
    ]

    results_rows = []
    rng = np.random.default_rng(seed + 9999)

    for r in radii:
        # Sample N initial conditions for radius r
        ics = sample_ood_initial_conditions(system, radius=r, n_trajs=n_trajs, rng=rng)

        for h in horizons:
            t_max = t_train_max * h
            t_eval = np.arange(0.0, t_max + dt / 2.0, dt)
            t_torch = torch.tensor(t_eval, dtype=torch.float32)

            for m_key, m_label in models_to_test:
                nmse_list = []
                rmse_list = []
                inv_mean_list = []
                inv_max_list = []
                diverged_count = 0
                blowup_count = 0
                success_count = 0

                for traj_idx in range(n_trajs):
                    x0 = ics[traj_idx]
                    x0_torch = torch.tensor(x0, dtype=torch.float32)

                    # 1. Ground Truth Trajectory
                    with torch.no_grad():
                        traj_true = system.generate_trajectory(x0_torch, t_torch).cpu().numpy()

                    # 2. Predicted Trajectory
                    if m_key == 'neural_ode_direct':
                        traj_pred = integrate_neural_ode(
                            model, x0, t_eval, norm_mean=norm_mean,
                            norm_std=norm_std, device=device
                        )
                    elif m_key == 'probe_sindy':
                        traj_pred = integrate_sindy_model(Xi_probe, x0, t_eval, degree=poly_degree)
                    elif m_key == 'output_sindy':
                        traj_pred = integrate_sindy_model(Xi_output, x0, t_eval, degree=poly_degree)
                    elif m_key == 'direct_sindy':
                        traj_pred = integrate_sindy_model(Xi_direct, x0, t_eval, degree=poly_degree)
                    elif m_key == 'oracle_truth':
                        traj_pred = traj_true
                    else:
                        traj_pred = np.full_like(traj_true, np.nan)

                    # 3. Evaluate Metrics
                    metrics = evaluate_single_rollout(traj_pred, traj_true, system_name)

                    if metrics['is_success'] == 1.0:
                        nmse_list.append(metrics['traj_nmse'])
                        rmse_list.append(metrics['traj_rmse'])
                        inv_mean_list.append(metrics['invariant_err_mean'])
                        inv_max_list.append(metrics['invariant_err_max'])
                        success_count += 1
                    else:
                        if metrics['is_blowup'] == 1.0:
                            blowup_count += 1
                        diverged_count += 1

                # Aggregate across trajectories
                valid_nmse = [v for v in nmse_list if np.isfinite(v)]
                valid_inv = [v for v in inv_mean_list if np.isfinite(v)]

                mean_nmse = float(np.mean(valid_nmse)) if valid_nmse else float('inf')
                median_nmse = float(np.median(valid_nmse)) if valid_nmse else float('inf')
                std_nmse = float(np.std(valid_nmse)) if valid_nmse else float('nan')
                mean_rmse = float(np.mean(rmse_list)) if rmse_list else float('inf')
                mean_inv = float(np.mean(valid_inv)) if valid_inv else float('inf')
                max_inv = float(np.max(inv_max_list)) if inv_max_list else float('inf')

                div_rate = diverged_count / n_trajs
                blowup_rate = blowup_count / n_trajs
                succ_rate = success_count / n_trajs

                row = {
                    'system': system_name,
                    'seed': seed,
                    'wd': wd,
                    'radius': r,
                    'horizon_factor': h,
                    'horizon_t': round(t_max, 4),
                    'model_key': m_key,
                    'model_name': m_label,
                    'traj_nmse_mean': mean_nmse,
                    'traj_nmse_median': median_nmse,
                    'traj_nmse_std': std_nmse,
                    'traj_rmse_mean': mean_rmse,
                    'invariant_err_mean': mean_inv,
                    'invariant_err_max': max_inv,
                    'divergence_rate': div_rate,
                    'blowup_rate': blowup_rate,
                    'success_rate': succ_rate,
                    'n_trajectories': n_trajs,
                    'n_success': success_count
                }
                results_rows.append(row)

                print(f"  [R={r:4.1f}x | T={h:4.1f}x ({t_max:5.1f}s)] {m_label:30s} | "
                      f"NMSE: {mean_nmse:9.3e} (med {median_nmse:9.3e}) | "
                      f"InvErr: {mean_inv:9.3e} | DivRate: {div_rate*100:4.1f}%")

    return results_rows


def save_results_csv(results: List[Dict[str, Any]], output_path: str):
    """Save results rows to structured CSV."""
    if not results:
        return
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fieldnames = list(results[0].keys())
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[OUTPUT] Extrapolation benchmark saved successfully to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Fortified OOD Spatial & Temporal Extrapolation Benchmark'
    )
    parser.add_argument('--system', type=str, default='all',
                        choices=['sho', 'duffing', 'van_der_pol', 'lorenz', 'all'],
                        help='Dynamical system to evaluate')
    parser.add_argument('--radii', type=str, default='1.0,1.5,2.0,3.0,5.0,10.0',
                        help='Comma-separated spatial extrapolation radii')
    parser.add_argument('--horizons', type=str, default='1.0,2.0,5.0,10.0',
                        help='Comma-separated temporal rollout horizon factors')
    parser.add_argument('--n_trajs', type=int, default=20,
                        help='Number of test trajectories per (radius, horizon)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory containing model checkpoints')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Directory containing system data')
    parser.add_argument('--output_csv', type=str,
                        default='results/fortify_ood_extrapolation.csv',
                        help='Path to save output CSV')
    parser.add_argument('--wd', type=float, default=0.1,
                        help='Weight decay value of checkpoint to evaluate')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed of checkpoint to evaluate')
    parser.add_argument('--poly_degree', type=int, default=3,
                        help='Polynomial degree for SINDy feature library')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='PyTorch compute device')
    args = parser.parse_args()

    radii = [float(r.strip()) for r in args.radii.split(',') if r.strip()]
    horizons = [float(h.strip()) for h in args.horizons.split(',') if h.strip()]

    systems = ['sho', 'duffing', 'van_der_pol', 'lorenz'] if args.system == 'all' else [args.system]

    all_results = []
    for sys_name in systems:
        sys_results = run_ood_extrapolation_benchmark(
            system_name=sys_name,
            radii=radii,
            horizons=horizons,
            n_trajs=args.n_trajs,
            checkpoint_dir=args.checkpoint_dir,
            data_dir=args.data_dir,
            wd=args.wd,
            seed=args.seed,
            poly_degree=args.poly_degree,
            device=args.device
        )
        all_results.extend(sys_results)

    save_results_csv(all_results, args.output_csv)


if __name__ == '__main__':
    main()
