"""
Robust Numerical Differentiation and Ensemble SINDy Baselines.

This script implements noise-robust differentiation techniques and Ensemble SINDy
to benchmark against Neural ODE Hidden Representation Probing and Direct SINDy:
1. Naive Central Differences (FD baseline)
2. Savitzky-Golay Filtered Differentiation (scipy.signal.savgol_filter)
3. Smoothing Spline Differentiation (scipy.interpolate.UnivariateSpline)
4. Total Variation Regularized Numerical Differentiation (TVDiff / Chartrand 2011)
5. Gaussian-Smoothed Finite Differences
6. Ensemble SINDy (E-SINDy bagging with inclusion probability thresholding)

Supports multi-system evaluation across noise levels (0%, 1%, 5%, 10%).
"""

import argparse
import csv
import glob
import os
import sys
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import interpolate, ndimage, signal
import torch

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from systems import get_system, SYSTEM_REGISTRY
from models.mlp_ode import MLPODE
from extraction.sindy_extract import extract_with_probe_finite_diff, try_pysindy, manual_sindy
from evaluation.coefficient_error import evaluate_coefficients
from evaluation.trajectory_error import evaluate_trajectory


# ==============================================================================
# Numerical Differentiation Algorithms
# ==============================================================================

def naive_finite_difference(trajs: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Standard 2nd-order central differences on interior trajectory points.
    
    Args:
        trajs: (N_trajs, T, D) array of trajectories
        dt: time step size
        
    Returns:
        X: (N_trajs * (T - 2), D) interior state points
        x_dot: (N_trajs * (T - 2), D) estimated time derivatives
    """
    if trajs.ndim != 3:
        raise ValueError(f"Expected 3D trajectory array (N, T, D), got shape {trajs.shape}")
    N, T, D = trajs.shape
    if T < 3:
        raise ValueError(f"Trajectories must have at least 3 timesteps, got T={T}")
    
    X = trajs[:, 1:-1, :].reshape(-1, D)
    x_dot = ((trajs[:, 2:, :] - trajs[:, :-2, :]) / (2.0 * dt)).reshape(-1, D)
    return X, x_dot


def savgol_filter_differentiation(
    trajs: np.ndarray,
    dt: float,
    window_length: int = 7,
    polyorder: int = 3
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Savitzky-Golay filtered differentiation.
    Fits local polynomials to smooth states and analytically compute derivatives.
    
    Args:
        trajs: (N_trajs, T, D) array of trajectories
        dt: time step size
        window_length: filter window length (must be odd, <= T)
        polyorder: polynomial order (must be < window_length)
        
    Returns:
        X_smooth: (N_trajs * T, D) smoothed states
        x_dot: (N_trajs * T, D) filtered time derivatives
    """
    N, T, D = trajs.shape
    # Ensure window_length is odd and valid
    if window_length % 2 == 0:
        window_length += 1
    window_length = max(polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3, window_length)
    window_length = min(window_length, T if T % 2 == 1 else T - 1)
    
    # Compute derivative along time axis (axis=1)
    x_dot_full = signal.savgol_filter(
        trajs,
        window_length=window_length,
        polyorder=polyorder,
        deriv=1,
        delta=dt,
        axis=1,
        mode='interp'
    )
    
    # Smoothed state trajectory
    X_smooth_full = signal.savgol_filter(
        trajs,
        window_length=window_length,
        polyorder=polyorder,
        deriv=0,
        axis=1,
        mode='interp'
    )
    
    # Trim boundary artifacts (1 step on each side)
    X = X_smooth_full[:, 1:-1, :].reshape(-1, D)
    x_dot = x_dot_full[:, 1:-1, :].reshape(-1, D)
    return X, x_dot


def spline_smoothing_differentiation(
    trajs: np.ndarray,
    t_eval: np.ndarray,
    smoothing_factor: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cubic smoothing spline differentiation via scipy.interpolate.UnivariateSpline.
    
    Args:
        trajs: (N_trajs, T, D) array of trajectories
        t_eval: (T,) array of time evaluation points
        smoothing_factor: spline smoothing parameter s. If None, uses noise-adaptive GCV estimate.
        
    Returns:
        X_smooth: (N_trajs * (T - 2), D) spline-evaluated states
        x_dot: (N_trajs * (T - 2), D) spline-evaluated derivatives
    """
    N, T, D = trajs.shape
    t_eval = np.asarray(t_eval, dtype=np.float64)
    
    X_smooth = np.zeros((N, T, D), dtype=np.float64)
    x_dot = np.zeros((N, T, D), dtype=np.float64)
    
    for i in range(N):
        for d in range(D):
            y = trajs[i, :, d]
            
            # Determine adaptive smoothing parameter if not provided
            if smoothing_factor is None:
                # Estimate noise variance from high-frequency second differences
                if T > 4:
                    diff2 = np.diff(y, n=2)
                    sigma_est = np.median(np.abs(diff2)) / 1.4826 / np.sqrt(6.0)
                    s_val = T * (sigma_est ** 2) if sigma_est > 1e-12 else 1e-6
                else:
                    s_val = None
            else:
                s_val = smoothing_factor
                
            try:
                spl = interpolate.UnivariateSpline(t_eval, y, k=3, s=s_val)
                X_smooth[i, :, d] = spl(t_eval)
                x_dot[i, :, d] = spl.derivative(n=1)(t_eval)
            except Exception:
                # Fallback to standard cubic spline
                tck = interpolate.splrep(t_eval, y, k=3, s=s_val if s_val is not None else 0.0)
                X_smooth[i, :, d] = interpolate.splev(t_eval, tck, der=0)
                x_dot[i, :, d] = interpolate.splev(t_eval, tck, der=1)
                
    # Interior points
    return X_smooth[:, 1:-1, :].reshape(-1, D), x_dot[:, 1:-1, :].reshape(-1, D)


def tvdiff_1d(
    data: np.ndarray,
    dt: float,
    alph: float = 1e-2,
    max_iters: int = 40,
    dx_tol: float = 1e-4,
    ep: float = 1e-6
) -> np.ndarray:
    """
    Total Variation Regularized Numerical Differentiation for a single 1D signal.
    Implementation of Rick Chartrand's iterative lagged-diffusivity algorithm.
    Reference: Rick Chartrand, 'Numerical differentiation of noisy, nonsmooth data',
               ISRN Applied Mathematics 2011.
               
    Args:
        data: 1D numpy array of length n
        dt: sample spacing
        alph: TV regularization parameter (higher = smoother)
        max_iters: maximum lagged-diffusivity iterations
        dx_tol: relative convergence tolerance
        ep: small epsilon to avoid division by zero in TV diffusivity
        
    Returns:
        u: estimated derivative vector of length n
    """
    n = len(data)
    if n < 3:
        return np.gradient(data, dt)
        
    # Integration matrix A (trapezoidal integration)
    # A u approx cumsum(u)*dt - dt/2 * u
    A = np.tril(np.ones((n, n), dtype=np.float64)) * dt
    A[:, 0] -= 0.5 * dt
    for k in range(1, n):
        A[k, k] -= 0.5 * dt

    # Centered data vector
    f = data - data[0]
    
    # Differentiation operator D on u
    D = np.diff(np.eye(n, dtype=np.float64), axis=0) / dt  # (n-1, n)
    
    # Initialize u with centered differences
    u = np.gradient(data, dt)
    AtA = A.T @ A
    Atf = A.T @ f
    
    for _ in range(max_iters):
        # Diffusivity weights
        Du = D @ u
        psi = 1.0 / np.sqrt(Du**2 + ep**2)
        L = D.T @ (psi[:, None] * D)
        
        # Solve (A^T A + alph * L) u_new = A^T f
        M = AtA + alph * L
        try:
            u_new = np.linalg.solve(M, Atf)
        except np.linalg.LinAlgError:
            u_new = np.linalg.lstsq(M, Atf, rcond=None)[0]
            
        rel_change = np.linalg.norm(u_new - u) / (np.linalg.norm(u) + 1e-12)
        u = u_new
        if rel_change < dx_tol:
            break
            
    return u


def tvdiff_differentiation(
    trajs: np.ndarray,
    dt: float,
    alpha: float = 1e-2
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply Total Variation Regularized Differentiation to trajectory batches.
    
    Args:
        trajs: (N_trajs, T, D) array of trajectories
        dt: time step size
        alpha: TV regularization coefficient
        
    Returns:
        X: (N_trajs * (T - 2), D) states
        x_dot: (N_trajs * (T - 2), D) TVDiff-estimated derivatives
    """
    N, T, D = trajs.shape
    x_dot = np.zeros((N, T, D), dtype=np.float64)
    
    for i in range(N):
        for d in range(D):
            x_dot[i, :, d] = tvdiff_1d(trajs[i, :, d], dt=dt, alph=alpha)
            
    X = trajs[:, 1:-1, :].reshape(-1, D)
    x_dot_interior = x_dot[:, 1:-1, :].reshape(-1, D)
    return X, x_dot_interior


def gaussian_smoothed_differentiation(
    trajs: np.ndarray,
    dt: float,
    sigma: float = 2.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gaussian-smoothed finite differences (derivative of Gaussian filter).
    
    Args:
        trajs: (N_trajs, T, D) array of trajectories
        dt: time step size
        sigma: standard deviation of Gaussian smoothing kernel (in timesteps)
        
    Returns:
        X_smooth: (N_trajs * (T - 2), D) smoothed states
        x_dot: (N_trajs * (T - 2), D) smoothed time derivatives
    """
    N, T, D = trajs.shape
    X_smooth = ndimage.gaussian_filter1d(trajs, sigma=sigma, order=0, axis=1)
    x_dot = ndimage.gaussian_filter1d(trajs, sigma=sigma, order=1, axis=1) / dt
    
    return X_smooth[:, 1:-1, :].reshape(-1, D), x_dot[:, 1:-1, :].reshape(-1, D)


# ==============================================================================
# Ensemble SINDy (E-SINDy)
# ==============================================================================

def ensemble_sindy(
    X: np.ndarray,
    x_dot: np.ndarray,
    feature_names: List[str],
    degree: int = 3,
    threshold: float = 0.1,
    alpha: float = 1e-5,
    n_models: int = 50,
    subsample_ratio: float = 0.8,
    inclusion_threshold: float = 0.6,
    rng: Optional[np.random.Generator] = None
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Ensemble SINDy via Bagging and Sub-sampling.
    
    Args:
        X: (N, D) state coordinates
        x_dot: (N, D) state time derivatives
        feature_names: list of state variable names
        degree: polynomial degree
        threshold: STLSQ sparsity threshold
        alpha: ridge regression regularizer
        n_models: number of bootstrap ensemble models
        subsample_ratio: fraction of data to sample per bootstrap replicate
        inclusion_threshold: minimum inclusion probability (gamma) to retain a term
        rng: optional numpy random generator
        
    Returns:
        Xi_ensemble: (n_features, state_dim) final refit coefficient matrix
        inclusion_probs: (n_features, state_dim) inclusion probabilities per feature
        feature_names_out: list of discovered feature names
    """
    if rng is None:
        rng = np.random.default_rng(42)
        
    n_samples = X.shape[0]
    sample_size = max(10, int(n_samples * subsample_ratio))
    
    # Run initial single fit to get feature dimensions and names
    xi_init, names_out = manual_sindy(
        X[:sample_size], x_dot[:sample_size],
        degree=degree, threshold=threshold, alpha=alpha,
        feature_names=feature_names
    )
    n_features, state_dim = xi_init.shape
    
    bootstrap_xis = np.zeros((n_models, n_features, state_dim), dtype=np.float64)
    
    for b in range(n_models):
        idx = rng.choice(n_samples, size=sample_size, replace=True)
        X_b = X[idx]
        x_dot_b = x_dot[idx]
        
        xi_b, _ = manual_sindy(
            X_b, x_dot_b,
            degree=degree, threshold=threshold, alpha=alpha,
            feature_names=feature_names
        )
        bootstrap_xis[b] = xi_b
        
    # Inclusion probabilities (fraction of models where term is non-zero)
    inclusion_probs = np.mean(np.abs(bootstrap_xis) > 1e-10, axis=0)
    
    # Active mask based on inclusion threshold
    active_mask = inclusion_probs >= inclusion_threshold
    
    # Refit on full dataset using only the ensemble-selected support
    from sklearn.preprocessing import PolynomialFeatures
    poly = PolynomialFeatures(degree=degree, include_bias=True)
    Theta = poly.fit_transform(X)
    
    Xi_ensemble = np.zeros((n_features, state_dim), dtype=np.float64)
    for j in range(state_dim):
        active_idx = active_mask[:, j]
        if np.sum(active_idx) > 0:
            Theta_act = Theta[:, active_idx]
            TtT = Theta_act.T @ Theta_act + alpha * np.eye(np.sum(active_idx))
            Ttf = Theta_act.T @ x_dot[:, j]
            Xi_ensemble[active_idx, j] = np.linalg.solve(TtT, Ttf)
            
    return Xi_ensemble, inclusion_probs, names_out


# ==============================================================================
# Checkpoint Helper Functions
# ==============================================================================

def _extract_step(path: str) -> int:
    import re
    match = re.search(r'_step(\d+)', os.path.basename(path))
    return int(match.group(1)) if match else 0


def find_system_checkpoints(
    checkpoint_dir: str,
    system_name: str,
    wd: float = 0.1,
    seed: int = 0,
    noise_frac: float = 0.0
) -> List[str]:
    """Locate available model checkpoints for a given system, weight decay, and noise level."""
    candidates = []
    
    if noise_frac > 0:
        p1 = os.path.join(checkpoint_dir, system_name, f"noise_{noise_frac}", f"{system_name}_wd{wd}_seed{seed}_noise{noise_frac}_step*.pt")
        candidates.extend(glob.glob(p1))
    else:
        p1 = os.path.join(checkpoint_dir, system_name, "noise_0.0", f"{system_name}_wd{wd}_seed{seed}_noise0.0_step*.pt")
        p2 = os.path.join(checkpoint_dir, system_name, f"{system_name}_wd{wd}_seed{seed}_step*.pt")
        p3 = os.path.join(checkpoint_dir, f"{system_name}_wd{wd}_seed{seed}_step*.pt")
        candidates.extend(glob.glob(p1))
        candidates.extend(glob.glob(p2))
        candidates.extend(glob.glob(p3))
        
    return sorted(list(set(candidates)), key=_extract_step)


# ==============================================================================
# Main Benchmark Pipeline
# ==============================================================================

def run_robust_sindy_benchmark(
    system_name: str,
    noise_levels: List[float],
    methods: List[str],
    data_dir: str = 'data',
    checkpoint_dir: str = 'checkpoints',
    results_dir: str = 'results',
    degree: int = 3,
    threshold: float = 0.1,
    savgol_window: int = 7,
    savgol_order: int = 3,
    tvdiff_alpha: float = 1e-2,
    n_ensemble: int = 50,
    ensemble_tau: float = 0.6,
    n_train_budget: int = 10,
    seed: int = 0,
    device: str = 'cpu',
    eval_trajectories: bool = True
) -> List[Dict[str, Union[str, float, int]]]:
    """
    Run comprehensive robust SINDy differentiation benchmarks on a given system.
    """
    system = get_system(system_name)
    data_path = os.path.join(data_dir, system_name)
    xi_true = system.ground_truth_coefficients(poly_degree=degree)
    
    # Load dataset
    if os.path.exists(os.path.join(data_path, 'eval.pt')) and os.path.exists(os.path.join(data_path, 'train.pt')):
        eval_data = torch.load(os.path.join(data_path, 'eval.pt'), weights_only=True)
        train_data = torch.load(os.path.join(data_path, 'train.pt'), weights_only=True)
        eval_trajs_clean = eval_data['trajs']
        train_trajs_clean = train_data['trajs'][:n_train_budget]
        eval_ics = eval_data['ics']
        t_eval = torch.load(os.path.join(data_path, 't_eval.pt'), weights_only=True)
    else:
        # Generate on the fly
        print(f"Generating on-the-fly dataset for {system_name}...")
        t_eval = system.t_eval
        train_ics, train_trajs_clean = system.generate_dataset(n_train_budget, seed=seed)
        eval_ics, eval_trajs_clean = system.generate_dataset(100, seed=seed + 2000)
        
    dt = float((t_eval[1] - t_eval[0]).item())
    
    results = []
    
    for noise_frac in noise_levels:
        print(f"\n[{system_name.upper()}] Evaluating Noise Level: {noise_frac * 100:.1f}%")
        
        # Add calibrated noise
        torch.manual_seed(seed + 9999)
        if noise_frac > 0:
            std_train = train_trajs_clean.reshape(-1, system.state_dim).std(dim=0).clamp(min=1e-6)
            train_trajs_noisy = train_trajs_clean + noise_frac * std_train * torch.randn_like(train_trajs_clean)
            
            torch.manual_seed(seed + 7777)
            std_eval = eval_trajs_clean.reshape(-1, system.state_dim).std(dim=0).clamp(min=1e-6)
            eval_trajs_noisy = eval_trajs_clean + noise_frac * std_eval * torch.randn_like(eval_trajs_clean)
        else:
            train_trajs_noisy = train_trajs_clean.clone()
            eval_trajs_noisy = eval_trajs_clean.clone()
            
        train_np = train_trajs_noisy.numpy()
        eval_np = eval_trajs_noisy.numpy()
        t_np = t_eval.numpy()
        
        # Differentiators to test on budget-matched training trajectories
        differentiator_map = {}
        
        if 'raw_fd' in methods or 'all' in methods:
            X_fd, xdot_fd = naive_finite_difference(train_np, dt)
            differentiator_map['Raw Central Differences'] = (X_fd, xdot_fd)
            
        if 'savgol' in methods or 'all' in methods:
            X_sg, xdot_sg = savgol_filter_differentiation(
                train_np, dt, window_length=savgol_window, polyorder=savgol_order
            )
            differentiator_map['Savitzky-Golay Filter'] = (X_sg, xdot_sg)
            
        if 'spline' in methods or 'all' in methods:
            X_sp, xdot_sp = spline_smoothing_differentiation(train_np, t_np)
            differentiator_map['Smoothing Spline'] = (X_sp, xdot_sp)
            
        if 'tvdiff' in methods or 'all' in methods:
            X_tv, xdot_tv = tvdiff_differentiation(train_np, dt, alpha=tvdiff_alpha)
            differentiator_map['TVRegDiff (Chartrand)'] = (X_tv, xdot_tv)
            
        if 'gaussian' in methods or 'all' in methods:
            X_gau, xdot_gau = gaussian_smoothed_differentiation(train_np, dt, sigma=2.0)
            differentiator_map['Gaussian Smoothed FD'] = (X_gau, xdot_gau)
            
        # 1. Run standard STLSQ on each differentiator output
        for m_name, (X_pts, xdot_pts) in differentiator_map.items():
            xi_disc, _ = try_pysindy(
                X_pts, xdot_pts,
                feature_names=system.state_names,
                degree=degree,
                threshold=threshold
            )
            m_coeff = evaluate_coefficients(xi_disc, xi_true)
            
            traj_metrics = {'traj_nmse': float('nan'), 'n_diverged': 0}
            if eval_trajectories:
                traj_metrics = evaluate_trajectory(
                    xi_disc, eval_ics, eval_trajs_clean, t_eval, degree=degree, max_trajs=20
                )
                
            res_row = {
                'system': system_name,
                'noise_level': noise_frac,
                'method': m_name,
                'budget': f'train_{n_train_budget}_trajs',
                'coeff_nmse': m_coeff['coeff_nmse'],
                'support_f1': m_coeff['support_f1'],
                'support_precision': m_coeff['support_precision'],
                'support_recall': m_coeff['support_recall'],
                'complexity': m_coeff['complexity'],
                'true_n_terms': m_coeff['true_n_terms'],
                'traj_nmse': traj_metrics['traj_nmse'],
                'n_diverged': traj_metrics['n_diverged']
            }
            results.append(res_row)
            print(f"  {m_name:<28} | NMSE: {m_coeff['coeff_nmse']:.4e} | F1: {m_coeff['support_f1']:.3f} | Terms: {m_coeff['complexity']}/{m_coeff['true_n_terms']}")
            
        # 2. Run Ensemble SINDy (E-SINDy) on Savitzky-Golay and Spline smoothed data
        if 'ensemble' in methods or 'all' in methods:
            X_sg, xdot_sg = savgol_filter_differentiation(train_np, dt, window_length=savgol_window, polyorder=savgol_order)
            xi_ens, inc_probs, _ = ensemble_sindy(
                X_sg, xdot_sg,
                feature_names=system.state_names,
                degree=degree,
                threshold=threshold,
                n_models=n_ensemble,
                inclusion_threshold=ensemble_tau,
                rng=np.random.default_rng(seed + 42)
            )
            m_ens = evaluate_coefficients(xi_ens, xi_true)
            traj_metrics = {'traj_nmse': float('nan'), 'n_diverged': 0}
            if eval_trajectories:
                traj_metrics = evaluate_trajectory(
                    xi_ens, eval_ics, eval_trajs_clean, t_eval, degree=degree, max_trajs=20
                )
            res_row = {
                'system': system_name,
                'noise_level': noise_frac,
                'method': 'Ensemble SINDy (E-SINDy + SavGol)',
                'budget': f'train_{n_train_budget}_trajs',
                'coeff_nmse': m_ens['coeff_nmse'],
                'support_f1': m_ens['support_f1'],
                'support_precision': m_ens['support_precision'],
                'support_recall': m_ens['support_recall'],
                'complexity': m_ens['complexity'],
                'true_n_terms': m_ens['true_n_terms'],
                'traj_nmse': traj_metrics['traj_nmse'],
                'n_diverged': traj_metrics['n_diverged']
            }
            results.append(res_row)
            print(f"  {'Ensemble SINDy (E-SINDy)':<28} | NMSE: {m_ens['coeff_nmse']:.4e} | F1: {m_ens['support_f1']:.3f} | Terms: {m_ens['complexity']}/{m_ens['true_n_terms']}")
            
        # 3. Checkpoint-based Hidden Probe & Output evaluation if checkpoints exist
        ckpts = find_system_checkpoints(checkpoint_dir, system_name, wd=0.1, seed=seed, noise_frac=noise_frac)
        if ckpts:
            # Pick the final converged or best checkpoint
            final_ckpt = ckpts[-1]
            try:
                probe_res = extract_with_probe_finite_diff(
                    final_ckpt,
                    MLPODE,
                    system.state_dim,
                    eval_trajs_noisy,
                    dt,
                    system.rhs,
                    device=device
                )
                
                # Output SINDy
                xi_out, _ = try_pysindy(
                    probe_res['X_fd'], probe_res['f_output_fd'],
                    feature_names=system.state_names, degree=degree, threshold=threshold
                )
                m_out = evaluate_coefficients(xi_out, xi_true)
                results.append({
                    'system': system_name,
                    'noise_level': noise_frac,
                    'method': 'Neural ODE Output SINDy',
                    'budget': f'step_{_extract_step(final_ckpt)}',
                    'coeff_nmse': m_out['coeff_nmse'],
                    'support_f1': m_out['support_f1'],
                    'support_precision': m_out['support_precision'],
                    'support_recall': m_out['support_recall'],
                    'complexity': m_out['complexity'],
                    'true_n_terms': m_out['true_n_terms'],
                    'traj_nmse': float('nan'),
                    'n_diverged': 0
                })
                
                # Hidden Probe SINDy
                xi_pr, _ = try_pysindy(
                    probe_res['X_fd'], probe_res['f_probe_fd'],
                    feature_names=system.state_names, degree=degree, threshold=threshold
                )
                m_pr = evaluate_coefficients(xi_pr, xi_true)
                results.append({
                    'system': system_name,
                    'noise_level': noise_frac,
                    'method': 'Hidden Probe SINDy (Ours)',
                    'budget': f'step_{_extract_step(final_ckpt)}',
                    'coeff_nmse': m_pr['coeff_nmse'],
                    'support_f1': m_pr['support_f1'],
                    'support_precision': m_pr['support_precision'],
                    'support_recall': m_pr['support_recall'],
                    'complexity': m_pr['complexity'],
                    'true_n_terms': m_pr['true_n_terms'],
                    'traj_nmse': float('nan'),
                    'n_diverged': 0
                })
                print(f"  {'Neural ODE Output SINDy':<28} | NMSE: {m_out['coeff_nmse']:.4e} | F1: {m_out['support_f1']:.3f}")
                print(f"  {'Hidden Probe SINDy (Ours)':<28} | NMSE: {m_pr['coeff_nmse']:.4e} | F1: {m_pr['support_f1']:.3f}")
            except Exception as e:
                print(f"  [Warning] Failed to evaluate checkpoint {final_ckpt}: {e}")
                
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Benchmark noise-robust SINDy differentiation and Ensemble SINDy baselines.'
    )
    parser.add_argument(
        '--system',
        default='all',
        choices=['all', 'lorenz', 'duffing', 'van_der_pol', 'sho'],
        help='Target dynamical system or all systems.'
    )
    parser.add_argument(
        '--noise_levels',
        nargs='+',
        type=float,
        default=[0.0, 0.01, 0.05, 0.1],
        help='Noise levels (fractions of data std).'
    )
    parser.add_argument(
        '--methods',
        nargs='+',
        default=['all'],
        choices=['all', 'raw_fd', 'savgol', 'spline', 'tvdiff', 'gaussian', 'ensemble'],
        help='Differentiation methods to benchmark.'
    )
    parser.add_argument('--degree', type=int, default=3, help='Polynomial library degree.')
    parser.add_argument('--threshold', type=float, default=0.1, help='STLSQ sparsity threshold.')
    parser.add_argument('--savgol_window', type=int, default=7, help='Savitzky-Golay window length.')
    parser.add_argument('--savgol_order', type=int, default=3, help='Savitzky-Golay polynomial order.')
    parser.add_argument('--tvdiff_alpha', type=float, default=1e-2, help='TVRegDiff regularization alpha.')
    parser.add_argument('--n_ensemble', type=int, default=50, help='Number of E-SINDy bagging models.')
    parser.add_argument('--ensemble_tau', type=float, default=0.6, help='E-SINDy inclusion probability threshold.')
    parser.add_argument('--n_train_budget', type=int, default=10, help='Budget-matched trajectory count.')
    parser.add_argument('--seed', type=int, default=0, help='Random seed.')
    parser.add_argument('--device', default='cpu', help='PyTorch device.')
    parser.add_argument('--data_dir', default='data', help='Data directory.')
    parser.add_argument('--checkpoint_dir', default='checkpoints', help='Checkpoint directory.')
    parser.add_argument('--results_dir', default='results', help='Results directory.')
    parser.add_argument('--output_csv', default=None, help='Custom CSV output path.')
    args = parser.parse_args()

    systems_to_run = list(SYSTEM_REGISTRY.keys()) if args.system == 'all' else [args.system]
    
    all_results = []
    for sys_name in systems_to_run:
        print(f"\n{'='*70}\nRunning Robust SINDy Baselines on {sys_name.upper()}\n{'='*70}")
        sys_res = run_robust_sindy_benchmark(
            system_name=sys_name,
            noise_levels=args.noise_levels,
            methods=args.methods,
            data_dir=args.data_dir,
            checkpoint_dir=args.checkpoint_dir,
            results_dir=args.results_dir,
            degree=args.degree,
            threshold=args.threshold,
            savgol_window=args.savgol_window,
            savgol_order=args.savgol_order,
            tvdiff_alpha=args.tvdiff_alpha,
            n_ensemble=args.n_ensemble,
            ensemble_tau=args.ensemble_tau,
            n_train_budget=args.n_train_budget,
            seed=args.seed,
            device=args.device
        )
        all_results.extend(sys_res)

    # Save to CSV
    if all_results:
        os.makedirs(args.results_dir, exist_ok=True)
        out_csv = args.output_csv or os.path.join(args.results_dir, 'robust_sindy_baselines_summary.csv')
        fieldnames = list(all_results[0].keys())
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\n[Done] All benchmark results saved to: {out_csv}")


if __name__ == '__main__':
    main()
