#!/usr/bin/env python3
"""
scripts/ablation_causal_mechanisms.py

Controlled mechanistic ablation study isolating the causal drivers of grokking:
  1. Loss Formulation Ablation:
     - Adjoint Neural ODE trajectory loss (continuous-time integration via odeint)
     - Pointwise Collocation loss (direct derivative MSE without integration)
     - k-step Euler autoregressive rollout loss (discrete multi-step rollout)
  2. Optimizer Ablation:
     - AdamW (decoupled weight decay)
     - Adam + L2 loss penalty (coupled gradient L2 regularization)
     - Standard SGD with momentum (m=0.9)
  3. Multi-Layer Simultaneous Probing:
     - Probe Layer 1 (shallow Tanh, idx 1), Layer 2 (middle Tanh, idx 3), and Layer 3 (deep Tanh, idx 5 / -2)
     - Simultaneous extraction at every checkpoint to resolve layer inversion and coordinate preservation
  4. Probe Source Comparison:
     - Empirical trajectory finite differences (data-driven)
     - Cubic spline smoothed trajectory derivatives
     - Model forward output
     - Ground-truth vector field grid (Oracle representation capacity upper bound)

Usage:
  # Multi-layer probe ablation across existing checkpoints
  python scripts/ablation_causal_mechanisms.py --system lorenz --ablation_type layers --output_csv results/ablations/lorenz_layers.csv

  # Probe source comparison on existing checkpoints
  python scripts/ablation_causal_mechanisms.py --system duffing --ablation_type probe_source --output_csv results/ablations/duffing_probe_sources.csv

  # Run full loss formulation ablation training
  python scripts/ablation_causal_mechanisms.py --system lorenz --ablation_type loss --run_training --output_csv results/ablations/lorenz_loss_ablation.csv

  # Run full optimizer ablation training
  python scripts/ablation_causal_mechanisms.py --system lorenz --ablation_type optimizer --run_training --output_csv results/ablations/lorenz_optimizer_ablation.csv
"""

import sys
import os
import glob
import time
import math
import argparse
import random
import csv
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
from scipy.interpolate import CubicSpline
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from systems import get_system
from models.mlp_ode import MLPODE
from monitoring.spectral_entropy import compute_spectral_entropy
from extraction.sindy_extract import manual_sindy
from evaluation.coefficient_error import evaluate_coefficients


# ----------------------------------------------------------------------------
# Representation Dimensionality and Geometric Diagnostics
# ----------------------------------------------------------------------------

def compute_representation_geometry(phi: np.ndarray) -> Dict[str, float]:
    """
    Compute geometric and spectral diagnostics for hidden representation matrix Phi:
      - Participation Ratio: PR = (sum sigma_i)^2 / sum (sigma_i^2)
      - Stable Rank: srank = ||Phi||_F^2 / ||Phi||_2^2
      - Condition Number: cond = sigma_max / sigma_min
    """
    if phi.ndim != 2 or phi.shape[0] < 2:
        return {'participation_ratio': 1.0, 'stable_rank': 1.0, 'condition_number': 1.0}

    # Center activations
    phi_centered = phi - np.mean(phi, axis=0, keepdims=True)

    # SVD of activations
    try:
        s = np.linalg.svd(phi_centered, compute_uv=False)
        s = s[s > 1e-12]
        if len(s) == 0:
            return {'participation_ratio': 0.0, 'stable_rank': 0.0, 'condition_number': 1.0}

        pr = float((np.sum(s) ** 2) / np.sum(s ** 2))
        stable_rank = float(np.sum(s ** 2) / (s[0] ** 2)) if s[0] > 0 else 0.0
        cond = float(s[0] / s[-1]) if s[-1] > 0 else float('inf')

        return {
            'participation_ratio': pr,
            'stable_rank': stable_rank,
            'condition_number': cond
        }
    except Exception:
        return {'participation_ratio': float('nan'), 'stable_rank': float('nan'), 'condition_number': float('nan')}


# ----------------------------------------------------------------------------
# Denoised / Smoothed Derivative Estimators
# ----------------------------------------------------------------------------

def compute_spline_derivatives(trajs: np.ndarray, dt: float) -> np.ndarray:
    """
    Compute cubic smoothing spline derivatives along trajectory paths.
    trajs: (N_trajs, T, state_dim)
    Returns: (N_trajs * (T - 2), state_dim)
    """
    n_traj, T, D = trajs.shape
    t = np.arange(T) * dt
    f_spline_list = []

    for i in range(n_traj):
        traj_i = trajs[i]  # (T, D)
        cs = CubicSpline(t, traj_i, axis=0)
        # Evaluate derivative at interior points
        t_interior = t[1:-1]
        f_dot_i = cs(t_interior, nu=1)  # (T-2, D)
        f_spline_list.append(f_dot_i)

    return np.concatenate(f_spline_list, axis=0)


# ----------------------------------------------------------------------------
# Multi-Layer Probe Extraction
# ----------------------------------------------------------------------------

def extract_multi_layer_probes(
    model: nn.Module,
    system: Any,
    eval_trajs: torch.Tensor,
    dt: float,
    device: str = 'cpu',
    poly_degree: int = 3,
    threshold: float = 0.1,
    alpha: float = 1e-5,
    norm_mean: Optional[torch.Tensor] = None,
    norm_std: Optional[torch.Tensor] = None
) -> Dict[str, Dict[str, float]]:
    """
    Simultaneously probe Layer 1 (shallow), Layer 2 (middle), and Layer 3 (deep)
    plus network output on evaluation trajectory data.
    """
    model.eval()
    trajs = eval_trajs.to(device)
    n_traj, T, D = trajs.shape

    # Interior state points and FD velocities
    X_raw = trajs[:, 1:-1, :].reshape(-1, D)
    f_fd_raw = ((trajs[:, 2:, :] - trajs[:, :-2, :]) / (2.0 * dt)).reshape(-1, D)

    if norm_mean is not None and norm_std is not None:
        X_norm = (X_raw - norm_mean.to(device)) / norm_std.to(device).clamp(min=1e-6)
    else:
        X_norm = X_raw

    # Ground truth analytic derivatives
    with torch.no_grad():
        f_true_raw = system.rhs(torch.tensor(0.0), X_raw).cpu().numpy()

    Xi_true = system.ground_truth_coefficients(poly_degree=poly_degree)
    ss_tot = np.sum((f_true_raw - f_true_raw.mean(axis=0)) ** 2)

    layer_configs = {
        'layer_1_shallow': 1,  # First Tanh
        'layer_2_middle': 3,   # Second Tanh
        'layer_3_deep': 5,     # Third Tanh (penultimate)
    }

    results: Dict[str, Dict[str, float]] = {}

    # 1. Evaluate Hidden Layers
    for layer_name, layer_idx in layer_configs.items():
        if layer_idx >= len(model.net):
            continue

        activations: Dict[str, torch.Tensor] = {}

        def hook_fn(module, inp, out):
            activations['h'] = out.detach()

        handle = model.net[layer_idx].register_forward_hook(hook_fn)

        with torch.no_grad():
            f_out_norm = model(torch.tensor(0.0, device=device), X_norm)

        handle.remove()

        phi = activations['h'].cpu().numpy()  # (M, hidden_dim)
        geom = compute_representation_geometry(phi)

        # Linear Probe fit: Phi @ W ≈ f_fd_raw
        f_fd_np = f_fd_raw.cpu().numpy()
        PtP = phi.T @ phi + 1e-6 * np.eye(phi.shape[1])
        W_probe = np.linalg.solve(PtP, phi.T @ f_fd_np)
        f_probe = phi @ W_probe

        # Probe R2 & NMSE vs true analytic RHS
        ss_res_probe = np.sum((f_true_raw - f_probe) ** 2)
        probe_r2 = float(1.0 - ss_res_probe / ss_tot if ss_tot > 0 else 0.0)

        mask = np.abs(f_true_raw) > 1e-10
        if mask.sum() > 0:
            probe_nmse = float(np.mean((f_probe[mask] - f_true_raw[mask]) ** 2) / np.mean(f_true_raw[mask] ** 2))
        else:
            probe_nmse = float('nan')

        # SINDy on probe predictions
        Xi_probe, _ = manual_sindy(X_raw.cpu().numpy(), f_probe, degree=poly_degree,
                                   threshold=threshold, alpha=alpha)
        sindy_metrics = evaluate_coefficients(Xi_probe, Xi_true)

        results[layer_name] = {
            'probe_nmse': probe_nmse,
            'probe_r2': probe_r2,
            'sindy_coeff_nmse': float(sindy_metrics['coeff_nmse']),
            'sindy_f1': float(sindy_metrics['support_f1']),
            'sindy_precision': float(sindy_metrics['support_precision']),
            'sindy_recall': float(sindy_metrics['support_recall']),
            'sindy_complexity': float(sindy_metrics['complexity']),
            'participation_ratio': geom['participation_ratio'],
            'stable_rank': geom['stable_rank'],
        }

    # 2. Evaluate Network Output
    with torch.no_grad():
        f_out_norm = model(torch.tensor(0.0, device=device), X_norm)
        if norm_mean is not None and norm_std is not None:
            f_out_raw = (f_out_norm * norm_std.to(device)).cpu().numpy()
        else:
            f_out_raw = f_out_norm.cpu().numpy()

    ss_res_out = np.sum((f_true_raw - f_out_raw) ** 2)
    out_r2 = float(1.0 - ss_res_out / ss_tot if ss_tot > 0 else 0.0)
    mask = np.abs(f_true_raw) > 1e-10
    out_nmse = float(np.mean((f_out_raw[mask] - f_true_raw[mask]) ** 2) / np.mean(f_true_raw[mask] ** 2)) if mask.sum() > 0 else float('nan')

    Xi_out, _ = manual_sindy(X_raw.cpu().numpy(), f_out_raw, degree=poly_degree,
                             threshold=threshold, alpha=alpha)
    sindy_out_metrics = evaluate_coefficients(Xi_out, Xi_true)

    results['network_output'] = {
        'probe_nmse': out_nmse,
        'probe_r2': out_r2,
        'sindy_coeff_nmse': float(sindy_out_metrics['coeff_nmse']),
        'sindy_f1': float(sindy_out_metrics['support_f1']),
        'sindy_precision': float(sindy_out_metrics['support_precision']),
        'sindy_recall': float(sindy_out_metrics['support_recall']),
        'sindy_complexity': float(sindy_out_metrics['complexity']),
        'participation_ratio': 1.0,
        'stable_rank': 1.0,
    }

    return results


# ----------------------------------------------------------------------------
# Probe Source Comparison Extraction
# ----------------------------------------------------------------------------

def extract_probe_sources_comparison(
    model: nn.Module,
    system: Any,
    eval_trajs: torch.Tensor,
    dt: float,
    state_grid: torch.Tensor,
    device: str = 'cpu',
    poly_degree: int = 3,
    threshold: float = 0.1,
    alpha: float = 1e-5,
    norm_mean: Optional[torch.Tensor] = None,
    norm_std: Optional[torch.Tensor] = None
) -> Dict[str, Dict[str, float]]:
    """
    Compare 4 probe target sources:
      1. Empirical Trajectory Finite Differences (FD)
      2. Spline Smoothed Trajectory Derivatives
      3. Network Model Output
      4. Ground-Truth Analytic Vector Field Grid (Oracle representation capacity)
    """
    model.eval()
    trajs = eval_trajs.to(device)
    n_traj, T, D = trajs.shape

    # Interior points & FD derivatives
    X_raw = trajs[:, 1:-1, :].reshape(-1, D)
    f_fd_raw = ((trajs[:, 2:, :] - trajs[:, :-2, :]) / (2.0 * dt)).reshape(-1, D).cpu().numpy()

    # Spline smoothed derivatives on trajectories
    f_spline_raw = compute_spline_derivatives(eval_trajs.numpy(), dt)

    if norm_mean is not None and norm_std is not None:
        X_norm = (X_raw - norm_mean.to(device)) / norm_std.to(device).clamp(min=1e-6)
    else:
        X_norm = X_raw

    # Hook penultimate layer (idx -2)
    activations: Dict[str, torch.Tensor] = {}

    def hook_fn(module, inp, out):
        activations['h'] = out.detach()

    handle = model.net[model._hidden_layer_idx].register_forward_hook(hook_fn)

    with torch.no_grad():
        f_out_norm = model(torch.tensor(0.0, device=device), X_norm)

    handle.remove()

    phi = activations['h'].cpu().numpy()  # (M, hidden_dim)

    # True analytic derivatives on trajectory points
    with torch.no_grad():
        f_true_raw = system.rhs(torch.tensor(0.0), X_raw).cpu().numpy()

    Xi_true = system.ground_truth_coefficients(poly_degree=poly_degree)
    ss_tot = np.sum((f_true_raw - f_true_raw.mean(axis=0)) ** 2)

    PtP = phi.T @ phi + 1e-6 * np.eye(phi.shape[1])

    # 1. Finite Difference Probe
    W_fd = np.linalg.solve(PtP, phi.T @ f_fd_raw)
    f_probe_fd = phi @ W_fd
    Xi_probe_fd, _ = manual_sindy(X_raw.cpu().numpy(), f_probe_fd, degree=poly_degree, threshold=threshold, alpha=alpha)
    m_fd = evaluate_coefficients(Xi_probe_fd, Xi_true)
    r2_fd = float(1.0 - np.sum((f_true_raw - f_probe_fd) ** 2) / ss_tot if ss_tot > 0 else 0.0)

    # 2. Spline Smoothed Probe
    W_spline = np.linalg.solve(PtP, phi.T @ f_spline_raw)
    f_probe_spline = phi @ W_spline
    Xi_probe_spline, _ = manual_sindy(X_raw.cpu().numpy(), f_probe_spline, degree=poly_degree, threshold=threshold, alpha=alpha)
    m_spline = evaluate_coefficients(Xi_probe_spline, Xi_true)
    r2_spline = float(1.0 - np.sum((f_true_raw - f_probe_spline) ** 2) / ss_tot if ss_tot > 0 else 0.0)

    # 3. Oracle Analytic Grid Probe
    grid = state_grid.to(device)
    if norm_mean is not None and norm_std is not None:
        grid_norm = (grid - norm_mean.to(device)) / norm_std.to(device).clamp(min=1e-6)
    else:
        grid_norm = grid

    activations_grid: Dict[str, torch.Tensor] = {}
    handle_grid = model.net[model._hidden_layer_idx].register_forward_hook(lambda m, inp, out: activations_grid.update({'h': out.detach()}))

    with torch.no_grad():
        model(torch.tensor(0.0, device=device), grid_norm)
        f_true_grid = system.rhs(torch.tensor(0.0), grid).cpu().numpy()

    handle_grid.remove()
    phi_grid = activations_grid['h'].cpu().numpy()

    PtP_grid = phi_grid.T @ phi_grid + 1e-6 * np.eye(phi_grid.shape[1])
    W_oracle = np.linalg.solve(PtP_grid, phi_grid.T @ f_true_grid)
    f_probe_oracle = phi_grid @ W_oracle
    Xi_oracle, _ = manual_sindy(grid.cpu().numpy(), f_probe_oracle, degree=poly_degree, threshold=threshold, alpha=alpha)
    m_oracle = evaluate_coefficients(Xi_oracle, Xi_true)
    ss_tot_grid = np.sum((f_true_grid - f_true_grid.mean(axis=0)) ** 2)
    r2_oracle = float(1.0 - np.sum((f_true_grid - f_probe_oracle) ** 2) / ss_tot_grid if ss_tot_grid > 0 else 0.0)

    # 4. Network Model Output
    if norm_mean is not None and norm_std is not None:
        f_out_raw = (f_out_norm * norm_std.to(device)).cpu().numpy()
    else:
        f_out_raw = f_out_norm.cpu().numpy()

    Xi_out, _ = manual_sindy(X_raw.cpu().numpy(), f_out_raw, degree=poly_degree, threshold=threshold, alpha=alpha)
    m_out = evaluate_coefficients(Xi_out, Xi_true)
    r2_out = float(1.0 - np.sum((f_true_raw - f_out_raw) ** 2) / ss_tot if ss_tot > 0 else 0.0)

    return {
        'fd_probe': {'coeff_nmse': float(m_fd['coeff_nmse']), 'f1': float(m_fd['support_f1']), 'r2': r2_fd},
        'spline_probe': {'coeff_nmse': float(m_spline['coeff_nmse']), 'f1': float(m_spline['support_f1']), 'r2': r2_spline},
        'oracle_probe': {'coeff_nmse': float(m_oracle['coeff_nmse']), 'f1': float(m_oracle['support_f1']), 'r2': r2_oracle},
        'model_output': {'coeff_nmse': float(m_out['coeff_nmse']), 'f1': float(m_out['support_f1']), 'r2': r2_out},
    }


# ----------------------------------------------------------------------------
# Controlled Training Ablation Loops (Loss Formulation & Optimizer)
# ----------------------------------------------------------------------------

def train_loss_or_optimizer_ablation(
    system_name: str,
    ablation_axis: str,  # 'loss' or 'optimizer'
    variant: str,        # e.g., 'adjoint_ode', 'collocation', 'k_step_euler', 'adamw', 'adam_l2', 'sgd_momentum'
    wd: float = 0.1,
    lr: float = 1e-3,
    n_train: int = 10,
    seed: int = 0,
    n_steps: int = 50000,
    log_every: int = 5000,
    k_steps: int = 5,
    device: str = 'cpu',
    data_dir: str = 'data'
) -> List[Dict[str, Any]]:
    """
    Train a neural ODE model under a specific loss formulation or optimizer ablation variant.
    Simultaneously probes all layers at every log interval.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith('cuda') and torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    system = get_system(system_name)
    state_dim = system.state_dim

    # Data
    t_eval = system.t_eval
    dt = float(t_eval[1] - t_eval[0])
    train_ics, train_trajs = system.generate_dataset(n_train, seed=seed)
    eval_ics, eval_trajs = system.generate_dataset(20, seed=seed + 1000)
    state_grid = system.generate_state_grid(500, seed=42)

    # Model
    model = MLPODE(state_dim=state_dim, hidden_dim=64, n_layers=3).to(device)

    # Optimizer configuration
    if variant == 'adamw' or ablation_axis == 'loss':
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        use_coupled_l2 = False
    elif variant == 'adam_l2':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
        use_coupled_l2 = True
    elif variant == 'sgd_momentum':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
        use_coupled_l2 = False
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        use_coupled_l2 = False

    T = train_trajs.shape[1]
    history: List[Dict[str, Any]] = []

    print(f"Training Ablation [{ablation_axis.upper()}:{variant}] on {system_name} (wd={wd}, seed={seed})...")

    for step in range(n_steps + 1):
        model.train()
        optimizer.zero_grad()

        # 1. Compute Loss based on variant
        if variant == 'collocation':
            # Pointwise derivative MSE on trajectory points
            # Estimate FD targets
            traj_idx = random.randint(0, n_train - 1)
            traj = train_trajs[traj_idx].to(device)
            X_mid = traj[1:-1, :]
            f_target = (traj[2:, :] - traj[:-2, :]) / (2.0 * dt)
            pred_f = model(torch.tensor(0.0, device=device), X_mid)
            task_loss = F.mse_loss(pred_f, f_target)

        elif variant == 'k_step_euler':
            # Autoregressive k-step rollout
            traj_idx = random.randint(0, n_train - 1)
            traj = train_trajs[traj_idx].to(device)
            start_t = random.randint(0, max(1, T - k_steps - 1))
            x_curr = traj[start_t, :]
            rollout_losses = []
            for k in range(k_steps):
                dx = model(torch.tensor(0.0, device=device), x_curr)
                x_next = x_curr + dt * dx
                target_next = traj[start_t + k + 1, :]
                rollout_losses.append(F.mse_loss(x_next, target_next))
                x_curr = x_next
            task_loss = torch.stack(rollout_losses).mean()

        else:
            # Standard continuous-time Neural ODE trajectory loss
            traj_idx = random.randint(0, n_train - 1)
            x0 = train_trajs[traj_idx, 0, :].unsqueeze(0).to(device)
            target = train_trajs[traj_idx, :, :].unsqueeze(0).to(device)
            pred = odeint(model, x0, t_eval.to(device), method='rk4', options={'step_size': dt})
            pred = pred.transpose(0, 1)
            task_loss = F.mse_loss(pred, target)

        # Coupled L2 penalty if requested
        if use_coupled_l2:
            l2_reg = sum(p.pow(2.0).sum() for p in model.parameters())
            total_loss = task_loss + (0.5 * wd * l2_reg)
        else:
            total_loss = task_loss

        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"Step {step}: Loss diverged!")
            break

        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Logging and multi-layer evaluation
        if step % log_every == 0 or step == n_steps:
            model.eval()
            layer_res = extract_multi_layer_probes(
                model, system, eval_trajs, dt, device=device
            )
            h_tilde = compute_spectral_entropy(model, state_grid.to(device))

            record = {
                'system': system_name,
                'ablation_axis': ablation_axis,
                'variant': variant,
                'step': step,
                'train_loss': float(task_loss.item()),
                'spectral_entropy': h_tilde,
                'l1_nmse': layer_res['layer_1_shallow']['probe_nmse'],
                'l1_r2': layer_res['layer_1_shallow']['probe_r2'],
                'l1_f1': layer_res['layer_1_shallow']['sindy_f1'],
                'l1_pr': layer_res['layer_1_shallow']['participation_ratio'],
                'l2_nmse': layer_res['layer_2_middle']['probe_nmse'],
                'l2_r2': layer_res['layer_2_middle']['probe_r2'],
                'l2_f1': layer_res['layer_2_middle']['sindy_f1'],
                'l2_pr': layer_res['layer_2_middle']['participation_ratio'],
                'l3_nmse': layer_res['layer_3_deep']['probe_nmse'],
                'l3_r2': layer_res['layer_3_deep']['probe_r2'],
                'l3_f1': layer_res['layer_3_deep']['sindy_f1'],
                'l3_pr': layer_res['layer_3_deep']['participation_ratio'],
                'out_nmse': layer_res['network_output']['probe_nmse'],
                'out_r2': layer_res['network_output']['probe_r2'],
                'out_f1': layer_res['network_output']['sindy_f1'],
            }
            history.append(record)

            print(f"Step {step:5d} | Loss: {task_loss.item():.4e} | H~: {h_tilde:.4f} | "
                  f"L1 R2: {record['l1_r2']:.3f} | L2 R2: {record['l2_r2']:.3f} | L3 R2: {record['l3_r2']:.3f}")

    return history


# ----------------------------------------------------------------------------
# Checkpoint Scanner for Post-Hoc Multi-Layer & Probe Source Evaluation
# ----------------------------------------------------------------------------

def evaluate_checkpoints_for_ablations(
    system_name: str,
    wd: float = 0.1,
    seed: int = 0,
    noise_frac: float = 0.0,
    checkpoints_dir: str = 'checkpoints',
    data_dir: str = 'data',
    device: str = 'cpu'
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Scan and evaluate existing checkpoints for multi-layer probes and probe sources."""
    system = get_system(system_name)

    data_path = os.path.join(data_dir, system_name)
    eval_data_path = os.path.join(data_path, 'eval.pt')
    if os.path.exists(eval_data_path):
        eval_data = torch.load(eval_data_path, weights_only=False)
        eval_trajs = eval_data['trajs'] if isinstance(eval_data, dict) else eval_data
    else:
        _, eval_trajs = system.generate_dataset(20, seed=42)

    t_eval = system.t_eval
    dt = float(t_eval[1] - t_eval[0])
    state_grid = system.generate_state_grid(500, seed=42)

    # Search for checkpoints
    patterns = [
        os.path.join(checkpoints_dir, system_name, f"noise_{noise_frac}", f"{system_name}_wd{wd}_seed{seed}_noise{noise_frac}_step*.pt"),
        os.path.join(checkpoints_dir, system_name, f"noise_{noise_frac}", f"{system_name}_wd{wd}_seed{seed}_step*.pt"),
        os.path.join(checkpoints_dir, f"{system_name}_wd{wd}_seed{seed}_step*.pt"),
    ]

    ckpt_files: List[str] = []
    for pat in patterns:
        found = glob.glob(pat)
        if found:
            ckpt_files = found
            break

    if not ckpt_files:
        print(f"No checkpoint files found for {system_name} wd={wd} seed={seed}")
        return [], []

    # Sort checkpoints by step number
    def parse_step(path: str) -> int:
        try:
            return int(path.split('step')[-1].split('.')[0].split('_')[0])
        except Exception:
            return 0

    ckpt_files = sorted(ckpt_files, key=parse_step)
    print(f"Found {len(ckpt_files)} checkpoints for {system_name} (wd={wd}, seed={seed}). Evaluating ablations...")

    layer_rows: List[Dict[str, Any]] = []
    source_rows: List[Dict[str, Any]] = []

    model = MLPODE(state_dim=system.state_dim, hidden_dim=64, n_layers=3)

    for ckpt_path in ckpt_files:
        step = parse_step(ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state'])
        model.to(device)
        model.eval()

        norm_mean = ckpt.get('norm_mean')
        norm_std = ckpt.get('norm_std')

        # 1. Multi-Layer Extraction
        layers_res = extract_multi_layer_probes(
            model, system, eval_trajs, dt, device=device,
            norm_mean=norm_mean, norm_std=norm_std
        )

        layer_row = {
            'system': system_name,
            'wd': wd,
            'seed': seed,
            'noise_frac': noise_frac,
            'step': step,
            'l1_nmse': layers_res['layer_1_shallow']['probe_nmse'],
            'l1_r2': layers_res['layer_1_shallow']['probe_r2'],
            'l1_f1': layers_res['layer_1_shallow']['sindy_f1'],
            'l1_pr': layers_res['layer_1_shallow']['participation_ratio'],
            'l1_srank': layers_res['layer_1_shallow']['stable_rank'],
            'l2_nmse': layers_res['layer_2_middle']['probe_nmse'],
            'l2_r2': layers_res['layer_2_middle']['probe_r2'],
            'l2_f1': layers_res['layer_2_middle']['sindy_f1'],
            'l2_pr': layers_res['layer_2_middle']['participation_ratio'],
            'l2_srank': layers_res['layer_2_middle']['stable_rank'],
            'l3_nmse': layers_res['layer_3_deep']['probe_nmse'],
            'l3_r2': layers_res['layer_3_deep']['probe_r2'],
            'l3_f1': layers_res['layer_3_deep']['sindy_f1'],
            'l3_pr': layers_res['layer_3_deep']['participation_ratio'],
            'l3_srank': layers_res['layer_3_deep']['stable_rank'],
            'out_nmse': layers_res['network_output']['probe_nmse'],
            'out_r2': layers_res['network_output']['probe_r2'],
            'out_f1': layers_res['network_output']['sindy_f1'],
        }
        layer_rows.append(layer_row)

        # 2. Probe Source Comparison
        sources_res = extract_probe_sources_comparison(
            model, system, eval_trajs, dt, state_grid, device=device,
            norm_mean=norm_mean, norm_std=norm_std
        )

        source_row = {
            'system': system_name,
            'wd': wd,
            'seed': seed,
            'noise_frac': noise_frac,
            'step': step,
            'fd_probe_nmse': sources_res['fd_probe']['coeff_nmse'],
            'fd_probe_f1': sources_res['fd_probe']['f1'],
            'fd_probe_r2': sources_res['fd_probe']['r2'],
            'spline_probe_nmse': sources_res['spline_probe']['coeff_nmse'],
            'spline_probe_f1': sources_res['spline_probe']['f1'],
            'spline_probe_r2': sources_res['spline_probe']['r2'],
            'oracle_probe_nmse': sources_res['oracle_probe']['coeff_nmse'],
            'oracle_probe_f1': sources_res['oracle_probe']['f1'],
            'oracle_probe_r2': sources_res['oracle_probe']['r2'],
            'model_out_nmse': sources_res['model_output']['coeff_nmse'],
            'model_out_f1': sources_res['model_output']['f1'],
            'model_out_r2': sources_res['model_output']['r2'],
        }
        source_rows.append(source_row)

    return layer_rows, source_rows


# ----------------------------------------------------------------------------
# Main CLI Entry Point
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Controlled Causal Mechanism Ablations (Loss, Optimizer, Layers, Probe Sources)"
    )
    parser.add_argument('--system', type=str, required=True,
                        choices=['lorenz', 'duffing', 'van_der_pol', 'sho'],
                        help="Dynamical system to evaluate")
    parser.add_argument('--ablation_type', type=str, default='layers',
                        choices=['layers', 'probe_source', 'loss', 'optimizer', 'all'],
                        help="Ablation experiment axis")
    parser.add_argument('--output_csv', type=str, default=None,
                        help="Path to save ablation CSV")
    parser.add_argument('--checkpoints_dir', type=str, default='checkpoints',
                        help="Path to checkpoints directory")
    parser.add_argument('--results_dir', type=str, default='results/ablations')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--wd', type=float, default=0.1, help="Weight decay")
    parser.add_argument('--seed', type=int, default=0, help="Random seed")
    parser.add_argument('--seeds', type=int, nargs='+', default=[0], help="List of seeds for training")
    parser.add_argument('--noise_frac', type=float, default=0.0)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--n_steps', type=int, default=50000)
    parser.add_argument('--log_every', type=int, default=5000)
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--run_training', action='store_true',
                        help="Execute fresh training loops for loss/optimizer ablations")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    print("=" * 80)
    print(f"CAUSAL MECHANISM ABLATION STUDY: {args.ablation_type.upper()}")
    print(f"System: {args.system} | WD: {args.wd} | Seed: {args.seed} | Device: {args.device}")
    print("=" * 80)

    # 1. Multi-Layer or Probe Source Post-Hoc Checkpoint Evaluation
    if args.ablation_type in ['layers', 'probe_source', 'all'] and not args.run_training:
        layer_rows, source_rows = evaluate_checkpoints_for_ablations(
            system_name=args.system,
            wd=args.wd,
            seed=args.seed,
            noise_frac=args.noise_frac,
            checkpoints_dir=args.checkpoints_dir,
            data_dir=args.data_dir,
            device=args.device
        )

        if args.ablation_type in ['layers', 'all'] and layer_rows:
            csv_path = args.output_csv if (args.output_csv and args.ablation_type == 'layers') else \
                os.path.join(args.results_dir, f"{args.system}_multi_layer_ablation_wd{args.wd}_seed{args.seed}.csv")
            with open(csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(layer_rows[0].keys()))
                writer.writeheader()
                writer.writerows(layer_rows)
            print(f"[OK] Saved multi-layer probe ablation to: {csv_path}")

        if args.ablation_type in ['probe_source', 'all'] and source_rows:
            csv_path = args.output_csv if (args.output_csv and args.ablation_type == 'probe_source') else \
                os.path.join(args.results_dir, f"{args.system}_probe_source_ablation_wd{args.wd}_seed{args.seed}.csv")
            with open(csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(source_rows[0].keys()))
                writer.writeheader()
                writer.writerows(source_rows)
            print(f"[OK] Saved probe source ablation to: {csv_path}")

    # 2. Training-based Ablations (Loss Formulation & Optimizer)
    if args.run_training or args.ablation_type in ['loss', 'optimizer']:
        all_training_records: List[Dict[str, Any]] = []

        if args.ablation_type in ['loss', 'all']:
            variants = ['adjoint_ode', 'collocation', 'k_step_euler']
            for var in variants:
                for s in args.seeds:
                    records = train_loss_or_optimizer_ablation(
                        system_name=args.system,
                        ablation_axis='loss',
                        variant=var,
                        wd=args.wd,
                        lr=args.lr,
                        seed=s,
                        n_steps=args.n_steps,
                        log_every=args.log_every,
                        device=args.device,
                        data_dir=args.data_dir
                    )
                    all_training_records.extend(records)

        if args.ablation_type in ['optimizer', 'all']:
            variants = ['adamw', 'adam_l2', 'sgd_momentum']
            for var in variants:
                for s in args.seeds:
                    records = train_loss_or_optimizer_ablation(
                        system_name=args.system,
                        ablation_axis='optimizer',
                        variant=var,
                        wd=args.wd,
                        lr=args.lr,
                        seed=s,
                        n_steps=args.n_steps,
                        log_every=args.log_every,
                        device=args.device,
                        data_dir=args.data_dir
                    )
                    all_training_records.extend(records)

        if all_training_records:
            out_csv = args.output_csv or os.path.join(
                args.results_dir, f"{args.system}_{args.ablation_type}_training_ablation.csv"
            )
            with open(out_csv, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(all_training_records[0].keys()))
                writer.writeheader()
                writer.writerows(all_training_records)
            print(f"[OK] Saved training ablation results to: {out_csv}")

    print("=" * 80)
    print("Ablation study execution finished.")
    print("=" * 80)


if __name__ == '__main__':
    main()
