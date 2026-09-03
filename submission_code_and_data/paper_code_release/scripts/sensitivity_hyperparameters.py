#!/usr/bin/env python3
"""
scripts/sensitivity_hyperparameters.py

Continuous phase boundary exploration and sensitivity mapping over hyperparameter grid:
  - Weight decay: lambda in [10^-5, 10^0] (log-scale)
  - Learning rate: eta in [10^-4, 10^-2]
  - Initialization scale: alpha_init in [0.1, 10.0]
  - Network width: W in {16, 32, 64, 128, 256}
  - Network depth: D in {1, 2, 3, 4, 5}
  - Activation functions: Tanh, GELU, SiLU, ReLU, Sin, Snake
  - Training dataset size: N_train in {1, 2, 3, 5, 10, 50, 100}
  - Batching configurations: batch_time x batch_size vs full trajectories (no_batch)

Outputs structured phase diagram CSVs mapping:
  - Grokking regime: Low train loss, low OOD gap, high probe R2 (>= 0.95), low NMSE (<= 0.01)
  - Memorization regime: Low train loss, high OOD gap, low probe R2 (< 0.80)
  - Divergence regime: Exploding train loss (NaN/Inf or > 1.0) or numerical failure
  - Underfitting regime: Incomplete convergence

Usage:
  python scripts/sensitivity_hyperparameters.py --system lorenz --param_sweep weight_decay --output_csv results/sensitivity/lorenz_wd_sweep.csv
  python scripts/sensitivity_hyperparameters.py --system duffing --param_sweep phase_2d_wd_lr --output_csv results/sensitivity/duffing_phase2d.csv
"""

import sys
import os
import time
import math
import argparse
import random
import csv
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from systems import get_system
from monitoring.spectral_entropy import compute_spectral_entropy
from extraction.sindy_extract import manual_sindy
from evaluation.coefficient_error import evaluate_coefficients


# ----------------------------------------------------------------------------
# Custom Activation Modules
# ----------------------------------------------------------------------------

class SinActivation(nn.Module):
    """Sinusoidal activation function for neural ODEs: f(x) = sin(x)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class SnakeActivation(nn.Module):
    """
    Snake activation function (Ziyin et al., NeurIPS 2020):
    f(x) = x + (1 / a) * sin^2(a * x), offering smooth monotonic periodic inductive bias.
    """
    def __init__(self, a: float = 1.0):
        super().__init__()
        self.a = a

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (torch.sin(self.a * x) ** 2) / self.a


# ----------------------------------------------------------------------------
# Flexible MLP ODE Architecture supporting Width, Depth, Activations, Init Scale
# ----------------------------------------------------------------------------

class FlexibleMLPODE(nn.Module):
    """
    Parametrically flexible MLP ODE representing dx/dt = f_theta(x).
    Supports arbitrary hidden dimensions, layer depths, activation functions,
    and initialization scale multipliers.
    """
    def __init__(self, state_dim: int, hidden_dim: int = 64, n_layers: int = 3,
                 activation: str = 'tanh', init_scale: float = 1.0):
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.n_layers = max(1, n_layers)
        self.activation_name = activation.lower()
        self.init_scale = init_scale

        act_map = {
            'tanh': nn.Tanh,
            'gelu': nn.GELU,
            'silu': nn.SiLU,
            'relu': nn.ReLU,
            'sin': SinActivation,
            'snake': SnakeActivation,
            'elu': nn.ELU,
        }

        if self.activation_name not in act_map:
            raise ValueError(f"Unsupported activation '{activation}'. Supported: {list(act_map.keys())}")

        act_cls = act_map[self.activation_name]

        layers: List[nn.Module] = []
        # Input layer
        layers.append(nn.Linear(state_dim, hidden_dim))
        layers.append(act_cls())

        # Intermediate hidden layers
        for _ in range(self.n_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(act_cls())

        # Output linear projection
        layers.append(nn.Linear(hidden_dim, state_dim))

        self.net = nn.Sequential(*layers)
        # Penultimate activation layer index (just before final Linear)
        self._hidden_layer_idx = -2

        # Apply custom initialization scale if requested
        if abs(init_scale - 1.0) > 1e-6:
            self._rescale_initialization(init_scale)

    def _rescale_initialization(self, scale: float) -> None:
        """Rescale initial weights and biases by alpha_init."""
        for m in self.net:
            if isinstance(m, nn.Linear):
                m.weight.data.mul_(scale)
                if m.bias is not None:
                    m.bias.data.mul_(scale)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Compute autonomous vector field dx/dt = f(x)."""
        return self.net(x)


# ----------------------------------------------------------------------------
# Helper Metric and Integration Functions
# ----------------------------------------------------------------------------

def fixed_step_size(t_eval: torch.Tensor) -> float:
    if t_eval.numel() < 2:
        return 1.0
    return float((t_eval[1] - t_eval[0]).item())


def compute_ood_trajectory_gap(model: nn.Module, monitor_ics: torch.Tensor,
                               monitor_trajs: torch.Tensor, t_eval: torch.Tensor,
                               device: str) -> float:
    """Compute normalized or mean squared error on held-out monitoring trajectories."""
    step_size = fixed_step_size(t_eval)
    with torch.no_grad():
        x0 = monitor_ics.to(device)
        x_true = monitor_trajs.to(device)
        try:
            x_pred = odeint(model, x0, t_eval.to(device), method='rk4',
                            options={'step_size': step_size})
            x_pred = x_pred.transpose(0, 1)  # (N_monitor, T, state_dim)
            if torch.isnan(x_pred).any() or torch.isinf(x_pred).any():
                return 1e6
            mse = F.mse_loss(x_pred, x_true).item()
            return float(mse) if np.isfinite(mse) else 1e6
        except Exception:
            return 1e6


def compute_within_class_variance(model: nn.Module, train_trajs: torch.Tensor,
                                  device: str, hook_layer_idx: int = -2) -> float:
    """Compute trajectory representation dispersion across time."""
    activations: Dict[str, torch.Tensor] = {}

    def hook_fn(module, inp, out):
        activations['h'] = out.detach()

    handle = model.net[hook_layer_idx].register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            trajs = train_trajs.to(device)
            model(torch.tensor(0.0, device=device), trajs)
            phi = activations['h']  # (N, T, hidden_dim)
            var_per_dim = phi.var(dim=1)  # (N, hidden_dim)
            mean_wcv = var_per_dim.mean().item()
            return float(mean_wcv) if np.isfinite(mean_wcv) else 1e6
    except Exception:
        return 1e6
    finally:
        handle.remove()


def evaluate_probe_and_output(model: nn.Module, system: Any, eval_trajs: torch.Tensor,
                              dt: float, state_grid: torch.Tensor, device: str,
                              poly_degree: int = 3, threshold: float = 0.1,
                              alpha: float = 1e-5) -> Dict[str, float]:
    """
    Extract vector fields and fit SINDy to both network output and penultimate hidden probe.
    Returns NMSE, R2, Support F1, and complexity.
    """
    model.eval()
    trajs = eval_trajs.to(device)
    n_traj, T, D = trajs.shape

    # Interior points and empirical finite difference velocities
    X_fd = trajs[:, 1:-1, :].reshape(-1, D)
    f_fd = ((trajs[:, 2:, :] - trajs[:, :-2, :]) / (2.0 * dt)).reshape(-1, D)

    # Analytic ground truth on X_fd
    with torch.no_grad():
        f_true = system.rhs(torch.tensor(0.0), X_fd).cpu().numpy()

    # Hook penultimate hidden layer
    activations: Dict[str, torch.Tensor] = {}

    def hook_fn(module, inp, out):
        activations['h'] = out.detach()

    handle = model.net[model._hidden_layer_idx].register_forward_hook(hook_fn)

    with torch.no_grad():
        f_out = model(torch.tensor(0.0, device=device), X_fd)

    handle.remove()

    phi = activations['h'].cpu().numpy()  # (M, hidden_dim)
    f_out_np = f_out.cpu().numpy()
    f_fd_np = f_fd.cpu().numpy()

    # Fit linear probe Phi @ W_probe approx f_fd
    PtP = phi.T @ phi + 1e-6 * np.eye(phi.shape[1])
    W_probe = np.linalg.solve(PtP, phi.T @ f_fd_np)
    f_probe = phi @ W_probe

    # Compute R2 vs ground truth
    ss_tot = np.sum((f_true - f_true.mean(axis=0)) ** 2)
    ss_res_out = np.sum((f_true - f_out_np) ** 2)
    ss_res_probe = np.sum((f_true - f_probe) ** 2)

    output_r2 = float(1.0 - ss_res_out / ss_tot if ss_tot > 0 else 0.0)
    probe_r2 = float(1.0 - ss_res_probe / ss_tot if ss_tot > 0 else 0.0)

    # Ground truth SINDy coefficients
    Xi_true = system.ground_truth_coefficients(poly_degree=poly_degree)

    # SINDy on Network Output
    Xi_out, _ = manual_sindy(X_fd.cpu().numpy(), f_out_np, degree=poly_degree,
                             threshold=threshold, alpha=alpha)
    out_metrics = evaluate_coefficients(Xi_out, Xi_true)

    # SINDy on Probe Output
    Xi_probe, _ = manual_sindy(X_fd.cpu().numpy(), f_probe, degree=poly_degree,
                               threshold=threshold, alpha=alpha)
    probe_metrics = evaluate_coefficients(Xi_probe, Xi_true)

    return {
        'output_r2': output_r2,
        'probe_r2': probe_r2,
        'output_coeff_nmse': float(out_metrics['coeff_nmse']),
        'output_support_f1': float(out_metrics['support_f1']),
        'output_complexity': float(out_metrics['complexity']),
        'probe_fd_coeff_nmse': float(probe_metrics['coeff_nmse']),
        'probe_fd_support_f1': float(probe_metrics['support_f1']),
        'probe_fd_complexity': float(probe_metrics['complexity']),
    }


def classify_phase_regime(train_loss: float, ood_gap: float, probe_r2: float,
                          probe_nmse: float) -> str:
    """
    Classify dynamic outcome into phase regimes:
      - GROKKING: High structural accuracy, low generalization error
      - MEMORIZATION: Fits training data but high generalization error / poor probe
      - DIVERGENCE: Numerical explosion or loss >= 1.0
      - UNDERFITTING: Incomplete optimization / intermediate loss
    """
    if not np.isfinite(train_loss) or not np.isfinite(ood_gap) or train_loss >= 1.0 or ood_gap >= 1e5:
        return "DIVERGENCE"

    if train_loss < 0.05:
        if probe_r2 >= 0.95 or (np.isfinite(probe_nmse) and probe_nmse <= 0.01):
            return "GROKKING"
        elif ood_gap > 0.10 or probe_r2 < 0.80 or (np.isfinite(probe_nmse) and probe_nmse > 0.05):
            return "MEMORIZATION"
        else:
            return "PARTIAL_GROKKING"

    return "UNDERFITTING"


# ----------------------------------------------------------------------------
# Core Single Configuration Training Loop
# ----------------------------------------------------------------------------

def run_single_hyperparameter_trial(
    system_name: str,
    wd: float,
    lr: float,
    init_scale: float,
    hidden_dim: int,
    n_layers: int,
    activation: str,
    n_train: int,
    batch_time: int,
    batch_size: int,
    no_batch: bool,
    seed: int,
    n_steps: int,
    log_every: int,
    device: str,
    data_dir: str = 'data'
) -> Dict[str, Any]:
    """Execute a single neural ODE training run and evaluate phase boundaries."""
    # Set seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith('cuda') and torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    system = get_system(system_name)
    state_dim = system.state_dim

    # Load / Generate Data
    data_path = os.path.join(data_dir, system_name)
    os.makedirs(data_path, exist_ok=True)

    t_eval_path = os.path.join(data_path, 't_eval.pt')
    if os.path.exists(t_eval_path):
        t_eval = torch.load(t_eval_path, weights_only=False)
    else:
        t_eval = system.t_eval
        torch.save(t_eval, t_eval_path)

    dt = float(t_eval[1] - t_eval[0])

    # Generate training data with requested n_train
    train_ics, train_trajs = system.generate_dataset(n_train, seed=seed)

    # Monitor and evaluation datasets
    eval_ics, eval_trajs = system.generate_dataset(20, seed=seed + 1000)
    monitor_ics, monitor_trajs = eval_ics[:10], eval_trajs[:10]

    # State grid for spectral entropy computation
    state_grid = system.generate_state_grid(500, seed=42)

    # Initialize model
    model = FlexibleMLPODE(
        state_dim=state_dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        activation=activation,
        init_scale=init_scale
    ).to(device)

    # Optimizer: AdamW
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    # Batching preparation
    T = train_trajs.shape[1]
    step_size = fixed_step_size(t_eval)

    def get_batch():
        if no_batch:
            traj_idx = random.randint(0, n_train - 1)
            return train_trajs[traj_idx, 0, :].unsqueeze(0).to(device), \
                   train_trajs[traj_idx, :, :].unsqueeze(0).to(device), \
                   t_eval.to(device)
        else:
            max_start = T - batch_time
            if max_start <= 0:
                raise ValueError("Trajectory length T must be greater than batch_time")
            start_indices = np.random.randint(0, max_start, size=batch_size)
            traj_indices = np.random.randint(0, n_train, size=batch_size)

            batch_x0 = torch.stack([
                train_trajs[traj_indices[i], start_indices[i], :]
                for i in range(batch_size)
            ]).to(device)

            batch_target = torch.stack([
                train_trajs[traj_indices[i], start_indices[i]:start_indices[i] + batch_time, :]
                for i in range(batch_size)
            ]).to(device)

            batch_t = t_eval[:batch_time].to(device)
            return batch_x0, batch_target, batch_t

    # Initial monitoring
    initial_h_tilde = compute_spectral_entropy(model, state_grid.to(device))
    h_tilde_max = initial_h_tilde
    t_grok = -1
    start_time = time.time()

    final_train_loss = float('nan')
    final_ood_gap = float('nan')
    final_h_tilde = float('nan')
    final_wcv = float('nan')

    # Training Loop
    for step in range(n_steps + 1):
        model.train()
        x0_b, target_b, t_b = get_batch()

        optimizer.zero_grad()
        try:
            pred_b = odeint(model, x0_b, t_b, method='rk4', options={'step_size': step_size})
            pred_b = pred_b.transpose(0, 1)
            loss = F.mse_loss(pred_b, target_b)

            if torch.isnan(loss) or torch.isinf(loss):
                final_train_loss = float('inf')
                break

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            current_loss = loss.item()
        except Exception:
            final_train_loss = float('inf')
            break

        # Periodic logging and dynamic checks
        if step % log_every == 0 or step == n_steps:
            model.eval()
            h_tilde = compute_spectral_entropy(model, state_grid.to(device))
            h_tilde_max = max(h_tilde_max, h_tilde)
            ood_gap = compute_ood_trajectory_gap(model, monitor_ics, monitor_trajs, t_eval, device)
            wcv = compute_within_class_variance(model, train_trajs, device)

            final_train_loss = current_loss
            final_ood_gap = ood_gap
            final_h_tilde = h_tilde
            final_wcv = wcv

            # Check grokking emergence
            if t_grok == -1 and step > 0 and current_loss < 0.05:
                # Fast probe check
                probe_res = evaluate_probe_and_output(
                    model, system, eval_trajs[:5], dt, state_grid, device
                )
                if probe_res['probe_r2'] >= 0.95:
                    t_grok = step

    elapsed = time.time() - start_time

    # Final Comprehensive Evaluation
    if np.isfinite(final_train_loss) and final_train_loss < 1.0:
        eval_metrics = evaluate_probe_and_output(
            model, system, eval_trajs, dt, state_grid, device
        )
    else:
        eval_metrics = {
            'output_r2': 0.0,
            'probe_r2': 0.0,
            'output_coeff_nmse': float('nan'),
            'output_support_f1': 0.0,
            'output_complexity': 0.0,
            'probe_fd_coeff_nmse': float('nan'),
            'probe_fd_support_f1': 0.0,
            'probe_fd_complexity': 0.0,
        }

    # Total weight norm
    total_norm = math.sqrt(sum(p.norm(2).item() ** 2 for p in model.parameters()))

    # Phase Classification
    regime = classify_phase_regime(
        final_train_loss, final_ood_gap,
        eval_metrics['probe_r2'], eval_metrics['probe_fd_coeff_nmse']
    )

    h_drop = h_tilde_max - final_h_tilde if np.isfinite(final_h_tilde) else 0.0

    return {
        'system': system_name,
        'weight_decay': wd,
        'lr': lr,
        'init_scale': init_scale,
        'width': hidden_dim,
        'depth': n_layers,
        'activation': activation,
        'n_train': n_train,
        'batch_time': batch_time,
        'batch_size': batch_size,
        'no_batch': int(no_batch),
        'seed': seed,
        'n_steps': n_steps,
        'final_train_loss': final_train_loss,
        'final_ood_gap': final_ood_gap,
        'initial_h_tilde': initial_h_tilde,
        'final_h_tilde': final_h_tilde,
        'h_tilde_drop': h_drop,
        'final_weight_norm': total_norm,
        'final_wcv': final_wcv,
        't_grok': t_grok,
        'regime': regime,
        'probe_fd_r2': eval_metrics['probe_r2'],
        'probe_fd_coeff_nmse': eval_metrics['probe_fd_coeff_nmse'],
        'probe_fd_support_f1': eval_metrics['probe_fd_support_f1'],
        'probe_fd_complexity': eval_metrics['probe_fd_complexity'],
        'output_r2': eval_metrics['output_r2'],
        'output_coeff_nmse': eval_metrics['output_coeff_nmse'],
        'output_support_f1': eval_metrics['output_support_f1'],
        'output_complexity': eval_metrics['output_complexity'],
        'wall_time_sec': elapsed,
    }


# ----------------------------------------------------------------------------
# Grid Construction and Sweep Orchestration
# ----------------------------------------------------------------------------

def build_parameter_grid(param_sweep: str, base_config: Dict[str, Any],
                         custom_overrides: Optional[Dict[str, List[Any]]] = None) -> List[Dict[str, Any]]:
    """Generate list of configuration dictionaries based on the specified sweep mode."""
    custom = custom_overrides or {}
    configs: List[Dict[str, Any]] = []

    if param_sweep == 'weight_decay':
        wds = custom.get('wds', [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0])
        for wd in wds:
            cfg = base_config.copy()
            cfg['wd'] = float(wd)
            cfg['param_name'] = 'weight_decay'
            cfg['param_val'] = float(wd)
            configs.append(cfg)

    elif param_sweep == 'learning_rate':
        lrs = custom.get('lrs', [1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
        for lr in lrs:
            cfg = base_config.copy()
            cfg['lr'] = float(lr)
            cfg['param_name'] = 'learning_rate'
            cfg['param_val'] = float(lr)
            configs.append(cfg)

    elif param_sweep == 'init_scale':
        scales = custom.get('inits', [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0])
        for scale in scales:
            cfg = base_config.copy()
            cfg['init_scale'] = float(scale)
            cfg['param_name'] = 'init_scale'
            cfg['param_val'] = float(scale)
            configs.append(cfg)

    elif param_sweep == 'width':
        widths = custom.get('widths', [16, 32, 64, 128, 256])
        for w in widths:
            cfg = base_config.copy()
            cfg['hidden_dim'] = int(w)
            cfg['param_name'] = 'width'
            cfg['param_val'] = int(w)
            configs.append(cfg)

    elif param_sweep == 'depth':
        depths = custom.get('depths', [1, 2, 3, 4, 5])
        for d in depths:
            cfg = base_config.copy()
            cfg['n_layers'] = int(d)
            cfg['param_name'] = 'depth'
            cfg['param_val'] = int(d)
            configs.append(cfg)

    elif param_sweep == 'activation':
        acts = custom.get('activations', ['tanh', 'gelu', 'silu', 'relu', 'sin', 'snake'])
        for act in acts:
            cfg = base_config.copy()
            cfg['activation'] = str(act)
            cfg['param_name'] = 'activation'
            cfg['param_val'] = str(act)
            configs.append(cfg)

    elif param_sweep == 'data_size':
        sizes = custom.get('ntrains', [1, 2, 3, 5, 10, 20, 50, 100])
        for n in sizes:
            cfg = base_config.copy()
            cfg['n_train'] = int(n)
            cfg['param_name'] = 'data_size'
            cfg['param_val'] = int(n)
            configs.append(cfg)

    elif param_sweep == 'phase_2d_wd_lr':
        wds = custom.get('wds', [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0])
        lrs = custom.get('lrs', [1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
        for wd in wds:
            for lr in lrs:
                cfg = base_config.copy()
                cfg['wd'] = float(wd)
                cfg['lr'] = float(lr)
                cfg['param_name'] = 'wd_vs_lr'
                cfg['param_val'] = f"{wd}_{lr}"
                configs.append(cfg)

    elif param_sweep == 'phase_2d_wd_init':
        wds = custom.get('wds', [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0])
        scales = custom.get('inits', [0.1, 0.5, 1.0, 2.0, 5.0])
        for wd in wds:
            for s in scales:
                cfg = base_config.copy()
                cfg['wd'] = float(wd)
                cfg['init_scale'] = float(s)
                cfg['param_name'] = 'wd_vs_init'
                cfg['param_val'] = f"{wd}_{s}"
                configs.append(cfg)

    elif param_sweep == 'phase_2d_wd_data':
        wds = custom.get('wds', [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0])
        sizes = custom.get('ntrains', [1, 2, 3, 5, 10, 20, 50])
        for wd in wds:
            for n in sizes:
                cfg = base_config.copy()
                cfg['wd'] = float(wd)
                cfg['n_train'] = int(n)
                cfg['param_name'] = 'wd_vs_data'
                cfg['param_val'] = f"{wd}_{n}"
                configs.append(cfg)

    elif param_sweep == 'all_1d':
        # Chain all 1D sweeps
        for sub_sweep in ['weight_decay', 'learning_rate', 'init_scale', 'width', 'depth', 'activation', 'data_size']:
            configs.extend(build_parameter_grid(sub_sweep, base_config, custom_overrides))

    else:
        # Default single trial using base_config
        cfg = base_config.copy()
        cfg['param_name'] = 'default'
        cfg['param_val'] = 'default'
        configs.append(cfg)

    return configs


# ----------------------------------------------------------------------------
# Main CLI Entry Point
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Continuous Phase Boundary Exploration & Hyperparameter Sensitivity"
    )
    parser.add_argument('--system', type=str, required=True,
                        choices=['lorenz', 'duffing', 'van_der_pol', 'sho'],
                        help="Dynamical system to evaluate")
    parser.add_argument('--param_sweep', type=str, default='weight_decay',
                        choices=[
                            'weight_decay', 'learning_rate', 'init_scale', 'width',
                            'depth', 'activation', 'data_size', 'phase_2d_wd_lr',
                            'phase_2d_wd_init', 'phase_2d_wd_data', 'all_1d', 'single'
                        ],
                        help="Parameter sweep type or phase diagram mode")
    parser.add_argument('--output_csv', type=str, default=None,
                        help="Path to save output phase diagram CSV")
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2],
                        help="Random seeds for statistical averaging")
    parser.add_argument('--n_steps', type=int, default=50000,
                        help="Number of training steps per run")
    parser.add_argument('--log_every', type=int, default=2000,
                        help="Step interval for metric logging and check")
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help="Compute device (cpu, cuda)")
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--results_dir', type=str, default='results/sensitivity')

    # Baseline default hyperparameter anchors
    parser.add_argument('--base_wd', type=float, default=0.1)
    parser.add_argument('--base_lr', type=float, default=1e-3)
    parser.add_argument('--base_init_scale', type=float, default=1.0)
    parser.add_argument('--base_width', type=int, default=64)
    parser.add_argument('--base_depth', type=int, default=3)
    parser.add_argument('--base_activation', type=str, default='tanh')
    parser.add_argument('--base_ntrain', type=int, default=None)
    parser.add_argument('--batch_time', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--no_batch', action='store_true',
                        help="Use full trajectory training (standard for non-chaotic systems)")

    # Custom Grid Overrides (Optional)
    parser.add_argument('--custom_wds', type=float, nargs='+', default=None)
    parser.add_argument('--custom_lrs', type=float, nargs='+', default=None)
    parser.add_argument('--custom_inits', type=float, nargs='+', default=None)
    parser.add_argument('--custom_widths', type=int, nargs='+', default=None)
    parser.add_argument('--custom_depths', type=int, nargs='+', default=None)
    parser.add_argument('--custom_activations', type=str, nargs='+', default=None)
    parser.add_argument('--custom_ntrains', type=int, nargs='+', default=None)

    args = parser.parse_args()

    # Determine default batching / data size per system
    if args.base_ntrain is None:
        args.base_ntrain = 10 if args.system == 'lorenz' else 3

    if args.system != 'lorenz' and not args.no_batch:
        # Non-chaotic systems use full trajectory by default in repo convention
        args.no_batch = True

    # Base configuration dictionary
    base_config = {
        'system_name': args.system,
        'wd': args.base_wd,
        'lr': args.base_lr,
        'init_scale': args.base_init_scale,
        'hidden_dim': args.base_width,
        'n_layers': args.base_depth,
        'activation': args.base_activation,
        'n_train': args.base_ntrain,
        'batch_time': args.batch_time,
        'batch_size': args.batch_size,
        'no_batch': args.no_batch,
        'n_steps': args.n_steps,
        'log_every': args.log_every,
        'device': args.device,
        'data_dir': args.data_dir,
    }

    # Custom overrides
    custom_overrides = {
        'wds': args.custom_wds,
        'lrs': args.custom_lrs,
        'inits': args.custom_inits,
        'widths': args.custom_widths,
        'depths': args.custom_depths,
        'activations': args.custom_activations,
        'ntrains': args.custom_ntrains,
    }
    custom_overrides = {k: v for k, v in custom_overrides.items() if v is not None}

    # Build grid
    grid = build_parameter_grid(args.param_sweep, base_config, custom_overrides)

    print("=" * 80)
    print(f"HYPERPARAMETER SENSITIVITY & PHASE BOUNDARY EXPLORATION")
    print(f"System: {args.system} | Sweep: {args.param_sweep} | Total Grid Points: {len(grid)} | Seeds: {args.seeds}")
    print(f"Device: {args.device} | Total Executions: {len(grid) * len(args.seeds)}")
    print("=" * 80)

    # Prepare output path
    if args.output_csv is None:
        os.makedirs(args.results_dir, exist_ok=True)
        args.output_csv = os.path.join(args.results_dir, f"{args.system}_{args.param_sweep}_phase_diagram.csv")
    else:
        out_dir = os.path.dirname(args.output_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    all_rows: List[Dict[str, Any]] = []

    fieldnames = [
        'system', 'param_name', 'param_val', 'weight_decay', 'lr', 'init_scale',
        'width', 'depth', 'activation', 'n_train', 'batch_time', 'batch_size',
        'no_batch', 'seed', 'n_steps', 'final_train_loss', 'final_ood_gap',
        'initial_h_tilde', 'final_h_tilde', 'h_tilde_drop', 'final_weight_norm',
        'final_wcv', 't_grok', 'regime', 'probe_fd_r2', 'probe_fd_coeff_nmse',
        'probe_fd_support_f1', 'probe_fd_complexity', 'output_r2',
        'output_coeff_nmse', 'output_support_f1', 'output_complexity', 'wall_time_sec'
    ]

    total_runs = len(grid) * len(args.seeds)
    run_idx = 0

    for cfg in grid:
        param_name = cfg.pop('param_name', 'custom')
        param_val = cfg.pop('param_val', 'custom')

        for seed in args.seeds:
            run_idx += 1
            print(f"[{run_idx}/{total_runs}] Running {param_name}={param_val} | seed={seed} | wd={cfg['wd']} | lr={cfg['lr']}...")

            trial_res = run_single_hyperparameter_trial(
                system_name=cfg['system_name'],
                wd=cfg['wd'],
                lr=cfg['lr'],
                init_scale=cfg['init_scale'],
                hidden_dim=cfg['hidden_dim'],
                n_layers=cfg['n_layers'],
                activation=cfg['activation'],
                n_train=cfg['n_train'],
                batch_time=cfg['batch_time'],
                batch_size=cfg['batch_size'],
                no_batch=cfg['no_batch'],
                seed=seed,
                n_steps=cfg['n_steps'],
                log_every=cfg['log_every'],
                device=cfg['device'],
                data_dir=cfg['data_dir'],
            )

            row = {
                'param_name': param_name,
                'param_val': param_val,
                **trial_res
            }
            all_rows.append(row)

            # Print brief summary of run
            print(f"       -> Loss: {row['final_train_loss']:.4e} | Probe NMSE: {row['probe_fd_coeff_nmse']:.4e} | "
                  f"F1: {row['probe_fd_support_f1']:.3f} | Regime: {row['regime']} | Time: {row['wall_time_sec']:.1f}s")

    # Save to CSV
    with open(args.output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("=" * 80)
    print(f"Phase exploration complete! Saved {len(all_rows)} trial records to: {args.output_csv}")
    print("=" * 80)


if __name__ == '__main__':
    main()
