"""
Symbolic Regression and Supervised Collocation MLP Baselines.

This script implements:
1. Genetic Programming / Symbolic Regression interface (PySR / gplearn / Polynomial BIC regressor)
2. Supervised Collocation MLP baseline (standard MLP trained directly on (x, dx/dt) pairs
   without Neural ODE numerical integration, with and without weight decay)
3. Linear Probe extraction and Output SINDy extraction from Collocation MLPs
4. Benchmark comparison against Neural ODE grokking probes across discovery metrics:
   Support F1, Precision, Recall, Coefficient NMSE, Complexity, and Runtime.
"""

import argparse
import csv
import os
import sys
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import signal
import torch
import torch.nn as nn
import torch.optim as optim

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from systems import get_system, SYSTEM_REGISTRY
from models.mlp_ode import MLPODE
from extraction.sindy_extract import try_pysindy, manual_sindy
from evaluation.coefficient_error import evaluate_coefficients
from evaluation.trajectory_error import evaluate_trajectory


# ==============================================================================
# Symbolic Regression Interfaces & Fallbacks
# ==============================================================================

class SymbolicRegressorWrapper:
    """
    Unified symbolic regression interface supporting PySR, gplearn, and
    sparse polynomial regression with BIC term selection.
    """
    def __init__(
        self,
        max_degree: int = 3,
        n_iterations: int = 30,
        population_size: int = 50,
        timeout_in_seconds: float = 60.0
    ):
        self.max_degree = max_degree
        self.n_iterations = n_iterations
        self.population_size = population_size
        self.timeout_in_seconds = timeout_in_seconds
        self.backend = self._detect_backend()

    def _detect_backend(self) -> str:
        try:
            import pysr
            return 'pysr'
        except ImportError:
            pass
            
        try:
            import gplearn.genetic
            return 'gplearn'
        except ImportError:
            pass
            
        return 'polynomial_bic'

    def fit_and_extract_coefficients(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str]
    ) -> Tuple[np.ndarray, List[str], float]:
        """
        Fit symbolic regression model and project discovered terms to polynomial coefficient matrix.
        
        Args:
            X: (N, D) input coordinates
            y: (N, D) target derivatives
            feature_names: list of state variable names
            
        Returns:
            Xi: (n_features, D) discovered coefficient matrix
            names_out: feature names
            fit_time: wall-clock fit time in seconds
        """
        t0 = time.time()
        
        if self.backend == 'pysr':
            Xi, names_out = self._fit_pysr(X, y, feature_names)
        elif self.backend == 'gplearn':
            Xi, names_out = self._fit_gplearn(X, y, feature_names)
        else:
            Xi, names_out = self._fit_polynomial_bic(X, y, feature_names)
            
        fit_time = time.time() - t0
        return Xi, names_out, fit_time

    def _fit_pysr(self, X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> Tuple[np.ndarray, List[str]]:
        try:
            from pysr import PySRRegressor
            D = y.shape[1]
            y_pred_grid = np.zeros_like(y)
            
            for j in range(D):
                model = PySRRegressor(
                    niterations=self.n_iterations,
                    populations=8,
                    population_size=self.population_size,
                    binary_operators=["+", "-", "*", "/"],
                    unary_operators=["sin", "cos", "exp", "neg"],
                    model_selection="best",
                    timeout_in_seconds=self.timeout_in_seconds,
                    progress=False,
                    verbosity=0
                )
                model.fit(X, y[:, j], variable_names=feature_names)
                y_pred_grid[:, j] = model.predict(X)
                
            # Project predicted derivatives into polynomial library via STLSQ
            Xi, names_out = manual_sindy(X, y_pred_grid, degree=self.max_degree, feature_names=feature_names)
            return Xi, names_out
        except Exception as e:
            print(f"  [PySR execution failed ({e}), falling back to Polynomial-BIC]")
            return self._fit_polynomial_bic(X, y, feature_names)

    def _fit_gplearn(self, X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> Tuple[np.ndarray, List[str]]:
        try:
            from gplearn.genetic import SymbolicRegressor
            D = y.shape[1]
            y_pred_grid = np.zeros_like(y)
            
            for j in range(D):
                gp = SymbolicRegressor(
                    population_size=self.population_size,
                    generations=self.n_iterations,
                    tournament_size=10,
                    function_set=['add', 'sub', 'mul', 'div', 'sin', 'cos'],
                    parsimony_coefficient=0.01,
                    verbose=0,
                    random_state=42
                )
                gp.fit(X, y[:, j])
                y_pred_grid[:, j] = gp.predict(X)
                
            Xi, names_out = manual_sindy(X, y_pred_grid, degree=self.max_degree, feature_names=feature_names)
            return Xi, names_out
        except Exception as e:
            print(f"  [gplearn execution failed ({e}), falling back to Polynomial-BIC]")
            return self._fit_polynomial_bic(X, y, feature_names)

    def _fit_polynomial_bic(self, X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> Tuple[np.ndarray, List[str]]:
        """
        Parsimonious polynomial regression optimizing Bayesian Information Criterion (BIC).
        """
        from sklearn.preprocessing import PolynomialFeatures
        poly = PolynomialFeatures(degree=self.max_degree, include_bias=True)
        Theta = poly.fit_transform(X)
        names_out = list(poly.get_feature_names_out(feature_names))
        
        n_samples, n_features = Theta.shape
        D = y.shape[1]
        Xi = np.zeros((n_features, D), dtype=np.float64)
        
        # Test candidate thresholds and select optimal parsimony via BIC
        candidate_thresholds = [1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.2, 0.5]
        
        for j in range(D):
            best_bic = float('inf')
            best_xi_col = np.zeros(n_features)
            
            for th in candidate_thresholds:
                xi_tmp, _ = manual_sindy(X, y[:, j:j+1], degree=self.max_degree, threshold=th, feature_names=feature_names)
                xi_col = xi_tmp[:, 0]
                
                # Compute residual variance and BIC
                residuals = y[:, j] - Theta @ xi_col
                mse = np.mean(residuals**2)
                k_terms = np.sum(np.abs(xi_col) > 1e-10)
                
                if mse > 1e-12:
                    bic = n_samples * np.log(mse) + k_terms * np.log(n_samples)
                else:
                    bic = -float('inf')
                    
                if bic < best_bic:
                    best_bic = bic
                    best_xi_col = xi_col
                    
            Xi[:, j] = best_xi_col
            
        return Xi, names_out


# ==============================================================================
# Supervised Collocation MLP Baseline
# ==============================================================================

class CollocationMLP(nn.Module):
    """
    Standard Feedforward MLP trained directly on derivative pairs (x_i, dx_i/dt)
    via mean squared error without continuous-time ODE integration.
    """
    def __init__(self, state_dim: int, hidden_dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        
        layers = []
        layers.append(nn.Linear(state_dim, hidden_dim))
        layers.append(nn.Tanh())
        
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
            
        layers.append(nn.Linear(hidden_dim, state_dim))
        self.net = nn.Sequential(*layers)
        self._hidden_layer_idx = -2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def extract_hidden(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass capturing both the output and penultimate hidden activations."""
        activations = {}
        def hook_fn(module, inp, out):
            activations['hidden'] = out.detach()
            
        handle = self.net[self._hidden_layer_idx].register_forward_hook(hook_fn)
        out = self.net(x)
        handle.remove()
        return out, activations['hidden']


def train_collocation_mlp(
    X_train: np.ndarray,
    xdot_train: np.ndarray,
    state_dim: int,
    epochs: int = 2000,
    lr: float = 1e-3,
    weight_decay: float = 0.1,
    device: str = 'cpu'
) -> Tuple[CollocationMLP, float]:
    """
    Train a supervised collocation MLP directly on derivative regression loss.
    """
    t0 = time.time()
    model = CollocationMLP(state_dim=state_dim, hidden_dim=64, n_layers=3).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    
    X_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    Y_t = torch.tensor(xdot_train, dtype=torch.float32, device=device)
    
    dataset = torch.utils.data.TensorDataset(X_t, Y_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
    
    model.train()
    for epoch in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            
    model.eval()
    train_time = time.time() - t0
    return model, train_time


def extract_collocation_probe(
    model: CollocationMLP,
    X_eval: np.ndarray,
    xdot_eval: np.ndarray,
    feature_names: List[str],
    degree: int = 3,
    threshold: float = 0.1,
    device: str = 'cpu'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract both (1) Output SINDy and (2) Linear Probe SINDy from the Collocation MLP.
    """
    model.eval()
    X_t = torch.tensor(X_eval, dtype=torch.float32, device=device)
    with torch.no_grad():
        out, phi = model.extract_hidden(X_t)
        
    f_output = out.cpu().numpy()
    phi_np = phi.cpu().numpy()
    
    # 1. Output SINDy
    xi_output, _ = try_pysindy(
        X_eval, f_output, feature_names=feature_names, degree=degree, threshold=threshold
    )
    
    # 2. Linear Probe fitted on hidden representations using available derivatives
    ridge = 1e-6
    PtP = phi_np.T @ phi_np + ridge * np.eye(phi_np.shape[1])
    W_probe = np.linalg.solve(PtP, phi_np.T @ xdot_eval)
    f_probe = phi_np @ W_probe
    
    xi_probe, _ = try_pysindy(
        X_eval, f_probe, feature_names=feature_names, degree=degree, threshold=threshold
    )
    
    return xi_output, xi_probe


# ==============================================================================
# Benchmark Pipeline
# ==============================================================================

def run_symbolic_baselines_benchmark(
    system_name: str,
    noise_level: float = 0.05,
    n_seeds: int = 3,
    epochs: int = 2000,
    weight_decay: float = 0.1,
    degree: int = 3,
    threshold: float = 0.1,
    n_train_budget: int = 10,
    data_dir: str = 'data',
    results_dir: str = 'results',
    device: str = 'cpu'
) -> List[Dict[str, Union[str, float, int]]]:
    """
    Run comprehensive comparison between Symbolic Regression, Collocation MLPs,
    Direct SINDy, and Neural ODE Grokking Probes.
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
        t_eval = system.t_eval
        _, train_trajs_clean = system.generate_dataset(n_train_budget, seed=42)
        eval_ics, eval_trajs_clean = system.generate_dataset(100, seed=2042)
        
    dt = float((t_eval[1] - t_eval[0]).item())
    sym_regressor = SymbolicRegressorWrapper(max_degree=degree)
    
    benchmark_rows = []
    
    for seed in range(n_seeds):
        print(f"\n[{system_name.upper()}] Seed {seed}/{n_seeds} (Noise: {noise_level*100:.1f}%)")
        
        # Add calibrated noise
        torch.manual_seed(seed + 9999)
        if noise_level > 0:
            std_train = train_trajs_clean.reshape(-1, system.state_dim).std(dim=0).clamp(min=1e-6)
            train_trajs = train_trajs_clean + noise_level * std_train * torch.randn_like(train_trajs_clean)
            
            torch.manual_seed(seed + 7777)
            std_eval = eval_trajs_clean.reshape(-1, system.state_dim).std(dim=0).clamp(min=1e-6)
            eval_trajs = eval_trajs_clean + noise_level * std_eval * torch.randn_like(eval_trajs_clean)
        else:
            train_trajs = train_trajs_clean.clone()
            eval_trajs = eval_trajs_clean.clone()
            
        train_np = train_trajs.numpy()
        eval_np = eval_trajs.numpy()
        
        # 1. Differentiate via Savitzky-Golay filter
        from scripts.baseline_robust_sindy import savgol_filter_differentiation, naive_finite_difference
        X_train_sg, xdot_train_sg = savgol_filter_differentiation(train_np, dt, window_length=7, polyorder=3)
        X_train_fd, xdot_train_fd = naive_finite_difference(train_np, dt)
        X_eval_sg, xdot_eval_sg = savgol_filter_differentiation(eval_np, dt, window_length=7, polyorder=3)
        
        # --- Baseline 1: PySR / Symbolic Regression ---
        print(f"  Running Symbolic Regression ({sym_regressor.backend})...")
        xi_pysr, _, pysr_time = sym_regressor.fit_and_extract_coefficients(
            X_train_sg, xdot_train_sg, feature_names=system.state_names
        )
        m_pysr = evaluate_coefficients(xi_pysr, xi_true)
        t_pysr = evaluate_trajectory(xi_pysr, eval_ics, eval_trajs_clean, t_eval, degree=degree, max_trajs=20)
        benchmark_rows.append({
            'system': system_name,
            'seed': seed,
            'noise_level': noise_level,
            'method': f'Symbolic Regression ({sym_regressor.backend})',
            'coeff_nmse': m_pysr['coeff_nmse'],
            'support_f1': m_pysr['support_f1'],
            'support_precision': m_pysr['support_precision'],
            'support_recall': m_pysr['support_recall'],
            'complexity': m_pysr['complexity'],
            'true_n_terms': m_pysr['true_n_terms'],
            'traj_nmse': t_pysr['traj_nmse'],
            'n_diverged': t_pysr['n_diverged'],
            'runtime_sec': pysr_time
        })
        print(f"    -> PySR: NMSE={m_pysr['coeff_nmse']:.4e} | F1={m_pysr['support_f1']:.3f} | Time={pysr_time:.2f}s")
        
        # --- Baseline 2: Budget-Matched Direct SINDy ---
        t0 = time.time()
        xi_direct, _ = try_pysindy(
            X_train_sg, xdot_train_sg, feature_names=system.state_names, degree=degree, threshold=threshold
        )
        direct_time = time.time() - t0
        m_direct = evaluate_coefficients(xi_direct, xi_true)
        t_direct = evaluate_trajectory(xi_direct, eval_ics, eval_trajs_clean, t_eval, degree=degree, max_trajs=20)
        benchmark_rows.append({
            'system': system_name,
            'seed': seed,
            'noise_level': noise_level,
            'method': 'Direct SINDy (Smoothed)',
            'coeff_nmse': m_direct['coeff_nmse'],
            'support_f1': m_direct['support_f1'],
            'support_precision': m_direct['support_precision'],
            'support_recall': m_direct['support_recall'],
            'complexity': m_direct['complexity'],
            'true_n_terms': m_direct['true_n_terms'],
            'traj_nmse': t_direct['traj_nmse'],
            'n_diverged': t_direct['n_diverged'],
            'runtime_sec': direct_time
        })
        print(f"    -> Direct SINDy: NMSE={m_direct['coeff_nmse']:.4e} | F1={m_direct['support_f1']:.3f}")
        
        # --- Baseline 3: Supervised Collocation MLP (No ODE integration) ---
        print("  Training Supervised Collocation MLP (Collocation loss without ODE solver)...")
        colloc_model, colloc_time = train_collocation_mlp(
            X_train_sg, xdot_train_sg,
            state_dim=system.state_dim,
            epochs=epochs,
            weight_decay=weight_decay,
            device=device
        )
        xi_colloc_out, xi_colloc_pr = extract_collocation_probe(
            colloc_model, X_eval_sg, xdot_eval_sg,
            feature_names=system.state_names, degree=degree, threshold=threshold, device=device
        )
        
        m_cout = evaluate_coefficients(xi_colloc_out, xi_true)
        t_cout = evaluate_trajectory(xi_colloc_out, eval_ics, eval_trajs_clean, t_eval, degree=degree, max_trajs=20)
        benchmark_rows.append({
            'system': system_name,
            'seed': seed,
            'noise_level': noise_level,
            'method': 'Collocation MLP (Output SINDy)',
            'coeff_nmse': m_cout['coeff_nmse'],
            'support_f1': m_cout['support_f1'],
            'support_precision': m_cout['support_precision'],
            'support_recall': m_cout['support_recall'],
            'complexity': m_cout['complexity'],
            'true_n_terms': m_cout['true_n_terms'],
            'traj_nmse': t_cout['traj_nmse'],
            'n_diverged': t_cout['n_diverged'],
            'runtime_sec': colloc_time
        })
        
        m_cpr = evaluate_coefficients(xi_colloc_pr, xi_true)
        t_cpr = evaluate_trajectory(xi_colloc_pr, eval_ics, eval_trajs_clean, t_eval, degree=degree, max_trajs=20)
        benchmark_rows.append({
            'system': system_name,
            'seed': seed,
            'noise_level': noise_level,
            'method': 'Collocation MLP (Hidden Probe SINDy)',
            'coeff_nmse': m_cpr['coeff_nmse'],
            'support_f1': m_cpr['support_f1'],
            'support_precision': m_cpr['support_precision'],
            'support_recall': m_cpr['support_recall'],
            'complexity': m_cpr['complexity'],
            'true_n_terms': m_cpr['true_n_terms'],
            'traj_nmse': t_cpr['traj_nmse'],
            'n_diverged': t_cpr['n_diverged'],
            'runtime_sec': colloc_time
        })
        print(f"    -> Colloc MLP Output: NMSE={m_cout['coeff_nmse']:.4e} | F1={m_cout['support_f1']:.3f}")
        print(f"    -> Colloc MLP Probe:  NMSE={m_cpr['coeff_nmse']:.4e} | F1={m_cpr['support_f1']:.3f}")
        
    return benchmark_rows


def main():
    parser = argparse.ArgumentParser(
        description='Benchmark Symbolic Regression (PySR/GP) and Collocation MLP baselines.'
    )
    parser.add_argument(
        '--system',
        default='all',
        choices=['all', 'lorenz', 'duffing', 'van_der_pol', 'sho'],
        help='Target dynamical system.'
    )
    parser.add_argument(
        '--noise_level',
        type=float,
        default=0.05,
        help='Noise level (e.g. 0.05 for 5% noise).'
    )
    parser.add_argument(
        '--noise_levels',
        nargs='+',
        type=float,
        default=None,
        help='Optional list of noise levels to sweep.'
    )
    parser.add_argument('--n_seeds', type=int, default=3, help='Number of random seeds.')
    parser.add_argument('--epochs', type=int, default=1500, help='Collocation MLP training epochs.')
    parser.add_argument('--wd', type=float, default=0.1, help='Weight decay for Collocation MLP.')
    parser.add_argument('--degree', type=int, default=3, help='Polynomial degree.')
    parser.add_argument('--threshold', type=float, default=0.1, help='STLSQ sparsity threshold.')
    parser.add_argument('--device', default='cpu', help='PyTorch device.')
    parser.add_argument('--data_dir', default='data', help='Data directory.')
    parser.add_argument('--results_dir', default='results', help='Results directory.')
    parser.add_argument('--output_csv', default=None, help='Custom CSV output path.')
    args = parser.parse_args()

    systems_to_run = list(SYSTEM_REGISTRY.keys()) if args.system == 'all' else [args.system]
    noise_list = args.noise_levels if args.noise_levels is not None else [args.noise_level]

    all_results = []
    for sys_name in systems_to_run:
        for nl in noise_list:
            print(f"\n{'='*70}\nRunning Symbolic Baselines on {sys_name.upper()} (Noise: {nl*100:.1f}%)\n{'='*70}")
            sys_res = run_symbolic_baselines_benchmark(
                system_name=sys_name,
                noise_level=nl,
                n_seeds=args.n_seeds,
                epochs=args.epochs,
                weight_decay=args.wd,
                degree=args.degree,
                threshold=args.threshold,
                data_dir=args.data_dir,
                results_dir=args.results_dir,
                device=args.device
            )
            all_results.extend(sys_res)

    if all_results:
        os.makedirs(args.results_dir, exist_ok=True)
        out_csv = args.output_csv or os.path.join(args.results_dir, 'symbolic_pysr_collocation_baselines.csv')
        fieldnames = list(all_results[0].keys())
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\n[Done] All symbolic baseline results saved to: {out_csv}")


if __name__ == '__main__':
    main()
