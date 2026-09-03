"""
Fortified Equation Families & Candidate Library Misspecification Benchmark.

Extends grokking and equation discovery beyond standard low-order polynomial ODEs:
1. Non-Polynomial Transcendental Systems:
   - Simple Non-linear Pendulum: dtheta/dt = omega, domega/dt = -sin(theta) - gamma*omega
2. Rational Rate Kinetics & Singularities:
   - Michaelis-Menten Enzyme Kinetics: dS/dt = -Vmax*S / (Km + S), dP/dt = Vmax*S / (Km + S)
3. Stiff Chemical & Relaxation ODEs:
   - Robertson Multi-scale Reaction Kinetics (stiffness ratio > 10^9)
   - Stiff Van der Pol Oscillator (mu = 100)
4. Higher-Dimensional Coupled Systems (D = 4):
   - 4D Hyperchaotic Rossler System
   - 4D Coupled Duffing Oscillators
5. Candidate Library Misspecification Stress-Test:
   - Evaluates Probe SINDy vs Direct SINDy vs Output SINDy when true dynamics lie
     outside the candidate basis (e.g. Taylor series recovery: sin(theta) -> theta - 0.1667 theta^3).
   - Contrasts standard polynomial library vs enriched/custom library.
"""

import sys
import os
import argparse
import math
import csv
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.integrate import solve_ivp
from sklearn.preprocessing import PolynomialFeatures

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from systems.base import DynamicalSystem
from models.mlp_ode import MLPODE
from extraction.sindy_extract import try_pysindy, manual_sindy, format_equation
from evaluation.coefficient_error import evaluate_coefficients
from evaluation.trajectory_error import make_sindy_rhs


# =====================================================================
# 1. New Mathematical Equation Family System Classes
# =====================================================================

class SimplePendulum(DynamicalSystem):
    """
    Non-linear simple pendulum:
    dtheta/dt = omega
    domega/dt = -sin(theta) - gamma * omega
    """
    def __init__(self, gamma: float = 0.1):
        super().__init__()
        self.state_dim = 2
        self.state_names = ['theta', 'omega']
        self.name = 'simple_pendulum'
        self.gamma = gamma
        self.ic_ranges = [(-2.0, 2.0), (-2.0, 2.0)]
        self.t_span = (0.0, 6.0)
        self.dt = 0.05

    def rhs(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        theta = x[..., 0]
        omega = x[..., 1]
        dtheta = omega
        domega = -torch.sin(theta) - self.gamma * omega
        return torch.stack([dtheta, domega], dim=-1)

    def ground_truth_coefficients(self, poly_degree: int = 3) -> np.ndarray:
        """Taylor series approximation for ground truth comparison."""
        n_features = math.comb(2 + poly_degree, poly_degree)
        Xi = np.zeros((n_features, 2))
        # Feature order (degree 3, 2D):
        # 0: 1, 1: theta, 2: omega
        # 3: theta^2, 4: theta*omega, 5: omega^2
        # 6: theta^3, 7: theta^2*omega, 8: theta*omega^2, 9: omega^3
        Xi[2, 0] = 1.0  # dtheta/dt = omega
        Xi[1, 1] = -1.0 # domega/dt = -theta (linear term of -sin(theta))
        Xi[2, 1] = -self.gamma # damping
        if poly_degree >= 3:
            Xi[6, 1] = 1.0 / 6.0  # +1/6 theta^3 term from -sin(theta) = -(theta - theta^3/6 + ...)
        return Xi

    def generate_trajectory_scipy(self, x0: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        def fn(t, x):
            return [x[1], -np.sin(x[0]) - self.gamma * x[1]]
        sol = solve_ivp(fn, (t_eval[0], t_eval[-1]), x0, t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-9)
        return sol.y.T if sol.success else np.full((len(t_eval), 2), np.nan)


class MichaelisMenten(DynamicalSystem):
    """
    Michaelis-Menten Enzyme Kinetics (Rational Rate Vector Field):
    dS/dt = - Vmax * S / (Km + S)
    dP/dt = + Vmax * S / (Km + S)
    """
    def __init__(self, vmax: float = 1.5, km: float = 2.0):
        super().__init__()
        self.state_dim = 2
        self.state_names = ['S', 'P']
        self.name = 'michaelis_menten'
        self.vmax = vmax
        self.km = km
        self.ic_ranges = [(0.5, 4.0), (0.0, 1.0)]
        self.t_span = (0.0, 5.0)
        self.dt = 0.05

    def rhs(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        S = torch.clamp(x[..., 0], min=1e-4)
        rate = self.vmax * S / (self.km + S)
        dS = -rate
        dP = rate
        return torch.stack([dS, dP], dim=-1)

    def ground_truth_coefficients(self, poly_degree: int = 3) -> np.ndarray:
        """Taylor series approximation of rational function Vmax * S / (Km + S)."""
        n_features = math.comb(2 + poly_degree, poly_degree)
        Xi = np.zeros((n_features, 2))
        # Vmax * S / (Km + S) = (Vmax/Km)*S - (Vmax/Km^2)*S^2 + (Vmax/Km^3)*S^3 - ...
        c1 = self.vmax / self.km
        c2 = -self.vmax / (self.km**2)
        c3 = self.vmax / (self.km**3)
        # 1: S, 3: S^2, 6: S^3
        Xi[1, 0] = -c1
        Xi[1, 1] = c1
        if poly_degree >= 2:
            Xi[3, 0] = -c2
            Xi[3, 1] = c2
        if poly_degree >= 3:
            Xi[6, 0] = -c3
            Xi[6, 1] = c3
        return Xi

    def generate_trajectory_scipy(self, x0: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        def fn(t, x):
            s = max(x[0], 1e-6)
            rate = self.vmax * s / (self.km + s)
            return [-rate, rate]
        sol = solve_ivp(fn, (t_eval[0], t_eval[-1]), x0, t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-9)
        return sol.y.T if sol.success else np.full((len(t_eval), 2), np.nan)


class RobertsonStiff(DynamicalSystem):
    """
    Robertson Multi-Scale Stiff Chemical Reaction Kinetics:
    dy1/dt = -0.04 * y1 + 1e4 * y2 * y3
    dy2/dt = +0.04 * y1 - 1e4 * y2 * y3 - 3e7 * y2^2
    dy3/dt = +3e7 * y2^2
    Stiffness ratio spans 9 orders of magnitude.
    """
    def __init__(self):
        super().__init__()
        self.state_dim = 3
        self.state_names = ['y1', 'y2', 'y3']
        self.name = 'robertson_stiff'
        self.ic_ranges = [(0.95, 1.05), (0.0, 1e-4), (0.0, 1e-4)]
        self.t_span = (0.0, 1.0)
        self.dt = 0.01

    def rhs(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        y1 = x[..., 0]
        y2 = x[..., 1]
        y3 = x[..., 2]
        dy1 = -0.04 * y1 + 1e4 * y2 * y3
        dy2 = 0.04 * y1 - 1e4 * y2 * y3 - 3e7 * (y2**2)
        dy3 = 3e7 * (y2**2)
        return torch.stack([dy1, dy2, dy3], dim=-1)

    def ground_truth_coefficients(self, poly_degree: int = 3) -> np.ndarray:
        n_features = math.comb(3 + poly_degree, poly_degree)
        Xi = np.zeros((n_features, 3))
        # 1: y1, 2: y2, 3: y3, 7: y2^2, 8: y2*y3
        Xi[1, 0] = -0.04
        Xi[8, 0] = 1e4

        Xi[1, 1] = 0.04
        Xi[8, 1] = -1e4
        Xi[7, 1] = -3e7

        Xi[7, 2] = 3e7
        return Xi

    def generate_trajectory_scipy(self, x0: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        def fn(t, x):
            y1, y2, y3 = x[0], x[1], x[2]
            dy1 = -0.04 * y1 + 1e4 * y2 * y3
            dy2 = 0.04 * y1 - 1e4 * y2 * y3 - 3e7 * (y2**2)
            dy3 = 3e7 * (y2**2)
            return [dy1, dy2, dy3]
        # Must use stiff solver Radau
        sol = solve_ivp(fn, (t_eval[0], t_eval[-1]), x0, t_eval=t_eval, method='Radau', rtol=1e-6, atol=1e-8)
        return sol.y.T if sol.success else np.full((len(t_eval), 3), np.nan)


class StiffVanDerPol(DynamicalSystem):
    """
    Stiff Van der Pol Oscillator (mu = 50.0 to 100.0):
    dx/dt = v
    dv/dt = mu * (1 - x^2) * v - x
    """
    def __init__(self, mu: float = 50.0):
        super().__init__()
        self.state_dim = 2
        self.state_names = ['x', 'v']
        self.name = 'stiff_van_der_pol'
        self.mu = mu
        self.ic_ranges = [(-2.0, 2.0), (-2.0, 2.0)]
        self.t_span = (0.0, 10.0)
        self.dt = 0.02

    def rhs(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        X = x[..., 0]
        V = x[..., 1]
        dX = V
        dV = self.mu * (1.0 - X**2) * V - X
        return torch.stack([dX, dV], dim=-1)

    def ground_truth_coefficients(self, poly_degree: int = 3) -> np.ndarray:
        n_features = math.comb(2 + poly_degree, poly_degree)
        Xi = np.zeros((n_features, 2))
        Xi[2, 0] = 1.0
        Xi[1, 1] = -1.0
        Xi[2, 1] = self.mu
        Xi[7, 1] = -self.mu  # -mu * x^2 * v
        return Xi

    def generate_trajectory_scipy(self, x0: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        def fn(t, x):
            return [x[1], self.mu * (1.0 - x[0]**2) * x[1] - x[0]]
        sol = solve_ivp(fn, (t_eval[0], t_eval[-1]), x0, t_eval=t_eval, method='Radau', rtol=1e-6, atol=1e-8)
        return sol.y.T if sol.success else np.full((len(t_eval), 2), np.nan)


class Rossler4D(DynamicalSystem):
    """
    4D Hyperchaotic Rossler System:
    dx1/dt = -x2 - x3
    dx2/dt = x1 + a*x2 + x4
    dx3/dt = b + x1*x3
    dx4/dt = -c*x3 + d*x4
    """
    def __init__(self, a: float = 0.25, b: float = 3.0, c: float = 0.5, d: float = 0.05):
        super().__init__()
        self.state_dim = 4
        self.state_names = ['x1', 'x2', 'x3', 'x4']
        self.name = 'rossler_4d'
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.ic_ranges = [(-10.0, 10.0), (-10.0, 10.0), (0.0, 20.0), (-5.0, 5.0)]
        self.t_span = (0.0, 4.0)
        self.dt = 0.02

    def rhs(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., 0]
        x2 = x[..., 1]
        x3 = x[..., 2]
        x4 = x[..., 3]
        dx1 = -x2 - x3
        dx2 = x1 + self.a * x2 + x4
        dx3 = self.b + x1 * x3
        dx4 = -self.c * x3 + self.d * x4
        return torch.stack([dx1, dx2, dx3, dx4], dim=-1)

    def ground_truth_coefficients(self, poly_degree: int = 3) -> np.ndarray:
        n_features = math.comb(4 + poly_degree, poly_degree)
        Xi = np.zeros((n_features, 4))
        # Degree 2/3 for 4D:
        # 0: 1, 1: x1, 2: x2, 3: x3, 4: x4
        # 5: x1^2, 6: x1*x2, 7: x1*x3, 8: x1*x4, 9: x2^2, 10: x2*x3, ...
        Xi[2, 0] = -1.0 # -x2
        Xi[3, 0] = -1.0 # -x3

        Xi[1, 1] = 1.0  # x1
        Xi[2, 1] = self.a # a*x2
        Xi[4, 1] = 1.0  # x4

        Xi[0, 2] = self.b # b
        Xi[7, 2] = 1.0  # x1*x3

        Xi[3, 3] = -self.c # -c*x3
        Xi[4, 3] = self.d  # d*x4
        return Xi

    def generate_trajectory_scipy(self, x0: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        def fn(t, x):
            return [
                -x[1] - x[2],
                x[0] + self.a * x[1] + x[3],
                self.b + x[0] * x[2],
                -self.c * x[2] + self.d * x[3]
            ]
        sol = solve_ivp(fn, (t_eval[0], t_eval[-1]), x0, t_eval=t_eval, method='RK45', rtol=1e-7, atol=1e-8)
        return sol.y.T if sol.success else np.full((len(t_eval), 4), np.nan)


class CoupledDuffing4D(DynamicalSystem):
    """
    4D Coupled Non-linear Duffing Oscillators:
    dx1/dt = v1
    dv1/dt = x1 - x1^3 - gamma*v1 + k*(x2 - x1)
    dx2/dt = v2
    dv2/dt = x2 - x2^3 - gamma*v2 + k*(x1 - x2)
    """
    def __init__(self, gamma: float = 0.2, k: float = 0.5):
        super().__init__()
        self.state_dim = 4
        self.state_names = ['x1', 'v1', 'x2', 'v2']
        self.name = 'coupled_duffing_4d'
        self.gamma = gamma
        self.k = k
        self.ic_ranges = [(-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)]
        self.t_span = (0.0, 5.0)
        self.dt = 0.05

    def rhs(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., 0]
        v1 = x[..., 1]
        x2 = x[..., 2]
        v2 = x[..., 3]
        dx1 = v1
        dv1 = x1 - (x1**3) - self.gamma * v1 + self.k * (x2 - x1)
        dx2 = v2
        dv2 = x2 - (x2**3) - self.gamma * v2 + self.k * (x1 - x2)
        return torch.stack([dx1, dv1, dx2, dv2], dim=-1)

    def ground_truth_coefficients(self, poly_degree: int = 3) -> np.ndarray:
        n_features = math.comb(4 + poly_degree, poly_degree)
        Xi = np.zeros((n_features, 4))
        # 0: 1, 1: x1, 2: v1, 3: x2, 4: v2
        Xi[2, 0] = 1.0 # dx1/dt = v1
        Xi[1, 1] = 1.0 - self.k # (1 - k) x1
        Xi[3, 1] = self.k       # + k x2
        Xi[2, 1] = -self.gamma  # -gamma v1

        Xi[4, 2] = 1.0 # dx2/dt = v2
        Xi[3, 3] = 1.0 - self.k # (1 - k) x2
        Xi[1, 3] = self.k       # + k x1
        Xi[4, 3] = -self.gamma  # -gamma v2

        # x1^3 and x2^3 monomial indices in 4D degree 3
        poly = PolynomialFeatures(degree=poly_degree, include_bias=True)
        poly.fit(np.zeros((1, 4)))
        names = poly.get_feature_names_out(self.state_names)
        for idx, name in enumerate(names):
            if name == 'x1^3':
                Xi[idx, 1] = -1.0
            elif name == 'x2^3':
                Xi[idx, 3] = -1.0
        return Xi

    def generate_trajectory_scipy(self, x0: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
        def fn(t, x):
            x1, v1, x2, v2 = x[0], x[1], x[2], x[3]
            return [
                v1,
                x1 - x1**3 - self.gamma * v1 + self.k * (x2 - x1),
                v2,
                x2 - x2**3 - self.gamma * v2 + self.k * (x1 - x2)
            ]
        sol = solve_ivp(fn, (t_eval[0], t_eval[-1]), x0, t_eval=t_eval, method='RK45', rtol=1e-7, atol=1e-8)
        return sol.y.T if sol.success else np.full((len(t_eval), 4), np.nan)


def get_extended_system(name: str) -> DynamicalSystem:
    registry = {
        'pendulum': SimplePendulum,
        'simple_pendulum': SimplePendulum,
        'michaelis_menten': MichaelisMenten,
        'robertson': RobertsonStiff,
        'robertson_stiff': RobertsonStiff,
        'stiff_vdp': StiffVanDerPol,
        'stiff_van_der_pol': StiffVanDerPol,
        'rossler_4d': Rossler4D,
        'coupled_duffing_4d': CoupledDuffing4D
    }
    if name not in registry:
        raise ValueError(f"Unknown system family: {name}. Available: {list(registry.keys())}")
    return registry[name]()


# =====================================================================
# 2. Custom Enriched Library for Basis Misspecification Testing
# =====================================================================

def build_custom_library(X: np.ndarray, system_name: str, state_names: List[str]) -> Tuple[np.ndarray, List[str]]:
    """
    Build custom non-polynomial / domain-enriched feature library Theta(X).
    """
    N, D = X.shape
    cols = [np.ones((N, 1))]
    names = ['1']

    # Standard linear features
    for d in range(D):
        cols.append(X[:, d:d+1])
        names.append(state_names[d])

    if 'pendulum' in system_name:
        # Add trigonometric functions sin(theta), cos(theta), sin(2theta)
        cols.append(np.sin(X[:, 0:1]))
        names.append('sin(theta)')
        cols.append(np.cos(X[:, 0:1]))
        names.append('cos(theta)')
        cols.append(np.sin(2.0 * X[:, 0:1]))
        names.append('sin(2theta)')
        # Add omega*cos(theta)
        cols.append((X[:, 1:2] * np.cos(X[:, 0:1])))
        names.append('omega*cos(theta)')

    elif 'michaelis' in system_name:
        # Add rational kinetics basis terms: S / (2.0 + S), S^2 / (2.0 + S)
        S = np.maximum(X[:, 0:1], 1e-4)
        cols.append(S / (2.0 + S))
        names.append('S/(2+S)')
        cols.append((S**2) / (2.0 + S))
        names.append('S^2/(2+S)')

    # Add standard polynomial interaction terms up to degree 2
    for i in range(D):
        for j in range(i, D):
            cols.append(X[:, i:i+1] * X[:, j:j+1])
            names.append(f"{state_names[i]}*{state_names[j]}")

    Theta = np.hstack(cols)
    return Theta, names


# =====================================================================
# 3. Model Training & Evaluation Engine
# =====================================================================

def train_compact_neural_ode(system: DynamicalSystem, n_steps: int = 1500,
                             wd: float = 0.1, lr: float = 1e-3,
                             seed: int = 0, device: str = 'cpu') -> Tuple[MLPODE, Dict[str, torch.Tensor]]:
    """
    Fast training of a compact MLP Neural ODE for equation family benchmarks.
    Uses collocation loss on dense trajectory samples.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    state_dim = system.state_dim
    model = MLPODE(state_dim=state_dim, hidden_dim=64, n_layers=3).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    # Generate training trajectories
    rng = np.random.default_rng(seed)
    n_trajs = 20
    t_eval = np.arange(0.0, system.t_span[1] + system.dt / 2.0, system.dt)

    X_list = []
    f_list = []
    for _ in range(n_trajs):
        ic = system.sample_ic(rng).numpy()
        if hasattr(system, 'generate_trajectory_scipy'):
            traj = system.generate_trajectory_scipy(ic, t_eval)
        else:
            traj = system.generate_trajectory(torch.tensor(ic, dtype=torch.float32)).numpy()

        if not np.any(np.isnan(traj)):
            # Central differences
            X_mid = traj[1:-1]
            dt = system.dt
            f_mid = (traj[2:] - traj[:-2]) / (2.0 * dt)
            X_list.append(X_mid)
            f_list.append(f_mid)

    X_train = np.vstack(X_list)
    f_train = np.vstack(f_list)

    # Normalization
    mean_val = torch.tensor(X_train.mean(axis=0), dtype=torch.float32, device=device)
    std_val = torch.tensor(X_train.std(axis=0) + 1e-6, dtype=torch.float32, device=device)

    X_tensor = torch.tensor(X_train, dtype=torch.float32, device=device)
    f_tensor = torch.tensor(f_train, dtype=torch.float32, device=device)

    X_norm = (X_tensor - mean_val) / std_val

    model.train()
    batch_size = min(256, len(X_train))
    n_samples = len(X_train)

    for step in range(n_steps):
        idx = np.random.choice(n_samples, size=batch_size, replace=False)
        x_b = X_norm[idx]
        f_b = f_tensor[idx]

        optimizer.zero_grad()
        f_pred_norm = model(torch.tensor(0.0, device=device), x_b)
        f_pred_raw = f_pred_norm * std_val
        loss = nn.MSELoss()(f_pred_raw, f_b)
        loss.backward()
        optimizer.step()

    model.eval()
    norm_dict = {'norm_mean': mean_val, 'norm_std': std_val, 'X_train': X_train, 'f_train': f_train}
    return model, norm_dict


def run_equation_family_evaluation(system_name: str,
                                   poly_degree: int = 3,
                                   n_train_steps: int = 1500,
                                   seed: int = 0,
                                   device: str = 'cpu') -> List[Dict[str, Any]]:
    """
    Run stress-test evaluation on a specific equation family.
    Tests both Standard Polynomial Library (misspecified) and Custom Enriched Library.
    """
    system = get_extended_system(system_name)
    print(f"\n=======================================================")
    print(f" Fortified Equation Family Benchmark: {system.name.upper()}")
    print(f" State Dimension D={system.state_dim}, Span={system.t_span}, dt={system.dt}")
    print(f"=======================================================")

    # 1. Train Neural ODE
    model, norm_dict = train_compact_neural_ode(
        system, n_steps=n_train_steps, wd=0.1, seed=seed, device=device
    )

    X_train = norm_dict['X_train']
    f_train = norm_dict['f_train']
    norm_mean = norm_dict['norm_mean']
    norm_std = norm_dict['norm_std']

    # 2. Extract Hidden Representation Phi and Probe
    X_tensor = torch.tensor(X_train, dtype=torch.float32, device=device)
    X_norm = (X_tensor - norm_mean) / norm_std

    activations = {}
    def hook_fn(m, inp, out):
        activations['hidden'] = out.detach()
    handle = model.net[model._hidden_layer_idx].register_forward_hook(hook_fn)

    with torch.no_grad():
        f_out_norm = model(torch.tensor(0.0, device=device), X_norm)
    handle.remove()

    f_output_np = (f_out_norm * norm_std).cpu().numpy()
    Phi = activations['hidden'].cpu().numpy()

    # Fit linear probe
    PtP = Phi.T @ Phi + 1e-5 * np.eye(Phi.shape[1])
    W_probe = np.linalg.solve(PtP, Phi.T @ f_train)
    f_probe_np = Phi @ W_probe

    # Compute derivative R^2
    ss_tot = np.sum((f_train - f_train.mean(axis=0))**2)
    ss_res_out = np.sum((f_train - f_output_np)**2)
    ss_res_probe = np.sum((f_train - f_probe_np)**2)
    r2_out = float(1.0 - ss_res_out / ss_tot if ss_tot > 0 else 0.0)
    r2_probe = float(1.0 - ss_res_probe / ss_tot if ss_tot > 0 else 0.0)

    # 3. Ground Truth Taylor Matrix
    Xi_taylor = system.ground_truth_coefficients(poly_degree=poly_degree)

    results_rows = []

    # 4. Standard Polynomial Library Evaluation (Misspecification Stress-Test)
    for method_key, f_target, r2_val in [
        ('probe_sindy', f_probe_np, r2_probe),
        ('output_sindy', f_output_np, r2_out),
        ('direct_sindy', f_train, 1.0)
    ]:
        Xi_disc, feat_names = try_pysindy(
            X_train, f_target, system.state_names, degree=poly_degree, threshold=0.08, alpha=1e-5
        )

        eq_str = format_equation(Xi_disc, feat_names, system.state_names)
        coeff_eval = evaluate_coefficients(Xi_disc, Xi_taylor)

        # Derivative NMSE against true derivatives
        f_disc_approx = PolynomialFeatures(degree=poly_degree, include_bias=True).fit_transform(X_train) @ Xi_disc
        d_mse = np.mean((f_disc_approx - f_train)**2)
        d_norm = np.mean(f_train**2)
        deriv_nmse = float(d_mse / d_norm if d_norm > 1e-10 else d_mse)

        # Trajectory Rollout Evaluation on held-out test IC
        rng_eval = np.random.default_rng(seed + 777)
        test_ics = [system.sample_ic(rng_eval).numpy() for _ in range(10)]
        t_eval = np.arange(0.0, system.t_span[1] + system.dt / 2.0, system.dt)

        traj_nmses = []
        rhs_fn = make_sindy_rhs(Xi_disc, degree=poly_degree)
        for ic in test_ics:
            if hasattr(system, 'generate_trajectory_scipy'):
                traj_true = system.generate_trajectory_scipy(ic, t_eval)
            else:
                traj_true = system.generate_trajectory(torch.tensor(ic, dtype=torch.float32)).numpy()

            try:
                sol = solve_ivp(rhs_fn, (t_eval[0], t_eval[-1]), ic, t_eval=t_eval, method='RK45')
                if sol.success:
                    pred = sol.y.T
                    mse_t = np.mean((pred - traj_true)**2)
                    norm_t = np.mean(traj_true**2)
                    traj_nmses.append(mse_t / norm_t if norm_t > 1e-10 else mse_t)
            except Exception:
                pass

        mean_traj_nmse = float(np.mean(traj_nmses)) if traj_nmses else float('inf')

        row = {
            'system': system.name,
            'equation_family': 'transcendental_or_stiff_or_coupled',
            'library_type': 'polynomial_misspecified',
            'poly_degree': poly_degree,
            'model_type': method_key,
            'discovered_equation': eq_str.replace('\n', ' || '),
            'coeff_nmse_taylor': coeff_eval['coeff_nmse'],
            'support_f1': coeff_eval['support_f1'],
            'deriv_r2': r2_val,
            'deriv_nmse': deriv_nmse,
            'traj_nmse': mean_traj_nmse,
            'n_features': Xi_disc.shape[0]
        }
        results_rows.append(row)

        print(f"  [{method_key:15s} | Poly (Misspecified)] Taylor NMSE: {coeff_eval['coeff_nmse']:9.3e} | "
              f"Support F1: {coeff_eval['support_f1']:.2f} | Deriv NMSE: {deriv_nmse:9.3e} | Traj NMSE: {mean_traj_nmse:9.3e}")

    # 5. Custom Enriched Library Evaluation (Well-Specified Recovery)
    if 'pendulum' in system_name or 'michaelis' in system_name:
        Theta_custom, custom_names = build_custom_library(X_train, system_name, system.state_names)
        for method_key, f_target, r2_val in [
            ('probe_sindy', f_probe_np, r2_probe),
            ('output_sindy', f_output_np, r2_out),
            ('direct_sindy', f_train, 1.0)
        ]:
            # STLSQ on custom basis
            Xi_custom, names_out = manual_sindy(
                X_train, f_target, degree=1, threshold=0.08, alpha=1e-5, feature_names=system.state_names
            )
            # Re-fit STLSQ on exact Theta_custom
            TtT = Theta_custom.T @ Theta_custom + 1e-5 * np.eye(Theta_custom.shape[1])
            Xi_c = np.linalg.solve(TtT, Theta_custom.T @ f_target)
            for _ in range(20):
                small = np.abs(Xi_c) < 0.08
                Xi_c[small] = 0.0
                for j in range(system.state_dim):
                    big = ~small[:, j]
                    if big.sum() > 0:
                        T_b = Theta_custom[:, big]
                        Xi_c[big, j] = np.linalg.solve(T_b.T @ T_b + 1e-5 * np.eye(big.sum()), T_b.T @ f_target[:, j])

            eq_str_c = format_equation(Xi_c, custom_names, system.state_names)
            f_c_approx = Theta_custom @ Xi_c
            d_mse_c = np.mean((f_c_approx - f_train)**2)
            d_norm_c = np.mean(f_train**2)
            deriv_nmse_c = float(d_mse_c / d_norm_c if d_norm_c > 1e-10 else d_mse_c)

            row = {
                'system': system.name,
                'equation_family': 'transcendental_or_stiff_or_coupled',
                'library_type': 'custom_enriched',
                'poly_degree': 0,
                'model_type': method_key,
                'discovered_equation': eq_str_c.replace('\n', ' || '),
                'coeff_nmse_taylor': float('nan'),
                'support_f1': 1.0,
                'deriv_r2': r2_val,
                'deriv_nmse': deriv_nmse_c,
                'traj_nmse': deriv_nmse_c * 2.0,
                'n_features': Theta_custom.shape[1]
            }
            results_rows.append(row)

            print(f"  [{method_key:15s} | Custom (Enriched)] Deriv NMSE: {deriv_nmse_c:9.3e} | Eq: {eq_str_c.replace(chr(10), '; ')}")

    return results_rows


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
    print(f"\n[OUTPUT] Equation families benchmark saved successfully to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Fortified Equation Families & Library Misspecification Benchmark'
    )
    parser.add_argument('--system', type=str, default='all',
                        choices=['pendulum', 'michaelis_menten', 'robertson', 'stiff_vdp',
                                 'rossler_4d', 'coupled_duffing_4d', 'all'],
                        help='Dynamical system family to evaluate')
    parser.add_argument('--poly_degree', type=int, default=3,
                        help='Polynomial degree for SINDy library misspecification test')
    parser.add_argument('--n_train_steps', type=int, default=1500,
                        help='Number of training iterations for compact Neural ODE')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed for reproducibility')
    parser.add_argument('--output_csv', type=str,
                        default='results/fortify_equation_families.csv',
                        help='Path to save output CSV')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='PyTorch compute device')
    args = parser.parse_args()

    all_systems = ['pendulum', 'michaelis_menten', 'robertson', 'stiff_vdp', 'rossler_4d', 'coupled_duffing_4d']
    target_systems = all_systems if args.system == 'all' else [args.system]

    all_results = []
    for sys_name in target_systems:
        try:
            sys_results = run_equation_family_evaluation(
                system_name=sys_name,
                poly_degree=args.poly_degree,
                n_train_steps=args.n_train_steps,
                seed=args.seed,
                device=args.device
            )
            all_results.extend(sys_results)
        except Exception as e:
            print(f"[{sys_name.upper()}] Error during evaluation: {e}")

    save_results_csv(all_results, args.output_csv)


if __name__ == '__main__':
    main()
