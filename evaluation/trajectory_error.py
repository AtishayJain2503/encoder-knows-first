import numpy as np
from scipy.integrate import solve_ivp
from sklearn.preprocessing import PolynomialFeatures
from typing import Dict, Optional
import torch


def make_sindy_rhs(Xi: np.ndarray, degree: int = 3):
    """
    Create a callable RHS function from SINDy coefficients.
    f(t, x) = Theta(x) @ Xi (returns derivatives for each state).
    """
    poly = PolynomialFeatures(degree=degree, include_bias=True)
    # Fit on a dummy to initialize
    state_dim = Xi.shape[1]
    poly.fit(np.zeros((1, state_dim)))
    
    def rhs(t, x):
        x_reshaped = x.reshape(1, -1)
        theta = poly.transform(x_reshaped)  # (1, n_features)
        dxdt = (theta @ Xi).flatten()  # (state_dim,)
        return dxdt
    
    return rhs


def evaluate_trajectory(Xi_discovered: np.ndarray, 
                        eval_ics: torch.Tensor,
                        eval_trajs: torch.Tensor,
                        t_eval: torch.Tensor,
                        degree: int = 3,
                        max_trajs: Optional[int] = None) -> Dict[str, float]:
    """
    Evaluate trajectory prediction from discovered SINDy equations on held-out ICs.
    
    Args:
        Xi_discovered: (n_features, state_dim) SINDy coefficients
        eval_ics: (n_eval, state_dim) initial conditions
        eval_trajs: (n_eval, T, state_dim) ground-truth trajectories
        t_eval: (T,) time points
        degree: polynomial degree used in SINDy
        max_trajs: limit number of trajectories to evaluate (for speed)
    
    Returns:
        dict with:
        - traj_nmse: mean normalized MSE across all evaluation trajectories
        - traj_nmse_std: std of NMSE across trajectories
        - n_diverged: number of trajectories where integration diverged
        - n_evaluated: total trajectories evaluated
    """
    rhs = make_sindy_rhs(Xi_discovered, degree=degree)
    
    t_np = t_eval.numpy()
    t_span = (t_np[0], t_np[-1])
    
    ics = eval_ics.numpy()
    trajs = eval_trajs.numpy()
    
    if max_trajs is not None:
        ics = ics[:max_trajs]
        trajs = trajs[:max_trajs]
    
    nmse_list = []
    n_diverged = 0
    
    for i in range(len(ics)):
        x0 = ics[i]
        x_true = trajs[i]  # (T, state_dim)
        
        try:
            sol = solve_ivp(rhs, t_span, x0, t_eval=t_np, 
                           method='RK45', max_step=0.1,
                           rtol=1e-6, atol=1e-8)
            if sol.success and sol.y.shape[1] == len(t_np):
                x_pred = sol.y.T  # (T, state_dim)
                # Check for divergence
                if np.any(np.abs(x_pred) > 1e6) or np.any(~np.isfinite(x_pred)):
                    n_diverged += 1
                    continue
                # NMSE
                mse = np.mean((x_pred - x_true)**2)
                norm = np.mean(x_true**2)
                nmse = mse / norm if norm > 1e-10 else mse
                nmse_list.append(nmse)
            else:
                n_diverged += 1
        except Exception:
            n_diverged += 1
    
    if len(nmse_list) > 0:
        return {
            'traj_nmse': float(np.mean(nmse_list)),
            'traj_nmse_std': float(np.std(nmse_list)),
            'n_diverged': n_diverged,
            'n_evaluated': len(ics),
        }
    else:
        return {
            'traj_nmse': float('inf'),
            'traj_nmse_std': float('nan'),
            'n_diverged': n_diverged,
            'n_evaluated': len(ics),
        }
