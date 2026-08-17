import torch
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from typing import Tuple, List, Dict

def extract_vector_field(checkpoint_path, model_class, state_dim, extraction_grid, device='cpu'):
    model = model_class(state_dim=state_dim)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()

    norm_mean = ckpt.get('norm_mean')
    norm_std = ckpt.get('norm_std')

    grid = extraction_grid.to(device)
    if norm_mean is not None and norm_std is not None:
        norm_mean = norm_mean.to(device)
        norm_std = norm_std.to(device).clamp(min=1e-6)
        grid_norm = (grid - norm_mean) / norm_std
    else:
        grid_norm = grid
    
    with torch.no_grad():
        f_theta = model(torch.tensor(0.0, device=device), grid_norm)

    if norm_mean is not None and norm_std is not None:
        f_theta = f_theta * norm_std
    
    return grid.cpu().numpy(), f_theta.cpu().numpy()

def manual_sindy(X_grid: np.ndarray, f_theta_grid: np.ndarray,
                 degree: int = 3, threshold: float = 0.1,
                 alpha: float = 1e-5, max_iter: int = 20,
                 feature_names: List[str] = None) -> Tuple[np.ndarray, List[str]]:
    """
    Manual SINDy: build polynomial library, solve sparse regression via STLSQ.
    
    Args:
        X_grid: (N, state_dim) state space points
        f_theta_grid: (N, state_dim) predicted derivatives at those points
        degree: polynomial degree for library
        threshold: STLSQ sparsity threshold
        alpha: L2 regularization for least squares
        max_iter: number of STLSQ iterations
        feature_names: names for input features (for labeling)
    
    Returns:
        Xi: (n_features, state_dim) coefficient matrix
        feature_names_out: list of feature names from PolynomialFeatures
    """
    poly = PolynomialFeatures(degree=degree, include_bias=True)
    Theta = poly.fit_transform(X_grid)  # (N, n_features)
    names_out = list(poly.get_feature_names_out(feature_names))
    
    n_features = Theta.shape[1]
    n_targets = f_theta_grid.shape[1]
    
    # Initial least-squares solve with ridge regularization
    TtT = Theta.T @ Theta + alpha * np.eye(n_features)
    Ttf = Theta.T @ f_theta_grid
    Xi = np.linalg.solve(TtT, Ttf)  # (n_features, state_dim)
    
    # STLSQ iterations
    for _ in range(max_iter):
        small = np.abs(Xi) < threshold
        Xi[small] = 0.0
        for j in range(n_targets):
            big_idx = ~small[:, j]
            if big_idx.sum() == 0:
                continue
            Theta_big = Theta[:, big_idx]
            TtT_big = Theta_big.T @ Theta_big + alpha * np.eye(big_idx.sum())
            Ttf_big = Theta_big.T @ f_theta_grid[:, j]
            Xi[big_idx, j] = np.linalg.solve(TtT_big, Ttf_big)
    
    return Xi, names_out

def try_pysindy(X_grid, f_theta_grid, feature_names, degree=3, threshold=0.1, alpha=1e-5):
    """Try PySINDy API. If it fails, fall back to manual_sindy."""
    try:
        import pysindy as ps
        library = ps.PolynomialLibrary(degree=degree, include_bias=True)
        optimizer = ps.STLSQ(threshold=threshold, alpha=alpha)
        sindy = ps.SINDy(
            feature_library=library,
            optimizer=optimizer,
        )
        sindy.fit(X_grid, t=1.0, x_dot=f_theta_grid, feature_names=feature_names)
        # Extract coefficient matrix
        Xi = sindy.coefficients()  # shape (state_dim, n_features)
        names = sindy.get_feature_names()
        return Xi.T, names  # transpose to (n_features, state_dim)
    except Exception as e:
        print(f"PySINDy failed ({e}), falling back to manual SINDy")
        return manual_sindy(X_grid, f_theta_grid, degree=degree,
                           threshold=threshold, alpha=alpha,
                           feature_names=feature_names)

def format_equation(Xi: np.ndarray, feature_names: list, state_names: list,
                    threshold: float = 1e-10) -> str:
    """Format the discovered equations as a readable string."""
    lines = []
    for i, state in enumerate(state_names):
        terms = []
        for j, fname in enumerate(feature_names):
            if abs(Xi[j, i]) > threshold:
                coeff = Xi[j, i]
                if fname == '1':
                    terms.append(f"{coeff:+.4f}")
                else:
                    terms.append(f"{coeff:+.4f}·{fname}")
        eq = ' '.join(terms) if terms else '0'
        lines.append(f"d{state}/dt = {eq}")
    return '\n'.join(lines)


def extract_with_probe(checkpoint_path, model_class, state_dim, extraction_grid,
                       true_rhs_fn, device='cpu'):
    """
    Extract both the network output and a linear probe from a checkpoint.

    The probe is fit on frozen hidden representations to predict the raw
    ground-truth derivatives on the same grid.

    Returns:
        X_raw: raw grid points, numpy array
        f_output_raw: raw network output derivatives, numpy array
        f_probe_raw: raw probe-predicted derivatives, numpy array
        probe_r2: R^2 of probe vs true derivatives
        output_r2: R^2 of network output vs true derivatives
    """
    model = model_class(state_dim=state_dim)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()

    norm_mean = ckpt.get('norm_mean')
    norm_std = ckpt.get('norm_std')

    grid = extraction_grid.to(device)
    if norm_mean is not None and norm_std is not None:
        norm_mean = norm_mean.to(device)
        norm_std = norm_std.to(device).clamp(min=1e-6)
        grid_norm = (grid - norm_mean) / norm_std
    else:
        grid_norm = grid

    activations = {}

    def hook_fn(module, input, output):
        activations['hidden'] = output.detach()

    handle = model.net[model._hidden_layer_idx].register_forward_hook(hook_fn)

    with torch.no_grad():
        f_output_norm = model(torch.tensor(0.0, device=device), grid_norm)

    handle.remove()

    phi = activations['hidden']  # (N, hidden_dim)

    if norm_mean is not None and norm_std is not None:
        f_output_raw = (f_output_norm * norm_std).cpu().numpy()
    else:
        f_output_raw = f_output_norm.cpu().numpy()

    with torch.no_grad():
        f_true_raw = true_rhs_fn(torch.tensor(0.0, device=device), grid).cpu().numpy()

    phi_np = phi.cpu().numpy()
    ridge = 1e-6
    PtP = phi_np.T @ phi_np + ridge * np.eye(phi_np.shape[1])
    Ptf = phi_np.T @ f_true_raw
    W_probe = np.linalg.solve(PtP, Ptf)
    f_probe_raw = phi_np @ W_probe

    ss_total = np.sum((f_true_raw - f_true_raw.mean(axis=0)) ** 2)
    ss_res_output = np.sum((f_true_raw - f_output_raw) ** 2)
    ss_res_probe = np.sum((f_true_raw - f_probe_raw) ** 2)
    output_r2 = 1.0 - ss_res_output / ss_total if ss_total > 0 else 0.0
    probe_r2 = 1.0 - ss_res_probe / ss_total if ss_total > 0 else 0.0

    return grid.cpu().numpy(), f_output_raw, f_probe_raw, float(probe_r2), float(output_r2)


def extract_with_probe_finite_diff(checkpoint_path, model_class, state_dim,
                                   eval_trajs, dt, true_rhs_fn, device='cpu'):
    """
    Control experiment: fit a probe on trajectory points using finite-difference
    derivative estimates, mirroring the data available in real settings.

    Returns:
        dict with keys:
          X_fd
          f_output_fd
          f_probe_fd
          f_probe_analytic
          f_true_fd
          f_true_analytic
    """
    model = model_class(state_dim=state_dim)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()

    norm_mean = ckpt.get('norm_mean')
    norm_std = ckpt.get('norm_std')
    if norm_mean is not None and norm_std is not None:
        norm_mean = norm_mean.to(device)
        norm_std = norm_std.to(device).clamp(min=1e-6)

    trajs = eval_trajs.to(device)
    n_traj, t_steps, dim = trajs.shape
    if dim != state_dim:
        raise ValueError(f"Expected state_dim={state_dim}, got trajectories with dim={dim}")
    if t_steps < 3:
        raise ValueError('Need at least 3 trajectory samples for central differences')

    X_fd = trajs[:, 1:-1, :].reshape(-1, state_dim)
    f_true_fd = ((trajs[:, 2:, :] - trajs[:, :-2, :]) / (2.0 * dt)).reshape(-1, state_dim)

    with torch.no_grad():
        f_true_analytic = true_rhs_fn(torch.tensor(0.0, device=device), X_fd)

    if norm_mean is not None and norm_std is not None:
        X_norm = (X_fd - norm_mean) / norm_std
    else:
        X_norm = X_fd

    activations: Dict[str, torch.Tensor] = {}

    def hook_fn(module, input, output):
        activations['hidden'] = output.detach()

    handle = model.net[model._hidden_layer_idx].register_forward_hook(hook_fn)

    with torch.no_grad():
        f_output_norm = model(torch.tensor(0.0, device=device), X_norm)

    handle.remove()

    if norm_mean is not None and norm_std is not None:
        f_output_fd = (f_output_norm * norm_std).cpu().numpy()
    else:
        f_output_fd = f_output_norm.cpu().numpy()

    phi = activations['hidden'].cpu().numpy()
    f_true_fd_np = f_true_fd.cpu().numpy()
    f_true_analytic_np = f_true_analytic.cpu().numpy()

    ridge = 1e-6
    ptp = phi.T @ phi + ridge * np.eye(phi.shape[1])

    def fit_probe(target: np.ndarray) -> np.ndarray:
        weights = np.linalg.solve(ptp, phi.T @ target)
        return phi @ weights

    f_probe_fd = fit_probe(f_true_fd_np)
    f_probe_analytic = fit_probe(f_true_analytic_np)

    return {
        'X_fd': X_fd.cpu().numpy(),
        'f_output_fd': f_output_fd,
        'f_probe_fd': f_probe_fd,
        'f_probe_analytic': f_probe_analytic,
        'f_true_fd': f_true_fd_np,
        'f_true_analytic': f_true_analytic_np,
    }
