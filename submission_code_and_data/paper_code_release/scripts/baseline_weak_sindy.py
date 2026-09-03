"""R3: Weak / integral SINDy (WSINDy) on the Lorenz noise sweep.

Integral formulation (Schaeffer & McCalla 2017; Messenger & Bortz 2021):
for a compactly-supported test function phi(t) that vanishes at the window ends,
integration by parts gives, per state j,

    integral( phi * xdot_j ) dt  =  - integral( phi' * x_j ) dt          (LHS, b)
    integral( phi * Theta(x) ) dt  =  G  (row per test function)

so  G @ Xi = B  with NO numerical differentiation of the (noisy) data.
We solve with the same STLSQ (threshold 0.1, ridge 1e-5, degree-3 library) as the
rest of the repo, on the SAME budget-matched 10 training trajectories.

Compared head-to-head, through the identical coefficient-error metric, against:
  - budget-matched Direct SINDy (central finite differences of the same 10 trajs)
  - the hidden probe (finite-difference target on the one available trained ckpt)

Run from repo root:  python3 scripts/baseline_weak_sindy.py
"""
import os, sys, glob, re, csv, warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch
from sklearn.preprocessing import PolynomialFeatures

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from systems import get_system
from models.mlp_ode import MLPODE
from extraction.sindy_extract import extract_with_probe_finite_diff, manual_sindy
from evaluation.coefficient_error import evaluate_coefficients

DEG = 3
THRESH = 0.1
ALPHA = 1e-5

_trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))  # NumPy 2.x renamed trapz->trapezoid


def stlsq(Theta, dXdt, threshold=THRESH, alpha=ALPHA, max_iter=20):
    """Sequentially-thresholded least squares (ridge), matching manual_sindy."""
    n_feat = Theta.shape[1]
    n_tgt = dXdt.shape[1]
    Xi = np.linalg.solve(Theta.T @ Theta + alpha * np.eye(n_feat), Theta.T @ dXdt)
    for _ in range(max_iter):
        small = np.abs(Xi) < threshold
        Xi[small] = 0.0
        for j in range(n_tgt):
            big = ~small[:, j]
            if big.sum() == 0:
                continue
            Tb = Theta[:, big]
            Xi[big, j] = np.linalg.solve(Tb.T @ Tb + alpha * np.eye(big.sum()),
                                         Tb.T @ dXdt[:, j])
    return Xi


def test_function(m, p=6):
    """Compactly-supported C^inf-ish bump on 2m+1 samples: phi(s)=(1-s^2)^p, s in [-1,1].
    Returns phi and its time-derivative phi' (analytic, scaled by 1/(m*dt) later)."""
    s = np.linspace(-1.0, 1.0, 2 * m + 1)
    phi = (1.0 - s ** 2) ** p
    dphi_ds = p * (1.0 - s ** 2) ** (p - 1) * (-2.0 * s)   # d/ds
    return phi, dphi_ds


def weak_sindy(trajs, dt, feature_names, degree=DEG, m=None, stride=None, p=6):
    """Weak-form SINDy on a set of trajectories (n_traj, T, D).

    Builds integral features over overlapping windows and solves G Xi = B via STLSQ.
    """
    n_traj, T, D = trajs.shape
    if m is None:
        m = max(6, (T - 1) // 4)          # window half-width in samples
    if stride is None:
        stride = max(1, m // 2)
    m = min(m, (T - 1) // 2)
    phi, dphi_ds = test_function(m, p=p)
    dphi_dt = dphi_ds / (m * dt)           # chain rule: s = (t - t_c)/(m*dt)

    poly = PolynomialFeatures(degree=degree, include_bias=True)
    poly.fit(np.zeros((1, D)))
    names_out = list(poly.get_feature_names_out(feature_names))

    G_rows, B_rows = [], []
    win = 2 * m + 1
    for k in range(n_traj):
        x = trajs[k]                       # (T, D)
        Theta = poly.transform(x)          # (T, n_feat)
        starts = list(range(0, T - win + 1, stride))
        if not starts:
            starts = [0] if T >= win else []
        for s0 in starts:
            sl = slice(s0, s0 + win)
            xw = x[sl]                      # (win, D)
            Tw = Theta[sl]                  # (win, n_feat)
            # LHS b_j = -integral(phi' * x_j) dt   (trapezoid)
            b = -_trapz(dphi_dt[:, None] * xw, dx=dt, axis=0)     # (D,)
            # G row_m = integral(phi * theta_m) dt
            g = _trapz(phi[:, None] * Tw, dx=dt, axis=0)          # (n_feat,)
            G_rows.append(g)
            B_rows.append(b)
    G = np.asarray(G_rows)
    B = np.asarray(B_rows)
    Xi = stlsq(G, B)
    return Xi, names_out


def add_noise(trajs, eta, seed, D):
    if eta == 0:
        return trajs
    sig = trajs.reshape(-1, D).std(0)
    g = torch.Generator().manual_seed(seed)
    return trajs + eta * sig * torch.randn(trajs.shape, generator=g)


def direct_sindy(trajs, dt, feature_names, degree=DEG):
    D = trajs.shape[-1]
    X = trajs[:, 1:-1, :].reshape(-1, D).numpy()
    dX = ((trajs[:, 2:, :] - trajs[:, :-2, :]) / (2.0 * dt)).reshape(-1, D).numpy()
    Xi, names = manual_sindy(X, dX, degree=degree, threshold=THRESH, alpha=ALPHA,
                             feature_names=feature_names)
    return Xi


def main():
    S = get_system('lorenz')
    D = S.state_dim
    names = S.state_names
    xi_true = S.ground_truth_coefficients(poly_degree=DEG)

    t_eval = torch.load('data/lorenz/t_eval.pt', weights_only=True)
    dt = float(t_eval[1] - t_eval[0])
    train = torch.load('data/lorenz/train.pt', weights_only=True)
    train_trajs = (train['trajs'] if isinstance(train, dict) else train)[:10]  # budget-matched

    # one available trained checkpoint for the probe arm
    cks = glob.glob('checkpoints/lorenz/noise_0.0/*step*.pt')
    trained = max(cks, key=lambda p: int(re.search(r'step(\d+)', p).group(1))) if cks else None

    noise_levels = [0.0, 0.01, 0.05, 0.1]
    rows = []
    print(f"dt={dt}, budget=10 trajs, T={train_trajs.shape[1]}, ckpt={os.path.basename(trained) if trained else None}")
    print(f"\n{'noise':>6} {'method':>8} {'n':>3} {'nmse_mean':>12} {'nmse_std':>11} {'f1_mean':>8}")
    for eta in noise_levels:
        n_real = 1 if eta == 0 else 10        # mirror committed weak_sindy CSV convention
        agg = {'weak': [], 'direct': [], 'probe': []}
        for r in range(n_real):
            seed = 9999 + r
            tj = add_noise(train_trajs, eta, seed, D)
            # weak
            xi_w, _ = weak_sindy(tj.numpy(), dt, names)
            agg['weak'].append(evaluate_coefficients(xi_w, xi_true))
            # direct (budget-matched)
            xi_d = direct_sindy(tj, dt, names)
            agg['direct'].append(evaluate_coefficients(xi_d, xi_true))
            # probe (single trained ckpt; noise applied to eval-style trajs = these trajs)
            if trained is not None:
                res = extract_with_probe_finite_diff(trained, MLPODE, D, tj, dt, S.rhs)
                xi_p, _ = manual_sindy(res['X_fd'], res['f_probe_fd'], degree=DEG,
                                       threshold=THRESH, alpha=ALPHA, feature_names=names)
                agg['probe'].append(evaluate_coefficients(xi_p, xi_true))
        for method in ['weak', 'direct', 'probe']:
            vals = agg[method]
            if not vals:
                continue
            nmse = np.array([v['coeff_nmse'] for v in vals])
            f1 = np.array([v['support_f1'] for v in vals])
            rows.append({'system': 'lorenz', 'noise': eta, 'method': method,
                         'n': len(vals), 'nmse_mean': float(nmse.mean()),
                         'nmse_std': float(nmse.std()), 'f1_mean': float(f1.mean()),
                         'f1_std': float(f1.std())})
            print(f"{eta:>6.2f} {method:>8} {len(vals):>3} {nmse.mean():>12.4e} "
                  f"{nmse.std():>11.4e} {f1.mean():>8.3f}")

    os.makedirs('results/spotlight', exist_ok=True)
    out = 'results/spotlight/weak_sindy_lorenz_reproduce.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == '__main__':
    main()
