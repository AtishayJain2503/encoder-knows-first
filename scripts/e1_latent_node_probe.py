"""
E1: Latent Neural-ODE + probe readout under PARTIAL observation of Lorenz.

Niche demonstration attempt:
  - Observe ONLY x(t) of Lorenz.
  - Reconstruct a latent state by time-delay embedding  s(t)=[x(t), x(t+tau), x(t+2tau)].
  - Train a Neural ODE (MLPODE, width 64, 3 layers, adjoint, AdamW lr1e-3 wd0.1)
    to fit the flow of the delay-embedded state.
  - Compare two symbolic readouts from the SAME trained surrogate:
       OUTPUT readout : SINDy on the network output field f_theta(s).
       PROBE  readout : ridge probe (penultimate hidden layer -> finite-difference
                        derivatives of s), then SINDy on the probe field.
  - Score by DYNAMICS, not by coefficient-NMSE (in delay coordinates the recovered
    ODE is only diffeomorphic to Lorenz, NOT the canonical sigma/rho/beta form):
       * forecast NMSE of reconstructed x(t) over ~1-2 Lyapunov times, and
       * attractor reconstruction proxies (Grassberger-Procaccia correlation
         dimension D2 ~ 2.05, and x-autocorrelation match).

Primary question: does the PROBE readout reconstruct the observed dynamics
better than / as well as the OUTPUT readout, and earlier in training?

Outputs -> results/e1/
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torchdiffeq import odeint, odeint_adjoint
from sklearn.preprocessing import PolynomialFeatures

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from systems import get_system
from models.mlp_ode import MLPODE
from extraction.sindy_extract import extract_with_probe_finite_diff, try_pysindy

# Lorenz largest Lyapunov exponent ~0.9056 -> Lyapunov time ~1.104 t.u. ~ 110 steps @ dt=0.01
LYAP_STEPS = 110


# --------------------------------------------------------------------------- #
#  Data: Lorenz on the attractor + time-delay embedding
# --------------------------------------------------------------------------- #
def integrate_lorenz(system, ic, n_steps, dt, transient):
    """RK4 integrate Lorenz from `ic` for n_steps+transient, drop transient."""
    x0 = torch.tensor(ic, dtype=torch.float32)
    t = torch.arange(n_steps + transient, dtype=torch.float32) * dt
    with torch.no_grad():
        traj = odeint(system.rhs, x0, t, method='rk4', options={'step_size': dt})
    return traj[transient:].numpy()  # (n_steps, 3), full state (only x used downstream)


def delay_embed(x, tau, dim):
    """s(t) = [x(t), x(t+tau), ..., x(t+(dim-1)tau)]."""
    M = len(x) - (dim - 1) * tau
    S = np.stack([x[i * tau: i * tau + M] for i in range(dim)], axis=1)
    return S.astype(np.float32)  # (M, dim)


# --------------------------------------------------------------------------- #
#  Training the latent Neural ODE on batched short segments
# --------------------------------------------------------------------------- #
def train_node(S_raw, dt, seed, n_steps, ckpt_steps, ckpt_dir, tag,
               batch_time=15, batch_size=32, use_adjoint=True):
    """Train MLPODE to fit ds/dt on the (normalized) delay-embedded trajectory.

    Saves checkpoints at ckpt_steps with norm_mean/norm_std, mirroring the repo
    convention so extract_with_probe_finite_diff can consume them.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    norm_mean = torch.tensor(S_raw.mean(0), dtype=torch.float32)
    norm_std = torch.tensor(S_raw.std(0), dtype=torch.float32).clamp(min=1e-6)
    S = torch.tensor(S_raw, dtype=torch.float32)
    Sn = (S - norm_mean) / norm_std                       # normalized trajectory
    Ntimes = Sn.shape[0]
    dim = Sn.shape[1]

    model = MLPODE(state_dim=dim, hidden_dim=64, n_layers=3)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    integ = odeint_adjoint if use_adjoint else odeint
    batch_t = torch.arange(batch_time, dtype=torch.float32) * dt

    os.makedirs(ckpt_dir, exist_ok=True)
    saved = {}
    for step in range(n_steps):
        model.train()
        idx = torch.randint(0, Ntimes - batch_time, (batch_size,))
        y0 = Sn[idx]
        y_true = torch.stack([Sn[i:i + batch_time] for i in idx], dim=1)  # (bt,bs,dim)
        y_pred = integ(model, y0, batch_t, method='rk4', options={'step_size': dt})
        loss = F.mse_loss(y_pred, y_true)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in ckpt_steps:
            path = os.path.join(ckpt_dir, f"{tag}_seed{seed}_step{step}.pt")
            torch.save({'model_state': model.state_dict(),
                        'step': step,
                        'norm_mean': norm_mean.cpu(),
                        'norm_std': norm_std.cpu()}, path)
            saved[step] = path
        if step % 2000 == 0 or step == n_steps - 1:
            print(f"    [seed {seed}] step {step:6d}  loss {loss.item():.4e}")
    return saved, model, (norm_mean, norm_std)


# --------------------------------------------------------------------------- #
#  Symbolic model -> forward simulation & dynamics scoring
# --------------------------------------------------------------------------- #
def make_poly_rhs(Xi, dim, degree):
    """Return f(s)->ds/dt from SINDy coeffs Xi (n_features, dim), raw coords."""
    poly = PolynomialFeatures(degree=degree, include_bias=True)
    poly.fit(np.zeros((1, dim)))

    def rhs(s):
        feats = poly.transform(np.atleast_2d(s))   # (N, nfeat)
        return feats @ Xi                            # (N, dim)
    return rhs


def rk4_sim(rhs, s0, n, dt, blow=1e3):
    """RK4 simulate polynomial ODE. Returns (traj, diverged)."""
    dim = len(s0)
    out = np.full((n, dim), np.nan, dtype=np.float64)
    s = np.asarray(s0, dtype=np.float64)
    out[0] = s
    for i in range(1, n):
        k1 = rhs(s)[0]
        k2 = rhs(s + 0.5 * dt * k1)[0]
        k3 = rhs(s + 0.5 * dt * k2)[0]
        k4 = rhs(s + dt * k3)[0]
        s = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (not np.all(np.isfinite(s))) or np.max(np.abs(s)) > blow:
            return out, True
        out[i] = s
    return out, False


def forecast_nmse(rhs, S_true, horizon, dt):
    """NMSE of reconstructed x(t)=s0(t) vs true over `horizon` steps."""
    s0 = S_true[0]
    sim, diverged = rk4_sim(rhs, s0, horizon, dt)
    if diverged or not np.all(np.isfinite(sim[:horizon, 0])):
        return np.nan, True
    xp = sim[:horizon, 0]
    xt = S_true[:horizon, 0]
    var = np.var(xt)
    nmse = np.mean((xp - xt) ** 2) / var if var > 0 else np.nan
    return float(nmse), False


def acf(x, nlags):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = len(x)
    full = np.correlate(x, x, mode='full')[n - 1: n - 1 + nlags]
    if full[0] == 0:
        return np.zeros(nlags)
    return full / full[0]


def corr_dim(X, n_points=4000, theiler=25, lo=0.5, hi=10.0, n_r=30):
    """Grassberger-Procaccia correlation dimension D2 (small-r scaling region).

    Uses a dense contiguous block (preserves small-scale structure) with a
    Theiler window. GP tends to underestimate with limited data; the same
    estimator is applied to the TRUE attractor as the calibration anchor
    (true delay-embedded Lorenz -> ~1.8 here vs textbook ~2.05).
    """
    X = np.asarray(X, dtype=np.float64)
    X = X[np.all(np.isfinite(X), axis=1)]
    if len(X) < 500:
        return np.nan
    if len(X) > n_points:
        X = X[:n_points]                       # contiguous dense block
    N = len(X)
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    i, j = np.triu_indices(N, k=theiler)
    d = D[i, j]
    d = d[d > 0]
    if len(d) < 100:
        return np.nan
    rs = np.logspace(np.log10(np.percentile(d, lo)),
                     np.log10(np.percentile(d, hi)), n_r)
    C = np.array([(d < r).mean() for r in rs])
    mask = C > 1e-4
    if mask.sum() < 5:
        return np.nan
    logr, logC = np.log(rs[mask]), np.log(C[mask])
    slope = np.polyfit(logr, logC, 1)[0]
    return float(slope)


# --------------------------------------------------------------------------- #
#  Evaluate one checkpoint: OUTPUT vs PROBE readout, dynamics scoring
# --------------------------------------------------------------------------- #
def eval_readout(Xi, dim, degree, eval_trajs_raw, dt, attractor_ic,
                 true_acf, sim_long=6000, sim_burn=2000):
    """Score a symbolic model by forecast NMSE + attractor proxies."""
    rhs = make_poly_rhs(Xi, dim, degree)

    # forecast NMSE over held-out trajectories at several horizons
    horizons = {'h0.5L': LYAP_STEPS // 2, 'h1L': LYAP_STEPS, 'h2L': 2 * LYAP_STEPS}
    per_h = {k: [] for k in horizons}
    div_count = 0
    for S_true in eval_trajs_raw:
        for k, H in horizons.items():
            nmse, div = forecast_nmse(rhs, S_true, H, dt)
            if div:
                div_count += 1
            per_h[k].append(nmse)
    fc = {k: float(np.nanmean(v)) if np.any(np.isfinite(v)) else np.nan
          for k, v in per_h.items()}

    # attractor reconstruction: long simulation from on-attractor IC
    sim, diverged = rk4_sim(rhs, attractor_ic, sim_long, dt)
    if diverged or not np.all(np.isfinite(sim[sim_burn:])):
        d2 = np.nan
        acf_corr = np.nan
        attr_std = np.nan
    else:
        attr = sim[sim_burn:]
        d2 = corr_dim(attr)
        m_acf = acf(attr[:, 0], len(true_acf))
        # correlation between model & true ACF (shape match of x-oscillation)
        if np.std(m_acf) > 0 and np.std(true_acf) > 0:
            acf_corr = float(np.corrcoef(m_acf, true_acf)[0, 1])
        else:
            acf_corr = np.nan
        attr_std = float(np.std(attr[:, 0]))

    return {
        'fc_h0.5L': fc['h0.5L'], 'fc_h1L': fc['h1L'], 'fc_h2L': fc['h2L'],
        'diverged_forecasts': div_count,
        'attractor_diverged': int(diverged),
        'corr_dim': d2,
        'acf_corr': acf_corr,
        'attr_x_std': attr_std,
    }


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--n_steps', type=int, default=20000)
    ap.add_argument('--tau', type=int, default=12, help='delay in steps')
    ap.add_argument('--embed_dim', type=int, default=3)
    ap.add_argument('--dt', type=float, default=0.01)
    ap.add_argument('--degrees', type=int, nargs='+', default=[2, 3])
    ap.add_argument('--threshold', type=float, default=0.02)
    ap.add_argument('--train_len', type=int, default=8000, help='training traj length (steps)')
    ap.add_argument('--n_eval', type=int, default=6, help='held-out trajectories')
    ap.add_argument('--eval_len', type=int, default=400)
    ap.add_argument('--transient', type=int, default=2000)
    ap.add_argument('--use_adjoint', action='store_true', default=True)
    ap.add_argument('--out_dir', default='results/e1')
    ap.add_argument('--ckpt_dir', default='checkpoints/e1')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    system = get_system('lorenz')
    dim, tau, dt = args.embed_dim, args.tau, args.dt

    ckpt_steps = sorted({s for s in [1000, 2000, 4000, 8000, 15000, args.n_steps - 1]
                         if s < args.n_steps})
    print(f"Config: seeds={args.seeds} n_steps={args.n_steps} tau={tau} dim={dim} "
          f"degrees={args.degrees} thr={args.threshold}")
    print(f"Checkpoint steps: {ckpt_steps}")

    # ---- data ----------------------------------------------------------- #
    # training trajectory (single long orbit on the attractor)
    train_full = integrate_lorenz(system, [1.0, 1.0, 1.0], args.train_len, dt, args.transient)
    S_train_raw = delay_embed(train_full[:, 0], tau, dim)

    # held-out trajectories from different on-attractor ICs (data fixed; seed varies model only)
    rng = np.random.default_rng(1234)
    eval_ics = [(-8.0, 8.0, 27.0), (5.0, 5.0, 20.0), (-5.0, -7.0, 22.0),
                (10.0, 12.0, 30.0), (-12.0, -5.0, 18.0), (7.0, -8.0, 33.0)][:args.n_eval]
    eval_trajs_raw = []
    for ic in eval_ics:
        full = integrate_lorenz(system, ic, args.eval_len + (dim - 1) * tau, dt, args.transient)
        eval_trajs_raw.append(delay_embed(full[:, 0], tau, dim))

    # attractor IC (on attractor) + reference statistics
    attractor_ic = S_train_raw[len(S_train_raw) // 2].astype(np.float64)
    true_acf = acf(S_train_raw[:, 0], 2 * LYAP_STEPS)
    true_d2 = corr_dim(S_train_raw)
    print(f"TRUE delay-embedded attractor: D2={true_d2:.3f}, x_std={S_train_raw[:,0].std():.3f}")

    # library set for SINDy (network trained here) -> (1, T, dim) for extract_*
    lib_trajs = torch.tensor(S_train_raw[None, :, :], dtype=torch.float32)
    dummy_rhs = lambda t, x: torch.zeros_like(x)  # analytic path unused in delay coords

    rows = []
    for seed in args.seeds:
        print(f"\n=== SEED {seed} : training latent Neural ODE ===")
        tag = f"lorenz_delay_tau{tau}"
        saved, _, _ = train_node(S_train_raw, dt, seed, args.n_steps, set(ckpt_steps),
                                 args.ckpt_dir, tag, use_adjoint=args.use_adjoint)

        for step in sorted(saved):
            res = extract_with_probe_finite_diff(
                saved[step], MLPODE, dim, lib_trajs, dt, dummy_rhs, device='cpu')
            feat_names = [f's{i}' for i in range(dim)]

            for degree in args.degrees:
                xi_out, _ = try_pysindy(res['X_fd'], res['f_output_fd'], feat_names,
                                        degree=degree, threshold=args.threshold)
                xi_prb, _ = try_pysindy(res['X_fd'], res['f_probe_fd'], feat_names,
                                        degree=degree, threshold=args.threshold)

                out_m = eval_readout(xi_out, dim, degree, eval_trajs_raw, dt,
                                     attractor_ic, true_acf)
                prb_m = eval_readout(xi_prb, dim, degree, eval_trajs_raw, dt,
                                     attractor_ic, true_acf)
                row = {'seed': seed, 'step': step, 'degree': degree}
                row.update({f'out_{k}': v for k, v in out_m.items()})
                row.update({f'prb_{k}': v for k, v in prb_m.items()})
                rows.append(row)
                print(f"  step {step:6d} deg {degree} | "
                      f"OUT fc1L={out_m['fc_h1L']:.3f} D2={out_m['corr_dim']:.2f} "
                      f"acf={out_m['acf_corr']:.2f} | "
                      f"PRB fc1L={prb_m['fc_h1L']:.3f} D2={prb_m['corr_dim']:.2f} "
                      f"acf={prb_m['acf_corr']:.2f}")

    # ---- write CSV ------------------------------------------------------ #
    csv_path = os.path.join(args.out_dir, 'e1_results.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {csv_path}")

    # ---- aggregate summary --------------------------------------------- #
    def agg(subset, key):
        vals = [r[key] for r in subset if np.isfinite(r[key])]
        return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (np.nan, np.nan, 0)

    summary = {'config': vars(args), 'true_corr_dim': true_d2,
               'true_x_std': float(S_train_raw[:, 0].std()),
               'lyap_steps': LYAP_STEPS, 'by_degree': {}}
    final_step = max(ckpt_steps)
    for degree in args.degrees:
        dd = {}
        for step in sorted(ckpt_steps):
            sub = [r for r in rows if r['degree'] == degree and r['step'] == step]
            dd[step] = {
                'out_fc_h1L': agg(sub, 'out_fc_h1L'),
                'prb_fc_h1L': agg(sub, 'prb_fc_h1L'),
                'out_corr_dim': agg(sub, 'out_corr_dim'),
                'prb_corr_dim': agg(sub, 'prb_corr_dim'),
                'out_acf_corr': agg(sub, 'out_acf_corr'),
                'prb_acf_corr': agg(sub, 'prb_acf_corr'),
            }
        summary['by_degree'][degree] = dd
    with open(os.path.join(args.out_dir, 'e1_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {os.path.join(args.out_dir, 'e1_summary.json')}")

    # ---- qualitative plot (best degree, final step, seed[0]) ----------- #
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        seed0 = args.seeds[0]
        # re-extract for a plot at final step
        pth = os.path.join(args.ckpt_dir, f"lorenz_delay_tau{tau}_seed{seed0}_step{final_step}.pt")
        res = extract_with_probe_finite_diff(pth, MLPODE, dim, lib_trajs, dt, dummy_rhs)
        feat_names = [f's{i}' for i in range(dim)]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        # true delay attractor
        axes[0].plot(S_train_raw[:3000, 0], S_train_raw[:3000, 1], lw=0.4, color='k')
        axes[0].set_title(f'True delay attractor (D2={true_d2:.2f})')
        for ax, name, fld in [(axes[1], 'OUTPUT', res['f_output_fd']),
                              (axes[2], 'PROBE', res['f_probe_fd'])]:
            xi, _ = try_pysindy(res['X_fd'], fld, feat_names,
                                degree=args.degrees[0], threshold=args.threshold)
            rhs = make_poly_rhs(xi, dim, args.degrees[0])
            sim, div = rk4_sim(rhs, attractor_ic, 6000, dt)
            d2 = corr_dim(sim[2000:]) if not div else np.nan
            if not div:
                ax.plot(sim[2000:, 0], sim[2000:, 1], lw=0.4, color='C0')
            ax.set_title(f'{name} SINDy (deg{args.degrees[0]})\nD2={d2:.2f} div={div}')
        for ax in axes:
            ax.set_xlabel('s0=x(t)'); ax.set_ylabel('s1=x(t+tau)')
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, 'e1_attractors.png'), dpi=120)
        print(f"Saved {os.path.join(args.out_dir, 'e1_attractors.png')}")
    except Exception as e:
        print(f"Plot skipped: {e}")


if __name__ == '__main__':
    main()
