"""
E1 -- Testing the paper's niche premise on network-free equation discovery from a
single observed coordinate of Lorenz.

PREMISE UNDER TEST: "When you observe only ONE coordinate of Lorenz (x(t); y,z hidden),
network-free equation-discovery methods CANNOT recover a usable model, so a
Neural-ODE-based method would be the only option."

This script tests three purely network-free (no neural net) approaches:
  M1. Delay-embedding SINDy (Takens embedding of x + STLSQ, pysindy) -> autonomous ODE
  M2. Weak / integral SINDy on the same delay embedding (derivative-free fit)
  M3. SINDy on derivative coordinates (x, xdot, xddot) via numerical derivatives

CONTROL: full-state SINDy on (x,y,z) -- confirms the pipeline recovers exact Lorenz,
so any partial-obs failure is genuinely about partial observation, not a pipeline bug.

For each method / config we report:
  - stable model? (bounded free-run, no NaN/blow-up)
  - short-horizon forecast NMSE of held-out x over ~1 and ~2 Lyapunov times
  - attractor-reconstruction quality: qualitative (plots) + quantitative proxies
    (correlation dimension D2, x autocorrelation-function L2 distance, x-marginal
     Wasserstein distance)

Lorenz (sigma=10, rho=28, beta=8/3): largest Lyapunov exponent ~0.906 -> Lyapunov
time t_lyap ~1.10 time units ~110 steps at dt=0.01.

Run from repo root:  python3 scripts/e1_baseline_partialobs.py
Outputs under results/e1/.
"""
import os, sys, json, warnings, itertools, time
warnings.filterwarnings('ignore')
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from scipy.spatial.distance import pdist
from scipy.stats import wasserstein_distance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pysindy as ps

# ----------------------------------------------------------------------------- #
# Config
# ----------------------------------------------------------------------------- #
DT = 0.01
T_LYAP = 1.10                      # Lorenz Lyapunov time (units)
LT_STEPS = int(round(T_LYAP / DT)) # ~110 steps per Lyapunov time
HORIZONS = [LT_STEPS // 2, LT_STEPS, 2 * LT_STEPS]  # forecast NMSE: 0.5, 1, 2 LT
ALPHA = 1e-5                       # STLSQ ridge (matches repo convention)
OUTDIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'e1')
OUTDIR = os.path.abspath(OUTDIR)
os.makedirs(OUTDIR, exist_ok=True)
RNG = np.random.default_rng(0)

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0


# ----------------------------------------------------------------------------- #
# Lorenz data (numpy RK4, dt=0.01)
# ----------------------------------------------------------------------------- #
def lorenz_deriv(s):
    x, y, z = s[..., 0], s[..., 1], s[..., 2]
    return np.stack([SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z], axis=-1)


def rk4_traj(x0, n, dt=DT):
    traj = np.empty((n, 3))
    s = np.asarray(x0, float).copy()
    for i in range(n):
        traj[i] = s
        k1 = lorenz_deriv(s)
        k2 = lorenz_deriv(s + 0.5 * dt * k1)
        k3 = lorenz_deriv(s + 0.5 * dt * k2)
        k4 = lorenz_deriv(s + dt * k3)
        s = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return traj


def make_data(n_train=3, n_test=2, transient=1500, n_keep=3000, seed=1):
    rng = np.random.default_rng(seed)
    def one():
        x0 = np.array([rng.uniform(-15, 15), rng.uniform(-15, 15), rng.uniform(10, 40)])
        full = rk4_traj(x0, transient + n_keep)
        return full[transient:]  # on the attractor
    train = [one() for _ in range(n_train)]
    test = [one() for _ in range(n_test)]
    return train, test


# ----------------------------------------------------------------------------- #
# Embeddings & helpers
# ----------------------------------------------------------------------------- #
def delay_embed(x, d, tau):
    """Forward Takens embedding: V[:,k] = x[t + k*tau].  Returns (M, d)."""
    x = np.asarray(x)
    M = len(x) - (d - 1) * tau
    if M <= 0:
        return np.empty((0, d))
    return np.column_stack([x[k * tau: k * tau + M] for k in range(d)])


def deriv_coords(x, dt=DT):
    """(x, xdot, xddot) via central finite differences."""
    xd = np.gradient(x, dt)
    xdd = np.gradient(xd, dt)
    return np.column_stack([x, xd, xdd])


def stlsq_manual(Theta, Y, threshold, alpha=ALPHA, max_iter=50):
    """Sequentially-thresholded ridge LS (same algorithm as pysindy STLSQ)."""
    n_feat = Theta.shape[1]
    n_tgt = Y.shape[1]
    Xi = np.linalg.solve(Theta.T @ Theta + alpha * np.eye(n_feat), Theta.T @ Y)
    for _ in range(max_iter):
        small = np.abs(Xi) < threshold
        Xi[small] = 0.0
        for j in range(n_tgt):
            big = ~small[:, j]
            if big.sum() == 0:
                continue
            Tb = Theta[:, big]
            Xi[big, j] = np.linalg.solve(Tb.T @ Tb + alpha * np.eye(big.sum()), Tb.T @ Y[:, j])
    return Xi  # (n_feat, n_tgt)


def make_predict(Xi, degree):
    """Fast numpy predictor state(n,d) -> dstate/dt(n,d).  Xi: (n_feat, d)."""
    def predict(state2d, _cache={}):
        s = np.atleast_2d(state2d)
        if 'p' not in _cache:
            _cache['p'] = PolynomialFeatures(degree=degree, include_bias=True).fit(s)
        return _cache['p'].transform(s) @ Xi
    return predict


def rk4_sim(predict, V0, n_steps, blowup, dt=DT):
    """Integrate autonomous ODE dV/dt = predict(V). Returns (traj, stable_bool)."""
    d = len(V0)
    traj = np.empty((n_steps, d))
    s = np.asarray(V0, float).copy()
    for i in range(n_steps):
        traj[i] = s
        f = lambda u: predict(u.reshape(1, -1)).ravel()
        k1 = f(s); k2 = f(s + 0.5 * dt * k1); k3 = f(s + 0.5 * dt * k2); k4 = f(s + dt * k3)
        s = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (not np.all(np.isfinite(s))) or np.max(np.abs(s)) > blowup:
            return traj[:i + 1], False
    return traj, True


# ----------------------------------------------------------------------------- #
# Metrics
# ----------------------------------------------------------------------------- #
def nmse(pred, true):
    true = np.asarray(true); pred = np.asarray(pred)
    denom = np.sum((true - true.mean()) ** 2)
    if denom < 1e-12:
        return np.nan
    return float(np.sum((pred - true) ** 2) / denom)


def acf(x, maxlag):
    x = np.asarray(x) - np.mean(x)
    var = np.dot(x, x)
    if var < 1e-12:
        return np.zeros(maxlag + 1)
    out = np.empty(maxlag + 1)
    for k in range(maxlag + 1):
        out[k] = np.dot(x[:len(x) - k], x[k:]) / var
    return out


def corr_dim(x, m=3, tau=10, n_pts=4000, n_r=30, seed=0):
    """Grassberger-Procaccia correlation dimension estimate on delay embedding.
    Slope fit in the small-r scaling region (C in [0.005, 0.2])."""
    V = delay_embed(x, m, tau)
    if len(V) < 50:
        return np.nan
    rng = np.random.default_rng(seed)
    if len(V) > n_pts:
        V = V[rng.choice(len(V), n_pts, replace=False)]
    D = pdist(V)
    D = D[D > 0]
    if len(D) < 10:
        return np.nan
    rs = np.logspace(np.log10(np.percentile(D, 0.1)), np.log10(np.percentile(D, 40)), n_r)
    C = np.array([(D < r).mean() for r in rs])
    mask = (C > 0.005) & (C < 0.2) & (rs > 0)
    if mask.sum() < 3:
        return np.nan
    slope = np.polyfit(np.log(rs[mask]), np.log(C[mask]), 1)[0]
    return float(slope)


# ----------------------------------------------------------------------------- #
# Fitting routines
# ----------------------------------------------------------------------------- #
def fit_pysindy(coord_list, degree, threshold):
    """Fit SINDy (pysindy STLSQ + PolynomialLibrary) on a list of coord trajectories.
    Returns (Xi (n_feat,d), predict_fn)."""
    lib = ps.PolynomialLibrary(degree=degree, include_bias=True)
    opt = ps.STLSQ(threshold=threshold, alpha=ALPHA, max_iter=50)
    model = ps.SINDy(feature_library=lib, optimizer=opt)
    model.fit(coord_list, t=DT)  # pysindy 2.x: list of trajectories with scalar dt
    Xi = model.optimizer.coef_.T  # (n_feat, d)
    return Xi, make_predict(Xi, degree)


def _bump(L, p=6):
    s = np.linspace(-1.0, 1.0, L)
    phi = (1.0 - s ** 2) ** p
    dphi_ds = -2 * p * s * (1.0 - s ** 2) ** (p - 1)
    m = (L - 1) / 2.0
    dphi_dt = dphi_ds / (m * DT)   # ds/dt = 1/(m*dt)
    return phi, dphi_dt


def fit_weak(coord_list, degree, threshold, m=25, p=6, stride=None):
    """Weak / integral SINDy on delay coords. Derivative-free: integrate test
    functions against the data.  G @ Xi = B,  B = -int(phi' * V),  G = int(phi * Theta)."""
    L = 2 * m + 1
    if stride is None:
        stride = m  # ~50% overlap
    phi, dphi = _bump(L, p)
    pf = PolynomialFeatures(degree=degree, include_bias=True)
    G_rows, B_rows = [], []
    trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))  # numpy 2.x renamed trapz
    for V in coord_list:
        Theta = pf.fit_transform(V)  # (T, n_feat)
        T = len(V)
        for start in range(0, T - L, stride):
            w = slice(start, start + L)
            Vw = V[w]                       # (L, d)
            Thw = Theta[w]                  # (L, n_feat)
            B_rows.append(-trapz(dphi[:, None] * Vw, dx=DT, axis=0))     # (d,)
            G_rows.append(trapz(phi[:, None] * Thw, dx=DT, axis=0))      # (n_feat,)
    G = np.array(G_rows)   # (K, n_feat)
    B = np.array(B_rows)   # (K, d)
    Xi = stlsq_manual(G, B, threshold=threshold)  # (n_feat, d)
    return Xi, make_predict(Xi, degree)


# ----------------------------------------------------------------------------- #
# Evaluation
# ----------------------------------------------------------------------------- #
def eval_forecast(predict, test_list, embed_fn, blowup, n_starts=4):
    """embed_fn(x, t0) -> initial state vector V0 tracking x as coord 0.
    Returns dict horizon->mean NMSE, and stability rate over starts."""
    maxH = max(HORIZONS)
    res = {H: [] for H in HORIZONS}
    stable_flags = []
    for x_full in test_list:
        x = x_full[:, 0]
        # choose starts leaving room for embedding window and horizon
        lo = 0
        hi = len(x) - maxH - 400
        if hi <= lo:
            continue
        starts = np.linspace(lo, hi, n_starts).astype(int)
        for t0 in starts:
            V0 = embed_fn(x, t0)
            if V0 is None:
                continue
            traj, stable = rk4_sim(predict, V0, maxH + 1, blowup)
            stable_flags.append(stable)
            pred_x = traj[:, 0]
            for H in HORIZONS:
                if len(pred_x) <= H:
                    res[H].append(np.nan)
                else:
                    res[H].append(nmse(pred_x[:H], x[t0:t0 + H]))
    out = {H: float(np.nanmean(v)) if len(v) else np.nan for H, v in res.items()}
    stab = float(np.mean(stable_flags)) if stable_flags else 0.0
    return out, stab


def eval_attractor(predict, x_true_ref, blowup, d_free, embed_fn_free, tau_cd=10,
                   n_free=8000, burn=1000):
    """Long free-run; compare attractor statistics to the true x reference."""
    V0 = embed_fn_free()
    traj, stable = rk4_sim(predict, V0, n_free + burn, blowup)
    if (not stable) or len(traj) < burn + 2000:
        return {'free_stable': False}
    xm = traj[burn:, 0]
    # correlation dimension (model vs true, same estimator for fairness)
    d2_model = corr_dim(xm, m=3, tau=tau_cd)
    d2_true = corr_dim(x_true_ref, m=3, tau=tau_cd)
    # ACF L2 distance over ~3 time units
    maxlag = 300
    acf_m = acf(xm, maxlag); acf_t = acf(x_true_ref, maxlag)
    acf_l2 = float(np.sqrt(np.mean((acf_m - acf_t) ** 2)))
    # x-marginal Wasserstein (normalized by true std)
    w = wasserstein_distance(xm, x_true_ref) / (np.std(x_true_ref) + 1e-9)
    return {
        'free_stable': True,
        'x_mean': float(xm.mean()), 'x_std': float(xm.std()),
        'x_min': float(xm.min()), 'x_max': float(xm.max()),
        'D2_model': d2_model, 'D2_true': d2_true,
        'acf_l2': acf_l2, 'wass_norm': float(w),
        '_free_x': xm,
    }


# ----------------------------------------------------------------------------- #
# Main
# ----------------------------------------------------------------------------- #
def main():
    t_start = time.time()
    print(f"[setup] dt={DT}, Lyapunov time ~{T_LYAP} ({LT_STEPS} steps), horizons={HORIZONS} steps")
    train, test = make_data()
    x_train_list = [tr[:, 0] for tr in train]
    x_ref = test[0][:, 0]   # true reference for attractor stats
    xmax = max(np.max(np.abs(t[:, 0])) for t in train)
    print(f"[data] {len(train)} train / {len(test)} test trajs, |x|max~{xmax:.1f}")

    rows = []

    # ------- CONTROL: full-state SINDy on (x,y,z) ------- #
    print("\n[control] full-state SINDy on (x,y,z)...")
    Xi_full, _ = fit_pysindy(train, degree=2, threshold=0.1)
    Xi_true = np.zeros_like(Xi_full)
    # feature order deg2 3D: 1,x,y,z,x^2,xy,xz,y^2,yz,z^2  (idx 0..9)
    Xi_true[1, 0] = -SIGMA; Xi_true[2, 0] = SIGMA
    Xi_true[1, 1] = RHO; Xi_true[2, 1] = -1.0; Xi_true[6, 1] = -1.0
    Xi_true[3, 2] = -BETA; Xi_true[5, 2] = 1.0
    support_true = np.abs(Xi_true) > 0
    support_found = np.abs(Xi_full) > 0
    coef_err = float(np.max(np.abs(Xi_full - Xi_true)))
    rel_err = float(np.max(np.abs((Xi_full[support_true] - Xi_true[support_true]) / Xi_true[support_true])))
    exact_support = bool(np.array_equal(support_true, support_found))
    print(f"  identified nonzero terms: {int(support_found.sum())} (true has {int(support_true.sum())}); "
          f"support exact = {exact_support}")
    print(f"  max abs coef err = {coef_err:.3e}; max rel coef err on true support = {rel_err:.3%}")
    print(f"  --> pipeline {'RECOVERS Lorenz (sanity OK)' if (exact_support and rel_err < 0.05) else 'CHECK'}")

    # ------- M1: delay-embedding SINDy (differential) ------- #
    print("\n[M1] delay-embedding SINDy (differential, pysindy STLSQ)...")
    for d, tau, deg, th in itertools.product([3, 5, 7], [5, 10], [2, 3], [0.05]):
        try:
            coords = [delay_embed(x, d, tau) for x in x_train_list]
            Xi, predict = fit_pysindy(coords, deg, th)
            blowup = 10 * xmax
            embed_fn = lambda x, t0, d=d, tau=tau: (
                np.array([x[t0 + k * tau] for k in range(d)])
                if t0 + (d - 1) * tau < len(x) else None)
            fc, stab = eval_forecast(predict, test, embed_fn, blowup)
            rows.append(dict(method='M1_delay_diff', d=d, tau=tau, deg=deg, th=th,
                             nz=int(np.sum(np.abs(Xi) > 0)),
                             nmse_0p5LT=fc[HORIZONS[0]], nmse_1LT=fc[HORIZONS[1]],
                             nmse_2LT=fc[HORIZONS[2]], fc_stable=stab))
            print(f"  d={d} tau={tau} deg={deg} th={th}: nz={int(np.sum(np.abs(Xi)>0)):3d} "
                  f"stable={stab:.2f} NMSE@0.5LT={fc[HORIZONS[0]]:.3g} @1LT={fc[HORIZONS[1]]:.3g} @2LT={fc[HORIZONS[2]]:.3g}")
        except Exception as e:
            print(f"  d={d} tau={tau} deg={deg} th={th}: ERROR {e}")

    # ------- M2: weak/integral SINDy on delay embedding ------- #
    print("\n[M2] weak/integral SINDy on delay embedding...")
    for d, tau, deg, th in itertools.product([3, 5, 7], [5, 10], [2, 3], [0.05]):
        try:
            coords = [delay_embed(x, d, tau) for x in x_train_list]
            Xi, predict = fit_weak(coords, deg, th)
            blowup = 10 * xmax
            embed_fn = lambda x, t0, d=d, tau=tau: (
                np.array([x[t0 + k * tau] for k in range(d)])
                if t0 + (d - 1) * tau < len(x) else None)
            fc, stab = eval_forecast(predict, test, embed_fn, blowup)
            rows.append(dict(method='M2_delay_weak', d=d, tau=tau, deg=deg, th=th,
                             nz=int(np.sum(np.abs(Xi) > 0)),
                             nmse_0p5LT=fc[HORIZONS[0]], nmse_1LT=fc[HORIZONS[1]],
                             nmse_2LT=fc[HORIZONS[2]], fc_stable=stab))
            print(f"  d={d} tau={tau} deg={deg} th={th}: nz={int(np.sum(np.abs(Xi)>0)):3d} "
                  f"stable={stab:.2f} NMSE@0.5LT={fc[HORIZONS[0]]:.3g} @1LT={fc[HORIZONS[1]]:.3g} @2LT={fc[HORIZONS[2]]:.3g}")
        except Exception as e:
            print(f"  d={d} tau={tau} deg={deg} th={th}: ERROR {e}")

    # ------- M3: SINDy on derivative coords (x, xdot, xddot) ------- #
    print("\n[M3] SINDy on derivative coords (x, xdot, xddot)...")
    Wmax = None
    for deg, th in itertools.product([2, 3, 4], [0.02, 0.05, 0.1]):
        try:
            coords = [deriv_coords(x) for x in x_train_list]
            if Wmax is None:
                Wmax = max(np.max(np.abs(c)) for c in coords)
            Xi, predict = fit_pysindy(coords, deg, th)
            blowup = 10 * Wmax
            def embed_fn(x, t0):
                xd = np.gradient(x, DT); xdd = np.gradient(xd, DT)
                return np.array([x[t0], xd[t0], xdd[t0]])
            fc, stab = eval_forecast(predict, test, embed_fn, blowup)
            rows.append(dict(method='M3_deriv', d=3, tau=0, deg=deg, th=th,
                             nz=int(np.sum(np.abs(Xi) > 0)),
                             nmse_0p5LT=fc[HORIZONS[0]], nmse_1LT=fc[HORIZONS[1]],
                             nmse_2LT=fc[HORIZONS[2]], fc_stable=stab))
            print(f"  deg={deg} th={th}: nz={int(np.sum(np.abs(Xi)>0)):3d} "
                  f"stable={stab:.2f} NMSE@0.5LT={fc[HORIZONS[0]]:.3g} @1LT={fc[HORIZONS[1]]:.3g} @2LT={fc[HORIZONS[2]]:.3g}")
        except Exception as e:
            print(f"  deg={deg} th={th}: ERROR {e}")

    # ------- write grid CSV ------- #
    import csv
    csv_path = os.path.join(OUTDIR, 'grid_results.csv')
    with open(csv_path, 'w', newline='') as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader(); wtr.writerows(rows)
    print(f"\n[write] {csv_path}")

    # ------- accuracy-vs-stability tradeoff (key evidence) ------- #
    print("\n[tradeoff] best short-horizon forecast vs stability, per method:")
    tradeoff = {}
    for meth in ['M1_delay_diff', 'M2_delay_weak', 'M3_deriv']:
        mr = [r for r in rows if r['method'] == meth]
        stable_cfgs = [r for r in mr if r['fc_stable'] >= 0.99 and np.isfinite(r['nmse_1LT'])]
        acc_all = [r for r in mr if np.isfinite(r['nmse_0p5LT'])]
        best_acc = min(acc_all, key=lambda r: r['nmse_0p5LT']) if acc_all else None
        best_stable = min(stable_cfgs, key=lambda r: r['nmse_1LT']) if stable_cfgs else None
        tradeoff[meth] = {
            'n_configs': len(mr),
            'n_fully_stable': len(stable_cfgs),
            'best_accuracy_any': (None if best_acc is None else
                dict(cfg=dict(d=best_acc['d'], tau=best_acc['tau'], deg=best_acc['deg'], th=best_acc['th']),
                     nmse_0p5LT=best_acc['nmse_0p5LT'], nmse_1LT=best_acc['nmse_1LT'],
                     fc_stable=best_acc['fc_stable'])),
            'best_among_fully_stable': (None if best_stable is None else
                dict(cfg=dict(d=best_stable['d'], tau=best_stable['tau'], deg=best_stable['deg'], th=best_stable['th']),
                     nmse_0p5LT=best_stable['nmse_0p5LT'], nmse_1LT=best_stable['nmse_1LT'])),
        }
        ba = tradeoff[meth]['best_accuracy_any']; bs = tradeoff[meth]['best_among_fully_stable']
        print(f"  {meth}: fully-stable {len(stable_cfgs)}/{len(mr)} configs")
        if ba: print(f"     lowest NMSE@0.5LT (any): {ba['nmse_0p5LT']:.3g} "
                     f"(stable={ba['fc_stable']:.2f})  <- accurate configs tend to be UNSTABLE")
        if bs: print(f"     best fully-stable NMSE@1LT: {bs['nmse_1LT']:.3g}  "
                     f"(NMSE>=1 => no better than predicting the mean)")

    # ------- pick best config per method (min NMSE@1LT among stable) & attractor eval ------- #
    print("\n[attractor] evaluating best stable config per method...")
    best = {}
    for meth in ['M1_delay_diff', 'M2_delay_weak', 'M3_deriv']:
        cand = [r for r in rows if r['method'] == meth and r['fc_stable'] >= 0.99
                and np.isfinite(r['nmse_1LT'])]
        if not cand:
            cand = [r for r in rows if r['method'] == meth and np.isfinite(r['nmse_1LT'])]
        if not cand:
            best[meth] = None; continue
        best[meth] = min(cand, key=lambda r: r['nmse_1LT'])

    attr_summary = {}
    plot_free = {}
    for meth, r in best.items():
        if r is None:
            attr_summary[meth] = {'note': 'no finite-NMSE config'}; continue
        d, tau, deg, th = r['d'], r['tau'], r['deg'], r['th']
        if meth == 'M1_delay_diff':
            coords = [delay_embed(x, d, tau) for x in x_train_list]
            Xi, predict = fit_pysindy(coords, deg, th); blow = 10 * xmax
            V0 = np.array([x_ref[k * tau] for k in range(d)])
            ef = lambda: V0
        elif meth == 'M2_delay_weak':
            coords = [delay_embed(x, d, tau) for x in x_train_list]
            Xi, predict = fit_weak(coords, deg, th); blow = 10 * xmax
            V0 = np.array([x_ref[k * tau] for k in range(d)])
            ef = lambda: V0
        else:
            coords = [deriv_coords(x) for x in x_train_list]
            Xi, predict = fit_pysindy(coords, deg, th); blow = 10 * Wmax
            xd = np.gradient(x_ref, DT); xdd = np.gradient(xd, DT)
            V0 = np.array([x_ref[0], xd[0], xdd[0]])
            ef = lambda: V0
        a = eval_attractor(predict, x_ref, blow, d, ef)
        if a.get('free_stable'):
            plot_free[meth] = a.pop('_free_x')
        attr_summary[meth] = {**{'config': dict(d=d, tau=tau, deg=deg, th=th),
                                 'nmse_1LT': r['nmse_1LT'], 'nmse_2LT': r['nmse_2LT']}, **a}
        print(f"  {meth} best {dict(d=d,tau=tau,deg=deg,th=th)}: {json.dumps({k:v for k,v in a.items() if not k.startswith('_')}, default=str)}")

    # reference D2 on true x for calibration
    d2_ref = corr_dim(x_ref, m=3, tau=10)
    print(f"  [ref] true-x correlation dimension D2 ~ {d2_ref:.3f} (Lorenz literature ~2.06)")

    # ------- summary json ------- #
    summary = {
        'setup': dict(dt=DT, t_lyap=T_LYAP, lt_steps=LT_STEPS, horizons_steps=HORIZONS,
                      n_train=len(train), n_test=len(test)),
        'control_full_state': dict(max_abs_coef_err=coef_err, max_rel_coef_err=rel_err,
                                    support_exact=exact_support,
                                    n_terms_found=int(support_found.sum()),
                                    n_terms_true=int(support_true.sum())),
        'true_x_D2': d2_ref,
        'accuracy_vs_stability': tradeoff,
        'best_per_method': attr_summary,
        'runtime_sec': round(time.time() - t_start, 1),
    }
    with open(os.path.join(OUTDIR, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"[write] {os.path.join(OUTDIR, 'summary.json')}")

    # ------- plots ------- #
    make_plots(best, x_train_list, x_ref, test, xmax, Wmax, plot_free, d2_ref)
    print(f"\n[done] runtime {summary['runtime_sec']}s")
    return summary


def make_plots(best, x_train_list, x_ref, test, xmax, Wmax, plot_free, d2_ref):
    # Attractor reconstruction: 2D delay projection (x(t) vs x(t+tau))
    tau_p = 10
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    xv = x_ref
    axes[0].plot(xv[:-tau_p], xv[tau_p:], lw=0.3, color='k')
    axes[0].set_title(f'TRUE Lorenz-x\n(delay proj, D2~{d2_ref:.2f})')
    axes[0].set_xlabel('x(t)'); axes[0].set_ylabel(f'x(t+{tau_p})')
    for ax, meth in zip(axes[1:], ['M1_delay_diff', 'M2_delay_weak', 'M3_deriv']):
        if meth in plot_free:
            xm = plot_free[meth]
            ax.plot(xm[:-tau_p], xm[tau_p:], lw=0.3, color='C0')
            ax.set_title(f'{meth}\nfree-run (stable)')
        else:
            ax.text(0.5, 0.5, f'{meth}\nunstable /\nno free-run', ha='center', va='center',
                    transform=ax.transAxes)
            ax.set_title(meth)
        ax.set_xlabel('x(t)'); ax.set_ylabel(f'x(t+{tau_p})')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'attractor_reconstruction.png'), dpi=110)
    plt.close()

    # Short-horizon forecast overlay (best config per method), one test start
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    x = test[0][:, 0]
    t0 = 200
    H = 2 * LT_STEPS
    tt = np.arange(H) * DT
    for ax, meth in zip(axes, ['M1_delay_diff', 'M2_delay_weak', 'M3_deriv']):
        r = best[meth]
        ax.plot(tt, x[t0:t0 + H], 'k-', lw=1.6, label='true x')
        if r is not None:
            d, tau, deg, th = r['d'], r['tau'], r['deg'], r['th']
            if meth == 'M1_delay_diff':
                coords = [delay_embed(xx, d, tau) for xx in x_train_list]
                Xi, predict = fit_pysindy(coords, deg, th); blow = 10 * xmax
                V0 = np.array([x[t0 + k * tau] for k in range(d)])
            elif meth == 'M2_delay_weak':
                coords = [delay_embed(xx, d, tau) for xx in x_train_list]
                Xi, predict = fit_weak(coords, deg, th); blow = 10 * xmax
                V0 = np.array([x[t0 + k * tau] for k in range(d)])
            else:
                coords = [deriv_coords(xx) for xx in x_train_list]
                Xi, predict = fit_pysindy(coords, deg, th); blow = 10 * Wmax
                xd = np.gradient(x, DT); xdd = np.gradient(xd, DT)
                V0 = np.array([x[t0], xd[t0], xdd[t0]])
            traj, stable = rk4_sim(predict, V0, H + 1, blow)
            n = min(len(traj), H)
            ax.plot(tt[:n], traj[:n, 0], 'C3--', lw=1.4,
                    label=f'{meth} (NMSE@1LT={r["nmse_1LT"]:.2g})')
        ax.axvline(T_LYAP, color='gray', ls=':', lw=1)
        ax.axvline(2 * T_LYAP, color='gray', ls=':', lw=1)
        ax.set_ylabel('x'); ax.legend(loc='upper right', fontsize=8)
        ax.set_ylim(-30, 30)
    axes[-1].set_xlabel('time (dotted = 1,2 Lyapunov times)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'forecast_overlay.png'), dpi=110)
    plt.close()

    # ACF overlay
    fig, ax = plt.subplots(figsize=(8, 4.5))
    maxlag = 300
    lags = np.arange(maxlag + 1) * DT
    ax.plot(lags, acf(x_ref, maxlag), 'k-', lw=2, label='true x')
    for meth in ['M1_delay_diff', 'M2_delay_weak', 'M3_deriv']:
        if meth in plot_free:
            ax.plot(lags, acf(plot_free[meth], maxlag), '--', lw=1.4, label=meth)
    ax.set_xlabel('lag (time units)'); ax.set_ylabel('autocorrelation of x')
    ax.set_title('x autocorrelation: true vs network-free reconstructions')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'acf_overlay.png'), dpi=110)
    plt.close()
    print(f"[write] plots -> {OUTDIR}")


if __name__ == '__main__':
    main()
