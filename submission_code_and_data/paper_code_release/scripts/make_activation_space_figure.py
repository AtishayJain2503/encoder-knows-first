"""Activation-space visualization of the last hidden layer (the space the probe
reads the equation from). Loads a trained Lorenz surrogate, hooks the last hidden
Tanh layer, PCA-projects the activations, and shows (a) the reconstructed attractor
geometry in the layer's own PCA space, (b) how few components carry the variance
(low effective rank), and (c) that a linear probe from this space matches the true
field. No retraining. Run: python scripts/make_activation_space_figure.py
"""
import sys, os, glob
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from systems import get_system
from models.mlp_ode import MLPODE

OUT = "submission 3/figures/fig14_activation_space"
CKPT_GLOB = "checkpoints/lorenz/noise_0.0/lorenz_wd0.1_seed0_noise0.0_step*.pt"
HIDDEN_IDX = 1  # readout layer: shallow Tanh (net[1]) = the label-free-selected layer for Lorenz


def main():
    ck = sorted(glob.glob(CKPT_GLOB),
                key=lambda p: int(p.split('step')[-1].split('.')[0]))[-1]
    system = get_system('lorenz')
    ev = torch.load('data/lorenz/eval.pt', weights_only=False)['trajs']
    t_eval = torch.load('data/lorenz/t_eval.pt', weights_only=False)
    dt = float(t_eval[1] - t_eval[0])

    model = MLPODE(state_dim=system.state_dim)
    ckpt = torch.load(ck, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state']); model.eval()
    nm, ns = ckpt.get('norm_mean'), ckpt.get('norm_std')

    X = ev[:, 1:-1, :].reshape(-1, system.state_dim)
    fd = ((ev[:, 2:, :] - ev[:, :-2, :]) / (2 * dt)).reshape(-1, system.state_dim).numpy()
    Xn = (X - nm) / ns.clamp(min=1e-6) if nm is not None else X

    act = {}
    h = model.net[HIDDEN_IDX].register_forward_hook(lambda m, i, o: act.__setitem__('h', o.detach()))
    with torch.no_grad():
        model(torch.tensor(0.0), Xn)
    h.remove()
    Phi = act['h'].numpy()                      # (M, 64)
    Xnp = X.numpy()

    # subsample for a legible scatter
    rng_idx = np.linspace(0, len(Phi) - 1, min(6000, len(Phi))).astype(int)
    P = PCA(n_components=10).fit(Phi)
    Z = P.transform(Phi)
    evr = P.explained_variance_ratio_
    # effective rank (participation ratio) of the full covariance
    ev_all = PCA().fit(Phi).explained_variance_
    pr = (ev_all.sum() ** 2) / (ev_all ** 2).sum()

    # linear probe from activations -> FD field (the readout), for panel (c)
    W = np.linalg.solve(Phi.T @ Phi + 1e-6 * np.eye(Phi.shape[1]), Phi.T @ fd)
    fhat = Phi @ W

    plt.rcParams.update({'font.size': 12})
    fig = plt.figure(figsize=(16.5, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.35)

    # (a) attractor in the layer's PCA space, colored by state x (lobe identity)
    ax = fig.add_subplot(gs[0], projection='3d')
    sc = ax.scatter(Z[rng_idx, 0], Z[rng_idx, 1], Z[rng_idx, 2],
                    c=Xnp[rng_idx, 0], cmap='coolwarm', s=2, alpha=0.5)
    ax.view_init(elev=22, azim=135)
    ax.set_title("(a)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_zlabel("PC3", labelpad=-2); ax.zaxis.set_rotate_label(False)
    fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.16, label="$x$")

    # (b) variance concentrates in a few PCs -> low effective rank
    ax = fig.add_subplot(gs[1])
    k = np.arange(1, 11)
    ax.bar(k, evr[:10], color='#4C78A8')
    ax.plot(k, np.cumsum(evr[:10]), '-o', color='#E45756', label='cumulative')
    ax.axhline(0.99, ls='--', c='gray', lw=1)
    ax.set_title("(b)")
    ax.set_xlabel("principal component"); ax.set_ylabel("explained variance ratio")
    ax.set_xticks(k); ax.legend(loc='center right')

    # (c) linear probe from this space matches the true field
    ax = fig.add_subplot(gs[2])
    ax.scatter(fd[rng_idx, 0], fhat[rng_idx, 0], s=2, alpha=0.4, color='#4C78A8', label='$\\dot x$')
    ax.scatter(fd[rng_idx, 2], fhat[rng_idx, 2], s=2, alpha=0.4, color='#F58518', label='$\\dot z$')
    lim = [fd.min(), fd.max()]
    ax.plot(lim, lim, 'k--', lw=1)
    ax.set_title("(c)")
    ax.set_xlabel("true derivative"); ax.set_ylabel("probe reconstruction"); ax.legend()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + ".pdf", bbox_inches='tight')
    fig.savefig(OUT + ".png", dpi=150, bbox_inches='tight')
    print(f"participation ratio = {pr:.2f}; top-3 PC var = {evr[:3].sum():.3f}")
    print(f"wrote {OUT}.pdf and .png")


if __name__ == '__main__':
    main()
