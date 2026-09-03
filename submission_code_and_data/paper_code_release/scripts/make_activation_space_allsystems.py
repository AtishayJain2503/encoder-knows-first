"""Cross-system activation-space visualization (companion to the Lorenz fig14).
For each of the 4 systems, PCA-projects the probed (shallow) hidden layer's
activations and shows the recovered manifold in a 2x2 grid, colored by a state
coordinate. Uses committed checkpoints + data; no retraining.
Run: python scripts/make_activation_space_allsystems.py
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

OUT = "submission 3/figures/fig16_activation_space_allsystems"
HIDDEN_IDX = 1  # shallow readout layer
SYS = [('lorenz', 'Lorenz'), ('duffing', 'Duffing'),
       ('van_der_pol', 'Van der Pol'), ('sho', 'SHO')]


def activations(system_name):
    ck = glob.glob(f"checkpoints/{system_name}/noise_0.0/{system_name}_wd0.1_seed0_noise0.0_step*.pt")
    if not ck:
        return None
    ck = sorted(ck, key=lambda p: int(p.split('step')[-1].split('.')[0]))[-1]
    system = get_system(system_name)
    ev = torch.load(f'data/{system_name}/eval.pt', weights_only=False)['trajs']
    model = MLPODE(state_dim=system.state_dim)
    c = torch.load(ck, map_location='cpu', weights_only=False)
    model.load_state_dict(c['model_state']); model.eval()
    nm, ns = c.get('norm_mean'), c.get('norm_std')
    X = ev[:, 1:-1, :].reshape(-1, system.state_dim)
    Xn = (X - nm) / ns.clamp(min=1e-6) if nm is not None else X
    act = {}
    h = model.net[HIDDEN_IDX].register_forward_hook(lambda m, i, o: act.__setitem__('h', o.detach()))
    with torch.no_grad():
        model(torch.tensor(0.0), Xn)
    h.remove()
    Phi = act['h'].numpy()
    Z = PCA(n_components=3).fit(Phi)
    var3 = Z.explained_variance_ratio_[:3].sum()
    return Z.transform(Phi), X.numpy(), var3


def main():
    plt.rcParams.update({'font.size': 11})
    fig = plt.figure(figsize=(11, 9))
    for i, (sysname, disp) in enumerate(SYS):
        ax = fig.add_subplot(2, 2, i + 1, projection='3d')
        r = activations(sysname)
        if r is None:
            ax.set_title(f"{disp} (no checkpoint)"); continue
        Z, X, var3 = r
        idx = np.linspace(0, len(Z) - 1, min(5000, len(Z))).astype(int)
        sc = ax.scatter(Z[idx, 0], Z[idx, 1], Z[idx, 2],
                        c=X[idx, 0], cmap='coolwarm', s=2, alpha=0.5)
        ax.view_init(elev=22, azim=135)
        ax.set_title(disp)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        ax.set_zlabel("PC3"); ax.zaxis.set_rotate_label(False)
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + ".pdf", bbox_inches='tight')
    fig.savefig(OUT + ".png", dpi=150, bbox_inches='tight')
    print(f"wrote {OUT}.pdf and .png")


if __name__ == '__main__':
    main()
