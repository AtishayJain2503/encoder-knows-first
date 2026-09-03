"""
Layer ablation: which hidden layer's representation best encodes the dynamics?
Probes all 3 Tanh layers and compares probe quality.
Uses existing checkpoints — no retraining needed.
"""
import sys, os, glob, csv
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from systems import get_system
from models.mlp_ode import MLPODE
from extraction.sindy_extract import try_pysindy


def probe_at_layer(checkpoint_path, model_class, state_dim, eval_trajs,
                   dt, true_rhs_fn, layer_index, device='cpu'):
    """Fit a linear probe at a specific layer and return NMSE."""
    model = model_class(state_dim=state_dim)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()

    norm_mean = ckpt.get('norm_mean')
    norm_std = ckpt.get('norm_std')
    if norm_mean is not None:
        norm_mean = norm_mean.to(device)
        norm_std = norm_std.to(device).clamp(min=1e-6)

    # Build trajectory interior points + FD derivatives
    trajs = eval_trajs.to(device)
    n_traj, T, D = trajs.shape
    X = trajs[:, 1:-1, :].reshape(-1, D)
    f_fd = ((trajs[:, 2:, :] - trajs[:, :-2, :]) / (2.0 * dt)).reshape(-1, D)

    # Normalize for network input
    if norm_mean is not None:
        X_norm = (X - norm_mean) / norm_std
    else:
        X_norm = X

    # Hook into the specified layer
    activations = {}
    def hook_fn(module, inp, out):
        activations['h'] = out.detach()
    handle = model.net[layer_index].register_forward_hook(hook_fn)

    with torch.no_grad():
        f_out_norm = model(torch.tensor(0.0, device=device), X_norm)
    handle.remove()

    Phi = activations['h'].cpu().numpy()  # (M, hidden_dim)
    f_fd_np = f_fd.cpu().numpy()

    # True derivatives for ground-truth comparison
    with torch.no_grad():
        f_true = true_rhs_fn(torch.tensor(0.0), X).cpu().numpy()

    # Fit probe: Phi @ W ≈ f_fd
    PtP = Phi.T @ Phi + 1e-6 * np.eye(Phi.shape[1])
    W = np.linalg.solve(PtP, Phi.T @ f_fd_np)
    f_probe = Phi @ W

    # NMSE vs ground truth
    mask = np.abs(f_true) > 1e-10
    if mask.sum() > 0:
        probe_nmse = np.mean((f_probe[mask] - f_true[mask])**2) / np.mean(f_true[mask]**2)
    else:
        probe_nmse = float('nan')

    # R2
    ss_tot = np.sum((f_true - f_true.mean(axis=0))**2)
    ss_res = np.sum((f_true - f_probe)**2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return float(probe_nmse), float(r2), Phi.shape[1]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', required=True)
    ap.add_argument('--wd', type=float, required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    system = get_system(args.system)
    data_path = os.path.join('data', args.system)
    eval_data = torch.load(os.path.join(data_path, 'eval.pt'), weights_only=False)
    eval_trajs = eval_data['trajs']
    t_eval = torch.load(os.path.join(data_path, 't_eval.pt'), weights_only=False)
    dt = float(t_eval[1] - t_eval[0])

    # The 3 Tanh layers to probe
    layers = {
        'Layer 1 (shallow)': 1,   # first Tanh, index 1
        'Layer 2 (middle)':  3,   # second Tanh, index 3
        'Layer 3 (deep)':    5,   # third Tanh, index 5 (= -2, current default)
    }

    # Find checkpoints (handles both old flat structure and new noise_0.0 subfolder structure)
    new_ckpt_dir = os.path.join('checkpoints', args.system, 'noise_0.0')
    new_pattern = f'{args.system}_wd{args.wd}_seed{args.seed}_noise0.0_step*.pt'
    old_pattern = f'{args.system}_wd{args.wd}_seed{args.seed}_step*.pt'
    
    if glob.glob(os.path.join(new_ckpt_dir, new_pattern)):
        pattern = os.path.join(new_ckpt_dir, new_pattern)
        results_dir = os.path.join('results', args.system, 'noise_0.0')
    else:
        pattern = os.path.join('checkpoints', old_pattern)
        results_dir = os.path.join('results', args.system, 'noise_0.0') # Still save results in unified place

    ckpts = sorted(glob.glob(pattern),
                   key=lambda p: int(p.split('step')[-1].split('.')[0].split('_')[0]))

    # Pick 5 representative checkpoints (early, 25%, 50%, 75%, converged)
    if len(ckpts) > 5:
        indices = [0, len(ckpts)//4, len(ckpts)//2, 3*len(ckpts)//4, len(ckpts)-1]
        ckpts = [ckpts[i] for i in indices]

    print(f"Layer Ablation: {args.system} wd={args.wd} seed={args.seed}")
    print(f"Probing {len(ckpts)} checkpoints x {len(layers)} layers")
    print()

    # Header
    print(f"{'Step':>8} | ", end="")
    for name in layers:
        print(f"{name:>22} | ", end="")
    print()
    print("-" * (10 + 25 * len(layers)))

    rows = []
    for ckpt in ckpts:
        step = int(ckpt.split('step')[-1].split('.')[0].split('_')[0])
        row = {'step': step}
        line = f"{step:>8} | "

        for name, idx in layers.items():
            nmse, r2, dim = probe_at_layer(
                ckpt, MLPODE, system.state_dim,
                eval_trajs, dt, system.rhs, idx, args.device
            )
            row[f'{name}_nmse'] = nmse
            row[f'{name}_r2'] = r2
            line += f"NMSE={nmse:.2e} R2={r2:.4f} | "

        print(line)
        rows.append(row)

    # Save
    out = os.path.join(results_dir, f'{args.system}_wd{args.wd}_seed{args.seed}_layer_ablation.csv')
    os.makedirs(results_dir, exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved to {out}")


if __name__ == '__main__':
    main()
