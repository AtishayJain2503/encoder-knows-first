"""Revision fix A -- label-free hidden-layer selection.

The paper uses "a hidden layer" (Phi_ell) without stating which one or how a
practitioner picks it WITHOUT ground truth. This script closes that gap.

Rule (label-free): choose the layer whose ridge probe best reconstructs the
FINITE-DIFFERENCE targets, i.e. argmax over layers of R^2(probe, Xdot_FD).
Xdot_FD needs no ground-truth equation, so the rule is deployable.

Validation (uses ground truth, reported only to check the rule): does the
label-free pick coincide with the layer that minimizes the ground-truth field
NMSE? If yes on every seed, the rule is safe to state as "the drop-in default".

NOTE: `layer_ablation.py` fits the probe to FD targets (correct) but scores
R^2/NMSE against f_true -- that R^2 is NOT label-free. This script adds the
FD-target R^2 (`r2_fd`, the selection criterion) alongside the ground-truth
NMSE (`nmse_gt`, validation only).

Run (per seed, reuses existing checkpoints -- no retraining):
    python scripts/rev_layer_selection.py --system lorenz --wd 0.1 --seeds 0
    python scripts/rev_layer_selection.py --system lorenz --wd 0.1 --seeds 0 1 2 3 4
Out: results/revision/layer_selection_<system>.{md,csv}
"""
import sys, os, glob, csv, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from systems import get_system
from models.mlp_ode import MLPODE

# first / second / third Tanh activation outputs in model.net
LAYERS = {'Layer 1 (shallow)': 1, 'Layer 2 (middle)': 3, 'Layer 3 (deep)': 5}
RIDGE = 1e-6  # matches layer_ablation.py


def probe_layer(ckpt_path, state_dim, eval_trajs, dt, true_rhs, layer_idx, device='cpu'):
    """Fit ridge probe (layer activations -> FD targets); return FD-R^2 and GT-NMSE."""
    model = MLPODE(state_dim=state_dim)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    nm, ns = ckpt.get('norm_mean'), ckpt.get('norm_std')
    if nm is not None:
        nm, ns = nm.to(device), ns.to(device).clamp(min=1e-6)

    trajs = eval_trajs.to(device)
    _, _, D = trajs.shape
    X = trajs[:, 1:-1, :].reshape(-1, D)
    f_fd = ((trajs[:, 2:, :] - trajs[:, :-2, :]) / (2.0 * dt)).reshape(-1, D).cpu().numpy()
    X_norm = (X - nm) / ns if nm is not None else X

    act = {}
    h = model.net[layer_idx].register_forward_hook(lambda m, i, o: act.__setitem__('h', o.detach()))
    with torch.no_grad():
        model(torch.tensor(0.0, device=device), X_norm)
    h.remove()
    Phi = act['h'].cpu().numpy()

    W = np.linalg.solve(Phi.T @ Phi + RIDGE * np.eye(Phi.shape[1]), Phi.T @ f_fd)
    f_probe = Phi @ W

    # label-free selection criterion: R^2 against the FD targets
    ss_tot_fd = np.sum((f_fd - f_fd.mean(0)) ** 2)
    r2_fd = 1.0 - np.sum((f_fd - f_probe) ** 2) / ss_tot_fd if ss_tot_fd > 0 else 0.0

    # validation only: NMSE against the true field
    with torch.no_grad():
        f_true = true_rhs(torch.tensor(0.0), X).cpu().numpy()
    mask = np.abs(f_true) > 1e-10
    nmse_gt = (np.mean((f_probe[mask] - f_true[mask]) ** 2) / np.mean(f_true[mask] ** 2)
               if mask.sum() else float('nan'))
    return float(r2_fd), float(nmse_gt)


def find_final_ckpt(system, wd, seed):
    new = glob.glob(os.path.join('checkpoints', system, 'noise_0.0',
                                 f'{system}_wd{wd}_seed{seed}_noise0.0_step*.pt'))
    old = glob.glob(os.path.join('checkpoints', f'{system}_wd{wd}_seed{seed}_step*.pt'))
    ck = new or old
    if not ck:
        return None
    return max(ck, key=lambda p: int(p.split('step')[-1].split('.')[0].split('_')[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', required=True)
    ap.add_argument('--wd', default='0.1')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    system = get_system(args.system)
    ddir = os.path.join('data', args.system)
    eval_trajs = torch.load(os.path.join(ddir, 'eval.pt'), weights_only=False)['trajs']
    t_eval = torch.load(os.path.join(ddir, 't_eval.pt'), weights_only=False)
    dt = float(t_eval[1] - t_eval[0])

    os.makedirs('results/revision', exist_ok=True)
    rows, agree = [], []
    names = list(LAYERS)
    for seed in args.seeds:
        ck = find_final_ckpt(args.system, args.wd, seed)
        if ck is None:
            print(f"[skip] no checkpoint for {args.system} wd{args.wd} seed{seed}")
            continue
        r2s, nmses = {}, {}
        for name, idx in LAYERS.items():
            r2, nmse = probe_layer(ck, system.state_dim, eval_trajs, dt, system.rhs, idx, args.device)
            r2s[name], nmses[name] = r2, nmse
            rows.append([args.system, seed, name, r2, nmse])
        pick_labelfree = max(names, key=lambda n: r2s[n])     # deployable choice
        best_gt = min(names, key=lambda n: nmses[n])          # validation target
        ok = (pick_labelfree == best_gt)
        agree.append(ok)
        print(f"[{args.system} seed{seed}] label-free pick = {pick_labelfree} "
              f"(R2_fd={r2s[pick_labelfree]:.4f}) | GT-best = {best_gt} "
              f"(NMSE={nmses[best_gt]:.2e}) | {'AGREE' if ok else 'DISAGREE'}")

    with open(f'results/revision/layer_selection_{args.system}.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['system', 'seed', 'layer', 'r2_fd_labelfree', 'nmse_ground_truth'])
        w.writerows(rows)

    n_ok = sum(agree)
    md = [f"# Fix A -- label-free layer selection ({args.system})\n",
          "Rule: pick layer = argmax R^2(probe, FD targets) (no ground truth).",
          "Validation: does it match argmin ground-truth field NMSE?\n",
          f"**Agreement: {n_ok}/{len(agree)} seeds** the label-free pick equals the GT-best layer.\n",
          "| system | seed | layer | R2_fd (label-free) | NMSE (ground truth) |",
          "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.4f} | {r[4]:.2e} |")
    with open(f'results/revision/layer_selection_{args.system}.md', 'w') as fh:
        fh.write("\n".join(md))
    print(f"\nAgreement {n_ok}/{len(agree)} seeds. "
          f"[wrote results/revision/layer_selection_{args.system}.md and .csv]")


if __name__ == '__main__':
    main()
