import sys
import os
import argparse
import random
import csv
import torch
import torch.nn.functional as F
import numpy as np
from torchdiffeq import odeint
from torchdiffeq import odeint_adjoint

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from systems import get_system
from models.mlp_ode import MLPODE
from monitoring.spectral_entropy import compute_spectral_entropy


def _fixed_step_size(t_eval: torch.Tensor) -> float:
    if t_eval.numel() < 2:
        return 1.0
    return float((t_eval[1] - t_eval[0]).item())


def compute_ood_gap(model, monitor_ics, monitor_trajs, t_eval, device):
    """Compute mean trajectory MSE on held-out monitoring trajectories."""
    step_size = _fixed_step_size(t_eval)
    with torch.no_grad():
        x0_batch = monitor_ics.to(device)
        x_true_batch = monitor_trajs.to(device)
        try:
            x_pred = odeint(model, x0_batch, t_eval.to(device),
                           method='rk4', options={'step_size': step_size})
            x_pred = x_pred.transpose(0, 1)  # (M, T, state_dim)
            error = F.mse_loss(x_pred, x_true_batch).item()
            if not np.isfinite(error):
                error = 1e6
        except Exception:
            error = 1e6
    return error


def compute_within_class_variance(model, train_ics, train_trajs, t_eval,
                                   device, hook_layer_idx=-2):
    """
    Compute within-class variance of hidden representations grouped by trajectory.
    
    For each training trajectory, we evaluate the model on the trajectory points,
    extract hidden activations, and compute the variance within each trajectory's
    representation cluster. Then average across trajectories.
    
    Collapse of within-class variance indicates the network is organizing
    representations by trajectory structure rather than by individual data points.
    
    Args:
        model: MLPODE instance
        train_ics: (n_train, state_dim) training initial conditions
        train_trajs: (n_train, T, state_dim) training trajectories
        t_eval: (T,) time points (unused, we evaluate on trajectory points directly)
        device: torch device
        hook_layer_idx: layer index for hook (default -2 = penultimate Tanh)
    
    Returns:
        mean_wcv: float, mean within-class variance across trajectories
    """
    activations = {}

    def hook_fn(module, input, output):
        activations['hidden'] = output.detach()

    handle = model.net[hook_layer_idx].register_forward_hook(hook_fn)

    with torch.no_grad():
        # Evaluate model on all points of all trajectories
        traj_points = train_trajs.to(device)  # (N, T, state_dim)
        model(torch.tensor(0.0, device=device), traj_points)
        phi = activations['hidden']  # (N, T, hidden_dim)
        
        # Within-class variance: variance across time T for each trajectory
        var_per_dim = phi.var(dim=1)  # (N, hidden_dim)
        # Average across hidden dims, then average across trajectories
        mean_wcv = var_per_dim.mean().item()

    handle.remove()
    return mean_wcv


def main():
    parser = argparse.ArgumentParser(description='Train Neural ODE with monitoring')
    parser.add_argument('--system', type=str, required=True,
                        choices=['lorenz', 'duffing', 'van_der_pol', 'sho'])
    parser.add_argument('--wd', type=float, required=True, help='Weight decay')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--n_steps', type=int, default=50000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--n_layers', type=int, default=3)
    parser.add_argument('--log_every', type=int, default=2000)
    parser.add_argument('--batch_time', type=int, default=15,
                        help='Number of time steps per training segment')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Number of segments per training batch')
    parser.add_argument('--no_batch', action='store_true',
                        help='Use full-trajectory training instead of batched short segments. '
                            'Required for grokking experiments on non-chaotic systems.')
    parser.add_argument('--n_train_override', type=int, default=None,
                        help='Override number of training trajectories (regenerates data). '
                            'Use 3 for grokking experiments (small enough to memorize).')
    parser.add_argument('--checkpoint_every', type=int, default=5000)
    parser.add_argument('--checkpoint_percentiles', type=float, nargs='+',
                        default=[10, 25, 50, 75],
                        help='Training percentiles at which to save extra checkpoints')
    parser.add_argument('--h_tilde_threshold', type=float, default=None,
                        help='Save a checkpoint when H_tilde first drops below this value. '
                             'If None, uses 0.5 * initial H_tilde as auto-threshold.')
    parser.add_argument('--ht_loss_gate', type=float, default=10.0,
                        help='Only allow H-tilde trigger if training loss is below this value.')
    parser.add_argument('--noise_frac', type=float, default=0.0,
                        help='Fraction of data std to add as Gaussian noise (0=clean, 0.05=5%%)')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    # Update directories to reduce clutter
    args.results_dir = os.path.join(args.results_dir, args.system, f"noise_{args.noise_frac}")
    args.checkpoint_dir = os.path.join(args.checkpoint_dir, args.system, f"noise_{args.noise_frac}")

    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed(args.seed)

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # ---- 1. Get system and data ----
    system = get_system(args.system)
    data_path = os.path.join(args.data_dir, args.system)

    # Generate data if not present, or regenerate if n_train_override is set
    n_train_requested = args.n_train_override if args.n_train_override else 10
    needs_regen = not os.path.exists(os.path.join(data_path, 'train.pt'))
    if args.n_train_override and not needs_regen:
        # Check if existing data has the right number of trajectories
        existing = torch.load(os.path.join(data_path, 'train.pt'), weights_only=True)
        if existing['ics'].shape[0] != args.n_train_override:
            print(f"Regenerating data: need {args.n_train_override} train trajs, "
                  f"found {existing['ics'].shape[0]}")
            needs_regen = True
    if needs_regen:
        print(f"Generating data for {args.system} (n_train={n_train_requested})...")
        system.save_data(data_path, n_train=n_train_requested)

    # Load data files
    train_data = torch.load(os.path.join(data_path, 'train.pt'), weights_only=True)
    monitor_data = torch.load(os.path.join(data_path, 'monitor.pt'), weights_only=True)
    state_grid = torch.load(os.path.join(data_path, 'state_grid.pt'), weights_only=True)
    t_eval = torch.load(os.path.join(data_path, 't_eval.pt'), weights_only=True)

    train_ics = train_data['ics'].to(args.device)
    train_trajs = train_data['trajs'].to(args.device)
    monitor_ics = monitor_data['ics']
    monitor_trajs = monitor_data['trajs']
    state_grid = state_grid.to(args.device)
    n_train = train_ics.shape[0]

    # Add measurement noise BEFORE normalization (so noise_frac is relative to raw data scale)
    if args.noise_frac > 0:
        torch.manual_seed(args.seed + 9999)  # reproducible noise per seed
        raw_std = train_trajs.reshape(-1, system.state_dim).std(dim=0).clamp(min=1e-6)
        train_noise = args.noise_frac * raw_std * torch.randn_like(train_trajs)
        train_trajs = train_trajs + train_noise
        monitor_noise = args.noise_frac * raw_std.to(monitor_trajs.device) * torch.randn_like(monitor_trajs)
        monitor_trajs = monitor_trajs + monitor_noise
        
        # Keep ICs in sync with the noisy trajectories
        train_ics = train_trajs[:, 0, :]
        monitor_ics = monitor_trajs[:, 0, :]
        
        print(f"Added {args.noise_frac*100:.0f}% noise (per-dim std: {(args.noise_frac * raw_std).tolist()})")

    # Normalize all state tensors into roughly unit scale.
    # Training, monitoring, and extraction all operate in this normalized space.
    norm_mean = train_trajs.reshape(-1, system.state_dim).mean(dim=0)
    norm_std = train_trajs.reshape(-1, system.state_dim).std(dim=0).clamp(min=1e-6)

    def normalize(x: torch.Tensor) -> torch.Tensor:
        return (x - norm_mean.to(x.device)) / norm_std.to(x.device)

    train_ics = normalize(train_ics)
    train_trajs = normalize(train_trajs)
    monitor_ics = normalize(monitor_ics.to(args.device))
    monitor_trajs = normalize(monitor_trajs.to(args.device))
    state_grid = normalize(state_grid)

    print(f"Normalization mean: {norm_mean.tolist()}")
    print(f"Normalization std:  {norm_std.tolist()}")

    print(f"System: {args.system} | state_dim={system.state_dim}")
    print(f"Train: {n_train} trajs, {train_trajs.shape[1]} timesteps")
    print(f"Monitor: {monitor_ics.shape[0]} trajs")
    print(f"State grid: {state_grid.shape[0]} points")
    print(f"Device: {args.device} | WD: {args.wd} | Seed: {args.seed}")
    print(f"Training for {args.n_steps} steps...")

    # ---- Precompute checkpoint steps ----
    # Regular cadence checkpoints
    regular_steps = set(
        s for s in range(args.checkpoint_every, args.n_steps, args.checkpoint_every)
    )
    # Percentile-based checkpoints (25%, 50%, 75%, etc.)
    percentile_steps = set()
    for pct in args.checkpoint_percentiles:
        step_at_pct = int(round(args.n_steps * pct / 100.0))
        step_at_pct = min(step_at_pct, args.n_steps - 1)
        percentile_steps.add(step_at_pct)
    # Final step
    final_step = args.n_steps - 1

    all_checkpoint_steps = regular_steps | percentile_steps | {final_step}
    all_checkpoint_steps.discard(0)  # don't save at step 0

    print(f"Checkpoint steps: {sorted(all_checkpoint_steps)}")
    print("-" * 80)

    # ---- 2. Create model ----
    model = MLPODE(
        state_dim=system.state_dim,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers
    ).to(args.device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    # ---- 3. Optimizer ----
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.wd
    )

    metrics_log = []
    latest_metrics = {}
    t_eval_device = t_eval.to(args.device)
    train_step_size = _fixed_step_size(t_eval_device)

    # ---- Training mode setup ----
    if args.no_batch:
        # Full-trajectory mode: one complete trajectory per step
        print("Training mode: FULL TRAJECTORY (no batching)")
    else:
        # Batched short-segment mode (default)
        n_times = train_trajs.shape[1]
        batch_time = min(args.batch_time, n_times)
        batch_t = t_eval_device[:batch_time]
        batch_t = batch_t - batch_t[0]
        print(f"Training mode: BATCHED (batch_time={batch_time}, batch_size={args.batch_size})")

        def get_batch():
            traj_idx = torch.randint(0, n_train, (args.batch_size,), device=args.device)
            start_high = max(1, n_times - batch_time)
            start_idx = torch.randint(0, start_high, (args.batch_size,), device=args.device)
            y0 = torch.stack([train_trajs[ti, si] for ti, si in zip(traj_idx, start_idx)])
            y_true = torch.stack([
                train_trajs[ti, si:si + batch_time]
                for ti, si in zip(traj_idx, start_idx)
            ])
            y_true = y_true.transpose(0, 1)
            return y0, y_true

    # H̃-triggered checkpoint state
    h_tilde_triggered = False
    h_tilde_initial = None
    h_tilde_auto_threshold = None

    # ---- 4. Training loop ----
    for step in range(args.n_steps):
        model.train()

        if args.no_batch:
            # Full trajectory: cycle through training trajectories
            idx = step % n_train
            x0 = train_ics[idx]
            x_true = train_trajs[idx]  # (T, D)
            x_pred = odeint_adjoint(model, x0, t_eval_device,
                                    method='rk4', options={'step_size': train_step_size})
            loss = F.mse_loss(x_pred, x_true)
        else:
            # Batched short segments
            y0, y_true = get_batch()
            y_pred = odeint(model, y0, batch_t,
                            method='rk4', options={'step_size': train_step_size})
            loss = F.mse_loss(y_pred, y_true)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # ---- Logging ----
        if step % args.log_every == 0 or step == 0:
            model.eval()
            ood_gap = compute_ood_gap(
                model, monitor_ics, monitor_trajs, t_eval, args.device
            )
            h_tilde = compute_spectral_entropy(model, state_grid)
            weight_norm = sum(
                p.norm(2).item() ** 2 for p in model.parameters()
            ) ** 0.5
            wcv = compute_within_class_variance(
                model, train_ics, train_trajs, t_eval, args.device
            )

            latest_metrics = {
                'step': step,
                'train_loss': loss.item(),
                'ood_gap': ood_gap,
                'h_tilde': h_tilde,
                'weight_norm': weight_norm,
                'within_class_var': wcv,
            }
            metrics_log.append(latest_metrics)

            print(
                f"Step {step:6d} | "
                f"Loss {loss.item():.4e} | "
                f"OOD {ood_gap:.4e} | "
                f"H_tilde {h_tilde:.4f} | "
                f"||theta|| {weight_norm:.4f} | "
                f"WCV {wcv:.4e}"
            )

            # ---- H̃-triggered checkpoint ----
            if h_tilde_initial is None:
                h_tilde_initial = h_tilde
                if args.h_tilde_threshold is not None:
                    h_tilde_auto_threshold = args.h_tilde_threshold
                else:
                    # Auto-threshold: 50% of initial value
                    h_tilde_auto_threshold = 0.5 * h_tilde_initial
                print(f"  H_tilde threshold set to {h_tilde_auto_threshold:.4f} "
                      f"(initial H_tilde={h_tilde_initial:.4f})")

            if (not h_tilde_triggered
                    and h_tilde_auto_threshold is not None
                    and h_tilde < h_tilde_auto_threshold
                    and loss.item() < args.ht_loss_gate
                    and step > 0):
                h_tilde_triggered = True
                ckpt_path = os.path.join(
                    args.checkpoint_dir,
                    f"{args.system}_wd{args.wd}_seed{args.seed}_noise{args.noise_frac}_step{step}_htriggered.pt"
                )
                torch.save({
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'step': step,
                    'metrics': latest_metrics,
                    'trigger': 'h_tilde',
                    'h_tilde_threshold': h_tilde_auto_threshold,
                    'norm_mean': norm_mean.cpu(),
                    'norm_std': norm_std.cpu(),
                }, ckpt_path)
                print(f"  * H_tilde-TRIGGERED checkpoint saved at step {step} "
                      f"(H_tilde={h_tilde:.4f} < {h_tilde_auto_threshold:.4f})")

        # ---- Regular + percentile checkpointing ----
        if step in all_checkpoint_steps:
            tag = ""
            if step in percentile_steps:
                pct = round(100.0 * step / args.n_steps)
                tag = f" [~{pct}%]"
            if step == final_step:
                tag = " [converged]"

            ckpt_path = os.path.join(
                args.checkpoint_dir,
                f"{args.system}_wd{args.wd}_seed{args.seed}_noise{args.noise_frac}_step{step}.pt"
            )
            torch.save({
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'step': step,
                'metrics': latest_metrics,
                'norm_mean': norm_mean.cpu(),
                'norm_std': norm_std.cpu(),
            }, ckpt_path)
            print(f"  -> Saved checkpoint{tag}: {ckpt_path}")

    # ---- 5. Save metrics log ----
    metrics_path = os.path.join(
        args.results_dir,
        f"{args.system}_wd{args.wd}_seed{args.seed}_noise{args.noise_frac}_metrics.csv"
    )
    if metrics_log:
        with open(metrics_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=metrics_log[0].keys())
            writer.writeheader()
            writer.writerows(metrics_log)
        print(f"\nMetrics saved to {metrics_path}")
    print("Training complete.")


if __name__ == '__main__':
    main()
