"""
Out-of-Distribution (OOD) Trajectory Prediction.
Demonstrates that the equations extracted via the hidden probe generalize
to unseen, out-of-distribution initial conditions much better than the 
Neural ODE's own forward pass.
"""
import sys, os, glob
import numpy as np
import torch
import pysindy as ps

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from systems import get_system
from models.mlp_ode import MLPODE
from extraction.sindy_extract import try_pysindy
from torchdiffeq import odeint

def get_last_checkpoint(system, wd, seed):
    new_pattern = os.path.join('checkpoints', system, 'noise_0.0', f'{system}_wd{wd}_seed{seed}_noise0.0_step*.pt')
    old_pattern = os.path.join('checkpoints', f'{system}_wd{wd}_seed{seed}_step*.pt')
    
    ckpts = glob.glob(new_pattern)
    if not ckpts:
        ckpts = glob.glob(old_pattern)
        
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found for {system} wd={wd} seed={seed}")
        
    return sorted(ckpts, key=lambda p: int(p.split('step')[-1].split('.')[0].split('_')[0]))[-1]

def run_ood_eval(system_name, wd, seed, device='cpu'):
    system = get_system(system_name)
    ckpt_path = get_last_checkpoint(system_name, wd, seed)
    
    model = MLPODE(state_dim=system.state_dim).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    norm_mean = ckpt.get('norm_mean')
    norm_std = ckpt.get('norm_std')
    if norm_mean is not None:
        norm_mean = norm_mean.to(device)
        norm_std = norm_std.to(device).clamp(min=1e-6)

    # 1. Extract the Probe SINDy Model
    data_path = os.path.join('data', system_name)
    eval_data = torch.load(os.path.join(data_path, 'eval.pt'), weights_only=False)
    eval_trajs = eval_data['trajs'].to(device)
    t_eval = torch.load(os.path.join(data_path, 't_eval.pt'), weights_only=False).to(device)
    dt = float(t_eval[1] - t_eval[0])
    
    X = eval_trajs[:, 1:-1, :].reshape(-1, system.state_dim)
    f_fd = ((eval_trajs[:, 2:, :] - eval_trajs[:, :-2, :]) / (2.0 * dt)).reshape(-1, system.state_dim)
    
    X_norm = (X - norm_mean) / norm_std if norm_mean is not None else X
    
    activations = {}
    def hook_fn(m, inp, out): activations['h'] = out.detach()
    handle = model.net[-3].register_forward_hook(hook_fn)
    
    with torch.no_grad():
        f_output_norm = model(torch.tensor(0.0, device=device), X_norm)
    handle.remove()
    
    if norm_mean is not None:
        f_output_np = (f_output_norm * norm_std).cpu().numpy()
    else:
        f_output_np = f_output_norm.cpu().numpy()
    
    Phi = activations['h'].cpu().numpy()
    f_fd_np = f_fd.cpu().numpy()
    
    PtP = Phi.T @ Phi + 1e-5 * np.eye(Phi.shape[1])
    W = np.linalg.solve(PtP, Phi.T @ f_fd_np)
    
    # We now have the probe matrix W. We need to fit PySINDy on the probe's decoded derivatives.
    X_np = X.cpu().numpy()
    f_probe_np = Phi @ W
    
    # Fit PySINDy directly so we can use its .simulate() method
    try:
        library_probe = ps.PolynomialLibrary(degree=3, include_bias=True)
        opt_probe = ps.STLSQ(threshold=0.1, alpha=1e-5)
        sindy_probe = ps.SINDy(feature_library=library_probe, optimizer=opt_probe)
        sindy_probe.fit(X_np, t=dt, x_dot=f_probe_np, feature_names=system.state_names)
        
        library_out = ps.PolynomialLibrary(degree=3, include_bias=True)
        opt_out = ps.STLSQ(threshold=0.1, alpha=1e-5)
        sindy_output = ps.SINDy(feature_library=library_out, optimizer=opt_out)
        sindy_output.fit(X_np, t=dt, x_dot=f_output_np, feature_names=system.state_names)
    except Exception as e:
        print(f"[{system_name.upper()}] Failed to fit SINDy models: {e}")
        return

    # 2. Generate OOD Initial Conditions (1.5x larger than training range)
    rng = np.random.default_rng(999)
    ood_ics = []
    for lo, hi in system.ic_ranges:
        # Sample outside the [lo, hi] box, e.g. [hi, 1.5*hi] or [1.5*lo, lo]
        if rng.random() > 0.5:
            ood_ics.append(rng.uniform(hi, hi + 0.5 * abs(hi)))
        else:
            ood_ics.append(rng.uniform(lo - 0.5 * abs(lo), lo))
    
    x0_ood = torch.tensor(ood_ics, dtype=torch.float32)
    
    # 3. Integrate True System
    # We use a short time horizon so chaotic systems don't diverge purely due to butterfly effect
    t_ood = torch.arange(0.0, 1.0 + dt/2, dt)
    with torch.no_grad():
        traj_true = odeint(system.rhs, x0_ood, t_ood, method='rk4').cpu().numpy()
        
    # 4. Integrate Output SINDy Model
    try:
        traj_out = sindy_output.simulate(x0_ood.numpy(), t_ood.numpy())
        if traj_out.shape[0] < t_ood.shape[0]:
            pad = np.full((t_ood.shape[0] - traj_out.shape[0], system.state_dim), np.nan)
            traj_out = np.vstack([traj_out, pad])
    except Exception:
        traj_out = np.full_like(traj_true, np.nan)
        
    # 5. Integrate Probe SINDy Model
    try:
        traj_probe = sindy_probe.simulate(x0_ood.numpy(), t_ood.numpy())
        if traj_probe.shape[0] < t_ood.shape[0]:
            pad = np.full((t_ood.shape[0] - traj_probe.shape[0], system.state_dim), np.nan)
            traj_probe = np.vstack([traj_probe, pad])
    except Exception:
        traj_probe = np.full_like(traj_true, np.nan)

    # 6. Calculate MSEs
    mse_out = np.nanmean((traj_true - traj_out)**2)
    mse_probe = np.nanmean((traj_true - traj_probe)**2)
    
    print(f"\n[{system_name.upper()}] Out-of-Distribution Trajectory Prediction (wd={wd}, seed={seed})")
    print("-" * 75)
    print("OOD Initial Condition:", [f"{v:.2f}" for v in x0_ood.numpy()])
    print(f"Output SINDy Equation MSE: {mse_out:.4e}")
    print(f"Probe SINDy Equation MSE:  {mse_probe:.4e}")
    if mse_probe < mse_out:
        print(f"CONCLUSION: Probe generalizes {mse_out/mse_probe:.1f}x better than the Output!")
    else:
        print(f"CONCLUSION: Output won by {mse_probe/mse_out:.1f}x.")
    print("-" * 75)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--wd', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    
    for sys in ['duffing', 'van_der_pol', 'sho', 'lorenz']:
        try:
            run_ood_eval(sys, args.wd, args.seed)
        except Exception as e:
            print(f"[{sys.upper()}] Error: {e}")
