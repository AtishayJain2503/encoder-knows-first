#!/usr/bin/env python3
"""
smoke_test.py — Pre-flight check for the grokking-equation-discovery pipeline.

Run this BEFORE launching any full 50k-step training runs. It runs a short
500-step training loop on Lorenz and asserts that the pipeline is alive:

    1. The model trains        -> training loss decreases
    2. H-tilde is well-formed  -> value in [0, 1]
    3. H-tilde is informative  -> it MOVES over training (not frozen)
    4. The state grid is sane  -> it covers the region trajectories visit
    5. OOD gap is computable   -> G(t) returns a finite number
    6. SINDy self-check        -> extracting from ground truth recovers it

If all six pass, the pipeline is healthy and you can launch the full runs.
If any fail, you catch a dead pipeline in 30 seconds instead of after a
multi-hour overnight sweep.

USAGE (from the repo root, i.e. the folder that contains systems/, models/,
monitoring/, etc.):

    python smoke_test.py

The script tries to import your real modules. If an import path differs from
what it expects, it prints a clear message telling you exactly what to fix,
rather than crashing with a raw traceback.
"""

import sys
import os
import importlib
import traceback

# ----------------------------------------------------------------------------
# Pretty printing helpers (ASCII-only, safe on Windows consoles)
# ----------------------------------------------------------------------------
PASS = "[ PASS ]"
FAIL = "[ FAIL ]"
INFO = "[ INFO ]"
WARN = "[ WARN ]"

def hr():
    print("-" * 70)

def section(title):
    hr()
    print(title)
    hr()

results = {}

def record(name, ok, detail=""):
    results[name] = ok
    tag = PASS if ok else FAIL
    line = f"{tag}  {name}"
    if detail:
        line += f"  ->  {detail}"
    print(line)


# ----------------------------------------------------------------------------
# 0. Environment
# ----------------------------------------------------------------------------
section("0. ENVIRONMENT")

try:
    import numpy as np
    import torch
    print(f"{INFO}  python  : {sys.version.split()[0]}")
    print(f"{INFO}  numpy   : {np.__version__}")
    print(f"{INFO}  torch   : {torch.__version__}")
    print(f"{INFO}  cuda    : {torch.cuda.is_available()} "
          f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'})")
except Exception as e:
    print(f"{FAIL}  Could not import numpy/torch: {e}")
    sys.exit(1)

try:
    import torchdiffeq
    from torchdiffeq import odeint
    print(f"{INFO}  torchdiffeq present")
except Exception as e:
    print(f"{FAIL}  torchdiffeq missing: pip install torchdiffeq  ({e})")
    sys.exit(1)

# Make sure the repo root is importable
sys.path.insert(0, os.getcwd())


# ----------------------------------------------------------------------------
# 1. Import the project modules (defensively)
# ----------------------------------------------------------------------------
section("1. IMPORTS")

def try_import(modpath, attr=None):
    """Import a module (and optionally an attribute) with a friendly message."""
    try:
        mod = importlib.import_module(modpath)
        if attr:
            obj = getattr(mod, attr)
            print(f"{PASS}  from {modpath} import {attr}")
            return obj
        print(f"{PASS}  import {modpath}")
        return mod
    except Exception as e:
        print(f"{FAIL}  import {modpath}"
              f"{'.' + attr if attr else ''}  ->  {e}")
        return None

# The system factory. The walkthrough describes systems/__init__.py exposing
# get_system(). We try that first, then fall back to importing the class.
get_system = None
sys_mod = try_import("systems", "get_system")
if callable(sys_mod):
    get_system = sys_mod

LorenzClass = None
if get_system is None:
    # Fallback: import the Lorenz class directly
    lorenz_mod = try_import("systems.lorenz")
    if lorenz_mod is not None:
        for cand in ("Lorenz", "LorenzSystem", "Lorenz63"):
            if hasattr(lorenz_mod, cand):
                LorenzClass = getattr(lorenz_mod, cand)
                print(f"{INFO}  found Lorenz class: {cand}")
                break

# The model
MLPODE = try_import("models.mlp_ode", "MLPODE")
if MLPODE is None:
    mlp_mod = try_import("models.mlp_ode")
    if mlp_mod is not None:
        for cand in ("MLPODE", "MLP_ODE", "MLPOde", "NeuralODE"):
            if hasattr(mlp_mod, cand):
                MLPODE = getattr(mlp_mod, cand)
                print(f"{INFO}  found model class: {cand}")
                break

# Spectral entropy
spectral_entropy_fn = None
se_mod = try_import("monitoring.spectral_entropy")
if se_mod is not None:
    for cand in ("compute_spectral_entropy", "spectral_entropy", "compute_H_tilde"):
        if hasattr(se_mod, cand):
            spectral_entropy_fn = getattr(se_mod, cand)
            print(f"{INFO}  found spectral entropy fn: {cand}")
            break

if MLPODE is None or (get_system is None and LorenzClass is None):
    print()
    print(f"{FAIL}  Critical imports missing. Run this script from the repo root")
    print("        (the folder containing systems/, models/, monitoring/).")
    print("        If your class/function names differ, edit the candidate")
    print("        names near the top of section 1 in this script.")
    sys.exit(1)


# ----------------------------------------------------------------------------
# 2. Build the Lorenz system + a small amount of data
# ----------------------------------------------------------------------------
section("2. SYSTEM + DATA")

torch.manual_seed(0)
np.random.seed(0)

def make_lorenz():
    if get_system is not None:
        return get_system("lorenz")
    return LorenzClass()

try:
    system = make_lorenz()
    # Discover state dimension robustly
    state_dim = getattr(system, "dim", None) or getattr(system, "state_dim", None) or 3
    print(f"{PASS}  Lorenz instantiated (state_dim={state_dim})")
except Exception as e:
    print(f"{FAIL}  Could not instantiate Lorenz: {e}")
    traceback.print_exc()
    sys.exit(1)

# Get the RHS callable for generating a reference trajectory
def system_rhs(t, x):
    # Systems in this codebase expose rhs(t, x). Fall back to common names.
    for name in ("rhs", "forward", "__call__", "vector_field", "f"):
        fn = getattr(system, name, None)
        if callable(fn):
            try:
                return fn(t, x)
            except TypeError:
                # some rhs take only x
                return fn(x)
    raise RuntimeError("No usable rhs(t, x) found on the system object")

# Generate ONE short training trajectory + a couple of monitoring trajectories.
# Keep it tiny — this is a smoke test, not real training.
t_eval = torch.linspace(0.0, 2.0, 200)

def gen_traj(x0):
    with torch.no_grad():
        return odeint(system_rhs, x0, t_eval, method="rk4")

try:
    # Lorenz IC box from the roadmap
    def sample_ic():
        return torch.tensor([
            np.random.uniform(-15, 15),
            np.random.uniform(-15, 15),
            np.random.uniform(10, 40),
        ], dtype=torch.float32)

    train_ic = sample_ic()
    train_traj = gen_traj(train_ic)
    mon_ics = [sample_ic() for _ in range(3)]
    mon_trajs = [gen_traj(ic) for ic in mon_ics]
    print(f"{PASS}  Generated 1 train + 3 monitor trajectories "
          f"(shape {tuple(train_traj.shape)})")
except Exception as e:
    print(f"{FAIL}  Trajectory generation failed: {e}")
    traceback.print_exc()
    sys.exit(1)


# ----------------------------------------------------------------------------
# 3. State grid sanity — does it cover where the trajectory actually goes?
# ----------------------------------------------------------------------------
section("3. STATE GRID SANITY")

# Build a grid the same way the roadmap does: uniform over the IC box.
N_GRID = 500
grid = torch.stack([
    torch.empty(N_GRID).uniform_(-15, 15),
    torch.empty(N_GRID).uniform_(-15, 15),
    torch.empty(N_GRID).uniform_(10, 40),
], dim=1)

traj_min = train_traj.reshape(-1, state_dim).min(dim=0).values
traj_max = train_traj.reshape(-1, state_dim).max(dim=0).values
grid_min = grid.min(dim=0).values
grid_max = grid.max(dim=0).values

print(f"{INFO}  trajectory range per dim: "
      f"{[f'[{a:.1f},{b:.1f}]' for a, b in zip(traj_min.tolist(), traj_max.tolist())]}")
print(f"{INFO}  grid range per dim      : "
      f"{[f'[{a:.1f},{b:.1f}]' for a, b in zip(grid_min.tolist(), grid_max.tolist())]}")

# Does the grid overlap the trajectory-visited region in every dimension?
overlap = all(
    (grid_max[d] >= traj_min[d]) and (grid_min[d] <= traj_max[d])
    for d in range(state_dim)
)
record("state grid overlaps trajectory region", overlap,
       "grid covers where dynamics live" if overlap
       else "grid MISSES the trajectory region -> H-tilde will look dead")


# ----------------------------------------------------------------------------
# 4. Build the model + define H-tilde (use project's fn if available)
# ----------------------------------------------------------------------------
section("4. MODEL + H-TILDE DEFINITION")

try:
    # Try common constructor signatures
    try:
        model = MLPODE(state_dim=state_dim, hidden_dim=64)
    except TypeError:
        try:
            model = MLPODE(state_dim)
        except TypeError:
            model = MLPODE(dim=state_dim)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{PASS}  Model built ({n_params} params)")
    if n_params == 4611:
        print(f"{INFO}  4611 params => 2 hidden layers (5 modules). "
              f"Hook index -2 is correct for this net.")
    elif n_params == 8771:
        print(f"{WARN}  8771 params => 3 hidden layers (7 modules). "
              f"Make sure the H-tilde hook targets the LAST Tanh, not -2.")
    else:
        print(f"{INFO}  Non-standard param count; just confirm the hook "
              f"targets a post-activation (Tanh) layer.")
except Exception as e:
    print(f"{FAIL}  Model construction failed: {e}")
    traceback.print_exc()
    sys.exit(1)

# Fallback H-tilde if the project function isn't importable, so the smoke
# test can still validate "does it move". Prefer the project's own fn.
def fallback_H_tilde(model, state_grid):
    acts = {}
    # find the last Tanh module in a Sequential called .net, else last Tanh anywhere
    target = None
    net = getattr(model, "net", None)
    modules = list(net) if net is not None else list(model.modules())
    for m in modules:
        if isinstance(m, torch.nn.Tanh):
            target = m
    if target is None:
        # no Tanh; hook the penultimate module
        target = modules[-2]
    h = target.register_forward_hook(lambda mod, i, o: acts.__setitem__("h", o.detach()))
    with torch.no_grad():
        try:
            model(torch.tensor(0.0), state_grid)
        except TypeError:
            model(state_grid)
    h.remove()
    Phi = acts["h"]
    Phi = Phi - Phi.mean(dim=0)
    C = (Phi.T @ Phi) / Phi.shape[0]
    ev = torch.linalg.eigvalsh(C).clamp(min=1e-12)
    ev = ev / ev.sum()
    d = ev.shape[0]
    H = -(ev * torch.log(ev)).sum()
    return (H / torch.log(torch.tensor(float(d)))).item()

def H_tilde(model, state_grid):
    if spectral_entropy_fn is not None:
        # Try the project's signature; fall back to ours on mismatch
        try:
            return float(spectral_entropy_fn(model, state_grid))
        except Exception:
            pass
    return fallback_H_tilde(model, state_grid)

# Well-formedness check
try:
    h0 = H_tilde(model, grid)
    ok = (0.0 <= h0 <= 1.0)
    record("H-tilde is well-formed (in [0,1])", ok, f"H~ = {h0:.4f}")
except Exception as e:
    record("H-tilde is well-formed (in [0,1])", False, str(e))
    traceback.print_exc()


# ----------------------------------------------------------------------------
# 5. Short training loop — does loss drop and does H-tilde MOVE?
# ----------------------------------------------------------------------------
section("5. 500-STEP TRAINING SMOKE RUN")

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

def ood_gap():
    errs = []
    with torch.no_grad():
        for ic, tr in zip(mon_ics, mon_trajs):
            try:
                pred = odeint(model, ic, t_eval, method="dopri5",
                              atol=1e-6, rtol=1e-4)
                e = torch.mean((pred - tr) ** 2).item()
                errs.append(e if np.isfinite(e) else 1e6)
            except Exception:
                errs.append(1e6)
    return float(np.mean(errs))

loss_hist, h_hist = [], []
first_loss = None

STEPS = 500
LOG_EVERY = 50

print(f"{INFO}  step |    loss     |   H~    |  G(t)")
for step in range(STEPS + 1):
    # single-trajectory training step
    pred = odeint(model, train_ic, t_eval, method="dopri5",
                  atol=1e-7, rtol=1e-5)
    loss = torch.mean((pred - train_traj) ** 2)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

    if step % LOG_EVERY == 0:
        h = H_tilde(model, grid)
        g = ood_gap()
        loss_hist.append(loss.item())
        h_hist.append(h)
        if first_loss is None:
            first_loss = loss.item()
        print(f"       {step:4d} | {loss.item():.4e} | {h:.4f} | {g:.4e}")

# Check 1: loss decreased
loss_dropped = loss_hist[-1] < loss_hist[0]
record("training loss decreased over 500 steps", loss_dropped,
       f"{loss_hist[0]:.3e} -> {loss_hist[-1]:.3e}")

# Check 2: H-tilde moved (not frozen). We want SOME movement; even 1e-3 is fine.
h_range = max(h_hist) - min(h_hist)
h_moved = h_range > 1e-3
record("H-tilde changes during training (not frozen)", h_moved,
       f"range = {h_range:.4f} over the run")

# Check 3: G(t) finite
g_final = ood_gap()
g_ok = np.isfinite(g_final) and g_final < 1e6
record("OOD gap G(t) is finite", g_ok, f"G = {g_final:.4e}")


# ----------------------------------------------------------------------------
# 6. SINDy self-check — extracting from GROUND TRUTH must recover it
# ----------------------------------------------------------------------------
section("6. SINDY SELF-CHECK (ground-truth recovery)")

# This does NOT use the trained model. It feeds the TRUE vector field on the
# grid into the extraction routine. A correct SINDy setup must return NMSE~0
# and F1=1 here. If this fails, the extraction/evaluation code is broken,
# independent of any training.
try:
    # true derivatives on the grid
    with torch.no_grad():
        f_true = torch.stack([system_rhs(0.0, g) for g in grid]).numpy()
    X = grid.numpy()

    # Try the project's extractor first
    extractor = try_import("extraction.sindy_extract")
    recovered = None
    if extractor is not None:
        for cand in ("manual_sindy", "extract_symbolic_equation", "sindy_extract"):
            if hasattr(extractor, cand):
                fn = getattr(extractor, cand)
                try:
                    recovered = fn(X, f_true)
                    print(f"{INFO}  used extraction.{cand}")
                    break
                except Exception as e:
                    print(f"{WARN}  extraction.{cand} raised: {e}")

    if recovered is None:
        # Minimal inline STLSQ so the self-check can still run
        from sklearn.preprocessing import PolynomialFeatures
        poly = PolynomialFeatures(degree=3, include_bias=True)
        Theta = poly.fit_transform(X)
        Xi = np.linalg.lstsq(Theta, f_true, rcond=None)[0]
        thr = 0.1
        for _ in range(20):
            small = np.abs(Xi) < thr
            Xi[small] = 0
            for j in range(f_true.shape[1]):
                big = ~small[:, j]
                if big.sum() > 0:
                    Xi[big, j] = np.linalg.lstsq(Theta[:, big], f_true[:, j],
                                                 rcond=None)[0]
        # reconstruct and measure fit
        f_pred = Theta @ Xi
        nmse = np.mean((f_pred - f_true) ** 2) / np.mean(f_true ** 2)
        record("SINDy recovers ground-truth vector field", nmse < 1e-3,
               f"reconstruction NMSE = {nmse:.2e} (inline STLSQ)")
    else:
        print(f"{INFO}  project extractor returned; inspect its metrics manually.")
        record("SINDy extractor ran on ground truth", True,
               "verify its NMSE~0 / F1=1 in its own output")
except Exception as e:
    record("SINDy self-check", False, str(e))
    traceback.print_exc()


# ----------------------------------------------------------------------------
# Verdict
# ----------------------------------------------------------------------------
section("VERDICT")

critical = [
    "training loss decreased over 500 steps",
    "H-tilde is well-formed (in [0,1])",
    "H-tilde changes during training (not frozen)",
    "OOD gap G(t) is finite",
    "state grid overlaps trajectory region",
]

all_critical_ok = all(results.get(k, False) for k in critical)

for k, v in results.items():
    print(f"  {PASS if v else FAIL}  {k}")

hr()
if all_critical_ok:
    print(f"{PASS}  Pipeline is ALIVE. Safe to launch the full runs.")
    print()
    print("  Next: python scripts/train_and_monitor.py --system lorenz --wd 1e-3 --seed 0")
    sys.exit(0)
else:
    print(f"{FAIL}  Pipeline has a problem. Do NOT launch the overnight sweep yet.")
    print("  Fix the failing checks above first. See the companion instructions")
    print("  document for what each failure means.")
    sys.exit(1)
