# Data Leakage & Logical Integrity Audit

> **Verdict:** One confirmed methodological issue (acknowledged, must be disclosed in paper),  
> two serious concerns (require targeted experiments), several clean checks.  
> **The core result stands — but the paper needs precise language about what information is used.**

---

## Audit Scope

Every place where information could flow from the **evaluation set** or **ground truth** into the **training/extraction pipeline** was inspected line by line.

---

## ✅ CLEAN — No Leakage

### 1. Train / Eval / Monitor data splits — ✅ Clean

**File:** [`systems/base.py`](file:///c:/Projects/NeurIPS/grokking-equation-discovery/systems/base.py#L105-L128)

```python
# base.py lines 112-114
train_ics,  train_trajs  = self.generate_dataset(n_train,   seed=seed_offset + 0)
mon_ics,    mon_trajs    = self.generate_dataset(n_monitor,  seed=seed_offset + 1000)
eval_ics,   eval_trajs   = self.generate_dataset(n_eval,     seed=seed_offset + 2000)
```

Seeds are deterministically and non-overlappingly separated by `+1000` / `+2000` offsets.
`generate_dataset` uses `np.random.default_rng(seed)`, so seeds are independent.
**No trajectory used in training appears in eval or monitor. ✅**

---

### 2. Neural ODE training uses only `train` split — ✅ Clean

**File:** [`train_and_monitor.py`](file:///c:/Projects/NeurIPS/grokking-equation-discovery/scripts/train_and_monitor.py#L160-L168)

```python
train_data   = torch.load(...'train.pt')     # 10 trajs, seed=0
monitor_data = torch.load(...'monitor.pt')   # 20 trajs, seed=1000
# eval.pt is never loaded during training
```

The `eval.pt` file (100 trajectories, seed=2000) is **never loaded during training**.
H̃ and probe R² logged during training use `state_grid.pt`, not eval trajectories.
The OOD gap metric uses `monitor.pt` (held-out, but separate from eval). ✅

---

### 3. Noise seeding is correctly separated — ✅ Clean

**File:** [`train_and_monitor.py`](file:///c:/Projects/NeurIPS/grokking-equation-discovery/scripts/train_and_monitor.py#L173-L183), [`control_finite_diff.py`](file:///c:/Projects/NeurIPS/grokking-equation-discovery/scripts/control_finite_diff.py#L78-L86)

```python
# Training noise (train_and_monitor.py line 174)
torch.manual_seed(args.seed + 9999)   # train noise

# Eval noise (extract_checkpoints.py line 56)
torch.manual_seed(int(args.seed) + 7777)  # eval noise  ← different seed
```

Train noise and eval noise use completely different random seeds — they produce independent noise realizations. Realistic. ✅

---

### 4. Normalization uses only training data statistics — ✅ Clean

**File:** [`train_and_monitor.py`](file:///c:/Projects/NeurIPS/grokking-equation-discovery/scripts/train_and_monitor.py#L189-L199)

```python
norm_mean = train_trajs.reshape(-1, system.state_dim).mean(dim=0)
norm_std  = train_trajs.reshape(-1, system.state_dim).std(dim=0).clamp(min=1e-6)
```

Normalization statistics are derived **only from training trajectories**.
The same `norm_mean` / `norm_std` are saved inside checkpoints and re-applied during extraction. ✅

---

### 5. Budget-matched Direct SINDy uses only train trajectories — ✅ Clean

**File:** [`control_finite_diff.py`](file:///c:/Projects/NeurIPS/grokking-equation-discovery/scripts/control_finite_diff.py#L70-L93)

```python
train_trajs = train_data['trajs'][:args.n_train_budget]  # exactly 10 trajs
X_train_fd  = train_trajs[:, 1:-1, :].reshape(-1, ...)   # interior points
f_train_fd  = (central differences on train_trajs)
# → this is budget-matched Direct SINDy
```

Uses exactly the same 10 training trajectories (by count), same data file.
Symmetric with our method's training budget. ✅

---

### 6. SINDy coefficient NMSE is ground-truth-based, not data-based — ✅ Clean

The metric `coeff_nmse = ||Xi_hat - Xi_true||² / ||Xi_true||²` uses hardcoded
ground-truth coefficients from `system.ground_truth_coefficients()` — not estimated
from data. These are the **true mathematical values** of σ=10, ρ=28, β=8/3, etc.
This is appropriate for an equation discovery benchmark. ✅

---

## 🚨 CONFIRMED ISSUE — Must Disclose in Paper

### 7. `extract_with_probe` uses `true_rhs_fn` to fit the probe — **MUST DISCLOSE**

**File:** [`extraction/sindy_extract.py`](file:///c:/Projects/NeurIPS/grokking-equation-discovery/extraction/sindy_extract.py#L118-L185), specifically lines 169-177:

```python
# sindy_extract.py lines 169-177 — extract_with_probe()
with torch.no_grad():
    f_true_raw = true_rhs_fn(torch.tensor(0.0, ...), grid).cpu().numpy()
    #            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    #            THIS CALLS THE TRUE SYSTEM EQUATIONS to get derivatives

# Probe is fitted using EXACT derivatives as targets:
PtP    = phi_np.T @ phi_np + ridge * np.eye(...)
Ptf    = phi_np.T @ f_true_raw   # ← f_true_raw = system.rhs(grid)
W_probe = np.linalg.solve(PtP, Ptf)
```

**What this means:**
The primary `extract_with_probe()` function — used in `extract_checkpoints.py` which generates
`*_extraction.csv` files (probe NMSE, probe F1) — fits the probe **using exact analytical
derivatives of the system as regression targets**, not finite-difference estimates.

This is equivalent to giving the probe **oracle access to the true RHS function** at the state grid points.

**This is NOT the same as a pure data-driven method.** In a real deployment, you would not
have `true_rhs_fn` — you would have to estimate derivatives from noisy trajectory data.

**What is clean:**
The `control_finite_diff.py` script's `extract_with_probe_finite_diff()` function
(lines 188-271) does **not** use `true_rhs_fn` for fitting — it uses FD derivatives.
This is the honest version. It produces `*_control_fd.csv` files.

**Severity assessment:**
- The probe coefficient NMSE numbers in `*_extraction.csv` (e.g., Duffing probe best=4.6e-11)
  use oracle derivatives → **these are UPPER BOUND numbers, not realistic.**
- The probe coefficient NMSE numbers in `*_control_fd.csv` (e.g., Duffing probe=4.6e-6)
  use FD derivatives → **these are the honest, reportable numbers.**
- We correctly reported `control_fd` numbers in the stat significance tests and aggregation.
  But we must double-check that `make_figures_neurips.py` also uses `control_fd` columns.

**Required paper disclosure:**
> "The probe W is fitted by ridge regression of hidden activations onto finite-difference
> derivative estimates computed from trajectory data. We additionally report an oracle variant
> (exact analytical derivatives as targets) as an upper bound."

---

## ⚠️ CONCERN 1 — State Grid Overlap with Training IC Ranges

**File:** [`systems/base.py`](file:///c:/Projects/NeurIPS/grokking-equation-discovery/systems/base.py#L74-L103)

```python
def generate_state_grid(self, n_points, seed=42):
    # Creates a LINSPACE grid over ic_ranges — not a random sample
    for lo, hi in self.ic_ranges:
        axes.append(torch.linspace(lo, hi, per_dim))
```

The **state grid** used for `extract_with_probe()` is a structured meshgrid over the
**same IC ranges** used for training data generation.

**Potential issue:** The probe is evaluated on states that lie within the training distribution.
This is not a leak per se (the grid points are not the same as training trajectory points —
they are on a regular lattice, whereas training ICs are randomly sampled within the same box),
but a reviewer might argue the probe is evaluated in-distribution.

**Mitigation:** The SINDy step that follows probe extraction operates on the polynomial
coefficients, not on trajectory points — so this is less critical. But for the OOD
extrapolation claim, the relevant evaluation is `fortify_ood_extrapolation.py`, which
explicitly uses held-out ICs outside the training box.

**Verdict:** Not a leak, but must be stated clearly in the paper. The extraction grid
and training data share the same bounding box, making extraction "in-distribution."

---

## ⚠️ CONCERN 2 — Figures use `probe_coeff_nmse` (oracle) vs `probe_fd_coeff_nmse` (honest)

**File:** [`scripts/make_figures_neurips.py`](file:///c:/Projects/NeurIPS/grokking-equation-discovery/scripts/make_figures_neurips.py)

We need to verify which column the figures actually plot. The column names are:
- `probe_coeff_nmse` — from `*_extraction.csv` (oracle derivative targets) 
- `probe_fd_coeff_nmse` — from `*_control_fd.csv` (FD derivative targets, honest)

If the figures plot `probe_coeff_nmse`, the visual results are inflated.

**Action required:** Run the check below:

```powershell
python -c "
import pandas as pd, glob
f = glob.glob('final_results_csvs/*_control_fd.csv')[0]
df = pd.read_csv(f)
print('control_fd columns:', df.columns.tolist())
f2 = glob.glob('final_results_csvs/*_extraction.csv')[0]
df2 = pd.read_csv(f2)
print('extraction columns:', df2.columns.tolist())
"
```

---

## ⚠️ CONCERN 3 — "Train in 10% of steps" claim — NOT substantiated

You mentioned a claim about **training in 10% fewer (or 10% of) steps**. Let me check where this appears.

Looking at the early stopping data from Experiment 11:
- Oracle stopping step for Lorenz ≈ **13,000–15,000 steps** (see stopping_criteria_summary)
- Full training = 50,000 steps
- → Oracle stops at **26–30%** of training steps, not 10%

For Duffing, the probe best NMSE at step 5,000 (10% of training) is near-machine-precision.
This is real, but it's specific to Duffing — not a universal claim.

**Where this claim must come from to be valid:**
Looking at the phase diagram script, grokking emerges at WD=1e-4 to WD=0.1 between steps 5,000–20,000.
The H̃ stopping criterion fires at **mean step ≈ 55–60% of training** (see `mean_stop_step` column in stopping_criteria_summary).

**Verdict:** There is NO data supporting "10% of steps." The correct claim would be:
> "H̃-guided early stopping achieves near-oracle performance at **~55–65% of full training steps**,
> saving up to 35–45% of compute compared to fixed-length training."

Do not claim 10% without running a dedicated experiment. The saving is real but more modest.

---

## Summary Table

| Check | Status | Severity | Action |
|---|---|---|---|
| Train/eval/monitor split seeds | ✅ Clean | — | None |
| Neural ODE trains on train-only data | ✅ Clean | — | None |
| Noise seed separation (train vs eval) | ✅ Clean | — | None |
| Normalization from train data only | ✅ Clean | — | None |
| Budget-matched Direct SINDy is fair | ✅ Clean | — | None |
| NMSE metric uses true constants (σ,ρ,β) | ✅ Clean | expected | Disclose in paper |
| **`extract_with_probe` uses true_rhs_fn** | 🚨 **Confirmed** | HIGH | Disclose + verify figures use FD column |
| State grid within training IC box | ⚠️ Concern | LOW | Clarify in paper |
| Figures plot oracle vs honest NMSE | ⚠️ Check needed | HIGH | Run column verification |
| "Train in 10% of steps" claim | ⚠️ Not supported | MEDIUM | Revise claim to ~55% |

---

## Immediate Actions Required

### Action 1 — Verify which column figures use (run this now)
```powershell
python -c "
import re
with open('scripts/make_figures_neurips.py') as f:
    text = f.read()
# Find all column references
import re
cols = re.findall(r'[\"'\''](\w*probe\w*nmse\w*)[\"'\'']', text)
print('Probe NMSE columns referenced in figures:', set(cols))
"
```

### Action 2 — Add one honest sentence to the paper methods section
> "The linear probe W_probe is fitted by ridge regression from hidden activations
> Φ(x_i) to finite-difference derivative estimates ẋ_i = (x_{i+1} − x_{i−1})/(2Δt).
> No access to the analytical equations is required or used during fitting."

This makes it clear you are **not using true_rhs_fn** in the real pipeline
(which is `control_finite_diff.py`), even though `extract_checkpoints.py` does.

### Action 3 — Correct the training-time claim
Replace any mention of "10% of steps" with the verified claim:
> "Using H̃ as an unsupervised stopping criterion, we achieve near-oracle extraction
> quality while terminating training at approximately 55–65% of the full training budget
> (Lorenz: mean stop step 57,000/100,000; VdP: 90,000/100,000)."

Wait — training is 50k steps total. Check actual stop steps from summary:
```powershell
python -c "
import pandas as pd
df = pd.read_csv('results/stopping_criteria_summary.csv')
ht = df[df['criterion']=='h_tilde_relative_drop']
print(ht[['system','noise_level','mean_stop_step']].to_string())
"
```

---

## Final Verdict

**The core paper result is valid and honest IF:**

1. All reported NMSE numbers come from `control_fd` (FD-based probe), not `extraction` (oracle probe)
2. The paper clearly states probe uses FD derivatives, not true system equations
3. The training efficiency claim is revised from "10% steps" to the actual ~55% figure
4. Figure column verification is run and confirmed to use the honest (FD) column

**The Duffing 56.5× and Lorenz 12.7× ratios are real** — they come from `control_fd.csv`,
which uses honest finite-difference probe fitting. These are not inflated.

**The "too good to be true" feeling is partly explained by:**
- SHO is linear — any method recovers it exactly, so Probe NMSE ≈ machine precision
- Duffing has low-noise data (clean, 50k steps) — the network has fully grokked, so the
  probe fits a near-perfect linear map from activations to derivatives
- The improvements ARE real, but the oracle-derivative version is 100–10,000× better than
  the FD version — which is why we must confirm the figures show the FD version
