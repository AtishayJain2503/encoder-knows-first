# Codebase Audit against Research Proposal

I have conducted a complete logic check of the entire implemented codebase against the provided research proposal ("Representation Crystallization as a Timing Signal for Symbolic Equation Discovery from Neural ODEs"). 

The codebase is highly consistent with the required **Proof-of-Concept (PoC)** plan, but there are a few notable gaps when measured against the **full** research proposal. Here is the detailed breakdown.

## ✅ What is fully aligned and working perfectly

### 1. Training Protocol and Monitoring (Section 5.3)
* **Metrics:** All 5 required monitoring quantities are now implemented and logged: 
    1. Training loss
    2. OOD gap ($G(t)$) evaluated on 100 held-out trajectories
    3. Spectral entropy ($\tilde{H}(t)$) evaluated on a structured, fixed state-grid
    4. **Within-class variance** (recently added)
    5. Weight norm ($||\theta||_2$)
* **Hyperparameters:** AdamW, 50k steps, weight decay sweep ($10^{-4}, 10^{-3}, 10^{-2}$), and seed iterators match the proposal.

### 2. Checkpoint Selection (Section 5.5)
* **Cadence:** The system now automatically saves checkpoints at:
    * The fixed baselines: **25%, 50%, 75%, and Converged** (100%).
    * **$\tilde{H}$-triggered**: Automatically triggers and saves a special checkpoint when spectral entropy first collapses below a threshold (defaulted to 50% of its initial value, configurable).
* **Extraction:** PySINDy with STLSQ is correctly implemented, with a robust manual STLSQ fallback if PySINDy fails.
* **Extraction Metrics:** Coefficient NMSE, Support F1, Complexity (nonzero terms), Trajectory NMSE, and Integration Stability (`n_diverged`) are all calculated correctly.

### 3. Core Systems (Section 5.1)
* The four most critical systems are fully verified: **Lorenz** (chaotic), **Duffing** (nonlinear oscillator), **Van der Pol** (limit cycle), and **SHO** (linear negative control).

---

## ⚠️ Gaps vs. The Full Research Proposal

While the codebase is perfect for the 5-day Proof-of-Concept, if you intend to run the *full* experimental battery for the paper right now, you should be aware of the following missing components:

### 1. Missing Architectures (Section 5.2)
* **The Gap:** The proposal states that **KAN-ODE** (Kolmogorov-Arnold Neural ODE) is the *primary* architecture, while MLP-ODE is a secondary baseline to rule out architectural confounds. 
* **Current State:** Only `MLPODE` is implemented. KAN-ODE is entirely absent. 

### 2. Missing Variance-Triggered Checkpoint (Section 5.5)
* **The Gap:** The proposal lists "Variance-triggered" (when within-class variance drops below a threshold) as a checkpoint selection criterion alongside $\tilde{H}$-triggered.
* **Current State:** We compute and log within-class variance, but we do not use it to trigger a specific checkpoint save yet. 

### 3. Missing Systems (Section 5.1)
* **The Gap:** The proposal targets 6 systems. 
* **Current State:** We have 4. We are missing **Lotka-Volterra** (conservative) and **Glycolytic oscillator** (high-dimensional, 7D).

### 4. Missing Positive Control (Section 5.4)
* **The Gap:** "Mandatory positive control: before running any dynamical systems experiments, we reproduce the polynomial regression grokking result of Kumar et al. (ICLR 2024)"
* **Current State:** This is not in the codebase.

### 5. Ablations Not Yet Parameterized (Section 5.6)
* **The Gap:** The proposal calls for ablations on Noise Robustness (adding Gaussian noise at SNR $\infty$, 40dB, 20dB) and Trajectory Budget ($k \in \{3,5,10,20\}$).
* **Current State:** The data generation script currently generates clean data, and the training script doesn't easily parameterize the $k$ training trajectories.

---

## Conclusion
The codebase is **ready for the 5-day PoC** described in your roadmap (which explicitly focuses on the MLP-ODE and the 4 implemented systems). 

All major bugs regarding extraction truncation, model depth, figure generation logic, and state-grid structure have been fixed. I also resolved a subtle Unicode printing bug that would have crashed the training script on Windows consoles when trying to print the $\tilde{H}$ symbol.
