# Revision Analysis — Run Summary

Scope: the three revision-analysis scripts for the ParSciML / Neural-ODE-probe paper.
Date: 2026-08-29. All numbers below trace to committed CSVs / freshly generated outputs.

| Fix | What it addresses | Script | Status | Artifacts |
|---|---|---|---|---|
| **C/E** | Per-seed table + t-test/Wilcoxon; reconcile the two "converged output" numbers | `scripts/rev_persheed_stats.py` | ✅ **done** | `results/revision/persheed_stats.{md,csv}` |
| **B** | Ĥ stopping-threshold sensitivity + leave-one-system-out | `scripts/rev_threshold_sweep.py` | ✅ **done** | `results/revision/threshold_sweep.{md,csv}`, `results/revision/sweep/regret_t*.csv` |
| **A** | Label-free hidden-layer selection (argmax R²(probe, FD) vs GT-best layer) | `scripts/rev_layer_selection.py` | ✅ **done** (retrained all cells) | `results/revision/layer_selection_<sys>.{md,csv}` |

---

## Fix C/E — DONE

Command: `python3 scripts/rev_persheed_stats.py`

**Fix C (per-seed probe vs output, oracle/min-over-steps checkpoint):**
- **Lorenz clean (n=5): mean ratio 12.7×, Hedges |g| = 11.01, paired-t p = 0.0000, Wilcoxon p = 0.0625.** Reproduces the headline.
- Note: with n=5 the Wilcoxon signed-rank test floors at p=0.0625 (all 5 seeds same direction) — it cannot reach <0.05 regardless; significance rests on the paired-t.
- SHO clean (n=5): mean 2.4×, |g|=0.86, paired-t p=0.074, Wilcoxon p=0.125 (underpowered, as expected).

**Fix E (the two "converged Lorenz output" numbers are one result, two checkpoint definitions):**
- min-over-steps output mean = **5.229e-3** → matches App E's ~5.2e-3
- final-step output mean = **6.392e-3** → matches Table 4's ~6.4e-3
- Action: state one definition in both places (recommend min-over-steps for both, or label Table 4's column `output@final`).

## Fix B — DONE

Command: `python3 scripts/rev_threshold_sweep.py --thresholds 0.05 0.10 0.15 0.20 0.25 0.30`

**Median oracle-regret (probe NMSE / oracle NMSE) by threshold:**

| threshold | duffing | lorenz | sho | van_der_pol | across-sys mean |
|---|---|---|---|---|---|
| 0.05 | 19.50 | 1.21 | 1.02 | 1.11 | 5.71 |
| 0.10 | 19.50 | 1.19 | 1.02 | 1.20 | 5.73 |
| 0.15 (default) | 19.50 | 1.13 | 1.02 | 1.20 | 5.71 |
| 0.20 | 19.50 | 1.13 | 1.02 | 1.20 | 5.71 |
| 0.25 | 19.50 | 1.11 | 1.02 | 1.20 | 5.71 |
| 0.30 | 19.50 | 1.11 | 1.02 | 1.20 | 5.71 |

- **Lorenz regret is flat (1.11–1.21) across 0.05→0.30 → the 0.15 threshold is not tuned.** SHO (~1.02) and VdP (~1.1–1.2) are also flat.
- Robust global threshold (min mean regret) = 0.25 (marginal vs 0.15).
- **LOSO:** held-out regret low for lorenz (1.21) / sho (1.02) / vdp (1.20); **Duffing is an outlier at 19.50 across every threshold** — the Ĥ stop fails on Duffing regardless of tuning. State this honestly in App B.

## Fix A — DONE (retrained 19 missing cells; ran ~1h49m, 00:52→02:41)

Command (per system): `python3 scripts/rev_layer_selection.py --system <sys> --wd 0.1 --seeds 0 1 2 3 4`
Artifacts: `results/revision/layer_selection_{lorenz,duffing,van_der_pol,sho}.{md,csv}`

**Blocker (resolved):** `checkpoints/` is git-ignored and had been cleaned; only lorenz seed0 + lorenz data survived. Retrained all 19 missing cells (`train_and_monitor.py`, default batched, 50k steps, auto-generating `data/<sys>/{eval,t_eval}.pt`).

### Headline: label-free rule agreement = **20/20 (system, seed) cells. DISAGREE cells: NONE.**
In every cell, argmax R²(probe, FD targets) — computed with **no ground truth** — picks exactly the ground-truth-best layer (argmin NMSE-vs-truth).

### Per-seed picks (label-free = GT-best in all):
| system | seed0 | seed1 | seed2 | seed3 | seed4 | mode |
|---|---|---|---|---|---|---|
| lorenz | L2 | L2 | L3 | L1 | L3 | L2 |
| duffing | L1 | L1 | L3 | L3 | L2 | L1 |
| van_der_pol | L3 | L3 | L3 | L2 | L2 | L3 |
| sho | L1 | L1 | L3 | L1 | L1 | L1 |

**Key finding — the best layer is NOT fixed; it varies by system AND by seed.** No single layer index is reliably best (lorenz alone spans L1/L2/L3 across seeds). This overturns the old layer-battery claim that "the shallow layer decodes best for polynomial systems." The correct framing: *you cannot hardcode a layer, but the label-free `r2_fd` rule selects the right one every time (20/20)* — which turns the "which layer?" researcher-degree-of-freedom criticism into a validated, automatic selection.

**Caveat:** retrained checkpoints are new (originals unrecoverable — gitignored + cleaned), so the per-cell NMSEs are fresh; this is valid for Fix A's purpose (validating the selection *rule*), and the old layer-battery table should be superseded by these multi-seed results.

---

## Notes / provenance

- Fix C de-dup: two filename variants per seed (`..._control_fd.csv` and `..._noise0.0_control_fd.csv`) — the earlier n=10 pseudo-replication hazard. The script keeps one per seed; preserved.
- Fix B reads committed `*_metrics.csv` (h_tilde) + `*_control_fd.csv` and drives `stopping_criterion_benchmark.py`; no checkpoints needed (ran clean).
- First background launch of the Fix-A retraining false-started (outer redirect targeted a not-yet-created log dir); fixed by creating `results/revision/retrain_logs/` first and relaunching.
