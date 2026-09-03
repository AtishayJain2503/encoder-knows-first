# Probe the Hidden Layer, Not the Output — Code & Data Release

Anonymized reproducibility package for the submission. Contains code, per-seed data,
and analysis scripts. Trained model checkpoints are **not** included (they are large and
regenerable); all figures and statistics in the paper regenerate from the committed CSVs.

## Layout
- `systems/`      — ground-truth ODE definitions (SHO, Van der Pol, Duffing, Lorenz).
- `models/`       — the Neural-ODE surrogate (an MLP vector field, `mlp_ode.py`).
- `scripts/`      — training, extraction, baselines, figure generation, and statistics:
  - `train_and_monitor.py`         — fit the Neural-ODE surrogate.
  - `control_finite_diff.py`       — probe / output / Direct-SINDy readouts (finite-difference pipeline).
  - `baseline_weak_sindy.py`, `baseline_robust_sindy.py` — weak/integral & Ensemble-SINDy baselines.
  - `layer_ablation.py`, `rev_layer_selection.py` — per-layer battery & label-free layer selection.
  - `stopping_criterion_benchmark.py`, `rev_threshold_sweep.py` — spectral-entropy early stop & threshold sweep.
  - `stat_significance_corrected.py`, `rev_persheed_stats.py` — significance matrix & per-seed stats.
  - `make_*figures*.py`, `make_activation_space*.py` — all paper figures (read the committed CSVs).
- `data/`         — per-seed trajectory data for the four benchmark systems.
- `final_results_csvs/` — per-seed results (`*_control_fd.csv`, `*_metrics.csv`, `*_extraction.csv`, `*_layer_ablation.csv`).
- `results/`      — aggregated statistics, ablations, and revision analyses.
- `requirements.txt` — Python dependencies.

## Reproduce
```bash
pip install -r requirements.txt
# figures and stats (from committed CSVs, no training needed):
python scripts/stat_significance_corrected.py
python scripts/make_figures_neurips.py --figures all
# to retrain a surrogate from scratch (optional):
python scripts/train_and_monitor.py --system lorenz --wd 0.1 --seed 0
```
All experiments use synthetic dynamical systems; no human, personal, or sensitive data.
