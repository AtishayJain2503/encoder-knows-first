"""
Comprehensive Unit & Integration Tests for Baseline Algorithms & Statistical Significance.

Covers:
- Savitzky-Golay, Spline, TVDiff, Gaussian, Ensemble SINDy differentiators
- PySR / GP / Polynomial-BIC symbolic regressors
- Collocation MLP training & probing
- BCa Non-parametric Bootstrap Confidence Intervals
- Hedge's g effect sizes & Benjamini-Hochberg FDR correction
- Publication LaTeX table generator
"""

import os
import sys
import numpy as np
import pytest
import torch

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.baseline_robust_sindy import (
    naive_finite_difference,
    savgol_filter_differentiation,
    spline_smoothing_differentiation,
    tvdiff_1d,
    tvdiff_differentiation,
    gaussian_smoothed_differentiation,
    ensemble_sindy
)
from scripts.baseline_pysr_comparison import (
    SymbolicRegressorWrapper,
    CollocationMLP,
    train_collocation_mlp,
    extract_collocation_probe
)
from scripts.stat_significance_tests import (
    bca_bootstrap_ci,
    compute_hedges_g,
    run_paired_hypothesis_test,
    benjamini_hochberg_correction,
    generate_publication_latex_table
)


# ==============================================================================
# 1. Tests for Robust Differentiation Algorithms
# ==============================================================================

class TestRobustDifferentiation:
    @pytest.fixture
    def synthetic_sine_trajectories(self):
        """Generate N=3 clean and noisy trajectories of x(t) = sin(2*pi*t), x_dot(t) = 2*pi*cos(2*pi*t)."""
        dt = 0.01
        t = np.arange(0, 1.0 + dt / 2, dt)  # 101 points
        N = 3
        D = 1
        
        trajs_clean = np.zeros((N, len(t), D))
        for i in range(N):
            phase = i * 0.2
            trajs_clean[i, :, 0] = np.sin(2 * np.pi * t + phase)
            
        rng = np.random.default_rng(42)
        noise = 0.05 * rng.standard_normal(trajs_clean.shape)
        trajs_noisy = trajs_clean + noise
        
        return t, dt, trajs_clean, trajs_noisy

    def test_naive_finite_difference(self, synthetic_sine_trajectories):
        t, dt, trajs_clean, _ = synthetic_sine_trajectories
        X, x_dot = naive_finite_difference(trajs_clean, dt)
        
        # Expected interior derivative for seed 0: 2*pi*cos(2*pi*t)
        t_int = t[1:-1]
        true_deriv_0 = 2 * np.pi * np.cos(2 * np.pi * t_int)
        
        nmse = np.mean((x_dot[:len(t_int), 0] - true_deriv_0) ** 2) / np.mean(true_deriv_0 ** 2)
        assert nmse < 1e-3, f"Naive FD NMSE too high on clean sine: {nmse}"

    def test_savgol_filter_differentiation(self, synthetic_sine_trajectories):
        t, dt, _, trajs_noisy = synthetic_sine_trajectories
        X_sg, x_dot_sg = savgol_filter_differentiation(trajs_noisy, dt, window_length=11, polyorder=3)
        
        t_int = t[1:-1]
        true_deriv_0 = 2 * np.pi * np.cos(2 * np.pi * t_int)
        
        nmse = np.mean((x_dot_sg[:len(t_int), 0] - true_deriv_0) ** 2) / np.mean(true_deriv_0 ** 2)
        assert nmse < 0.15, f"Savitzky-Golay NMSE on 5% noisy data failed threshold: {nmse}"

    def test_spline_smoothing_differentiation(self, synthetic_sine_trajectories):
        t, dt, _, trajs_noisy = synthetic_sine_trajectories
        X_sp, x_dot_sp = spline_smoothing_differentiation(trajs_noisy, t)
        
        t_int = t[1:-1]
        true_deriv_0 = 2 * np.pi * np.cos(2 * np.pi * t_int)
        
        nmse = np.mean((x_dot_sp[:len(t_int), 0] - true_deriv_0) ** 2) / np.mean(true_deriv_0 ** 2)
        assert nmse < 0.15, f"Spline smoothing NMSE on 5% noisy data failed threshold: {nmse}"

    def test_tvdiff_differentiation(self, synthetic_sine_trajectories):
        t, dt, _, trajs_noisy = synthetic_sine_trajectories
        X_tv, x_dot_tv = tvdiff_differentiation(trajs_noisy, dt, alpha=1e-3)
        
        assert X_tv.shape == (3 * (len(t) - 2), 1)
        assert x_dot_tv.shape == (3 * (len(t) - 2), 1)
        assert np.all(np.isfinite(x_dot_tv))

    def test_gaussian_smoothed_differentiation(self, synthetic_sine_trajectories):
        t, dt, _, trajs_noisy = synthetic_sine_trajectories
        X_gau, x_dot_gau = gaussian_smoothed_differentiation(trajs_noisy, dt, sigma=2.0)
        
        assert X_gau.shape == (3 * (len(t) - 2), 1)
        assert x_dot_gau.shape == (3 * (len(t) - 2), 1)
        assert np.all(np.isfinite(x_dot_gau))

    def test_ensemble_sindy(self):
        # Linear harmonic oscillator derivative pairs: dx/dt = v, dv/dt = -x
        rng = np.random.default_rng(123)
        N = 200
        x = rng.uniform(-2, 2, size=(N, 1))
        v = rng.uniform(-2, 2, size=(N, 1))
        X = np.hstack([x, v])
        
        # True derivatives
        x_dot = np.hstack([v, -x]) + 0.02 * rng.standard_normal((N, 2))
        
        xi_ens, inc_probs, names = ensemble_sindy(
            X, x_dot, feature_names=['x', 'v'], degree=2, threshold=0.05, n_models=20, rng=rng
        )
        
        assert xi_ens.shape[1] == 2
        assert inc_probs.shape[1] == 2
        # Check that linear terms have high inclusion probability
        assert np.max(inc_probs) > 0.8


# ==============================================================================
# 2. Tests for Symbolic Regression & Collocation MLP
# ==============================================================================

class TestSymbolicAndCollocationMLP:
    def test_symbolic_regressor_wrapper(self):
        wrapper = SymbolicRegressorWrapper(max_degree=2)
        # Test on simple linear equation y = 2*x1 - 3*x2
        rng = np.random.default_rng(42)
        X = rng.uniform(-1, 1, size=(50, 2))
        y = np.hstack([2.0 * X[:, 0:1] - 3.0 * X[:, 1:2], 1.5 * X[:, 0:1]])
        
        Xi, names_out, fit_time = wrapper.fit_and_extract_coefficients(X, y, feature_names=['x1', 'x2'])
        assert Xi.shape[1] == 2
        assert fit_time > 0
        assert len(names_out) == Xi.shape[0]

    def test_collocation_mlp_training_and_probing(self):
        state_dim = 2
        rng = np.random.default_rng(42)
        X_train = rng.uniform(-1, 1, size=(40, state_dim))
        # Simple dynamics: dx1/dt = -x2, dx2/dt = x1
        xdot_train = np.hstack([-X_train[:, 1:2], X_train[:, 0:1]])
        
        model, train_time = train_collocation_mlp(
            X_train, xdot_train, state_dim=state_dim, epochs=20, lr=1e-2, weight_decay=0.01, device='cpu'
        )
        assert train_time > 0
        
        X_eval = rng.uniform(-1, 1, size=(30, state_dim))
        xdot_eval = np.hstack([-X_eval[:, 1:2], X_eval[:, 0:1]])
        
        xi_out, xi_probe = extract_collocation_probe(
            model, X_eval, xdot_eval, feature_names=['x', 'y'], degree=2, threshold=0.05, device='cpu'
        )
        
        assert xi_out.shape == xi_probe.shape
        assert np.all(np.isfinite(xi_out))
        assert np.all(np.isfinite(xi_probe))


# ==============================================================================
# 3. Tests for Statistical Significance & Bootstrap Algorithms
# ==============================================================================

class TestStatisticalSignificance:
    def test_bca_bootstrap_ci_coverage(self):
        # Known standard normal distribution
        rng = np.random.default_rng(42)
        data = rng.normal(loc=5.0, scale=1.0, size=50)
        
        stat, ci_lo, ci_hi = bca_bootstrap_ci(data, stat_fn=np.mean, n_resamples=2000, confidence_level=0.95, rng=rng)
        
        assert ci_lo < stat < ci_hi
        assert 4.5 < stat < 5.5
        assert 4.0 < ci_lo < 5.0
        assert 5.0 < ci_hi < 6.0

    def test_bca_bootstrap_degenerate(self):
        # Single element or constant array
        data = np.array([3.14, 3.14, 3.14])
        stat, ci_lo, ci_hi = bca_bootstrap_ci(data, stat_fn=np.mean, n_resamples=500)
        assert stat == pytest.approx(3.14)
        assert ci_lo == pytest.approx(3.14)
        assert ci_hi == pytest.approx(3.14)

    def test_hedges_g_effect_size(self):
        # Condition A is significantly smaller than Condition B
        sample_a = np.array([0.001, 0.0012, 0.0009, 0.0011])
        sample_b = np.array([0.05, 0.06, 0.045, 0.055])
        
        d, g, cles = compute_hedges_g(sample_a, sample_b, paired=True)
        assert g < -2.0, f"Hedge's g should be strongly negative (large effect): {g}"
        assert cles < 0.05

    def test_paired_hypothesis_test_log_space(self):
        # Paired test with 10x improvement in log space
        sample_probe = np.array([1e-4, 2e-4, 1.5e-4, 1.8e-4, 1.2e-4])
        sample_output = np.array([1e-2, 2e-2, 1.5e-2, 1.8e-2, 1.2e-2])
        
        res = run_paired_hypothesis_test(sample_probe, sample_output, in_log_space=True, alternative='less')
        assert res['p_val_ttest'] < 0.001
        assert res['t_stat'] < -10.0

    def test_benjamini_hochberg_correction(self):
        raw_p = [0.001, 0.008, 0.03, 0.04, 0.45, 0.80]
        p_adj, sig = benjamini_hochberg_correction(raw_p, alpha=0.05)
        
        assert len(p_adj) == len(raw_p)
        assert p_adj[0] < p_adj[1] <= p_adj[2]
        assert sig[0] is True or sig[0] == True
        assert sig[-1] is False or sig[-1] == False

    def test_latex_table_generator(self):
        import pandas as pd
        mock_df = pd.DataFrame([{
            'system': 'lorenz',
            'condition': 'noise_0.05',
            'comparison': 'Probe vs Output',
            'metric': 'Coeff NMSE',
            'n_seeds': 3,
            'probe_mean': 2.41e-3,
            'probe_ci_lo': 2.1e-3,
            'probe_ci_hi': 2.7e-3,
            'baseline_mean': 1.37e-2,
            'baseline_ci_lo': 1.1e-2,
            'baseline_ci_hi': 1.6e-2,
            'hedges_g': -3.5,
            'ratio': 5.68,
            'p_fdr': 0.002,
            'is_significant_fdr': True
        }])
        
        latex_str = generate_publication_latex_table(mock_df)
        assert '\\begin{table*}' in latex_str
        assert '\\textbf{Lorenz}' in latex_str
        assert '\\textbf{5.7$\\times$}' in latex_str
        assert '\\end{table*}' in latex_str
