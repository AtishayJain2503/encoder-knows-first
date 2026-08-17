"""
Unit and integration tests for Group C fortification scripts:
  - scripts/sensitivity_hyperparameters.py
  - scripts/ablation_causal_mechanisms.py
  - scripts/stopping_criterion_benchmark.py
"""

import os
import sys
import unittest
import numpy as np
import torch

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from systems import get_system
from scripts.sensitivity_hyperparameters import (
    FlexibleMLPODE,
    SinActivation,
    SnakeActivation,
    classify_phase_regime,
    build_parameter_grid
)
from scripts.ablation_causal_mechanisms import (
    compute_representation_geometry,
    compute_spline_derivatives,
    extract_multi_layer_probes,
    extract_probe_sources_comparison
)
from scripts.stopping_criterion_benchmark import (
    parse_run_metadata_from_filename,
    compute_bootstrap_ci,
    evaluate_all_stopping_criteria,
    aggregate_benchmark_results
)


# ==============================================================================
# 1. Tests for Flexible Architecture & Sensitivity Exploration
# ==============================================================================

class TestSensitivityAndArchitectures(unittest.TestCase):

    def test_custom_activations(self):
        """Test Sin and Snake custom activation functions."""
        x = torch.linspace(-3.0, 3.0, 50, requires_grad=True)

        sin_act = SinActivation()
        y_sin = sin_act(x)
        self.assertTrue(torch.allclose(y_sin, torch.sin(x)))
        y_sin.sum().backward()
        self.assertIsNotNone(x.grad)

        x.grad = None
        snake_act = SnakeActivation(a=2.0)
        y_snake = snake_act(x)
        expected = x + (torch.sin(2.0 * x) ** 2) / 2.0
        self.assertTrue(torch.allclose(y_snake, expected))
        y_snake.sum().backward()
        self.assertIsNotNone(x.grad)

    def test_flexible_mlp_ode_instantiation_and_forward(self):
        """Test FlexibleMLPODE across widths, depths, and activations."""
        state_dim = 3
        activations = ["tanh", "gelu", "silu", "relu", "sin", "snake"]
        depths = [1, 2, 4]
        widths = [16, 64]

        for act_name in activations:
            for depth in depths:
                for width in widths:
                    model = FlexibleMLPODE(
                        state_dim=state_dim,
                        hidden_dim=width,
                        n_layers=depth,
                        activation=act_name,
                        init_scale=1.5
                    )

                    batch_x = torch.randn(8, state_dim)
                    t = torch.tensor(0.0)
                    out = model(t, batch_x)

                    self.assertEqual(out.shape, (8, state_dim))
                    self.assertFalse(torch.isnan(out).any())
                    self.assertTrue(hasattr(model, '_hidden_layer_idx'))
                    self.assertEqual(model._hidden_layer_idx, -2)

    def test_phase_regime_classification(self):
        """Test grokking, memorization, divergence, and underfitting classifications."""
        # Divergence
        self.assertEqual(classify_phase_regime(float('nan'), 0.01, 0.99, 0.001), "DIVERGENCE")
        self.assertEqual(classify_phase_regime(1.5, 0.01, 0.99, 0.001), "DIVERGENCE")
        self.assertEqual(classify_phase_regime(0.01, 1e6, 0.99, 0.001), "DIVERGENCE")

        # Grokking
        self.assertEqual(classify_phase_regime(0.001, 0.005, 0.995, 0.0005), "GROKKING")

        # Memorization (low train loss, large OOD gap or poor probe)
        self.assertEqual(classify_phase_regime(0.001, 0.50, 0.40, 0.25), "MEMORIZATION")

        # Underfitting
        self.assertEqual(classify_phase_regime(0.20, 0.30, 0.50, 0.15), "UNDERFITTING")

    def test_parameter_grid_builder(self):
        """Test parameter grid builder for 1D and 2D sweeps."""
        base_config = {
            'system_name': 'lorenz',
            'wd': 0.1,
            'lr': 1e-3,
            'init_scale': 1.0,
            'hidden_dim': 64,
            'n_layers': 3,
            'activation': 'tanh',
            'n_train': 10
        }

        # 1D Weight Decay sweep
        grid_wd = build_parameter_grid('weight_decay', base_config)
        self.assertGreaterEqual(len(grid_wd), 7)
        self.assertTrue(all('wd' in cfg for cfg in grid_wd))

        # 2D Phase Sweep
        grid_2d = build_parameter_grid('phase_2d_wd_lr', base_config)
        self.assertGreaterEqual(len(grid_2d), 20)

        # All 1D sweeps combined
        grid_all = build_parameter_grid('all_1d', base_config)
        self.assertGreater(len(grid_all), 30)


# ==============================================================================
# 2. Tests for Causal Mechanism Ablations
# ==============================================================================

class TestCausalMechanismAblations(unittest.TestCase):

    def test_representation_geometry(self):
        """Test Participation Ratio and Stable Rank computations."""
        # Rank 1 matrix
        u = np.ones((50, 1))
        v = np.ones((1, 10))
        phi_rank1 = u @ v
        geom_r1 = compute_representation_geometry(phi_rank1)
        self.assertTrue(np.isfinite(geom_r1['participation_ratio']))

        # Full rank random matrix
        rng = np.random.default_rng(42)
        phi_full = rng.normal(size=(100, 10))
        geom_full = compute_representation_geometry(phi_full)
        self.assertGreater(geom_full['participation_ratio'], 1.0)
        self.assertGreater(geom_full['stable_rank'], 1.0)

    def test_spline_derivative_computation(self):
        """Test cubic smoothing spline derivative computation on synthetic data."""
        dt = 0.02
        t = np.arange(0, 1.0 + dt / 2, dt)
        # x(t) = t^2, x_dot(t) = 2*t
        trajs = (t ** 2).reshape(1, len(t), 1)

        f_dot = compute_spline_derivatives(trajs, dt)
        t_interior = t[1:-1]
        expected_dot = 2.0 * t_interior

        self.assertTrue(np.allclose(f_dot.flatten(), expected_dot, atol=1e-3))

    def test_multi_layer_probe_extraction(self):
        """Test multi-layer simultaneous probe extraction on a mock system."""
        system = get_system('sho')
        model = FlexibleMLPODE(state_dim=system.state_dim, hidden_dim=32, n_layers=3)

        _, eval_trajs = system.generate_dataset(5, seed=42)
        dt = float(system.dt)

        res = extract_multi_layer_probes(
            model=model,
            system=system,
            eval_trajs=eval_trajs,
            dt=dt,
            device='cpu'
        )

        self.assertIn('layer_1_shallow', res)
        self.assertIn('layer_2_middle', res)
        self.assertIn('layer_3_deep', res)
        self.assertIn('network_output', res)

        for k, v in res.items():
            self.assertIn('probe_r2', v)
            self.assertIn('sindy_f1', v)
            self.assertIn('participation_ratio', v)

    def test_probe_source_comparison_extraction(self):
        """Test 4-way probe source comparison extraction."""
        system = get_system('sho')
        model = FlexibleMLPODE(state_dim=system.state_dim, hidden_dim=32, n_layers=3)

        _, eval_trajs = system.generate_dataset(5, seed=42)
        dt = float(system.dt)
        grid = system.generate_state_grid(100, seed=42)

        res = extract_probe_sources_comparison(
            model=model,
            system=system,
            eval_trajs=eval_trajs,
            dt=dt,
            state_grid=grid,
            device='cpu'
        )

        self.assertIn('fd_probe', res)
        self.assertIn('spline_probe', res)
        self.assertIn('oracle_probe', res)
        self.assertIn('model_output', res)

        for k, v in res.items():
            self.assertIn('coeff_nmse', v)
            self.assertIn('f1', v)
            self.assertIn('r2', v)


# ==============================================================================
# 3. Tests for Stopping Criterion Benchmark & Oracle Regret
# ==============================================================================

class TestStoppingCriterionBenchmark(unittest.TestCase):

    def test_filename_parsing(self):
        """Test regex extraction of metadata from standard CSV filenames."""
        m1 = parse_run_metadata_from_filename("lorenz_wd0.1_seed0_noise0.05_control_fd.csv")
        self.assertIsNotNone(m1)
        self.assertEqual(m1['system'], 'lorenz')
        self.assertEqual(m1['wd'], 0.1)
        self.assertEqual(m1['seed'], 0)
        self.assertEqual(m1['noise'], 0.05)
        self.assertEqual(m1['file_type'], 'control_fd')

        m2 = parse_run_metadata_from_filename("duffing_wd0.0001_seed3_metrics.csv")
        self.assertIsNotNone(m2)
        self.assertEqual(m2['system'], 'duffing')
        self.assertEqual(m2['wd'], 0.0001)
        self.assertEqual(m2['seed'], 3)
        self.assertEqual(m2['noise'], 0.0)
        self.assertEqual(m2['file_type'], 'metrics')

    def test_bootstrap_ci_computation(self):
        """Test non-parametric bootstrap confidence interval estimation."""
        vals = [1.0, 1.02, 1.05, 1.03, 1.04, 1.01]
        mean_val, low, high = compute_bootstrap_ci(vals)

        self.assertTrue(np.isclose(mean_val, np.mean(vals)))
        self.assertTrue(low <= mean_val <= high)
        self.assertGreaterEqual(low, 0.99)
        self.assertLessEqual(high, 1.07)

    def test_stopping_criteria_evaluation_and_regret(self):
        """Test evaluating all stopping criteria on a synthetic step trace."""
        # Construct synthetic run with grokking at step 20000
        steps = [
            {'step': 0, 'probe_nmse': 0.10, 'probe_f1': 0.5, 'out_nmse': 0.15, 'out_f1': 0.4,
             'h_tilde': 0.35, 'train_loss': 0.8, 'ood_gap': 1.2, 'wcv': 0.01, 'weight_norm': 5.0},
            {'step': 5000, 'probe_nmse': 0.05, 'probe_f1': 0.7, 'out_nmse': 0.08, 'out_f1': 0.6,
             'h_tilde': 0.40, 'train_loss': 0.04, 'ood_gap': 0.3, 'wcv': 0.20, 'weight_norm': 12.0},
            {'step': 20000, 'probe_nmse': 0.0010, 'probe_f1': 1.0, 'out_nmse': 0.010, 'out_f1': 0.8,
             'h_tilde': 0.32, 'train_loss': 0.002, 'ood_gap': 0.08, 'wcv': 0.10, 'weight_norm': 18.0},
            {'step': 50000, 'probe_nmse': 0.0011, 'probe_f1': 1.0, 'out_nmse': 0.018, 'out_f1': 0.7,
             'h_tilde': 0.30, 'train_loss': 0.001, 'ood_gap': 0.07, 'wcv': 0.09, 'weight_norm': 18.2},
        ]

        run_data = {
            'system': 'lorenz',
            'wd': 0.1,
            'seed': 0,
            'noise': 0.0,
            'steps': steps
        }

        results = evaluate_all_stopping_criteria(
            run=run_data,
            threshold_rel_h=0.15,
            val_patience=2,
            loss_gate=0.05,
            warmup_step=5000
        )

        self.assertGreaterEqual(len(results), 6)
        crit_names = [r['criterion'] for r in results]
        self.assertIn('oracle_min_nmse', crit_names)
        self.assertIn('fixed_final_checkpoint', crit_names)
        self.assertIn('h_tilde_relative_drop', crit_names)
        self.assertIn('val_loss_min', crit_names)

        # Check Oracle Regret computation
        final_res = next(r for r in results if r['criterion'] == 'fixed_final_checkpoint')
        # Final NMSE is 0.0011 vs Oracle NMSE 0.0010 -> Regret = 1.10
        self.assertTrue(np.isclose(final_res['oracle_regret_ratio'], 1.10, atol=1e-2))
        self.assertEqual(final_res['step_savings_pct'], 0.0)

        # Summary aggregation
        summary = aggregate_benchmark_results(results)
        self.assertGreaterEqual(len(summary), 6)
        for s in summary:
            self.assertIn('mean_oracle_regret', s)
            self.assertIn('ci95_regret_low', s)
            self.assertIn('ci95_regret_high', s)


if __name__ == '__main__':
    unittest.main()
