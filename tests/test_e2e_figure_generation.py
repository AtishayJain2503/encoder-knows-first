"""
Comprehensive E2E and Modular Test Suite for Grokking Equation Discovery Figure Generation.

This test suite covers:
- Tier 1: Feature Coverage (Data parsing, statistical aggregation, individual figure generation, CLI parsing)
- Tier 2: Boundary & Corner Cases (Missing CSVs, truncated files, empty dirs, single seeds, format switches)
- Tier 3: Cross-Feature Combinations (Combinatorial CLI flags, path styles, subsets)
- Tier 4: Real-World Scenarios (Full pipeline runs on real final_results_csvs/, PDF/PNG integrity verification)
"""
import os
import sys
import glob
import subprocess
import tempfile
import importlib.util
from pathlib import Path
from typing import Dict, Any, List

import pytest
import numpy as np
import pandas as pd

from tests.conftest import assert_valid_pdf, assert_valid_png


# -----------------------------------------------------------------------------
# Helper utilities for module loading and CLI invocation
# -----------------------------------------------------------------------------

def get_cli_script_path(repo_root: Path) -> Path:
    """Find the figure generation script in standard repository locations."""
    candidates = [
        repo_root / "scripts" / "make_figures_neurips.py",
        repo_root / "make_figures_neurips.py",
        repo_root / "scripts" / "make_figures.py",
    ]
    for c in candidates:
        if c.exists():
            return c
    # Default to the NeurIPS primary target
    return candidates[0]


def run_cli_script(
    script_path: Path,
    args: List[str],
    cwd: Path = None,
    timeout: int = 60
) -> subprocess.CompletedProcess:
    """Run the figure generation script as a CLI subprocess."""
    cmd = [sys.executable, str(script_path)] + args
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout
    )
    return result


def load_figure_module(script_path: Path):
    """Dynamically import the figure generation script as a Python module."""
    if not script_path.exists():
        pytest.skip(f"Script {script_path} does not exist yet (pending implementer creation).")
    spec = importlib.util.spec_from_file_location("make_figures_neurips", str(script_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_figures_neurips"] = mod
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# TIER 1: FEATURE COVERAGE
# =============================================================================

class TestTier1FeatureCoverage:
    """
    Tier 1 tests focus on individual features, data schemas, aggregation logic,
    and single-component figure generators.
    """

    def test_parse_noise_robustness_data(self, real_data_dir):
        """
        Verify that Noise Robustness CSVs (Lorenz wd=0.1 across noise levels)
        can be read, aggregated, and contain required columns and reasonable NMSEs.
        """
        noise_levels = [0.0, 0.01, 0.05, 0.1]
        records = []

        for noise in noise_levels:
            if noise == 0.0:
                files = list(real_data_dir.glob("lorenz_wd0.1_seed*_control_fd.csv"))
                if not files:
                    files = list(real_data_dir.glob("lorenz_wd0.1_seed*_noise0.0_control_fd.csv"))
            else:
                files = list(real_data_dir.glob(f"lorenz_wd0.1_seed*_noise{noise}_control_fd.csv"))

            assert len(files) > 0, f"Expected control_fd files for noise={noise} in {real_data_dir}"

            out_nmses = []
            probe_nmses = []
            direct_nmses = []

            for f in files:
                df = pd.read_csv(f)
                assert "output_coeff_nmse" in df.columns, f"Missing output_coeff_nmse in {f.name}"
                assert "probe_fd_coeff_nmse" in df.columns, f"Missing probe_fd_coeff_nmse in {f.name}"
                assert "direct_coeff_nmse" in df.columns, f"Missing direct_coeff_nmse in {f.name}"

                out_nmses.append(df["output_coeff_nmse"].min())
                probe_nmses.append(df["probe_fd_coeff_nmse"].min())
                direct_nmses.append(df["direct_coeff_nmse"].iloc[0])

            records.append({
                "noise": noise,
                "output_mean": np.mean(out_nmses),
                "probe_mean": np.mean(probe_nmses),
                "direct_mean": np.mean(direct_nmses),
                "count": len(files)
            })

        summary_df = pd.DataFrame(records)
        assert len(summary_df) == 4, "Should have 4 noise levels: 0%, 1%, 5%, 10%"
        assert (summary_df["count"] >= 3).all(), "Each noise level must have at least 3 seeds"
        # Verify non-negative NMSE values
        assert (summary_df["output_mean"] >= 0).all()
        assert (summary_df["probe_mean"] >= 0).all()

    def test_parse_cross_system_data(self, real_data_dir):
        """
        Verify that all 4 dynamical systems (Lorenz, Duffing, Van der Pol, SHO)
        exist in the dataset and have valid control_fd / metrics metrics.
        """
        expected_systems = ["lorenz", "duffing", "van_der_pol", "sho"]
        system_counts = {}

        for sys_name in expected_systems:
            files = list(real_data_dir.glob(f"{sys_name}_*control_fd.csv"))
            system_counts[sys_name] = len(files)
            assert len(files) >= 3, f"System {sys_name} has insufficient control_fd files: {len(files)}"

            sample_df = pd.read_csv(files[0])
            assert "output_coeff_nmse" in sample_df.columns
            assert "probe_fd_coeff_nmse" in sample_df.columns

    def test_parse_layer_ablation_data(self, synthetic_data_dir):
        """
        Verify that Layer Ablation CSVs contain NMSE and R2 columns across
        network depths (Layer 1 shallow, Layer 2 middle, Layer 3 deep).
        """
        abl_files = list(synthetic_data_dir.glob("*_layer_ablation.csv"))
        assert len(abl_files) > 0, "No layer ablation CSVs found in synthetic dataset"

        for f in abl_files:
            df = pd.read_csv(f)
            required_cols = [
                "step",
                "Layer 1 (shallow)_nmse", "Layer 1 (shallow)_r2",
                "Layer 2 (middle)_nmse", "Layer 2 (middle)_r2",
                "Layer 3 (deep)_nmse", "Layer 3 (deep)_r2"
            ]
            for col in required_cols:
                assert col in df.columns, f"Missing required column {col} in {f.name}"
            assert len(df) >= 3, f"Layer ablation file {f.name} should have at least 3 checkpoints"

    def test_parse_grokking_dynamics_data(self, real_data_dir):
        """
        Verify that Grokking Dynamics data contains Spectral Entropy (h_tilde),
        loss/ood_gap in metrics.csv, and probe_r2 / coeff_nmse in extraction.csv.
        """
        metrics_files = list(real_data_dir.glob("lorenz_wd0.1_seed*_metrics.csv"))
        ext_files = list(real_data_dir.glob("lorenz_wd0.1_seed*_extraction.csv"))

        assert len(metrics_files) >= 3, "Missing Lorenz wd=0.1 metrics files"
        assert len(ext_files) >= 3, "Missing Lorenz wd=0.1 extraction files"

        m_df = pd.read_csv(metrics_files[0])
        assert "step" in m_df.columns
        assert "h_tilde" in m_df.columns
        assert "train_loss" in m_df.columns

        e_df = pd.read_csv(ext_files[0])
        assert "step" in e_df.columns
        assert "probe_r2" in e_df.columns or "probe_coeff_nmse" in e_df.columns
        assert "h_tilde" in e_df.columns

    def test_csv_aggregation_statistics(self, synthetic_data_dir):
        """
        Test multi-seed aggregation logic computing mean and standard deviation.
        """
        files = list(synthetic_data_dir.glob("lorenz_wd0.1_seed*_noise0.0_metrics.csv"))
        assert len(files) >= 2

        dfs = [pd.read_csv(f) for f in files]
        steps = dfs[0]["step"].values
        h_matrix = np.array([df["h_tilde"].values for df in dfs])

        mean_h = np.mean(h_matrix, axis=0)
        std_h = np.std(h_matrix, axis=0)

        assert len(mean_h) == len(steps)
        assert (std_h >= 0).all()
        assert not np.isnan(mean_h).any()

    def test_fig1_noise_robustness_isolated_execution(self, repo_root, synthetic_data_dir, tmp_path):
        """Test isolated generation of Figure 1 (Noise Robustness)."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "figs_fig1"
        res = run_cli_script(script, [
            "--data_dir", str(synthetic_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ])
        assert res.returncode == 0, f"Script failed: {res.stderr}\n{res.stdout}"

        fig1_pdf = out_dir / "fig1_noise_robustness.pdf"
        assert_valid_pdf(fig1_pdf)

    def test_fig2_cross_system_isolated_execution(self, repo_root, synthetic_data_dir, tmp_path):
        """Test isolated generation of Figure 2 (Cross-System Generalization)."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "figs_fig2"
        res = run_cli_script(script, [
            "--data_dir", str(synthetic_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ])
        assert res.returncode == 0, f"Script failed: {res.stderr}\n{res.stdout}"

        fig2_pdf = out_dir / "fig2_cross_system_generalization.pdf"
        assert_valid_pdf(fig2_pdf)

    def test_fig3_layer_ablation_isolated_execution(self, repo_root, synthetic_data_dir, tmp_path):
        """Test isolated generation of Figure 3 (Layer Ablation)."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "figs_fig3"
        res = run_cli_script(script, [
            "--data_dir", str(synthetic_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ])
        assert res.returncode == 0, f"Script failed: {res.stderr}\n{res.stdout}"

        fig3_pdf = out_dir / "fig3_layer_ablation.pdf"
        assert_valid_pdf(fig3_pdf)

    def test_fig4_grokking_dynamics_isolated_execution(self, repo_root, synthetic_data_dir, tmp_path):
        """Test isolated generation of Figure 4 (Grokking Dynamics)."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "figs_fig4"
        res = run_cli_script(script, [
            "--data_dir", str(synthetic_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ])
        assert res.returncode == 0, f"Script failed: {res.stderr}\n{res.stdout}"

        fig4_pdf = out_dir / "fig4_grokking_dynamics.pdf"
        assert_valid_pdf(fig4_pdf)

    def test_cli_help_flag(self, repo_root):
        """Verify that invoking the script with --help prints usage and exits cleanly."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        res = run_cli_script(script, ["--help"])
        assert res.returncode == 0
        assert "usage:" in res.stdout.lower() or "options:" in res.stdout.lower()
        assert "--data_dir" in res.stdout or "--data-dir" in res.stdout


# =============================================================================
# TIER 2: BOUNDARY & CORNER CASES
# =============================================================================

class TestTier2BoundaryCornerCases:
    """
    Tier 2 tests focus on edge cases, missing data, malformed CSVs,
    directory creation, and format filtering.
    """

    def test_boundary_nonexistent_output_dir_created(self, repo_root, synthetic_data_dir, tmp_path):
        """Verify that non-existent output directory is created automatically."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        non_existent_dir = tmp_path / "deeply" / "nested" / "output_figs"
        assert not non_existent_dir.exists()

        res = run_cli_script(script, [
            "--data_dir", str(synthetic_data_dir),
            "--figures_dir", str(non_existent_dir),
            "--format", "pdf"
        ])
        assert res.returncode == 0, f"Failed with: {res.stderr}"
        assert non_existent_dir.exists(), "Output directory should have been created"
        assert len(list(non_existent_dir.glob("*.pdf"))) >= 4

    def test_boundary_existing_output_dir_overwritten(self, repo_root, synthetic_data_dir, tmp_path):
        """Verify that running figure generation into an existing folder overwrites cleanly."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "overwrite_test"
        out_dir.mkdir(parents=True, exist_ok=True)

        dummy_file = out_dir / "fig1_noise_robustness.pdf"
        dummy_file.write_bytes(b"STALE DUMMY CONTENT")

        res = run_cli_script(script, [
            "--data_dir", str(synthetic_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ])
        assert res.returncode == 0
        assert dummy_file.exists()
        assert dummy_file.read_bytes() != b"STALE DUMMY CONTENT", "File should have been overwritten"
        assert_valid_pdf(dummy_file)

    def test_boundary_missing_optional_csv_graceful(self, repo_root, synthetic_data_dir, tmp_path):
        """
        Verify that missing optional CSV files (e.g., missing layer_ablation or missing one seed)
        is handled defensively without an unhandled crash.
        """
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        # Create a partial dataset missing layer_ablation files
        partial_dir = tmp_path / "partial_csvs"
        partial_dir.mkdir()
        for f in synthetic_data_dir.glob("*_metrics.csv"):
            (partial_dir / f.name).write_bytes(f.read_bytes())
        for f in synthetic_data_dir.glob("*_control_fd.csv"):
            (partial_dir / f.name).write_bytes(f.read_bytes())
        for f in synthetic_data_dir.glob("*_extraction.csv"):
            (partial_dir / f.name).write_bytes(f.read_bytes())

        out_dir = tmp_path / "partial_figs"
        res = run_cli_script(script, [
            "--data_dir", str(partial_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ])
        assert res.returncode == 0, f"Script crashed on missing optional CSVs: {res.stderr}"

    def test_boundary_truncated_corrupt_csv_graceful(self, repo_root, synthetic_data_dir, tmp_path):
        """
        Verify that truncated CSV files (like legacy duffing_wd0.0001_seed0_metrics.csv with only 3 lines)
        are filtered out or handled without IndexError.
        """
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        corrupt_dir = tmp_path / "corrupt_csvs"
        corrupt_dir.mkdir()
        for f in synthetic_data_dir.glob("*.csv"):
            (corrupt_dir / f.name).write_bytes(f.read_bytes())

        # Inject a truncated 3-line file
        trunc_file = corrupt_dir / "duffing_wd0.0001_seed0_metrics.csv"
        trunc_file.write_text("step,train_loss,ood_gap,h_tilde,weight_norm,within_class_var\n0,1.0,1.0,0.3,1.0,0.1\n1000,0.5,0.8,0.29,2.0,0.1\n")

        out_dir = tmp_path / "corrupt_figs"
        res = run_cli_script(script, [
            "--data_dir", str(corrupt_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ])
        assert res.returncode == 0, f"Failed on truncated CSV: {res.stderr}"

    def test_boundary_format_pdf_only(self, repo_root, synthetic_data_dir, tmp_path):
        """Verify that --format pdf outputs ONLY PDF files and NO PNG files."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "pdf_only_figs"
        res = run_cli_script(script, [
            "--data_dir", str(synthetic_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ])
        assert res.returncode == 0
        pdfs = list(out_dir.glob("*.pdf"))
        pngs = list(out_dir.glob("*.png"))
        assert len(pdfs) >= 4, "Should have generated at least 4 PDF figures"
        assert len(pngs) == 0, f"Should have generated 0 PNG figures when --format pdf, got {len(pngs)}"

    def test_boundary_format_png_only(self, repo_root, synthetic_data_dir, tmp_path):
        """Verify that --format png outputs ONLY PNG files and NO PDF files."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "png_only_figs"
        res = run_cli_script(script, [
            "--data_dir", str(synthetic_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "png"
        ])
        assert res.returncode == 0
        pngs = list(out_dir.glob("*.png"))
        pdfs = list(out_dir.glob("*.pdf"))
        assert len(pngs) >= 4, "Should have generated at least 4 PNG figures"
        assert len(pdfs) == 0, f"Should have generated 0 PDF figures when --format png, got {len(pdfs)}"
        for png_file in pngs:
            assert_valid_png(png_file)

    def test_boundary_format_all(self, repo_root, synthetic_data_dir, tmp_path):
        """Verify that --format all generates BOTH PDF and PNG versions of each figure."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "all_formats_figs"
        res = run_cli_script(script, [
            "--data_dir", str(synthetic_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "all"
        ])
        assert res.returncode == 0
        pdfs = list(out_dir.glob("*.pdf"))
        pngs = list(out_dir.glob("*.png"))
        assert len(pdfs) >= 4
        assert len(pngs) >= 4
        for p in pdfs:
            assert_valid_pdf(p)
        for p in pngs:
            assert_valid_png(p)

    def test_boundary_single_seed_handling(self, repo_root, tmp_path):
        """Verify that data with only 1 seed is handled without std/sem division crash."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        single_seed_dir = tmp_path / "single_seed_csvs"
        single_seed_dir.mkdir()

        # Write single seed files for lorenz
        m_file = single_seed_dir / "lorenz_wd0.1_seed0_noise0.0_metrics.csv"
        pd.DataFrame([
            {"step": 0, "train_loss": 1.0, "ood_gap": 0.5, "h_tilde": 0.35, "weight_norm": 5.0, "within_class_var": 0.1},
            {"step": 50000, "train_loss": 1e-4, "ood_gap": 0.05, "h_tilde": 0.15, "weight_norm": 20.0, "within_class_var": 0.01}
        ]).to_csv(m_file, index=False)

        cfd_file = single_seed_dir / "lorenz_wd0.1_seed0_noise0.0_control_fd.csv"
        pd.DataFrame([
            {"step": 50000, "output_coeff_nmse": 0.005, "probe_fd_coeff_nmse": 0.0005, "direct_coeff_nmse": 0.0003}
        ]).to_csv(cfd_file, index=False)

        out_dir = tmp_path / "single_seed_figs"
        res = run_cli_script(script, [
            "--data_dir", str(single_seed_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ])
        assert res.returncode == 0, f"Script failed on single seed data: {res.stderr}"

    def test_boundary_nonexistent_data_dir_error_handling(self, repo_root, tmp_path):
        """Verify that passing an invalid / non-existent data_dir exits with non-zero code or error."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        bogus_dir = tmp_path / "does_not_exist_data_dir"
        out_dir = tmp_path / "bogus_out"
        res = run_cli_script(script, [
            "--data_dir", str(bogus_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ])
        assert res.returncode != 0 or "error" in res.stderr.lower() or "not found" in res.stdout.lower()


# =============================================================================
# TIER 3: CROSS-FEATURE COMBINATIONS
# =============================================================================

class TestTier3CrossFeatureCombinations:
    """
    Tier 3 tests focus on combinatorial options: relative vs absolute paths,
    custom system subsets, custom weight decays, and format combinations.
    """

    def test_combo_relative_paths(self, repo_root, synthetic_data_dir, tmp_path):
        """Verify CLI execution using relative path arguments."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        rel_data = os.path.relpath(synthetic_data_dir, repo_root)
        rel_out = os.path.relpath(tmp_path / "rel_figs", repo_root)

        res = run_cli_script(
            script,
            ["--data_dir", rel_data, "--figures_dir", rel_out, "--format", "pdf"],
            cwd=repo_root
        )
        assert res.returncode == 0, f"Relative path execution failed: {res.stderr}"
        out_dir = repo_root / rel_out
        assert len(list(out_dir.glob("*.pdf"))) >= 4

    def test_combo_absolute_paths(self, repo_root, synthetic_data_dir, tmp_path):
        """Verify CLI execution using absolute path arguments."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        abs_data = str(synthetic_data_dir.resolve())
        abs_out = str((tmp_path / "abs_figs").resolve())

        res = run_cli_script(
            script,
            ["--data_dir", abs_data, "--figures_dir", abs_out, "--format", "png"]
        )
        assert res.returncode == 0, f"Absolute path execution failed: {res.stderr}"
        out_dir = Path(abs_out)
        assert len(list(out_dir.glob("*.png"))) >= 4

    def test_combo_system_filtering_subset(self, repo_root, synthetic_data_dir, tmp_path):
        """Verify CLI execution filtering to a subset of systems (e.g. lorenz duffing)."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "subset_systems_figs"
        res = run_cli_script(script, [
            "--data_dir", str(synthetic_data_dir),
            "--figures_dir", str(out_dir),
            "--systems", "lorenz", "duffing",
            "--format", "pdf"
        ])
        assert res.returncode == 0, f"System subset execution failed: {res.stderr}"
        assert len(list(out_dir.glob("*.pdf"))) >= 4

    def test_combo_custom_weight_decay_and_seeds(self, repo_root, synthetic_data_dir, tmp_path):
        """Verify CLI execution specifying custom weight decays and seeds."""
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "custom_wds_figs"
        res = run_cli_script(script, [
            "--data_dir", str(synthetic_data_dir),
            "--figures_dir", str(out_dir),
            "--wds", "0.1",
            "--seeds", "0",
            "--format", "all"
        ])
        assert res.returncode == 0, f"Custom wds/seeds execution failed: {res.stderr}"
        assert len(list(out_dir.glob("*.pdf"))) >= 4
        assert len(list(out_dir.glob("*.png"))) >= 4


# =============================================================================
# TIER 4: REAL-WORLD SCENARIOS
# =============================================================================

class TestTier4RealWorldScenarios:
    """
    Tier 4 tests focus on end-to-end execution on the actual 225 CSV files
    in final_results_csvs/, validating all 4 PDF figures, binary headers,
    file sizes, vector integrity, and idempotency.
    """

    def test_e2e_real_data_pipeline_execution(self, repo_root, real_data_dir, tmp_path):
        """
        Execute figure generation on the real final_results_csvs dataset.
        Assert exit code 0 and all 4 PDF figure files exist.
        """
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "real_figures"
        res = run_cli_script(script, [
            "--data_dir", str(real_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ], timeout=120)

        assert res.returncode == 0, f"Pipeline failed on real CSVs: {res.stderr}\n{res.stdout}"

        expected_figures = [
            "fig1_noise_robustness.pdf",
            "fig2_cross_system_generalization.pdf",
            "fig3_layer_ablation.pdf",
            "fig4_grokking_dynamics.pdf"
        ]

        for fig_name in expected_figures:
            fig_path = out_dir / fig_name
            assert fig_path.exists(), f"Expected figure {fig_name} was not created in {out_dir}"

    def test_e2e_pdf_magic_bytes_and_structure(self, repo_root, real_data_dir, tmp_path):
        """
        Validate that all 4 generated PDF figures start with the magic %PDF- header.
        """
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "real_figures_headers"
        res = run_cli_script(script, [
            "--data_dir", str(real_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ], timeout=120)
        assert res.returncode == 0

        for pdf_file in out_dir.glob("*.pdf"):
            with open(pdf_file, "rb") as f:
                header = f.read(8)
                assert header.startswith(b"%PDF-"), (
                    f"PDF {pdf_file.name} invalid binary header: {header!r}"
                )

    def test_e2e_pdf_file_size_thresholds(self, repo_root, real_data_dir, tmp_path):
        """
        Validate that all 4 generated PDF figures exceed minimum publication-ready
        vector size threshold (minimum 5,000 bytes).
        """
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "real_figures_sizes"
        res = run_cli_script(script, [
            "--data_dir", str(real_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ], timeout=120)
        assert res.returncode == 0

        expected_figures = [
            "fig1_noise_robustness.pdf",
            "fig2_cross_system_generalization.pdf",
            "fig3_layer_ablation.pdf",
            "fig4_grokking_dynamics.pdf"
        ]

        for fig_name in expected_figures:
            fig_path = out_dir / fig_name
            assert_valid_pdf(fig_path, min_size_bytes=5000)

    def test_e2e_pdf_eof_trailer_integrity(self, repo_root, real_data_dir, tmp_path):
        """
        Validate that each PDF file has a valid EOF marker and trailer structure.
        """
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "real_figures_eof"
        res = run_cli_script(script, [
            "--data_dir", str(real_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ], timeout=120)
        assert res.returncode == 0

        for pdf_file in out_dir.glob("*.pdf"):
            size = pdf_file.stat().st_size
            with open(pdf_file, "rb") as f:
                f.seek(max(0, size - 512))
                tail = f.read()
                assert b"%%EOF" in tail or b"startxref" in tail, (
                    f"PDF {pdf_file.name} missing trailer/%%EOF marker"
                )

    def test_e2e_dual_pdf_png_export_real_data(self, repo_root, real_data_dir, tmp_path):
        """
        Validate that --format all on real data produces 4 valid PDFs and 4 valid PNGs (at 300 DPI).
        """
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "real_figures_dual"
        res = run_cli_script(script, [
            "--data_dir", str(real_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "all"
        ], timeout=120)
        assert res.returncode == 0

        for base_name in [
            "fig1_noise_robustness",
            "fig2_cross_system_generalization",
            "fig3_layer_ablation",
            "fig4_grokking_dynamics"
        ]:
            pdf_path = out_dir / f"{base_name}.pdf"
            png_path = out_dir / f"{base_name}.png"
            assert_valid_pdf(pdf_path, min_size_bytes=5000)
            assert_valid_png(png_path, min_size_bytes=5000)

    def test_e2e_pipeline_idempotency_and_overwrite(self, repo_root, real_data_dir, tmp_path):
        """
        Validate that running the pipeline twice consecutively produces valid figures
        without error or corruption.
        """
        script = get_cli_script_path(repo_root)
        if not script.exists():
            pytest.skip("Figure generator script not yet implemented.")

        out_dir = tmp_path / "real_figures_idempotent"
        res1 = run_cli_script(script, [
            "--data_dir", str(real_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ], timeout=120)
        assert res1.returncode == 0

        res2 = run_cli_script(script, [
            "--data_dir", str(real_data_dir),
            "--figures_dir", str(out_dir),
            "--format", "pdf"
        ], timeout=120)
        assert res2.returncode == 0

        for fig_name in [
            "fig1_noise_robustness.pdf",
            "fig2_cross_system_generalization.pdf",
            "fig3_layer_ablation.pdf",
            "fig4_grokking_dynamics.pdf"
        ]:
            assert_valid_pdf(out_dir / fig_name)
