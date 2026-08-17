"""
Shared test fixtures and verification helpers for E2E Figure Generation tests.
"""
import os
import sys
import subprocess
import pytest
import pandas as pd
import numpy as np
from pathlib import Path


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the absolute path to the repository root."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def real_data_dir(repo_root) -> Path:
    """Return the absolute path to the final_results_csvs directory."""
    data_dir = repo_root / "final_results_csvs"
    if not data_dir.exists():
        pytest.fail(f"Real data directory not found at {data_dir}")
    return data_dir


@pytest.fixture(scope="session")
def script_path(repo_root) -> Path:
    """Locate the target figure generation script."""
    candidates = [
        repo_root / "scripts" / "make_figures_neurips.py",
        repo_root / "make_figures_neurips.py",
        repo_root / "scripts" / "make_figures.py",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]  # Return primary target even if not yet created by implementer


@pytest.fixture
def synthetic_data_dir(tmp_path) -> Path:
    """
    Create a clean, self-contained synthetic CSV dataset matching all 4 systems,
    multiple noise levels, seeds, and weight decays.
    """
    data_dir = tmp_path / "synthetic_csvs"
    data_dir.mkdir(parents=True, exist_ok=True)

    systems = ["lorenz", "duffing", "van_der_pol", "sho"]
    wds = [0.1, 0.01]
    seeds = [0, 1]
    noise_levels = [0.0, 0.01, 0.05, 0.1]
    steps_metrics = [0, 5000, 10000, 20000, 30000, 40000, 49999]
    steps_extraction = [5000, 10000, 20000, 30000, 40000, 49999]

    # 1. Metrics CSVs
    for sys_name in systems:
        for wd in wds:
            for seed in seeds:
                metrics_file = data_dir / f"{sys_name}_wd{wd}_seed{seed}_noise0.0_metrics.csv"
                rows = []
                for s in steps_metrics:
                    rows.append({
                        "step": s,
                        "train_loss": 0.5 * np.exp(-s / 10000.0) + 1e-4,
                        "ood_gap": 0.8 * np.exp(-s / 15000.0) + 0.05,
                        "h_tilde": 0.35 - 0.15 * (s / 50000.0),
                        "weight_norm": 8.0 + 12.0 * (s / 50000.0),
                        "within_class_var": 0.2 * np.exp(-s / 20000.0)
                    })
                pd.DataFrame(rows).to_csv(metrics_file, index=False)

    # 2. Extraction CSVs
    for sys_name in systems:
        for wd in wds:
            for seed in seeds:
                ext_file = data_dir / f"{sys_name}_wd{wd}_seed{seed}_noise0.0_extraction.csv"
                rows = []
                for s in steps_extraction:
                    rows.append({
                        "step": s,
                        "h_tilde": 0.35 - 0.15 * (s / 50000.0),
                        "output_coeff_nmse": 0.05 * np.exp(-s / 15000.0) + 1e-3,
                        "output_support_f1": 0.5 + 0.4 * (s / 50000.0),
                        "output_support_precision": 0.6,
                        "output_support_recall": 0.7,
                        "output_complexity": 10,
                        "output_true_n_terms": 7,
                        "output_traj_nmse": 0.1,
                        "output_traj_nmse_std": 0.02,
                        "output_n_diverged": 0,
                        "probe_coeff_nmse": 0.01 * np.exp(-s / 10000.0) + 1e-4,
                        "probe_support_f1": 0.7 + 0.3 * (s / 50000.0),
                        "probe_support_precision": 0.9,
                        "probe_support_recall": 1.0,
                        "probe_complexity": 7,
                        "probe_true_n_terms": 7,
                        "output_r2": 0.75 + 0.15 * (s / 50000.0),
                        "probe_r2": 0.85 + 0.14 * (s / 50000.0),
                        "r2_gap": 0.10,
                        "output_equation": "dx/dt = -10*x + 10*y",
                        "probe_equation": "dx/dt = -10*x + 10*y | dy/dt = 28*x - y - x*z"
                    })
                pd.DataFrame(rows).to_csv(ext_file, index=False)

    # 3. Control FD CSVs (Noise sweep)
    for sys_name in systems:
        for wd in [0.1]:
            for seed in seeds:
                for noise in noise_levels:
                    # Lorenz clean sometimes omitted noise string in legacy naming
                    if sys_name == "lorenz" and noise == 0.0:
                        cfd_file = data_dir / f"lorenz_wd{wd}_seed{seed}_control_fd.csv"
                    else:
                        cfd_file = data_dir / f"{sys_name}_wd{wd}_seed{seed}_noise{noise}_control_fd.csv"

                    rows = []
                    for s in steps_extraction:
                        noise_scale = 1.0 + 5.0 * noise
                        rows.append({
                            "step": s,
                            "output_coeff_nmse": 0.005 * noise_scale,
                            "output_support_f1": max(0.4, 0.8 - 0.3 * noise),
                            "output_support_precision": 0.8,
                            "output_support_recall": 0.9,
                            "output_complexity": 10,
                            "probe_fd_coeff_nmse": 0.0005 * noise_scale,
                            "probe_fd_support_f1": max(0.6, 1.0 - 0.2 * noise),
                            "probe_fd_support_precision": 0.95,
                            "probe_fd_support_recall": 1.0,
                            "probe_fd_complexity": 7,
                            "probe_analytic_coeff_nmse": 0.0001,
                            "probe_analytic_support_f1": 1.0,
                            "probe_analytic_support_precision": 1.0,
                            "probe_analytic_support_recall": 1.0,
                            "probe_analytic_complexity": 7,
                            "direct_coeff_nmse": 0.0003 * (1.0 + 20.0 * noise),
                            "direct_support_f1": 1.0 if noise == 0 else 0.5,
                            "direct_support_precision": 1.0,
                            "direct_support_recall": 1.0,
                            "direct_complexity": 7,
                            "direct_train_coeff_nmse": 0.0005 * (1.0 + 30.0 * noise),
                            "direct_train_support_f1": 1.0 if noise == 0 else 0.4,
                            "direct_train_support_precision": 1.0,
                            "direct_train_support_recall": 1.0,
                            "direct_train_complexity": 7,
                            "fd_vs_output_ratio": 10.0
                        })
                    pd.DataFrame(rows).to_csv(cfd_file, index=False)

    # 4. Layer Ablation CSVs
    for sys_name in ["lorenz", "duffing", "van_der_pol"]:
        for seed in [0]:
            abl_file = data_dir / f"{sys_name}_wd0.1_seed{seed}_layer_ablation.csv"
            rows = []
            for s in [5000, 15000, 30000, 40000, 49999]:
                rows.append({
                    "step": s,
                    "Layer 1 (shallow)_nmse": 0.05 * np.exp(-s / 20000.0) + 0.01,
                    "Layer 1 (shallow)_r2": 0.60 + 0.20 * (s / 50000.0),
                    "Layer 2 (middle)_nmse": 0.02 * np.exp(-s / 20000.0) + 0.005,
                    "Layer 2 (middle)_r2": 0.75 + 0.15 * (s / 50000.0),
                    "Layer 3 (deep)_nmse": 0.005 * np.exp(-s / 20000.0) + 0.0005,
                    "Layer 3 (deep)_r2": 0.88 + 0.11 * (s / 50000.0),
                })
            pd.DataFrame(rows).to_csv(abl_file, index=False)

    return data_dir


def assert_valid_pdf(pdf_path: Path, min_size_bytes: int = 5000):
    """
    Validate that a file exists, is non-empty, exceeds minimum size,
    and has valid PDF binary structure.
    """
    assert pdf_path.exists(), f"Expected PDF file does not exist: {pdf_path}"
    file_size = pdf_path.stat().st_size
    assert file_size >= min_size_bytes, (
        f"PDF file {pdf_path.name} is too small ({file_size} bytes < {min_size_bytes} bytes threshold)"
    )

    with open(pdf_path, "rb") as f:
        header = f.read(10)
        assert header.startswith(b"%PDF-"), (
            f"File {pdf_path.name} does not start with %PDF- header (got {header!r})"
        )

        f.seek(-1024, os.SEEK_END) if file_size > 1024 else f.seek(0)
        tail = f.read()
        assert b"%%EOF" in tail or b"startxref" in tail, (
            f"File {pdf_path.name} is missing standard PDF EOF marker in tail"
        )


def assert_valid_png(png_path: Path, min_size_bytes: int = 1000):
    """Validate PNG existence, size, and magic byte signature."""
    assert png_path.exists(), f"Expected PNG file does not exist: {png_path}"
    file_size = png_path.stat().st_size
    assert file_size >= min_size_bytes, (
        f"PNG file {png_path.name} is too small ({file_size} bytes < {min_size_bytes} bytes threshold)"
    )

    with open(png_path, "rb") as f:
        header = f.read(8)
        assert header == b"\x89PNG\r\n\x1a\n", (
            f"File {png_path.name} does not match PNG signature (got {header!r})"
        )
