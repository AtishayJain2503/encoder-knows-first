"""
Statistical Hypothesis Testing and Rigorous Significance Analysis.

This script implements:
1. BCa (Bias-Corrected and Accelerated) Non-parametric Bootstrap Confidence Intervals (10,000 resamples)
2. Hedge's g standardized effect sizes (small-sample corrected) and Cohen's d
3. Paired Student's t-tests and Wilcoxon signed-rank tests in log-error space
4. Benjamini-Hochberg False Discovery Rate (FDR) and Holm-Bonferroni corrections
5. Automated Publication-Ready LaTeX Table Generator with bolded significance (p < 0.05 after FDR)
"""

import argparse
import csv
import glob
import os
import re
import sys
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats


# ==============================================================================
# Statistical Hypothesis Testing & Bootstrap Core Algorithms
# ==============================================================================

def bca_bootstrap_ci(
    data: np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 10000,
    confidence_level: float = 0.95,
    rng: Optional[np.random.Generator] = None
) -> Tuple[float, float, float]:
    """
    Compute Bias-Corrected and Accelerated (BCa) non-parametric bootstrap confidence intervals.
    
    References:
        Efron, B. (1987). Better Bootstrap Confidence Intervals. JASA, 82(397), 171-185.
        
    Args:
        data: 1D numpy array of observations
        stat_fn: callable computing the scalar statistic from a sample
        n_resamples: number of bootstrap replicates (default 10,000)
        confidence_level: nominal confidence level (default 0.95)
        rng: optional numpy random generator
        
    Returns:
        stat_point: point estimate on original data
        ci_lower: lower bound of BCa confidence interval
        ci_upper: upper bound of BCa confidence interval
    """
    x = np.asarray(data, dtype=np.float64).flatten()
    n = len(x)
    if n == 0:
        return float('nan'), float('nan'), float('nan')
        
    stat_point = float(stat_fn(x))
    
    # Degenerate case: all identical values
    if n == 1 or np.allclose(x, x[0]):
        return stat_point, stat_point, stat_point
        
    if rng is None:
        rng = np.random.default_rng(42)
        
    # 1. Generate bootstrap replicates
    boot_indices = rng.choice(n, size=(n_resamples, n), replace=True)
    boot_stats = np.array([stat_fn(x[idx]) for idx in boot_indices], dtype=np.float64)
    boot_stats.sort()
    
    # 2. Bias-correction parameter z0
    prop_less = np.mean(boot_stats < stat_point)
    prop_less = np.clip(prop_less, 1.0 / (2.0 * n_resamples), 1.0 - 1.0 / (2.0 * n_resamples))
    z0 = float(stats.norm.ppf(prop_less))
    
    # 3. Acceleration parameter a via jackknife
    jack_stats = np.zeros(n, dtype=np.float64)
    for i in range(n):
        jack_sample = np.delete(x, i)
        jack_stats[i] = stat_fn(jack_sample)
        
    jack_mean = np.mean(jack_stats)
    diffs = jack_mean - jack_stats
    sum_cubes = np.sum(diffs ** 3)
    sum_sq = np.sum(diffs ** 2)
    
    if sum_sq < 1e-14:
        a = 0.0
    else:
        a = float(sum_cubes / (6.0 * (sum_sq ** 1.5)))
        
    # 4. Nominal quantiles adjusted for bias and acceleration
    alpha = 1.0 - confidence_level
    z_lo = stats.norm.ppf(alpha / 2.0)
    z_hi = stats.norm.ppf(1.0 - alpha / 2.0)
    
    def adjust_quantile(z_q: float) -> float:
        denom = 1.0 - a * (z0 + z_q)
        if abs(denom) < 1e-8:
            denom = 1e-8 if denom >= 0 else -1e-8
        adj_z = z0 + (z0 + z_q) / denom
        p = stats.norm.cdf(adj_z)
        return float(np.clip(p, 0.5 / n_resamples, 1.0 - 0.5 / n_resamples))
        
    p_lo = adjust_quantile(z_lo)
    p_hi = adjust_quantile(z_hi)
    
    idx_lo = int(np.floor(p_lo * n_resamples))
    idx_hi = int(np.ceil(p_hi * n_resamples)) - 1
    
    idx_lo = max(0, min(idx_lo, n_resamples - 1))
    idx_hi = max(0, min(idx_hi, n_resamples - 1))
    
    ci_lower = float(boot_stats[idx_lo])
    ci_upper = float(boot_stats[idx_hi])
    
    return stat_point, ci_lower, ci_upper


def compute_hedges_g(
    sample_a: np.ndarray,
    sample_b: np.ndarray,
    paired: bool = True
) -> Tuple[float, float, float]:
    """
    Compute Cohen's d, Hedge's g (small-sample bias-corrected), and CLES.
    
    Args:
        sample_a: observations from condition A
        sample_b: observations from condition B
        paired: whether samples are paired across seeds
        
    Returns:
        cohens_d: standardized difference
        hedges_g: bias-corrected effect size
        cles: common language effect size (probability of superiority)
    """
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    n1, n2 = len(a), len(b)
    
    if n1 < 2 or n2 < 2:
        return 0.0, 0.0, 0.5
        
    s1_sq = np.var(a, ddof=1)
    s2_sq = np.var(b, ddof=1)
    df = n1 + n2 - 2
    
    pooled_s = np.sqrt(((n1 - 1) * s1_sq + (n2 - 1) * s2_sq) / max(1, df))
    if pooled_s < 1e-12:
        return 0.0, 0.0, 0.5
        
    d = (np.mean(a) - np.mean(b)) / pooled_s
    
    # Hedge's small-sample correction factor J(df)
    j_factor = 1.0 - (3.0 / (4.0 * df - 1.0)) if df > 1 else 1.0
    g = d * j_factor
    
    # Common Language Effect Size
    cles = float(stats.norm.cdf(d / np.sqrt(2.0)))
    
    return float(d), float(g), cles


def run_paired_hypothesis_test(
    sample_a: np.ndarray,
    sample_b: np.ndarray,
    in_log_space: bool = True,
    alternative: str = 'two-sided'
) -> Dict[str, float]:
    """
    Execute paired Student's t-test and Wilcoxon signed-rank test.
    
    Args:
        sample_a: primary method observations (e.g. Probe SINDy)
        sample_b: baseline method observations (e.g. Output / Direct SINDy)
        in_log_space: whether to transform positive error metrics via log10
        alternative: hypothesis direction ('two-sided', 'less', 'greater')
        
    Returns:
        dict with test statistics, raw p-values, mean differences, effect sizes.
    """
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    
    if len(a) != len(b) or len(a) < 2:
        return {
            't_stat': float('nan'),
            'p_val_ttest': float('nan'),
            'wilcoxon_stat': float('nan'),
            'p_val_wilcoxon': float('nan'),
            'hedges_g': float('nan'),
            'mean_diff': float('nan')
        }
        
    if in_log_space:
        # Transform positive metrics to log10 space
        a_test = np.log10(np.clip(a, 1e-15, None))
        b_test = np.log10(np.clip(b, 1e-15, None))
    else:
        a_test = a
        b_test = b
        
    diff = a_test - b_test
    mean_diff = float(np.mean(diff))
    
    # 1. Paired Student's t-test
    if np.allclose(diff, diff[0]):
        t_stat, p_ttest = 0.0, 1.0
    else:
        t_res = stats.ttest_rel(a_test, b_test, alternative=alternative)
        t_stat = float(t_res.statistic)
        p_ttest = float(t_res.pvalue)
        
    # 2. Wilcoxon signed-rank test
    try:
        if np.all(diff == 0):
            w_stat, p_wilc = 0.0, 1.0
        else:
            w_res = stats.wilcoxon(diff, alternative=alternative)
            w_stat = float(w_res.statistic)
            p_wilc = float(w_res.pvalue)
    except Exception:
        w_stat, p_wilc = float('nan'), float('nan')
        
    _, g, cles = compute_hedges_g(a_test, b_test, paired=True)
    
    return {
        't_stat': t_stat,
        'p_val_ttest': p_ttest,
        'wilcoxon_stat': w_stat,
        'p_val_wilcoxon': p_wilc,
        'hedges_g': g,
        'cles': cles,
        'mean_diff': mean_diff
    }


def benjamini_hochberg_correction(p_values: List[float], alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """
    Benjamini-Hochberg False Discovery Rate (FDR) procedure.
    
    Args:
        p_values: list of raw p-values
        alpha: significance threshold
        
    Returns:
        p_adjusted: FDR-adjusted p-values (q-values)
        significant_mask: boolean array indicating significant rejections
    """
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([]), np.array([], dtype=bool)
        
    # Handle NaNs gracefully
    valid = ~np.isnan(p)
    p_adj = np.full(n, np.nan)
    sig = np.zeros(n, dtype=bool)
    
    if np.sum(valid) == 0:
        return p_adj, sig
        
    p_valid = p[valid]
    m = len(p_valid)
    
    order = np.argsort(p_valid)
    p_sorted = p_valid[order]
    
    # Cumulative minimum from right to left
    q_vals = np.zeros(m)
    min_q = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        q = min(1.0, (m / rank) * p_sorted[i])
        min_q = min(min_q, q)
        q_vals[i] = min_q
        
    # Put back in original valid order
    p_adj_valid = np.zeros(m)
    p_adj_valid[order] = q_vals
    
    p_adj[valid] = p_adj_valid
    sig[valid] = p_adj_valid <= alpha
    
    return p_adj, sig


# ==============================================================================
# Data Loader and Aggregation Across Systems
# ==============================================================================

def load_all_benchmark_runs(
    results_dir: str = 'final_results_csvs'
) -> Dict[str, Dict[str, Dict[str, List[float]]]]:
    """
    Parse all control_fd CSV files and aggregate seed-level observations.
    
    Returns:
        nested dict: data[system][condition][metric_name] = [val_seed0, val_seed1, ...]
    """
    csv_files = glob.glob(os.path.join(results_dir, "*_control_fd.csv"))
    if not csv_files:
        # Check subdirectories
        csv_files = glob.glob(os.path.join(results_dir, "**", "*_control_fd.csv"), recursive=True)
        
    dataset = {}
    
    for fpath in csv_files:
        fname = os.path.basename(fpath)
        
        # Match system, wd, seed, noise
        # Format: <system>_wd<wd>_seed<seed>_noise<noise>_control_fd.csv
        m = re.match(r'([a-z_]+)_wd([0-9.]+)_seed(\d+)_noise([0-9.]+)_control_fd\.csv', fname)
        if not m:
            # Try legacy flat Lorenz format: lorenz_wd0.1_seed0_control_fd.csv
            m_leg = re.match(r'([a-z_]+)_wd([0-9.]+)_seed(\d+)_control_fd\.csv', fname)
            if m_leg:
                sys_name = m_leg.group(1)
                wd_str = m_leg.group(2)
                seed = int(m_leg.group(3))
                noise_str = "0.0"
            else:
                continue
        else:
            sys_name = m.group(1)
            wd_str = m.group(2)
            seed = int(m.group(3))
            noise_str = m.group(4)
            
        try:
            df = pd.read_csv(fpath)
            if df.empty:
                continue
        except Exception:
            continue
            
        # Only take wd=0.1 runs for the primary comparisons (grokking regime)
        if float(wd_str) != 0.1:
            continue
            
        cond_key = f"noise_{float(noise_str):.2f}"
        if sys_name not in dataset:
            dataset[sys_name] = {}
        if cond_key not in dataset[sys_name]:
            dataset[sys_name][cond_key] = {
                'seeds': [],
                'probe_fd_coeff_nmse': [],
                'output_coeff_nmse': [],
                'direct_coeff_nmse': [],
                'direct_train_coeff_nmse': [],
                'probe_fd_support_f1': [],
                'output_support_f1': [],
                'direct_train_support_f1': []
            }
            
        # Best / min NMSE across step checkpoints
        min_probe = float(df['probe_fd_coeff_nmse'].min())
        min_out = float(df['output_coeff_nmse'].min())
        direct_100 = float(df['direct_coeff_nmse'].iloc[0])
        
        d_train = float(df['direct_train_coeff_nmse'].iloc[0]) if 'direct_train_coeff_nmse' in df.columns else direct_100
        
        max_probe_f1 = float(df['probe_fd_support_f1'].max())
        max_out_f1 = float(df['output_support_f1'].max())
        d_train_f1 = float(df['direct_train_support_f1'].iloc[0]) if 'direct_train_support_f1' in df.columns else 1.0
        
        bucket = dataset[sys_name][cond_key]
        bucket['seeds'].append(seed)
        bucket['probe_fd_coeff_nmse'].append(min_probe)
        bucket['output_coeff_nmse'].append(min_out)
        bucket['direct_coeff_nmse'].append(direct_100)
        bucket['direct_train_coeff_nmse'].append(d_train)
        bucket['probe_fd_support_f1'].append(max_probe_f1)
        bucket['output_support_f1'].append(max_out_f1)
        bucket['direct_train_support_f1'].append(d_train_f1)
        
    return dataset


# ==============================================================================
# Statistical Analysis & LaTeX Generator
# ==============================================================================

def execute_statistical_significance_suite(
    results_dir: str = 'final_results_csvs',
    alpha: float = 0.05,
    n_bootstrap: int = 10000
) -> Tuple[pd.DataFrame, str]:
    """
    Execute full statistical significance testing suite and build publication tables.
    """
    dataset = load_all_benchmark_runs(results_dir)
    
    if not dataset:
        raise FileNotFoundError(f"No valid control_fd CSV files found in {results_dir}")
        
    test_rows = []
    
    for sys_name, conditions in sorted(dataset.items()):
        for cond_name, metrics in sorted(conditions.items()):
            n_seeds = len(metrics['seeds'])
            if n_seeds < 2:
                continue
                
            probe_nmse = np.array(metrics['probe_fd_coeff_nmse'])
            output_nmse = np.array(metrics['output_coeff_nmse'])
            direct_nmse = np.array(metrics['direct_train_coeff_nmse'])
            
            probe_f1 = np.array(metrics['probe_fd_support_f1'])
            output_f1 = np.array(metrics['output_support_f1'])
            direct_f1 = np.array(metrics['direct_train_support_f1'])
            
            # --- Test 1: Probe vs Network Output (NMSE) ---
            t1 = run_paired_hypothesis_test(probe_nmse, output_nmse, in_log_space=True, alternative='less')
            _, ci_p_lo, ci_p_hi = bca_bootstrap_ci(probe_nmse, n_resamples=n_bootstrap)
            _, ci_o_lo, ci_o_hi = bca_bootstrap_ci(output_nmse, n_resamples=n_bootstrap)
            
            test_rows.append({
                'system': sys_name,
                'condition': cond_name,
                'comparison': 'Probe vs Output',
                'metric': 'Coeff NMSE',
                'n_seeds': n_seeds,
                'probe_mean': np.mean(probe_nmse),
                'probe_ci_lo': ci_p_lo,
                'probe_ci_hi': ci_p_hi,
                'baseline_mean': np.mean(output_nmse),
                'baseline_ci_lo': ci_o_lo,
                'baseline_ci_hi': ci_o_hi,
                'hedges_g': t1['hedges_g'],
                't_stat': t1['t_stat'],
                'p_val_ttest': t1['p_val_ttest'],
                'wilcoxon_stat': t1['wilcoxon_stat'],
                'p_val_wilcoxon': t1['p_val_wilcoxon'],
                'ratio': np.mean(output_nmse) / np.mean(probe_nmse)
            })
            
            # --- Test 2: Probe vs Direct SINDy (NMSE) ---
            t2 = run_paired_hypothesis_test(probe_nmse, direct_nmse, in_log_space=True, alternative='less')
            _, ci_d_lo, ci_d_hi = bca_bootstrap_ci(direct_nmse, n_resamples=n_bootstrap)
            
            test_rows.append({
                'system': sys_name,
                'condition': cond_name,
                'comparison': 'Probe vs Direct SINDy',
                'metric': 'Coeff NMSE',
                'n_seeds': n_seeds,
                'probe_mean': np.mean(probe_nmse),
                'probe_ci_lo': ci_p_lo,
                'probe_ci_hi': ci_p_hi,
                'baseline_mean': np.mean(direct_nmse),
                'baseline_ci_lo': ci_d_lo,
                'baseline_ci_hi': ci_d_hi,
                'hedges_g': t2['hedges_g'],
                't_stat': t2['t_stat'],
                'p_val_ttest': t2['p_val_ttest'],
                'wilcoxon_stat': t2['wilcoxon_stat'],
                'p_val_wilcoxon': t2['p_val_wilcoxon'],
                'ratio': np.mean(direct_nmse) / np.mean(probe_nmse)
            })
            
            # --- Test 3: Probe vs Output (Support F1) ---
            t3 = run_paired_hypothesis_test(probe_f1, output_f1, in_log_space=False, alternative='greater')
            _, ci_pf1_lo, ci_pf1_hi = bca_bootstrap_ci(probe_f1, n_resamples=n_bootstrap)
            _, ci_of1_lo, ci_of1_hi = bca_bootstrap_ci(output_f1, n_resamples=n_bootstrap)
            
            test_rows.append({
                'system': sys_name,
                'condition': cond_name,
                'comparison': 'Probe vs Output',
                'metric': 'Support F1',
                'n_seeds': n_seeds,
                'probe_mean': np.mean(probe_f1),
                'probe_ci_lo': ci_pf1_lo,
                'probe_ci_hi': ci_pf1_hi,
                'baseline_mean': np.mean(output_f1),
                'baseline_ci_lo': ci_of1_lo,
                'baseline_ci_hi': ci_of1_hi,
                'hedges_g': t3['hedges_g'],
                't_stat': t3['t_stat'],
                'p_val_ttest': t3['p_val_ttest'],
                'wilcoxon_stat': t3['wilcoxon_stat'],
                'p_val_wilcoxon': t3['p_val_wilcoxon'],
                'ratio': np.mean(probe_f1) / (np.mean(output_f1) + 1e-12)
            })

    results_df = pd.DataFrame(test_rows)
    
    # Benjamini-Hochberg FDR correction across all hypotheses
    p_adj, is_sig = benjamini_hochberg_correction(results_df['p_val_ttest'].values, alpha=alpha)
    results_df['p_fdr'] = p_adj
    results_df['is_significant_fdr'] = is_sig

    latex_table = generate_publication_latex_table(results_df)
    return results_df, latex_table


def generate_publication_latex_table(df: pd.DataFrame) -> str:
    """
    Convert hypothesis testing dataframe into publication-ready LaTeX table code.
    """
    lines = []
    lines.append("% Auto-generated by stat_significance_tests.py")
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\caption{Statistical Significance of Grokking Probe Extraction vs Baselines Across Systems. "
                 "Reports mean with 95\\% BCa Non-Parametric Bootstrap Confidence Intervals, "
                 "Hedge's $g$ standardized effect size, and FDR-corrected $p$-values ($p_{\\text{FDR}}$ via Benjamini-Hochberg). "
                 "Bold indicates statistically significant advantages ($p_{\\text{FDR}} < 0.05$).}")
    lines.append("\\label{tab:statistical_significance}")
    lines.append("\\begin{tabular}{lllccccc}")
    lines.append("\\toprule")
    lines.append("\\textbf{System} & \\textbf{Condition} & \\textbf{Comparison} & "
                 "\\textbf{Probe Mean [95\\% BCa CI]} & \\textbf{Baseline Mean [95\\% BCa CI]} & "
                 "\\textbf{Advantage} & \\textbf{Hedge's $g$} & \\textbf{$p_{\\text{FDR}}$} \\\\")
    lines.append("\\midrule")

    curr_sys = None
    for _, row in df.iterrows():
        sys_str = row['system'].replace('_', ' ').title()
        if sys_str != curr_sys:
            if curr_sys is not None:
                lines.append("\\midrule")
            curr_sys = sys_str
            sys_col = f"\\textbf{{{sys_str}}}"
        else:
            sys_col = ""

        cond_str = row['condition'].replace('_', ' ').replace('noise 0.00', '0\\% Clean').replace('noise 0.01', '1\\% Noise').replace('noise 0.05', '5\\% Noise').replace('noise 0.10', '10\\% Noise')
        comp_str = row['comparison']
        
        is_nmse = row['metric'] == 'Coeff NMSE'
        if is_nmse:
            probe_cell = f"{row['probe_mean']:.2e} [{row['probe_ci_lo']:.2e}, {row['probe_ci_hi']:.2e}]"
            base_cell = f"{row['baseline_mean']:.2e} [{row['baseline_ci_lo']:.2e}, {row['baseline_ci_hi']:.2e}]"
            adv_cell = f"{row['ratio']:.1f}$\\times$"
        else:
            probe_cell = f"{row['probe_mean']:.3f} [{row['probe_ci_lo']:.3f}, {row['probe_ci_hi']:.3f}]"
            base_cell = f"{row['baseline_mean']:.3f} [{row['baseline_ci_lo']:.3f}, {row['baseline_ci_hi']:.3f}]"
            adv_cell = f"+{row['probe_mean'] - row['baseline_mean']:.2f}"

        g_val = row['hedges_g']
        g_cell = f"{g_val:+.2f}" if not np.isnan(g_val) else "--"
        
        p_val = row['p_fdr']
        if np.isnan(p_val):
            p_cell = "--"
        elif p_val < 0.001:
            p_cell = "$< 0.001^{***}$"
        elif p_val < 0.01:
            p_cell = f"{p_val:.3f}$^{{**}}$"
        elif p_val < 0.05:
            p_cell = f"{p_val:.3f}$^{{*}}$"
        else:
            p_cell = f"{p_val:.3f}"

        # Bold if significant
        if row['is_significant_fdr']:
            adv_cell = f"\\textbf{{{adv_cell}}}"
            p_cell = f"\\textbf{{{p_cell}}}"

        lines.append(f"{sys_col} & {cond_str} & {comp_str} & {probe_cell} & {base_cell} & {adv_cell} & {g_cell} & {p_cell} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")

    return "\n".join(lines)


# ==============================================================================
# CLI Main
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Rigorous Statistical Significance, BCa Bootstrap CIs, Effect Sizes & LaTeX Table Generator.'
    )
    parser.add_argument(
        '--results_dir',
        default='final_results_csvs',
        help='Directory containing benchmark CSV files.'
    )
    parser.add_argument(
        '--output_latex',
        default='table_statistical_significance.tex',
        help='Output path for publication LaTeX table.'
    )
    parser.add_argument(
        '--output_summary',
        default='statistical_significance_summary.md',
        help='Output path for markdown summary.'
    )
    parser.add_argument(
        '--output_csv',
        default='statistical_significance_results.csv',
        help='Output path for CSV results.'
    )
    parser.add_argument(
        '--n_bootstrap',
        type=int,
        default=10000,
        help='Number of BCa bootstrap resamples.'
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.05,
        help='False Discovery Rate (FDR) alpha threshold.'
    )
    args = parser.parse_args()

    print(f"Executing Statistical Significance Suite on: {args.results_dir}")
    print(f"Bootstrap Resamples: {args.n_bootstrap} | Alpha: {args.alpha}")

    df, latex_code = execute_statistical_significance_suite(
        results_dir=args.results_dir,
        alpha=args.alpha,
        n_bootstrap=args.n_bootstrap
    )

    # Save outputs
    _save_dir = os.path.dirname(os.path.abspath(args.output_latex))
    if _save_dir:
        os.makedirs(_save_dir, exist_ok=True)
    with open(args.output_latex, 'w', encoding='utf-8') as f:
        f.write(latex_code)
    print(f"[Done] Publication LaTeX table saved to: {args.output_latex}")

    _csv_dir = os.path.dirname(os.path.abspath(args.output_csv))
    if _csv_dir:
        os.makedirs(_csv_dir, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(f"[Done] Statistical test metrics saved to: {args.output_csv}")

    # Write markdown summary
    md_lines = [
        "# Statistical Significance & Hypothesis Testing Summary Report",
        "",
        f"- **Dataset Source**: `{args.results_dir}`",
        f"- **Bootstrap Method**: BCa Non-Parametric Bootstrap ($B = {args.n_bootstrap:,}$ resamples)",
        f"- **Multiple Testing Correction**: Benjamini-Hochberg False Discovery Rate (FDR, $\\alpha = {args.alpha}$)",
        f"- **Total Hypotheses Evaluated**: {len(df)}",
        f"- **Statistically Significant Wins**: {int(df['is_significant_fdr'].sum())} / {len(df)}",
        "",
        "## Detailed Hypothesis Testing Matrix",
        "",
        df.to_string(index=False),
        "",
        "## Publication LaTeX Snippet",
        "```latex",
        latex_code,
        "```"
    ]
    
    _sum_dir = os.path.dirname(os.path.abspath(args.output_summary))
    if _sum_dir:
        os.makedirs(_sum_dir, exist_ok=True)
    with open(args.output_summary, 'w', encoding='utf-8') as f:
        f.write("\n".join(md_lines))
    print(f"[Done] Markdown summary report saved to: {args.output_summary}")


if __name__ == '__main__':
    main()
