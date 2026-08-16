"""
Generate the 3 key figures for the paper:
  Figure 1: Training dynamics (4-panel grid)
  Figure 2: Extraction quality vs checkpoint (grouped bars)
  Figure 3: Example discovered equations
"""
import sys
import os
import argparse
import glob
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 9,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# Color palette
WD_COLORS = {
    1e-4: '#2196F3',
    1e-3: '#FF9800',
    1e-2: '#4CAF50',
}


def make_figure1(args):
    """Training Dynamics — 4-panel grid (systems × metrics)."""
    metrics_cols = ['train_loss', 'ood_gap', 'h_tilde', 'weight_norm']
    titles = ['Training Loss', 'OOD Gap G(t)', 'Spectral Entropy H̃(t)', 'Weight Norm ‖θ‖']

    n_sys = len(args.systems)
    fig, axes = plt.subplots(n_sys, 4, figsize=(20, 4 * n_sys), squeeze=False)

    for i, system in enumerate(args.systems):
        for wd in args.wds:
            color = WD_COLORS.get(wd, '#9C27B0')
            dfs = []
            for seed in args.seeds:
                path = os.path.join(
                    args.results_dir,
                    f"{system}_wd{wd}_seed{seed}_metrics.csv"
                )
                if os.path.exists(path):
                    dfs.append(pd.read_csv(path))

            if not dfs:
                continue

            # Align on steps from first seed
            steps = dfs[0]['step'].values

            for j, col in enumerate(metrics_cols):
                ax = axes[i, j]

                # Stack data from all seeds
                data = np.array([df[col].values[:len(steps)] for df in dfs])
                mean_val = np.mean(data, axis=0)
                std_val = np.std(data, axis=0)

                ax.plot(steps, mean_val, color=color,
                        label=f'wd={wd}', linewidth=1.5)
                ax.fill_between(steps,
                                mean_val - std_val,
                                mean_val + std_val,
                                alpha=0.15, color=color)

                if col in ('train_loss', 'ood_gap'):
                    ax.set_yscale('log')

                if i == 0:
                    ax.set_title(titles[j])
                if i == n_sys - 1:
                    ax.set_xlabel('Step')
                if j == 0:
                    ax.set_ylabel(system.replace('_', ' ').title())

                ax.grid(True, alpha=0.3)
                ax.tick_params(axis='both', which='major')

        # Add legend on top-left panel of each row
        axes[i, 0].legend(loc='upper right')

    fig.suptitle('Training Dynamics: Loss, OOD Gap, Spectral Entropy, Weight Norm',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(args.figures_dir, 'fig1_training_dynamics.png'))
    fig.savefig(os.path.join(args.figures_dir, 'fig1_training_dynamics.pdf'))
    plt.close(fig)
    print("Saved Figure 1: Training Dynamics")


def make_figure2(args):
    """Extraction Quality vs Checkpoint — grouped bar chart."""
    n_sys = len(args.systems)
    fig, axes = plt.subplots(n_sys, 2, figsize=(14, 4 * n_sys), squeeze=False)

    for i, system in enumerate(args.systems):
        # Select the best weight decay: lowest mean converged coeff_nmse
        best_wd = None
        best_wd_score = float('inf')
        best_dfs = []
        for wd_candidate in args.wds:
            candidate_dfs = []
            for seed in args.seeds:
                path = os.path.join(
                    args.results_dir,
                    f"{system}_wd{wd_candidate}_seed{seed}_extraction.csv"
                )
                if os.path.exists(path):
                    candidate_dfs.append(pd.read_csv(path))
            if candidate_dfs:
                # Score by mean of the last checkpoint's coeff_nmse
                final_nmses = [df['coeff_nmse'].iloc[-1] for df in candidate_dfs]
                score = np.mean(final_nmses)
                if score < best_wd_score:
                    best_wd_score = score
                    best_wd = wd_candidate
                    best_dfs = candidate_dfs

        dfs = best_dfs
        if not dfs:
            axes[i, 0].text(0.5, 0.5, 'No data', ha='center', va='center',
                            transform=axes[i, 0].transAxes)
            continue
        wd = best_wd

        steps = dfs[0]['step'].values
        x = np.arange(len(steps))

        # Coefficient NMSE
        coeff_data = np.array([df['coeff_nmse'].values for df in dfs])
        mean_nmse = np.mean(coeff_data, axis=0)
        std_nmse = np.std(coeff_data, axis=0)

        ax_nmse = axes[i, 0]
        bars = ax_nmse.bar(x, mean_nmse, yerr=std_nmse, capsize=4,
                          color='#2196F3', alpha=0.8, edgecolor='#1565C0')
        # Highlight minimum
        best_idx = np.argmin(mean_nmse)
        bars[best_idx].set_color('#E91E63')
        bars[best_idx].set_edgecolor('#880E4F')

        ax_nmse.set_xticks(x)
        ax_nmse.set_xticklabels([str(s) for s in steps], rotation=45)
        ax_nmse.set_ylabel('Coefficient NMSE')
        ax_nmse.set_title(f'{system.replace("_", " ").title()} — Coefficient Error')
        ax_nmse.set_yscale('log')
        ax_nmse.grid(True, alpha=0.3, axis='y')
        ax_nmse.annotate(f'Best: step {steps[best_idx]}',
                        xy=(best_idx, mean_nmse[best_idx]),
                        xytext=(best_idx + 0.5, mean_nmse[best_idx] * 3),
                        arrowprops=dict(arrowstyle='->', color='#E91E63'),
                        fontsize=9, color='#E91E63')

        # Support F1
        f1_data = np.array([df['support_f1'].values for df in dfs])
        mean_f1 = np.mean(f1_data, axis=0)
        std_f1 = np.std(f1_data, axis=0)

        ax_f1 = axes[i, 1]
        bars_f1 = ax_f1.bar(x, mean_f1, yerr=std_f1, capsize=4,
                           color='#4CAF50', alpha=0.8, edgecolor='#2E7D32')
        # Highlight maximum
        best_f1_idx = np.argmax(mean_f1)
        bars_f1[best_f1_idx].set_color('#FF9800')
        bars_f1[best_f1_idx].set_edgecolor('#E65100')

        ax_f1.set_xticks(x)
        ax_f1.set_xticklabels([str(s) for s in steps], rotation=45)
        ax_f1.set_ylabel('Support F1 Score')
        ax_f1.set_title(f'{system.replace("_", " ").title()} — Support Recovery')
        ax_f1.set_ylim(0, 1.1)
        ax_f1.grid(True, alpha=0.3, axis='y')
        ax_f1.annotate(f'Best: step {steps[best_f1_idx]}',
                      xy=(best_f1_idx, mean_f1[best_f1_idx]),
                      xytext=(best_f1_idx + 0.5, min(mean_f1[best_f1_idx] + 0.15, 1.0)),
                      arrowprops=dict(arrowstyle='->', color='#FF9800'),
                      fontsize=9, color='#FF9800')

    fig.suptitle('Extraction Quality vs Training Checkpoint',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(args.figures_dir, 'fig2_extraction_quality.png'))
    fig.savefig(os.path.join(args.figures_dir, 'fig2_extraction_quality.pdf'))
    plt.close(fig)
    print("Saved Figure 2: Extraction Quality")


def make_figure3(args):
    """Example Discovered Equations — ground truth vs mid-training vs converged."""
    system_name = args.example_system

    # Find the best (wd, seed) combination by lowest best coeff_nmse
    best_path = None
    best_score = float('inf')
    for wd_candidate in args.wds:
        for seed_candidate in args.seeds:
            p = os.path.join(
                args.results_dir,
                f"{system_name}_wd{wd_candidate}_seed{seed_candidate}_extraction.csv"
            )
            if os.path.exists(p):
                df_tmp = pd.read_csv(p)
                score = df_tmp['coeff_nmse'].min()
                if score < best_score:
                    best_score = score
                    best_path = p

    path = best_path if best_path else os.path.join(
        args.results_dir,
        f"{system_name}_wd{args.wds[0]}_seed{args.seeds[0]}_extraction.csv"
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('off')

    if not os.path.exists(path):
        ax.text(0.5, 0.5, f'No extraction data found for {system_name}',
                ha='center', va='center', transform=ax.transAxes, fontsize=14)
    else:
        df = pd.read_csv(path)

        # Get ground truth equation
        from systems import get_system as _get_sys
        from extraction.sindy_extract import format_equation as _fmt
        from sklearn.preprocessing import PolynomialFeatures
        sys_obj = _get_sys(system_name)
        Xi_true = sys_obj.ground_truth_coefficients(poly_degree=args.degree)
        poly = PolynomialFeatures(degree=args.degree, include_bias=True)
        poly.fit(np.zeros((1, sys_obj.state_dim)))
        gt_names = list(poly.get_feature_names_out(sys_obj.state_names))
        gt_eq = _fmt(Xi_true, gt_names, sys_obj.state_names)

        # Pick mid-training (best coeff_nmse) and converged (last) checkpoints
        best_idx = df['coeff_nmse'].idxmin()
        end_idx = len(df) - 1

        mid_step = int(df.iloc[best_idx]['step'])
        end_step = int(df.iloc[end_idx]['step'])
        mid_eq = df.iloc[best_idx]['equation'].replace(' | ', '\n')
        end_eq = df.iloc[end_idx]['equation'].replace(' | ', '\n')
        mid_h = df.iloc[best_idx]['h_tilde']
        end_h = df.iloc[end_idx]['h_tilde']

        text = ""
        text += f"System: {system_name.replace('_', ' ').title()}\n"
        text += "=" * 60 + "\n\n"
        text += "GROUND TRUTH:\n"
        text += gt_eq + "\n\n"
        text += "-" * 60 + "\n\n"
        text += f"BEST EXTRACTION (Step {mid_step}, H̃={mid_h:.4f}):\n"
        text += mid_eq + "\n\n"
        text += "-" * 60 + "\n\n"
        text += f"CONVERGED (Step {end_step}, H̃={end_h:.4f}):\n"
        text += end_eq + "\n"

        ax.text(0.05, 0.95, text, transform=ax.transAxes,
                fontsize=11, family='monospace', va='top',
                bbox=dict(boxstyle='round,pad=0.8', facecolor='#F5F5F5',
                          edgecolor='#BDBDBD', alpha=0.9))

    ax.set_title(f'Discovered Equations — {system_name.replace("_", " ").title()}',
                 fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    fig.savefig(os.path.join(args.figures_dir, 'fig3_equations.png'))
    fig.savefig(os.path.join(args.figures_dir, 'fig3_equations.pdf'))
    plt.close(fig)
    print("Saved Figure 3: Example Equations")


def main():
    parser = argparse.ArgumentParser(description='Generate paper figures')
    parser.add_argument('--systems', nargs='+',
                        default=['lorenz', 'duffing', 'van_der_pol'])
    parser.add_argument('--wds', nargs='+', type=float,
                        default=[1e-4, 1e-3])
    parser.add_argument('--seeds', nargs='+', type=int,
                        default=[0, 1, 2])
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--figures_dir', type=str, default='figures')
    parser.add_argument('--example_system', type=str, default='lorenz')
    parser.add_argument('--degree', type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.figures_dir, exist_ok=True)

    print("Generating figures...")
    print(f"  Systems: {args.systems}")
    print(f"  Weight decays: {args.wds}")
    print(f"  Seeds: {args.seeds}")
    print()

    make_figure1(args)
    make_figure2(args)
    make_figure3(args)

    print("\nAll figures saved to:", args.figures_dir)


if __name__ == '__main__':
    main()
