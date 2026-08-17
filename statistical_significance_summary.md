# Statistical Significance & Hypothesis Testing Summary Report

- **Dataset Source**: `final_results_csvs`
- **Bootstrap Method**: BCa Non-Parametric Bootstrap ($B = 10,000$ resamples)
- **Multiple Testing Correction**: Benjamini-Hochberg False Discovery Rate (FDR, $\alpha = 0.05$)
- **Total Hypotheses Evaluated**: 21
- **Statistically Significant Wins**: 7 / 21

## Detailed Hypothesis Testing Matrix

     system  condition            comparison     metric  n_seeds   probe_mean  probe_ci_lo  probe_ci_hi  baseline_mean  baseline_ci_lo  baseline_ci_hi   hedges_g     t_stat  p_val_ttest  wilcoxon_stat  p_val_wilcoxon     ratio        p_fdr  is_significant_fdr
    duffing noise_0.00       Probe vs Output Coeff NMSE        5 4.627946e-06 5.607704e-07 1.584471e-05   2.614055e-04    1.687531e-04    3.675296e-04  -3.859753  -5.938874 2.015447e-03            0.0        0.031250 56.484133 1.058110e-02                True
    duffing noise_0.00 Probe vs Direct SINDy Coeff NMSE        5 4.627946e-06 5.607704e-07 1.584471e-05   2.663732e-05    2.663732e-05    2.663732e-05  -2.332570  -4.083272 7.528977e-03            0.0        0.031250  5.755753 2.258693e-02                True
    duffing noise_0.00       Probe vs Output Support F1        5 1.000000e+00 1.000000e+00 1.000000e+00   1.000000e+00    1.000000e+00    1.000000e+00   0.000000   0.000000 1.000000e+00            0.0        1.000000  1.000000 1.000000e+00               False
     lorenz noise_0.00       Probe vs Output Coeff NMSE       10 4.119997e-04 3.910822e-04 4.278042e-04   5.228552e-03    4.768557e-03    5.905780e-03 -18.347375 -46.172979 2.623404e-12            0.0        0.000977 12.690669 5.509148e-11                True
     lorenz noise_0.00 Probe vs Direct SINDy Coeff NMSE       10 4.119997e-04 3.910822e-04 4.278042e-04   4.016933e-04    3.227993e-04    4.411403e-04   0.264125   0.616657 7.236310e-01           35.0        0.784180  0.974985 8.442362e-01               False
     lorenz noise_0.00       Probe vs Output Support F1       10 1.000000e+00 1.000000e+00 1.000000e+00   8.544118e-01    8.338235e-01    8.647059e-01   7.419051  17.321392 1.607216e-08           55.0        0.000977  1.170396 1.687577e-07                True
     lorenz noise_0.01       Probe vs Output Coeff NMSE        3 5.153129e-04 4.785285e-04 5.625684e-04   5.853737e-03    5.527215e-03    6.091726e-03 -26.781240 -45.567470 2.406282e-04            0.0        0.125000 11.359578 1.684398e-03                True
     lorenz noise_0.01 Probe vs Direct SINDy Coeff NMSE        3 5.153129e-04 4.785285e-04 5.625684e-04   6.115163e-04    5.194090e-04    7.805555e-04  -0.713972  -1.786752 1.079452e-01            0.0        0.125000  1.186689 1.743730e-01               False
     lorenz noise_0.01       Probe vs Output Support F1        3 9.777778e-01 9.333333e-01 1.000000e+00   8.750000e-01    8.750000e-01    8.750000e-01   3.021037   4.625000 2.185367e-02            6.0        0.125000  1.117460 5.736588e-02               False
     lorenz noise_0.05       Probe vs Output Coeff NMSE        3 1.616625e-03 1.141523e-03 2.040205e-03   1.110294e-02    8.918044e-03    1.269178e-02  -4.899123 -13.437277 2.746362e-03            0.0        0.125000  6.867974 1.153472e-02                True
     lorenz noise_0.05 Probe vs Direct SINDy Coeff NMSE        3 1.616625e-03 1.141523e-03 2.040205e-03   2.146853e-03    1.111445e-03    3.974422e-03  -0.245465  -0.913911 2.286190e-01            1.0        0.250000  1.327985 3.000624e-01               False
     lorenz noise_0.05       Probe vs Output Support F1        3 9.555556e-01 9.333333e-01 9.777778e-01   7.641326e-01    7.368421e-01    7.777778e-01   4.794881   9.861506 5.063458e-03            6.0        0.125000  1.250510 1.772210e-02                True
     lorenz noise_0.10       Probe vs Output Coeff NMSE        3 1.032326e-02 8.855707e-03 1.128297e-02   1.420560e-02    1.103894e-02    1.794552e-02  -1.229208  -2.504178 6.462987e-02            0.0        0.125000  1.376077 1.131023e-01               False
     lorenz noise_0.10 Probe vs Direct SINDy Coeff NMSE        3 1.032326e-02 8.855707e-03 1.128297e-02   1.144324e-02    5.227521e-03    1.536544e-02   0.001665   0.003392 5.011992e-01            3.0        0.625000  1.108492 6.191284e-01               False
     lorenz noise_0.10       Probe vs Output Support F1        3 9.166667e-01 8.750000e-01 9.583333e-01   7.504873e-01    7.368421e-01    7.641326e-01   2.475771   3.329683 3.978969e-02            6.0        0.125000  1.221429 8.206368e-02               False
        sho noise_0.00       Probe vs Output Coeff NMSE        5 1.660601e-07 1.519624e-07 1.745720e-07   3.952181e-07    2.272986e-07    5.135593e-07  -1.424810  -2.403424 3.704040e-02            1.0        0.062500  2.379970 8.206368e-02               False
        sho noise_0.00 Probe vs Direct SINDy Coeff NMSE        5 1.660601e-07 1.519624e-07 1.745720e-07   1.737101e-07    1.737101e-07    1.737101e-07  -0.659565  -1.154599 1.562685e-01            4.0        0.218750  1.046068 2.187760e-01               False
        sho noise_0.00       Probe vs Output Support F1        5 1.000000e+00 1.000000e+00 1.000000e+00   1.000000e+00    1.000000e+00    1.000000e+00   0.000000   0.000000 1.000000e+00            0.0        1.000000  1.000000 1.000000e+00               False
van_der_pol noise_0.00       Probe vs Output Coeff NMSE        5 7.082516e-05 2.445077e-05 9.978949e-05   2.823849e-04    1.692895e-04    4.758613e-04  -1.366080  -2.267429 4.298574e-02            0.0        0.031250  3.987071 8.206368e-02               False
van_der_pol noise_0.00 Probe vs Direct SINDy Coeff NMSE        5 7.082516e-05 2.445077e-05 9.978949e-05   9.707575e-05    9.707575e-05    9.707575e-05  -0.691800  -1.211029 1.462699e-01            6.0        0.406250  1.370639 2.187760e-01               False
van_der_pol noise_0.00       Probe vs Output Support F1        5 1.000000e+00 1.000000e+00 1.000000e+00   1.000000e+00    1.000000e+00    1.000000e+00   0.000000   0.000000 1.000000e+00            0.0        1.000000  1.000000 1.000000e+00               False

## Publication LaTeX Snippet
```latex
% Auto-generated by stat_significance_tests.py
\begin{table*}[t]
\centering
\small
\caption{Statistical Significance of Grokking Probe Extraction vs Baselines Across Systems. Reports mean with 95\% BCa Non-Parametric Bootstrap Confidence Intervals, Hedge's $g$ standardized effect size, and FDR-corrected $p$-values ($p_{\text{FDR}}$ via Benjamini-Hochberg). Bold indicates statistically significant advantages ($p_{\text{FDR}} < 0.05$).}
\label{tab:statistical_significance}
\begin{tabular}{lllccccc}
\toprule
\textbf{System} & \textbf{Condition} & \textbf{Comparison} & \textbf{Probe Mean [95\% BCa CI]} & \textbf{Baseline Mean [95\% BCa CI]} & \textbf{Advantage} & \textbf{Hedge's $g$} & \textbf{$p_{\text{FDR}}$} \\
\midrule
\textbf{Duffing} & 0\% Clean & Probe vs Output & 4.63e-06 [5.61e-07, 1.58e-05] & 2.61e-04 [1.69e-04, 3.68e-04] & \textbf{56.5$\times$} & -3.86 & \textbf{0.011$^{*}$} \\
 & 0\% Clean & Probe vs Direct SINDy & 4.63e-06 [5.61e-07, 1.58e-05] & 2.66e-05 [2.66e-05, 2.66e-05] & \textbf{5.8$\times$} & -2.33 & \textbf{0.023$^{*}$} \\
 & 0\% Clean & Probe vs Output & 1.000 [1.000, 1.000] & 1.000 [1.000, 1.000] & +0.00 & +0.00 & 1.000 \\
\midrule
\textbf{Lorenz} & 0\% Clean & Probe vs Output & 4.12e-04 [3.91e-04, 4.28e-04] & 5.23e-03 [4.77e-03, 5.91e-03] & \textbf{12.7$\times$} & -18.35 & \textbf{$< 0.001^{***}$} \\
 & 0\% Clean & Probe vs Direct SINDy & 4.12e-04 [3.91e-04, 4.28e-04] & 4.02e-04 [3.23e-04, 4.41e-04] & 1.0$\times$ & +0.26 & 0.844 \\
 & 0\% Clean & Probe vs Output & 1.000 [1.000, 1.000] & 0.854 [0.834, 0.865] & \textbf{+0.15} & +7.42 & \textbf{$< 0.001^{***}$} \\
 & 1\% Noise & Probe vs Output & 5.15e-04 [4.79e-04, 5.63e-04] & 5.85e-03 [5.53e-03, 6.09e-03] & \textbf{11.4$\times$} & -26.78 & \textbf{0.002$^{**}$} \\
 & 1\% Noise & Probe vs Direct SINDy & 5.15e-04 [4.79e-04, 5.63e-04] & 6.12e-04 [5.19e-04, 7.81e-04] & 1.2$\times$ & -0.71 & 0.174 \\
 & 1\% Noise & Probe vs Output & 0.978 [0.933, 1.000] & 0.875 [0.875, 0.875] & +0.10 & +3.02 & 0.057 \\
 & 5\% Noise & Probe vs Output & 1.62e-03 [1.14e-03, 2.04e-03] & 1.11e-02 [8.92e-03, 1.27e-02] & \textbf{6.9$\times$} & -4.90 & \textbf{0.012$^{*}$} \\
 & 5\% Noise & Probe vs Direct SINDy & 1.62e-03 [1.14e-03, 2.04e-03] & 2.15e-03 [1.11e-03, 3.97e-03] & 1.3$\times$ & -0.25 & 0.300 \\
 & 5\% Noise & Probe vs Output & 0.956 [0.933, 0.978] & 0.764 [0.737, 0.778] & \textbf{+0.19} & +4.79 & \textbf{0.018$^{*}$} \\
 & 10\% Noise & Probe vs Output & 1.03e-02 [8.86e-03, 1.13e-02] & 1.42e-02 [1.10e-02, 1.79e-02] & 1.4$\times$ & -1.23 & 0.113 \\
 & 10\% Noise & Probe vs Direct SINDy & 1.03e-02 [8.86e-03, 1.13e-02] & 1.14e-02 [5.23e-03, 1.54e-02] & 1.1$\times$ & +0.00 & 0.619 \\
 & 10\% Noise & Probe vs Output & 0.917 [0.875, 0.958] & 0.750 [0.737, 0.764] & +0.17 & +2.48 & 0.082 \\
\midrule
\textbf{Sho} & 0\% Clean & Probe vs Output & 1.66e-07 [1.52e-07, 1.75e-07] & 3.95e-07 [2.27e-07, 5.14e-07] & 2.4$\times$ & -1.42 & 0.082 \\
 & 0\% Clean & Probe vs Direct SINDy & 1.66e-07 [1.52e-07, 1.75e-07] & 1.74e-07 [1.74e-07, 1.74e-07] & 1.0$\times$ & -0.66 & 0.219 \\
 & 0\% Clean & Probe vs Output & 1.000 [1.000, 1.000] & 1.000 [1.000, 1.000] & +0.00 & +0.00 & 1.000 \\
\midrule
\textbf{Van Der Pol} & 0\% Clean & Probe vs Output & 7.08e-05 [2.45e-05, 9.98e-05] & 2.82e-04 [1.69e-04, 4.76e-04] & 4.0$\times$ & -1.37 & 0.082 \\
 & 0\% Clean & Probe vs Direct SINDy & 7.08e-05 [2.45e-05, 9.98e-05] & 9.71e-05 [9.71e-05, 9.71e-05] & 1.4$\times$ & -0.69 & 0.219 \\
 & 0\% Clean & Probe vs Output & 1.000 [1.000, 1.000] & 1.000 [1.000, 1.000] & +0.00 & +0.00 & 1.000 \\
\bottomrule
\end{tabular}
\end{table*}
```