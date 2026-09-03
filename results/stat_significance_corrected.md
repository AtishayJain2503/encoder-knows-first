# Corrected significance (de-duplicated n; budget-matched Direct SINDy)

**10/21 significant after Benjamini-Hochberg FDR (alpha=0.05).**

| system | condition | comparison | metric | n | advantage | |g| | p_fdr | sig |
|---|---|---|---|---|---|---|---|---|
| lorenz | clean | Probe vs Output | NMSE | 5 | 12.69x | 11.01 | 0.000 | * |
| lorenz | clean | Probe vs Direct SINDy | NMSE | 5 | 1.21x | 1.90 | 0.014 | * |
| lorenz | clean | Probe vs Output | F1 | 5 | +0.15 | 4.13 | 0.002 | * |
| lorenz | 1% | Probe vs Output | NMSE | 5 | 13.08x | 8.40 | 0.000 | * |
| lorenz | 1% | Probe vs Direct SINDy | NMSE | 5 | 1.42x | 0.93 | 0.114 |  |
| lorenz | 1% | Probe vs Output | F1 | 5 | +0.12 | 2.32 | 0.010 | * |
| lorenz | 5% | Probe vs Output | NMSE | 5 | 7.50x | 4.86 | 0.001 | * |
| lorenz | 5% | Probe vs Direct SINDy | NMSE | 5 | 1.67x | 0.70 | 0.173 |  |
| lorenz | 5% | Probe vs Output | F1 | 5 | +0.16 | 2.51 | 0.009 | * |
| lorenz | 10% | Probe vs Output | NMSE | 5 | 1.33x | 0.83 | 0.129 |  |
| lorenz | 10% | Probe vs Direct SINDy | NMSE | 5 | 1.20x | 0.25 | 0.613 |  |
| lorenz | 10% | Probe vs Output | F1 | 5 | +0.16 | 2.03 | 0.012 | * |
| duffing | clean | Probe vs Output | NMSE | 5 | 56.48x | 2.12 | 0.012 | * |
| duffing | clean | Probe vs Direct SINDy | NMSE | 5 | 5.76x | 1.46 | 0.032 | * |
| duffing | clean | Probe vs Output | F1 | 5 | +0.00 | 0.00 | 1.000 |  |
| van_der_pol | clean | Probe vs Output | NMSE | 5 | 3.99x | 0.81 | 0.129 |  |
| van_der_pol | clean | Probe vs Direct SINDy | NMSE | 5 | 1.37x | 0.43 | 0.384 |  |
| van_der_pol | clean | Probe vs Output | F1 | 5 | +0.00 | 0.00 | 1.000 |  |
| sho | clean | Probe vs Output | NMSE | 5 | 2.38x | 0.86 | 0.129 |  |
| sho | clean | Probe vs Direct SINDy | NMSE | 5 | 1.05x | 0.41 | 0.386 |  |
| sho | clean | Probe vs Output | F1 | 5 | +0.00 | 0.00 | 1.000 |  |
