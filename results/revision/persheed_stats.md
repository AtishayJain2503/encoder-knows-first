# Revision fixes C & E -- per-seed transparency + output-number reconciliation

## Fix C -- per-seed probe vs output (oracle / min-over-steps checkpoint)

### lorenz clean  (n=5)
| seed | probe NMSE | output NMSE | output/probe |
|---|---|---|---|
| 0 | 4.111e-04 | 4.234e-03 | 10.3x |
| 1 | 3.599e-04 | 4.911e-03 | 13.6x |
| 2 | 4.506e-04 | 4.819e-03 | 10.7x |
| 3 | 4.118e-04 | 5.301e-03 | 12.9x |
| 4 | 4.265e-04 | 6.878e-03 | 16.1x |

**mean ratio 12.7x** · Hedges |g|=11.01 · paired t p=0.0000 · Wilcoxon p=0.0625

### lorenz 1%  (n=5)
| seed | probe NMSE | output NMSE | output/probe |
|---|---|---|---|
| 0 | 5.626e-04 | 5.793e-03 | 10.3x |
| 1 | 4.785e-04 | 5.527e-03 | 11.6x |
| 2 | 5.048e-04 | 6.241e-03 | 12.4x |
| 3 | 4.158e-04 | 6.418e-03 | 15.4x |
| 4 | 2.780e-04 | 5.314e-03 | 19.1x |

**mean ratio 13.1x** · Hedges |g|=8.40 · paired t p=0.0000 · Wilcoxon p=0.0625

### lorenz 5%  (n=5)
| seed | probe NMSE | output NMSE | output/probe |
|---|---|---|---|
| 0 | 2.412e-03 | 1.368e-02 | 5.7x |
| 1 | 1.296e-03 | 8.918e-03 | 6.9x |
| 2 | 1.142e-03 | 1.071e-02 | 9.4x |
| 3 | 1.852e-03 | 1.399e-02 | 7.6x |
| 4 | 4.474e-04 | 6.308e-03 | 14.1x |

**mean ratio 7.5x** · Hedges |g|=4.86 · paired t p=0.0002 · Wilcoxon p=0.0625

### lorenz 10%  (n=5)
| seed | probe NMSE | output NMSE | output/probe |
|---|---|---|---|
| 0 | 1.173e-02 | 1.795e-02 | 1.5x |
| 1 | 1.038e-02 | 1.104e-02 | 1.1x |
| 2 | 8.856e-03 | 1.363e-02 | 1.5x |
| 3 | 9.963e-03 | 1.468e-02 | 1.5x |
| 4 | 6.863e-03 | 6.369e-03 | 0.9x |

**mean ratio 1.3x** · Hedges |g|=0.83 · paired t p=0.0802 · Wilcoxon p=0.1875

### duffing clean  (n=5)
| seed | probe NMSE | output NMSE | output/probe |
|---|---|---|---|
| 0 | 1.970e-06 | 4.314e-04 | 219.0x |
| 1 | 6.659e-07 | 2.099e-04 | 315.3x |
| 2 | 4.311e-07 | 1.946e-04 | 451.5x |
| 3 | 3.749e-07 | 3.488e-04 | 930.4x |
| 4 | 1.970e-05 | 1.223e-04 | 6.2x |

**mean ratio 56.5x** · Hedges |g|=2.12 · paired t p=0.0040 · Wilcoxon p=0.0625

### van_der_pol clean  (n=5)
| seed | probe NMSE | output NMSE | output/probe |
|---|---|---|---|
| 0 | 1.065e-04 | 2.016e-04 | 1.9x |
| 1 | 9.763e-05 | 9.818e-05 | 1.0x |
| 2 | 3.940e-06 | 2.844e-04 | 72.2x |
| 3 | 9.828e-05 | 6.035e-04 | 6.1x |
| 4 | 4.779e-05 | 2.242e-04 | 4.7x |

**mean ratio 4.0x** · Hedges |g|=0.81 · paired t p=0.0860 · Wilcoxon p=0.0625

### sho clean  (n=5)
| seed | probe NMSE | output NMSE | output/probe |
|---|---|---|---|
| 0 | 1.408e-07 | 3.935e-07 | 2.8x |
| 1 | 1.713e-07 | 4.047e-07 | 2.4x |
| 2 | 1.781e-07 | 1.127e-07 | 0.6x |
| 3 | 1.660e-07 | 4.376e-07 | 2.6x |
| 4 | 1.740e-07 | 6.275e-07 | 3.6x |

**mean ratio 2.4x** · Hedges |g|=0.86 · paired t p=0.0741 · Wilcoxon p=0.1250

## Fix E -- reconciling the two 'converged Lorenz output' numbers

| seed | output (min-over-steps = App E defn) | output@final-step (Table 4 defn) | final step |
|---|---|---|---|
| 0 | 4.234e-03 | 4.234e-03 | 49999 |
| 1 | 4.911e-03 | 4.911e-03 | 49999 |
| 2 | 4.819e-03 | 5.391e-03 | 49999 |
| 3 | 5.301e-03 | 5.661e-03 | 49999 |
| 4 | 6.878e-03 | 1.177e-02 | 49999 |

**mean output (min-over-steps) = 5.229e-03**  ->  App E's ~5.2e-3

**mean output@final-step   = 6.392e-03**  ->  Table 4's ~6.4e-3

> The gap is purely the checkpoint definition, not two conflicting results. Pick ONE definition and use it in both App E and Table 4 (recommend: state that App E/Table 2 use the oracle min-over-steps output, and Table 4's `output@conv.` is the final step -- or switch Table 4 to the same min-over-steps output).
