# Fix B -- H-tilde stopping threshold: sensitivity + LOSO

## Sensitivity: MEDIAN oracle-regret (probe NMSE / oracle NMSE) by threshold

(median across seeds; heavy-tailed, so median not mean. Last col = mean across systems.)

| threshold | duffing | lorenz | sho | van_der_pol | across-sys mean |
|---|---|---|---|---|---|
| 0.05 | 19.50 | 1.21 | 1.02 | 1.11 | 5.71 |
| 0.10 | 19.50 | 1.19 | 1.02 | 1.20 | 5.73 |
| 0.15 **<- default 0.15** | 19.50 | 1.13 | 1.02 | 1.20 | 5.71 |
| 0.20 | 19.50 | 1.13 | 1.02 | 1.20 | 5.71 |
| 0.25 | 19.50 | 1.11 | 1.02 | 1.20 | 5.71 |
| 0.30 | 19.50 | 1.11 | 1.02 | 1.20 | 5.71 |

**Robust global threshold** (min mean regret) = 0.25

## LOSO: threshold chosen on the OTHER systems, regret on the held-out one

| held-out system | threshold picked (on others) | held-out regret |
|---|---|---|
| duffing | 0.25 | 19.50 |
| lorenz | 0.05 | 1.21 |
| sho | 0.25 | 1.02 |
| van_der_pol | 0.25 | 1.20 |

> If the LOSO-picked thresholds cluster near 0.15 and held-out regret stays low, 0.15 is a robust default rather than a per-system fit -- state that in App B.
