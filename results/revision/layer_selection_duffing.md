# Fix A -- label-free layer selection (duffing)

Rule: pick layer = argmax R^2(probe, FD targets) (no ground truth).
Validation: does it match argmin ground-truth field NMSE?

**Agreement: 5/5 seeds** the label-free pick equals the GT-best layer.

| system | seed | layer | R2_fd (label-free) | NMSE (ground truth) |
|---|---|---|---|---|
| duffing | 0 | Layer 1 (shallow) | 0.9967 | 3.38e-03 |
| duffing | 0 | Layer 2 (middle) | 0.9421 | 5.81e-02 |
| duffing | 0 | Layer 3 (deep) | 0.9957 | 4.35e-03 |
| duffing | 1 | Layer 1 (shallow) | 0.9975 | 2.59e-03 |
| duffing | 1 | Layer 2 (middle) | 0.8664 | 1.33e-01 |
| duffing | 1 | Layer 3 (deep) | 0.9963 | 3.75e-03 |
| duffing | 2 | Layer 1 (shallow) | 0.9918 | 8.19e-03 |
| duffing | 2 | Layer 2 (middle) | 0.9548 | 4.55e-02 |
| duffing | 2 | Layer 3 (deep) | 0.9977 | 2.36e-03 |
| duffing | 3 | Layer 1 (shallow) | 0.9899 | 1.00e-02 |
| duffing | 3 | Layer 2 (middle) | 0.9847 | 1.54e-02 |
| duffing | 3 | Layer 3 (deep) | 0.9922 | 7.73e-03 |
| duffing | 4 | Layer 1 (shallow) | 0.9972 | 2.88e-03 |
| duffing | 4 | Layer 2 (middle) | 0.9991 | 8.95e-04 |
| duffing | 4 | Layer 3 (deep) | 0.9967 | 3.37e-03 |