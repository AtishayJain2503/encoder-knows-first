# Fix A -- label-free layer selection (lorenz)

Rule: pick layer = argmax R^2(probe, FD targets) (no ground truth).
Validation: does it match argmin ground-truth field NMSE?

**Agreement: 5/5 seeds** the label-free pick equals the GT-best layer.

| system | seed | layer | R2_fd (label-free) | NMSE (ground truth) |
|---|---|---|---|---|
| lorenz | 0 | Layer 1 (shallow) | 0.9917 | 8.46e-03 |
| lorenz | 0 | Layer 2 (middle) | 0.9941 | 6.38e-03 |
| lorenz | 0 | Layer 3 (deep) | 0.9861 | 1.42e-02 |
| lorenz | 1 | Layer 1 (shallow) | 0.9047 | 9.27e-02 |
| lorenz | 1 | Layer 2 (middle) | 0.9969 | 3.52e-03 |
| lorenz | 1 | Layer 3 (deep) | 0.9960 | 4.41e-03 |
| lorenz | 2 | Layer 1 (shallow) | 0.9936 | 6.60e-03 |
| lorenz | 2 | Layer 2 (middle) | 0.9614 | 3.84e-02 |
| lorenz | 2 | Layer 3 (deep) | 0.9960 | 4.33e-03 |
| lorenz | 3 | Layer 1 (shallow) | 0.9910 | 9.35e-03 |
| lorenz | 3 | Layer 2 (middle) | 0.4269 | 5.61e-01 |
| lorenz | 3 | Layer 3 (deep) | 0.8252 | 1.72e-01 |
| lorenz | 4 | Layer 1 (shallow) | 0.9791 | 2.09e-02 |
| lorenz | 4 | Layer 2 (middle) | 0.9901 | 1.05e-02 |
| lorenz | 4 | Layer 3 (deep) | 0.9975 | 2.99e-03 |