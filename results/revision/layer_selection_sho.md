# Fix A -- label-free layer selection (sho)

Rule: pick layer = argmax R^2(probe, FD targets) (no ground truth).
Validation: does it match argmin ground-truth field NMSE?

**Agreement: 5/5 seeds** the label-free pick equals the GT-best layer.

| system | seed | layer | R2_fd (label-free) | NMSE (ground truth) |
|---|---|---|---|---|
| sho | 0 | Layer 1 (shallow) | 1.0000 | 8.11e-06 |
| sho | 0 | Layer 2 (middle) | 1.0000 | 1.93e-05 |
| sho | 0 | Layer 3 (deep) | 0.9999 | 5.26e-05 |
| sho | 1 | Layer 1 (shallow) | 1.0000 | 1.30e-05 |
| sho | 1 | Layer 2 (middle) | 0.9999 | 1.13e-04 |
| sho | 1 | Layer 3 (deep) | 1.0000 | 1.81e-05 |
| sho | 2 | Layer 1 (shallow) | 0.9965 | 3.45e-03 |
| sho | 2 | Layer 2 (middle) | 1.0000 | 3.22e-05 |
| sho | 2 | Layer 3 (deep) | 1.0000 | 1.34e-05 |
| sho | 3 | Layer 1 (shallow) | 1.0000 | 3.86e-06 |
| sho | 3 | Layer 2 (middle) | 0.9999 | 1.35e-04 |
| sho | 3 | Layer 3 (deep) | 1.0000 | 8.74e-06 |
| sho | 4 | Layer 1 (shallow) | 1.0000 | 7.71e-06 |
| sho | 4 | Layer 2 (middle) | 0.9967 | 3.33e-03 |
| sho | 4 | Layer 3 (deep) | 1.0000 | 2.54e-05 |