# Fix A -- label-free layer selection (van_der_pol)

Rule: pick layer = argmax R^2(probe, FD targets) (no ground truth).
Validation: does it match argmin ground-truth field NMSE?

**Agreement: 5/5 seeds** the label-free pick equals the GT-best layer.

| system | seed | layer | R2_fd (label-free) | NMSE (ground truth) |
|---|---|---|---|---|
| van_der_pol | 0 | Layer 1 (shallow) | -2.3088 | 3.27e+00 |
| van_der_pol | 0 | Layer 2 (middle) | 0.9479 | 5.06e-02 |
| van_der_pol | 0 | Layer 3 (deep) | 0.9900 | 9.41e-03 |
| van_der_pol | 1 | Layer 1 (shallow) | -3.7976 | 4.74e+00 |
| van_der_pol | 1 | Layer 2 (middle) | 0.9670 | 3.16e-02 |
| van_der_pol | 1 | Layer 3 (deep) | 0.9914 | 7.58e-03 |
| van_der_pol | 2 | Layer 1 (shallow) | 0.6204 | 3.71e-01 |
| van_der_pol | 2 | Layer 2 (middle) | 0.3294 | 6.55e-01 |
| van_der_pol | 2 | Layer 3 (deep) | 0.9653 | 3.34e-02 |
| van_der_pol | 3 | Layer 1 (shallow) | -1150.8713 | 1.14e+03 |
| van_der_pol | 3 | Layer 2 (middle) | 0.9031 | 9.28e-02 |
| van_der_pol | 3 | Layer 3 (deep) | 0.4855 | 5.09e-01 |
| van_der_pol | 4 | Layer 1 (shallow) | -3.0137 | 3.96e+00 |
| van_der_pol | 4 | Layer 2 (middle) | 0.9875 | 1.21e-02 |
| van_der_pol | 4 | Layer 3 (deep) | 0.9858 | 1.31e-02 |