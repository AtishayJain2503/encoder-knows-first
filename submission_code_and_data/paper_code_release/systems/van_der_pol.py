import torch
import numpy as np
from math import comb
from .base import DynamicalSystem

class VanDerPol(DynamicalSystem):
    def __init__(self):
        super().__init__()
        self.state_dim = 2
        self.state_names = ['x', 'v']
        self.name = 'van_der_pol'
        self.ic_ranges = [(-3.0, 3.0), (-3.0, 3.0)]
        self.t_span = (0.0, 5.0)   # limit cycle established well within 5s for mu=2
        self.dt = 0.05

    def rhs(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # x shape: (*, 2)
        X = x[..., 0]
        V = x[..., 1]
        
        dX = V
        dV = -X + 2.0 * V - 2.0 * (X**2) * V
        
        return torch.stack([dX, dV], dim=-1)

    def ground_truth_coefficients(self, poly_degree: int = 3) -> np.ndarray:
        if poly_degree < 3:
            raise ValueError("Van der Pol oscillator requires at least degree 3 polynomials.")
            
        n_features = comb(2 + poly_degree, poly_degree)
        Xi = np.zeros((n_features, 2))
        
        # Feature order for 2D inputs and degree=3 with sklearn PolynomialFeatures:
        # 0: 1
        # 1: x, 2: v
        # 3: x^2, 4: xv, 5: v^2
        # 6: x^3, 7: x^2v, 8: xv^2, 9: v^3
        
        # dx/dt = v
        Xi[2, 0] = 1.0
        
        # dv/dt = -x + 2v - 2x^2v
        Xi[1, 1] = -1.0
        Xi[2, 1] = 2.0
        Xi[7, 1] = -2.0
        
        return Xi
