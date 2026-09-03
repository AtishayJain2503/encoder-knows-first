import torch
import numpy as np
from math import comb
from .base import DynamicalSystem

class Duffing(DynamicalSystem):
    def __init__(self):
        super().__init__()
        self.state_dim = 2
        self.state_names = ['x', 'v']
        self.name = 'duffing'
        self.ic_ranges = [(-2.0, 2.0), (-2.0, 2.0)]
        self.t_span = (0.0, 5.0)
        self.dt = 0.05

    def rhs(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # x shape: (*, 2)
        X = x[..., 0]
        V = x[..., 1]
        
        dX = V
        dV = X - 0.3 * V - X**3
        
        return torch.stack([dX, dV], dim=-1)

    def ground_truth_coefficients(self, poly_degree: int = 3) -> np.ndarray:
        if poly_degree < 3:
            raise ValueError("Duffing oscillator requires at least degree 3 polynomials.")
            
        n_features = comb(2 + poly_degree, poly_degree)
        Xi = np.zeros((n_features, 2))
        
        # Feature order for 2D inputs and degree=3 with sklearn PolynomialFeatures:
        # 0: 1
        # 1: x, 2: v
        # 3: x^2, 4: xv, 5: v^2
        # 6: x^3, 7: x^2v, 8: xv^2, 9: v^3
        
        # dx/dt = v
        Xi[2, 0] = 1.0
        
        # dv/dt = x - 0.3v - x^3
        Xi[1, 1] = 1.0
        Xi[2, 1] = -0.3
        Xi[6, 1] = -1.0
        
        return Xi
