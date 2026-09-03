import torch
import numpy as np
from math import comb
from typing import Tuple, List
from .base import DynamicalSystem

class Lorenz(DynamicalSystem):
    def __init__(self):
        super().__init__()
        self.state_dim = 3
        self.state_names = ['x', 'y', 'z']
        self.name = 'lorenz'
        self.ic_ranges = [(-15.0, 15.0), (-15.0, 15.0), (10.0, 40.0)]
        self.t_span = (0.0, 1.0)
        self.dt = 0.02

    def rhs(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # x shape: (*, 3)
        X = x[..., 0]
        Y = x[..., 1]
        Z = x[..., 2]
        
        dX = 10.0 * (Y - X)
        dY = X * (28.0 - Z) - Y
        dZ = X * Y - (8.0 / 3.0) * Z
        
        return torch.stack([dX, dY, dZ], dim=-1)

    def ground_truth_coefficients(self, poly_degree: int = 3) -> np.ndarray:
        if poly_degree < 2:
            raise ValueError("Lorenz system requires at least degree 2 polynomials.")
        
        n_features = comb(3 + poly_degree, poly_degree)
        Xi = np.zeros((n_features, 3))
        
        # Feature order for 3D inputs and degree=3 with sklearn PolynomialFeatures:
        # 0: 1
        # 1: x, 2: y, 3: z
        # 4: x^2, 5: xy, 6: xz, 7: y^2, 8: yz, 9: z^2
        # 10: x^3, 11: x^2y, 12: x^2z, 13: xy^2, 14: xyz, 15: xz^2, 16: y^3, 17: y^2z, 18: yz^2, 19: z^3
        
        # dx/dt = -10x + 10y
        Xi[1, 0] = -10.0
        Xi[2, 0] = 10.0
        
        # dy/dt = 28x - y - xz
        Xi[1, 1] = 28.0
        Xi[2, 1] = -1.0
        Xi[6, 1] = -1.0
        
        # dz/dt = -8/3 z + xy
        Xi[3, 2] = -8.0 / 3.0
        Xi[5, 2] = 1.0
        
        return Xi
