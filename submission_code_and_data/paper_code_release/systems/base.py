from abc import ABC, abstractmethod
import torch
import numpy as np
from torchdiffeq import odeint
from typing import Tuple, List, Optional, Dict
import os

class DynamicalSystem(ABC):
    """
    Abstract base class for dynamical systems.
    All systems implement the same interface for data generation,
    ground truth coefficients, and initial condition sampling.
    """
    
    def __init__(self):
        # Subclass must set these
        self.state_dim: int
        self.state_names: List[str]
        self.name: str
        self.ic_ranges: List[Tuple[float, float]]  # [(lo, hi), ...] per state
        self.t_span: Tuple[float, float]
        self.dt: float
    
    @abstractmethod
    def rhs(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Compute dx/dt. Must work batched (x shape: (*, state_dim))."""
        pass
    
    @abstractmethod
    def ground_truth_coefficients(self, poly_degree: int = 3) -> np.ndarray:
        """
        Return the SINDy coefficient matrix Xi_true of shape (n_features, state_dim).
        Must match the ordering of sklearn's PolynomialFeatures(degree=poly_degree, include_bias=True).
        """
        pass
    
    def sample_ic(self, rng: np.random.Generator) -> torch.Tensor:
        """Sample a random initial condition from ic_ranges."""
        ic = [rng.uniform(lo, hi) for lo, hi in self.ic_ranges]
        return torch.tensor(ic, dtype=torch.float32)
    
    @property
    def t_eval(self) -> torch.Tensor:
        """Time evaluation points."""
        return torch.arange(self.t_span[0], self.t_span[1] + self.dt/2, self.dt)
    
    def generate_trajectory(self, x0: torch.Tensor, t_eval: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Integrate from x0, return trajectory of shape (T, state_dim)."""
        if t_eval is None:
            t_eval = self.t_eval
        traj = odeint(self.rhs, x0, t_eval, method='rk4')
        return traj
    
    def generate_dataset(self, n_trajs: int, seed: int, t_eval: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate a dataset of trajectories.
        Returns:
            ics: (n_trajs, state_dim)
            trajs: (n_trajs, T, state_dim)
        """
        rng = np.random.default_rng(seed)
        if t_eval is None:
            t_eval = self.t_eval
        
        ics = []
        trajs = []
        for _ in range(n_trajs):
            x0 = self.sample_ic(rng)
            traj = self.generate_trajectory(x0, t_eval)
            ics.append(x0)
            trajs.append(traj)
        
        return torch.stack(ics), torch.stack(trajs)
    
    def generate_state_grid(self, n_points: int, seed: int = 42) -> torch.Tensor:
        """Generate a fixed, structured grid of points in the state space for H̃ computation.
        
        Uses a meshgrid for uniform coverage rather than random sampling,
        ensuring consistent state-space coverage across runs.
        """
        d = self.state_dim
        # Compute number of points per dimension
        # For n_points total: per_dim = n_points^(1/d), rounded
        per_dim = max(2, int(round(n_points ** (1.0 / d))))
        
        # Create 1D linspaces for each dimension
        axes = []
        for lo, hi in self.ic_ranges:
            axes.append(torch.linspace(lo, hi, per_dim))
        
        # Build meshgrid
        grids = torch.meshgrid(*axes, indexing='ij')
        
        # Flatten and stack: (per_dim^d, state_dim)
        grid = torch.stack([g.flatten() for g in grids], dim=-1)
        
        # If we have more points than requested, subsample deterministically
        if grid.shape[0] > n_points:
            rng = np.random.default_rng(seed)
            indices = rng.choice(grid.shape[0], size=n_points, replace=False)
            indices.sort()
            grid = grid[indices]
        
        return grid
    
    def save_data(self, save_dir: str, seed_offset: int = 0,
                  n_train: int = 10, n_monitor: int = 20, 
                  n_eval: int = 100, n_grid: int = 1000):
        """Pre-generate and save all datasets for this system."""
        os.makedirs(save_dir, exist_ok=True)
        
        # Use different seeds for each split to ensure no overlap
        train_ics, train_trajs = self.generate_dataset(n_train, seed=seed_offset + 0)
        mon_ics, mon_trajs = self.generate_dataset(n_monitor, seed=seed_offset + 1000)
        eval_ics, eval_trajs = self.generate_dataset(n_eval, seed=seed_offset + 2000)
        state_grid = self.generate_state_grid(n_grid, seed=42)  # fixed grid always same
        
        torch.save({'ics': train_ics, 'trajs': train_trajs}, os.path.join(save_dir, 'train.pt'))
        torch.save({'ics': mon_ics, 'trajs': mon_trajs}, os.path.join(save_dir, 'monitor.pt'))
        torch.save({'ics': eval_ics, 'trajs': eval_trajs}, os.path.join(save_dir, 'eval.pt'))
        torch.save(state_grid, os.path.join(save_dir, 'state_grid.pt'))
        torch.save(self.t_eval, os.path.join(save_dir, 't_eval.pt'))
        
        print(f"Saved data for {self.name} to {save_dir}")
        print(f"  Train: {train_ics.shape[0]} trajs, {train_trajs.shape[1]} timesteps")
        print(f"  Monitor: {mon_ics.shape[0]} trajs")
        print(f"  Eval: {eval_ics.shape[0]} trajs")
        print(f"  State grid: {state_grid.shape[0]} points")
