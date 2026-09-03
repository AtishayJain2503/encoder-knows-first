import torch
import torch.nn as nn

class MLPODE(nn.Module):
    """
    MLP model representing the right-hand side of an ODE.
    """
    def __init__(self, state_dim: int, hidden_dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        
        layers = []
        layers.append(nn.Linear(state_dim, hidden_dim))
        layers.append(nn.Tanh())
        
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
            
        layers.append(nn.Linear(hidden_dim, state_dim))
        
        self.net = nn.Sequential(*layers)
        self._hidden_layer_idx = -2  # Penultimate Tanh activation output
        
    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Compute dx/dt = f(x). Note that f is autonomous, so t is unused.
        """
        return self.net(x)
