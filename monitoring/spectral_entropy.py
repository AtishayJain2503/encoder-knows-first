import torch
import torch.nn as nn
from typing import Optional


def compute_spectral_entropy(model: nn.Module, state_grid: torch.Tensor,
                              hook_layer_idx: int = -2) -> float:
    """
    Compute normalized spectral entropy of hidden representations.
    
    This measures how structured the network's internal representations are.
    H̃ = 1.0 means maximally spread eigenvalues (uniform, unstructured)
    H̃ = 0.0 means single dominant eigenvalue (fully collapsed/crystallized)
    
    Args:
        model: MLPODE instance with a net attribute (nn.Sequential)
        state_grid: (N, state_dim) tensor, FIXED across all evaluations
        hook_layer_idx: index of the layer to hook in model.net (default -3 = penultimate Tanh)
    
    Returns:
        H_tilde: float in [0, 1]
    """
    activations = {}
    
    def hook_fn(module, input, output):
        activations['hidden'] = output.detach()
    
    # Register hook on the specified layer
    handle = model.net[hook_layer_idx].register_forward_hook(hook_fn)
    
    with torch.no_grad():
        model(torch.tensor(0.0), state_grid)
    
    handle.remove()
    Phi = activations['hidden']  # (N, hidden_dim)
    
    # Center the activations
    Phi = Phi - Phi.mean(dim=0)
    
    # Covariance matrix (hidden_dim × hidden_dim)
    C = (Phi.T @ Phi) / Phi.shape[0]
    
    # Eigenvalues
    eigvals = torch.linalg.eigvalsh(C)  # sorted ascending
    eigvals = eigvals.clamp(min=1e-12)
    
    # Normalize to probability distribution
    eigvals_norm = eigvals / eigvals.sum()
    
    # Shannon entropy, normalized by log(d)
    d = eigvals.shape[0]
    H = -(eigvals_norm * torch.log(eigvals_norm)).sum()
    H_tilde = H / torch.log(torch.tensor(float(d)))
    
    return H_tilde.item()
