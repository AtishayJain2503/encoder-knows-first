import numpy as np
from typing import Dict

def evaluate_coefficients(Xi_discovered: np.ndarray, Xi_true: np.ndarray) -> Dict[str, float]:
    """
    Compare discovered SINDy coefficients to ground truth.
    
    Args:
        Xi_discovered: (n_features, state_dim) discovered coefficients
        Xi_true: (n_features, state_dim) ground truth coefficients
    
    Returns:
        dict with:
        - coeff_nmse: Normalized MSE on the ground-truth support
        - support_f1: F1 score for recovering correct sparsity pattern
        - support_precision: precision
        - support_recall: recall  
        - complexity: total number of non-zero terms discovered
        - true_n_terms: total number of non-zero terms in ground truth
    """
    # Coefficient NMSE (only on ground-truth support)
    true_support = np.abs(Xi_true) > 1e-10
    if true_support.sum() > 0:
        coeff_nmse = float(np.mean((Xi_discovered[true_support] - Xi_true[true_support])**2) / 
                         np.mean(Xi_true[true_support]**2))
    else:
        coeff_nmse = float('nan')
    
    # Support recovery (F1, precision, recall)
    disc_support = np.abs(Xi_discovered) > 1e-10
    tp = int((true_support & disc_support).sum())
    fp = int((~true_support & disc_support).sum())
    fn = int((true_support & ~disc_support).sum())
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'coeff_nmse': coeff_nmse,
        'support_f1': f1,
        'support_precision': precision,
        'support_recall': recall,
        'complexity': int(disc_support.sum()),
        'true_n_terms': int(true_support.sum()),
    }
