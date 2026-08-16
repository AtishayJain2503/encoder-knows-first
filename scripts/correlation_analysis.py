"""
Analyzes the correlation between Spectral Entropy (H_tilde), Probe R2, and actual NMSE.
This validates if H_tilde or Probe R2 can be used as blind stopping criteria.
"""
import os, glob, csv
import numpy as np
from scipy.stats import pearsonr, spearmanr

def analyze_system(system):
    # Find all extraction CSVs for this system
    pattern = os.path.join('results', system, 'noise_0.0', f'{system}_*_extraction.csv')
    csv_files = glob.glob(pattern)
    
    if not csv_files:
        # Fallback to old flat structure
        csv_files = glob.glob(os.path.join('results', f'{system}_*_extraction.csv'))
        
    if not csv_files:
        return
        
    h_tildes = []
    probe_r2s = []
    probe_nmses = []
    
    for fpath in csv_files:
        with open(fpath, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    # Ignore early steps where NMSE might be NaN or massive
                    # Use probe_fd_coeff_nmse if present, otherwise probe_coeff_nmse
                    if 'probe_fd_coeff_nmse' in row:
                        nmse = float(row['probe_fd_coeff_nmse'])
                    else:
                        nmse = float(row.get('probe_coeff_nmse', row.get('Probe NMSE', 100.0)))
                        
                    if nmse > 10.0 or np.isnan(nmse): continue
                    
                    # Need to check exactly how the keys are named in extraction.csv
                    # They might be 'H_tilde', 'probe_r2', etc. Let's gracefully check variations
                    h_tilde = float(row.get('H_tilde', row.get('h_tilde', 1.0)))
                    
                    if 'probe_r2' in row:
                        r2 = float(row['probe_r2'])
                    elif 'probe_fd_r2' in row:
                        r2 = float(row['probe_fd_r2'])
                    elif 'Probe R2' in row:
                        r2 = float(row['Probe R2'])
                    else:
                        continue
                        
                    h_tildes.append(h_tilde)
                    probe_r2s.append(r2)
                    probe_nmses.append(np.log10(nmse + 1e-12)) # Log scale for NMSE
                except (KeyError, ValueError):
                    continue

    if len(h_tildes) < 2:
        return

    # 1. Can we use Probe R2 to predict Probe NMSE? (Stopping criterion)
    r2_nmse_pearson, _ = pearsonr(probe_r2s, probe_nmses)
    
    # 2. Does H_tilde dropping predict Probe R2 rising? (Original hypothesis)
    h_r2_spearman, _ = spearmanr(h_tildes, probe_r2s)
    
    print(f"{system.upper()} ({len(h_tildes)} checkpoints analyzed)")
    print(f"  Probe R2 vs Log(NMSE) Correlation: {r2_nmse_pearson:.3f} (closer to -1.0 is better)")
    print(f"  H_tilde vs Probe R2 Correlation:   {h_r2_spearman:.3f} (closer to -1.0 is better)")
    print("-" * 60)

if __name__ == '__main__':
    print("=" * 60)
    print("STOPPING CRITERION & HYPOTHESIS CORRELATION ANALYSIS")
    print("=" * 60)
    for sys in ['lorenz', 'duffing', 'van_der_pol', 'sho']:
        analyze_system(sys)
