import os
import csv
import glob
import numpy as np

def main():
    wds = ['0.0001', '0.001', '0.01', '0.1']
    seeds = [0, 1, 2, 3, 4]
    
    print("| WD | Output NMSE (mean±std) | FD Probe NMSE (mean±std) | Direct SINDy NMSE (mean±std) | Improvement (Output/Probe) |")
    print("|---|---|---|---|---|")
    
    for wd in wds:
        out_nmses = []
        probe_nmses = []
        direct_nmses = []
        
        for seed in seeds:
            file_path = f"results/lorenz_wd{wd}_seed{seed}_control_fd.csv"
            if not os.path.exists(file_path):
                print(f"Missing file: {file_path}")
                continue
                
            with open(file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                
            if not rows:
                continue
                
            min_out = min(float(r['output_coeff_nmse']) for r in rows)
            min_probe = min(float(r['probe_fd_coeff_nmse']) for r in rows)
            # Direct SINDy is independent of the network step, just take the first row
            direct = float(rows[0]['direct_coeff_nmse'])
            
            out_nmses.append(min_out)
            probe_nmses.append(min_probe)
            direct_nmses.append(direct)
            
        if out_nmses:
            out_mean = np.mean(out_nmses)
            out_std = np.std(out_nmses)
            
            probe_mean = np.mean(probe_nmses)
            probe_std = np.std(probe_nmses)
            
            direct_mean = np.mean(direct_nmses)
            direct_std = np.std(direct_nmses)
            
            improvement = out_mean / probe_mean if probe_mean > 0 else float('inf')
            
            wd_label = f"1e-{int(abs(np.log10(float(wd))))}"
            
            print(f"| {wd_label} | {out_mean:.3e} ± {out_std:.3e} | {probe_mean:.3e} ± {probe_std:.3e} | {direct_mean:.3e} ± {direct_std:.3e} | {improvement:.1f}x |")

if __name__ == '__main__':
    main()
