"""Corrected significance analysis (committed, reproducible).
Fixes the pseudo-replication bug: de-duplicates Lorenz-clean seeds (uses ONE file per
seed, preferring the noise0.0-tagged variant) and compares the probe against the
BUDGET-MATCHED Direct SINDy (direct_train_coeff_nmse), not the oracle 100-traj Direct.
Paired tests in log10 space (one-sample vs the budget-matched constant where the
baseline arm is deterministic), paired Hedges' |g|, Benjamini-Hochberg FDR.
Outputs results/stat_significance_corrected.{csv,md}."""
import glob, csv, re, math, numpy as np
from scipy import stats
DIR="final_results_csvs"
SYS={'lorenz':dict(state=3,terms=7),'duffing':dict(state=2,terms=4),
     'van_der_pol':dict(state=2,terms=4),'sho':dict(state=2,terms=2)}
NOISE={'lorenz':['0.0','0.01','0.05','0.1'],'duffing':['0.0'],'van_der_pol':['0.0'],'sho':['0.0']}

def per_seed(sys,noise):
    byseed={}
    files=glob.glob(f"{DIR}/{sys}_wd0.1_seed*_control_fd.csv")
    # prefer noise0.0-tagged (richer schema) over legacy when de-duplicating a seed
    files=sorted(files, key=lambda p:(0 if 'noise0.0' in p else 1, p))
    for f in files:
        # dedup: only the requested noise; for clean accept noise0.0 OR legacy(no token)
        if noise=='0.0':
            if re.search(r'noise0\.(01|05|1)',f): continue
        else:
            if f"noise{noise}" not in f: continue
        sd=re.search(r'seed(\d+)',f).group(1)
        if sd in byseed: continue        # keep first per seed -> de-duplicated
        rows=list(csv.DictReader(open(f)))
        byseed[sd]=dict(
            probe=min(float(r['probe_fd_coeff_nmse']) for r in rows),
            output=min(float(r['output_coeff_nmse']) for r in rows),
            pf1=max(float(r['probe_fd_support_f1']) for r in rows),
            of1=max(float(r['output_support_f1']) for r in rows),
            direct=float(next((r.get('direct_train_coeff_nmse') or r.get('direct_coeff_nmse') for r in rows if (r.get('direct_train_coeff_nmse') or r.get('direct_coeff_nmse')) not in (None,'','nan')))))
    return byseed

def hedges_g(a,b):
    d=np.asarray(a)-np.asarray(b); n=len(d)
    if np.std(d,ddof=1)==0: return 0.0
    return abs(np.mean(d)/np.std(d,ddof=1))*(1-3/(4*n-5))

def test(base,probe,logspace=True):
    a=np.array(base,float); b=np.array(probe,float)
    if logspace: a,b=np.log10(a),np.log10(b)
    n=len(a)
    if np.allclose(a,b): return 1.0,0.0
    t,p=stats.ttest_rel(a,b)
    return float(p), hedges_g(a,b)

def bh(ps):
    p=np.array(ps); m=len(p); o=np.argsort(p); r=p[o]
    adj=np.minimum.accumulate((r*m/np.arange(1,m+1))[::-1])[::-1]
    out=np.empty(m); out[o]=np.clip(adj,0,1); return out

H=[]
for s in SYS:
    for nz in NOISE[s]:
        d=per_seed(s,nz)
        if not d: continue
        pr=[v['probe'] for v in d.values()]; ou=[v['output'] for v in d.values()]
        di=[v['direct'] for v in d.values()]; pf=[v['pf1'] for v in d.values()]; of=[v['of1'] for v in d.values()]
        cond={'0.0':'clean','0.01':'1%','0.05':'5%','0.1':'10%'}[nz]
        p,g=test(ou,pr); H.append([s,cond,'Probe vs Output','NMSE',len(d),np.mean(ou)/np.mean(pr),g,p])
        p,g=test(di,pr); H.append([s,cond,'Probe vs Direct SINDy','NMSE',len(d),np.mean(di)/np.mean(pr),g,p])
        p,g=test(pf,of,logspace=False); H.append([s,cond,'Probe vs Output','F1',len(d),np.mean(pf)-np.mean(of),g,p])
ps=[h[7] for h in H]; pf=bh(ps)
cols=['system','condition','comparison','metric','n','advantage','hedges_g','p_raw','p_fdr','sig']
with open('results/stat_significance_corrected.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(cols)
    for h,q in zip(H,pf): w.writerow(h+[q, q<0.05])
nsig=int((pf<0.05).sum())
with open('results/stat_significance_corrected.md','w') as fh:
    fh.write(f"# Corrected significance (de-duplicated n; budget-matched Direct SINDy)\n\n")
    fh.write(f"**{nsig}/{len(H)} significant after Benjamini-Hochberg FDR (alpha=0.05).**\n\n")
    fh.write("| system | condition | comparison | metric | n | advantage | |g| | p_fdr | sig |\n|---|---|---|---|---|---|---|---|---|\n")
    for h,q in zip(H,pf):
        adv=f"{h[5]:.2f}x" if h[3]=='NMSE' else f"+{h[5]:.2f}"
        fh.write(f"| {h[0]} | {h[1]} | {h[2]} | {h[3]} | {h[4]} | {adv} | {h[6]:.2f} | {q:.3f} | {'*' if q<0.05 else ''} |\n")
print(f"{nsig}/{len(H)} significant. Key cells:")
for h,q in zip(H,pf):
    if h[0] in('lorenz','duffing') and h[1]=='clean':
        print(f"  {h[0]:8} {h[2]:22} {h[3]:5} adv={h[5]:.2f} |g|={h[6]:.2f} p_fdr={q:.3f} {'SIG' if q<0.05 else ''}")
print("wrote results/stat_significance_corrected.{csv,md}")
