import glob, csv, math, re
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':11,'font.family':'serif','axes.grid':True,'grid.alpha':0.3,
                     'savefig.dpi':300,'savefig.bbox':'tight','axes.spines.top':False,'axes.spines.right':False})
D=64.0
SYS={'lorenz':dict(state=3,terms=7,c='#08306B',lab='Lorenz'),
     'duffing':dict(state=2,terms=4,c='#1F78B4',lab='Duffing'),
     'van_der_pol':dict(state=2,terms=4,c='#6BAED6',lab='Van der Pol'),
     'sho':dict(state=2,terms=2,c='#9ECAE1',lab='SHO')}
def load(sys):
    byseed={}
    for f in sorted(glob.glob(f"final_results_csvs/{sys}_wd0.1_seed*_extraction.csv")):
        if re.search(r'noise0\.(01|05|1)',f): continue
        sd=re.search(r'seed(\d+)',f).group(1)
        if sd in byseed: continue
        rows=[]
        for r in csv.DictReader(open(f)):
            try: rows.append((int(r['step']),float(r['h_tilde']),float(r['probe_coeff_nmse']),float(r['probe_r2'])))
            except: pass
        if rows: byseed[sd]=sorted(rows)
    return byseed
data={s:load(s) for s in SYS}

# FIG A: effective rank at plateau vs state dim and term count
fig,ax=plt.subplots(figsize=(6.2,3.6))
names=list(SYS); x=np.arange(len(names)); w=0.26
Rp=[]; 
for s in names:
    plats=[D**np.mean([r[1] for r in sorted(rs)[-3:]]) for rs in data[s].values() if len(rs)>=3]
    Rp.append((np.mean(plats),np.std(plats)))
ax.bar(x-w,[SYS[s]['state'] for s in names],w,label='State dimension',color='#BDBDBD',edgecolor='k',lw=.6)
ax.bar(x,[m for m,_ in Rp],w,yerr=[e for _,e in Rp],label='Effective rank $e^{H}$ (plateau)',color='#1F78B4',edgecolor='#08306B',lw=.8,capsize=3)
ax.bar(x+w,[SYS[s]['terms'] for s in names],w,label='# SINDy terms',color='#FB9A99',edgecolor='#67000D',lw=.6)
ax.set_xticks(x); ax.set_xticklabels([SYS[s]['lab'] for s in names]); ax.set_ylabel('Dimension / rank')
ax.legend(fontsize=8.5,framealpha=.9)
fig.savefig('submission 3/figures/fig5_compression.pdf',bbox_inches='tight'); fig.savefig('submission 3/figures/fig5_compression.png',bbox_inches='tight'); plt.close(fig)

# FIG B: H~ vs log NMSE scatter, per system, with r annotated
fig,ax=plt.subplots(figsize=(6.2,3.8))
for s in names:
    pts=[(r[1],math.log10(r[2])) for rs in data[s].values() for r in rs if r[2]>0]
    if len(pts)<4: continue
    h,y=zip(*pts); r=np.corrcoef(h,y)[0,1]
    ax.scatter(h,y,s=22,color=SYS[s]['c'],alpha=.8,edgecolor='none',label=f"{SYS[s]['lab']} ($r$={r:+.2f})")
    if abs(r)>0.4:
        m,b=np.polyfit(h,y,1); xs=np.array([min(h),max(h)]); ax.plot(xs,m*xs+b,color=SYS[s]['c'],lw=1.2,alpha=.7)
ax.set_xlabel(r'Spectral entropy $\widetilde{H}$ (lower = more compressed)'); ax.set_ylabel(r'$\log_{10}$ probe coeff. NMSE')
ax.legend(fontsize=8.5,framealpha=.9,loc='lower right')
fig.savefig('submission 3/figures/fig6_correlation.pdf',bbox_inches='tight'); fig.savefig('submission 3/figures/fig6_correlation.png',bbox_inches='tight'); plt.close(fig)

# FIG C: Lorenz equation crystallization: probe NMSE + eff rank over training
fig,ax=plt.subplots(figsize=(6.2,3.6))
rs=sorted(next(iter(data['lorenz'].values())))
st=[r[0] for r in rs]; nm=[r[2] for r in rs]; er=[D**r[1] for r in rs]
ax.plot(st,nm,'o-',color='#08306B',label='Probe coeff. NMSE'); ax.set_yscale('log')
ax.set_xlabel('Training step'); ax.set_ylabel('Probe coeff. NMSE (log)',color='#08306B')
ax2=ax.twinx(); ax2.plot(st,er,'s--',color='#E6550D',label='Effective rank $e^{H}$',alpha=.8)
ax2.set_ylabel('Effective rank',color='#E6550D'); ax2.grid(False)
ax.axvspan(5000,12000,color='#FFF3CD',alpha=.6,zorder=0)
ax.annotate('spurious terms pruned',xy=(8000,nm[1]),xytext=(14000,nm[0]*3),fontsize=8.5,
            arrowprops=dict(arrowstyle='->',color='k',lw=.8))
ax.annotate('late-stage\ndegradation',xy=(st[-1],nm[-1]),xytext=(38000,nm[-1]*4),fontsize=8.5,
            arrowprops=dict(arrowstyle='->',color='k',lw=.8))
fig.savefig('submission 3/figures/fig7_crystallization.pdf',bbox_inches='tight'); fig.savefig('submission 3/figures/fig7_crystallization.png',bbox_inches='tight'); plt.close(fig)
print("wrote figA_compression, figB_correlation, figC_crystallization")
