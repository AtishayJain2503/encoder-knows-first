import csv,glob,numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':11,'font.family':'serif','axes.grid':True,'grid.alpha':0.3,
   'savefig.dpi':300,'savefig.bbox':'tight','axes.spines.top':False,'axes.spines.right':False})
SYS={'lorenz':('Lorenz','#08306B'),'duffing':('Duffing','#1F78B4'),
     'van_der_pol':('Van der Pol','#6BAED6'),'sho':('SHO','#D62728')}
def rows(s):
    fs=[f for f in glob.glob(f"final_results_csvs/{s}_wd0.1_seed0*extraction.csv") if ('noise0.0' in f) or ('noise' not in f)]
    return sorted([(int(r['step']),float(r['probe_r2'])) for r in csv.DictReader(open(fs[0]))]) if fs else []

# FIG 11: time-to-equation (probe R2 vs training step, all systems)
fig,ax=plt.subplots(figsize=(6.2,3.8))
for s,(lab,c) in SYS.items():
    rs=rows(s)
    if not rs: continue
    st=[r[0]/1000 for r in rs]; r2=[r[1] for r in rs]
    ax.plot(st,r2,'o-',color=c,label=lab,ms=4)
ax.axvspan(5,12,color='#FFF3CD',alpha=.6,zorder=0)
ax.axhline(0.99,ls='--',color='grey',lw=.8)
ax.annotate('usable by 10--20%\nof training',xy=(10,0.99),xytext=(20,0.90),fontsize=9,
            arrowprops=dict(arrowstyle='->',lw=.8))
ax.set_xlabel('Training step ($\\times10^3$)'); ax.set_ylabel('Probe derivative $R^2$')
ax.set_ylim(0.80,1.005)
ax.legend(fontsize=8.5,loc='lower right',framealpha=.9)
fig.tight_layout(); fig.savefig('submission 3/figures/fig11_time_to_equation.pdf',bbox_inches='tight'); fig.savefig('submission 3/figures/fig11_time_to_equation.png',bbox_inches='tight')
plt.close(fig)

# FIG 12: wall-clock latency (log bars) — measured this session
fig,ax=plt.subplots(figsize=(6.2,3.6))
labels=['Neural ODE\ntraining (50k)','Probe+SINDy\nextraction','Direct\nSINDy','Ensemble\nSINDy']
lorenz=[5.9*60, 0.033, 0.0037, 0.064]        # seconds
duffing=[84.8*60, 0.003, 0.0018, 0.037]
x=np.arange(len(labels)); w=0.38
ax.bar(x-w/2,lorenz,w,label='Lorenz (batched)',color='#08306B')
ax.bar(x+w/2,duffing,w,label='Duffing (full-traj.)',color='#1F78B4')
ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(labels,fontsize=8.5)
ax.set_ylabel('Wall-clock time (s, log)')
ax.legend(fontsize=9,framealpha=.9)
for xi,(a,b) in enumerate(zip(lorenz,duffing)):
    ax.text(xi-w/2, a*1.3, f'{a:.0f}s' if a>1 else f'{a*1000:.0f}ms', ha='center',fontsize=7)
fig.tight_layout(); fig.savefig('submission 3/figures/fig12_latency.pdf',bbox_inches='tight'); fig.savefig('submission 3/figures/fig12_latency.png',bbox_inches='tight')
plt.close(fig)
print("wrote fig11_time_to_equation, fig12_latency")
