import glob,csv,re,numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':11,'font.family':'serif','axes.grid':True,'grid.alpha':0.3,
   'savefig.dpi':300,'savefig.bbox':'tight','axes.spines.top':False,'axes.spines.right':False})
SYS={'lorenz':'Lorenz','duffing':'Duffing','van_der_pol':'Van der Pol','sho':'SHO'}
LAY=['l1','l2','l3','out']; LABS=['L1 (shallow)','L2 (middle)','L3 (deep)','Output']
COL=['#08306B','#2171B5','#6BAED6','#D62728']
def rd(p):
    try: return list(csv.DictReader(open(p,encoding='latin-1')))
    except: return []
def agg(s):
    fs=sorted(glob.glob(f"results/ablations/{s}_seed*_layers.csv")); out={l:{'nmse':[],'pr':[]} for l in LAY}
    for f in fs:
        rows=rd(f)
        if not rows: continue
        last=rows[-1]
        for l in LAY:
            try: out[l]['nmse'].append(float(last[f'{l}_nmse']))
            except: pass
            try: out[l]['pr'].append(float(last[f'{l}_pr']))
            except: pass
    return out
data={s:agg(s) for s in SYS}

# FIG 8: per-layer NMSE (a) and participation ratio (b), grouped bars over systems
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11,3.8))
x=np.arange(len(SYS)); w=0.2
for i,l in enumerate(LAY):
    med=[np.median(data[s][l]['nmse']) if data[s][l]['nmse'] else np.nan for s in SYS]
    ax1.bar(x+(i-1.5)*w,med,w,label=LABS[i],color=COL[i],edgecolor='k',lw=.4)
ax1.set_yscale('log'); ax1.set_xticks(x); ax1.set_xticklabels(list(SYS.values()),fontsize=9)
ax1.set_ylabel('Coefficient NMSE (median, 5 seeds)'); ax1.set_title('(a)',fontsize=10.5)
ax1.legend(fontsize=8,ncol=2,framealpha=.9)
for i,l in enumerate(LAY[:3]):
    m=[np.mean(data[s][l]['pr']) if data[s][l]['pr'] else np.nan for s in SYS]
    e=[np.std(data[s][l]['pr']) if data[s][l]['pr'] else 0 for s in SYS]
    ax2.bar(x+(i-1)*w,m,w,yerr=e,label=LABS[i],color=COL[i],edgecolor='k',lw=.4,capsize=2)
ax2.set_xticks(x); ax2.set_xticklabels(list(SYS.values()),fontsize=9)
ax2.set_ylabel('Participation ratio'); ax2.set_title('(b)',fontsize=10.5)
ax2.legend(fontsize=8,framealpha=.9)
fig.tight_layout(); fig.savefig('submission 3/figures/fig8_layer_geometry.pdf',bbox_inches='tight'); fig.savefig('submission 3/figures/fig8_layer_geometry.png',bbox_inches='tight'); plt.close(fig)

# FIG 9: PR vs NMSE scatter across (system,layer) at convergence
fig,ax=plt.subplots(figsize=(5.6,4.0))
mk={'lorenz':'o','duffing':'s','van_der_pol':'^','sho':'D'}
for s in SYS:
    for i,l in enumerate(['l1','l2','l3']):
        if data[s][l]['pr'] and data[s][l]['nmse']:
            ax.scatter(np.mean(data[s][l]['pr']),np.median(data[s][l]['nmse']),
                       s=70,marker=mk[s],color=COL[i],edgecolor='k',lw=.5)
ax.set_yscale('log'); ax.set_xlabel('Participation ratio (per layer)')
ax.set_ylabel('Coefficient NMSE')
from matplotlib.lines import Line2D
leg1=[Line2D([0],[0],marker=mk[s],color='w',markerfacecolor='grey',markeredgecolor='k',markersize=8,label=SYS[s]) for s in SYS]
leg2=[Line2D([0],[0],marker='o',color='w',markerfacecolor=COL[i],markersize=8,label=LABS[i]) for i in range(3)]
ax.legend(handles=leg1+leg2,fontsize=7.5,ncol=2,framealpha=.9)
fig.tight_layout(); fig.savefig('submission 3/figures/fig9_pr_nmse.pdf',bbox_inches='tight'); fig.savefig('submission 3/figures/fig9_pr_nmse.png',bbox_inches='tight'); plt.close(fig)

# FIG 10: probe source over training (Lorenz)
rows=rd("results/ablations/lorenz_probe_source_ablation_wd0.1_seed0.csv")
st=[int(r['step']) for r in rows]
fig,ax=plt.subplots(figsize=(6.0,3.7))
for key,lab,c in [('oracle_probe_nmse','Oracle (upper bound)','#7F7F7F'),
                  ('spline_probe_nmse','Spline probe','#E6550D'),
                  ('fd_probe_nmse','FD probe (ours, deployable)','#08306B'),
                  ('model_out_nmse','Network output','#D62728')]:
    y=[float(r[key]) for r in rows]; ax.plot(st,y,'o-',color=c,label=lab,ms=4)
ax.set_yscale('log'); ax.set_xlabel('Training step'); ax.set_ylabel('Coefficient NMSE (log)')
ax.axvspan(45000,50000,color='#FDE0DC',alpha=.5); 
ax.annotate('spline collapses',xy=(49999,1.4),xytext=(30000,0.3),fontsize=8.5,arrowprops=dict(arrowstyle='->',lw=.8))
ax.legend(fontsize=8,framealpha=.9,loc='lower left')
fig.tight_layout(); fig.savefig('submission 3/figures/fig10_probe_source.pdf',bbox_inches='tight'); fig.savefig('submission 3/figures/fig10_probe_source.png',bbox_inches='tight'); plt.close(fig)
print("wrote fig8_layer_geometry, fig9_pr_nmse, fig10_probe_source")
