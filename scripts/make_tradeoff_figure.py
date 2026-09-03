import csv,numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':11,'font.family':'serif','axes.grid':True,'grid.alpha':0.3,
   'savefig.dpi':300,'savefig.bbox':'tight','axes.spines.top':False,'axes.spines.right':False})
SEC_PER_STEP=0.007  # measured, Lorenz batched
f="final_results_csvs/lorenz_wd0.1_seed0_noise0.1_control_fd.csv"
rows=sorted([r for r in csv.DictReader(open(f))],key=lambda r:int(r['step']))
step=np.array([int(r['step']) for r in rows])
probe=np.array([float(r['probe_fd_coeff_nmse']) for r in rows]); probef1=np.array([float(r['probe_fd_support_f1']) for r in rows])
out=np.array([float(r['output_coeff_nmse']) for r in rows]);   outf1=np.array([float(r['output_support_f1']) for r in rows])
dtr=float(rows[0]['direct_train_coeff_nmse']); dtrf1=float(rows[0]['direct_train_support_f1'])
ES_NMSE, ES_F1 = 0.0031, 0.667   # Ensemble-SINDy @10% noise (research log)
hstop=27500  # H-tilde stop (~55% of 50k)
def topaxis(ax):
    a2=ax.twiny(); a2.set_xlim(ax.get_xlim()); 
    ticks=[0,10000,20000,30000,40000,50000]; a2.set_xticks(ticks)
    a2.set_xticklabels([f"{t*SEC_PER_STEP:.0f}s" for t in ticks],fontsize=8); a2.set_xlabel("wall-clock (Lorenz, batched)",fontsize=9); a2.grid(False)

fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11,4.0))
# Panel a: coefficient NMSE
ax1.plot(step,probe,'o-',color='#08306B',label='Hidden probe (ours)',ms=4)
ax1.plot(step,out,'s-',color='#D62728',label='Network output',ms=4)
ax1.axhline(dtr,ls='--',color='#7570B3',label='Direct SINDy (budget, instant)')
ax1.axhline(ES_NMSE,ls=':',color='#2CA02C',label='Ensemble-SINDy (instant)')
ax1.axvline(hstop,color='goldenrod',lw=1.2); ax1.text(hstop+700,ax1.get_ylim()[1]*0.5 if False else 2e-2,r'$\widetilde{H}$ stop',color='goldenrod',fontsize=9,rotation=90,va='top')
ax1.set_yscale('log'); ax1.set_xlabel('Training step'); ax1.set_ylabel('Coefficient NMSE (log)')
ax1.set_title('(a)',fontsize=10.5); ax1.legend(fontsize=8,loc='upper right',framealpha=.9); topaxis(ax1)
# Panel b: support F1
ax2.plot(step,probef1,'o-',color='#08306B',label='Hidden probe (ours)',ms=4)
ax2.plot(step,outf1,'s-',color='#D62728',label='Network output',ms=4)
ax2.axhline(dtrf1,ls='--',color='#7570B3',label='Direct SINDy (budget)')
ax2.axhline(ES_F1,ls=':',color='#2CA02C',label='Ensemble-SINDy')
ax2.axvline(hstop,color='goldenrod',lw=1.2)
ax2.set_xlabel('Training step'); ax2.set_ylabel('Support $F_1$'); ax2.set_ylim(0.6,1.02)
ax2.set_title('(b)',fontsize=10.5); ax2.legend(fontsize=8,loc='lower right',framealpha=.9); topaxis(ax2)
fig.tight_layout(); fig.savefig('submission 3/figures/fig13_accuracy_time.pdf',bbox_inches='tight'); fig.savefig('submission 3/figures/fig13_accuracy_time.png',bbox_inches='tight')
print("wrote fig13; probe final NMSE %.2e F1 %.2f | output %.2e/%.2f | direct %.2e/%.2f | ES %.4f/%.2f"%(
    probe[-1],probef1[-1],out[-1],outf1[-1],dtr,dtrf1,ES_NMSE,ES_F1))
