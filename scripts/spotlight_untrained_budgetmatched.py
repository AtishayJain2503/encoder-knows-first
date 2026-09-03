"""#1c: budget-matched (same 10 training trajectories) probe equation quality,
UNTRAINED (5 seeds) vs TRAINED, clean + 10% noise. The airtight control."""
import sys,os,glob,re,warnings; warnings.filterwarnings('ignore')
import numpy as np, torch
sys.path.insert(0,os.getcwd())
from systems import get_system
from models.mlp_ode import MLPODE
from extraction.sindy_extract import extract_with_probe_finite_diff, try_pysindy
from evaluation.coefficient_error import evaluate_coefficients
S=get_system('lorenz'); d=S.state_dim
t_eval=torch.load('data/lorenz/t_eval.pt',weights_only=True); dt=float(t_eval[1]-t_eval[0])
train=torch.load('data/lorenz/train.pt',weights_only=True); train_trajs=train['trajs'] if isinstance(train,dict) else train
nm=train_trajs.reshape(-1,d).mean(0); ns=train_trajs.reshape(-1,d).std(0).clamp(min=1e-6)
xi_true=S.ground_truth_coefficients(poly_degree=3); names=S.state_names; true_rhs=S.rhs
cks=glob.glob('checkpoints/lorenz/noise_0.0/*step*.pt'); trained=max(cks,key=lambda p:int(re.search(r'step(\d+)',p).group(1)))
def noisy(tr,eta):
    if eta==0: return tr
    sig=tr.reshape(-1,d).std(0); g=torch.Generator().manual_seed(7777); return tr+eta*sig*torch.randn(tr.shape,generator=g)
def run(ck,eta):
    r=extract_with_probe_finite_diff(ck,MLPODE,d,noisy(train_trajs,eta),dt,true_rhs)
    xi,_=try_pysindy(r['X_fd'],r['f_probe_fd'],names,degree=3); m=evaluate_coefficients(xi,xi_true)
    return m['coeff_nmse'],m['support_f1']
print("BUDGET-MATCHED (same 10 training trajectories) probe, Lorenz:")
print(f"{'model':16}{'noise':>7}{'probe_nmse':>12}{'probe_F1':>10}")
n,f=run(trained,0.0); print(f"{'trained':16}{'0%':>7}{n:12.2e}{f:10.3f}")
n,f=run(trained,0.10); print(f"{'trained':16}{'10%':>7}{n:12.2e}{f:10.3f}")
for tag,eta in [('0%',0.0),('10%',0.10)]:
    nl,fl=[],[]
    for seed in range(5):
        torch.manual_seed(4000+seed); um=MLPODE(state_dim=d)
        p=f'checkpoints/_untrained/u{seed}.pt'; os.makedirs('checkpoints/_untrained',exist_ok=True)
        torch.save({'model_state':um.state_dict(),'norm_mean':nm,'norm_std':ns,'step':0},p)
        n,f=run(p,eta); nl.append(n); fl.append(f)
    print(f"{'UNTRAINED(5seed)':16}{tag:>7}{np.mean(nl):12.2e}{np.mean(fl):10.3f}   (F1 range {min(fl):.2f}-{max(fl):.2f})")
print("\nReference committed TRAINED (5-seed, full 50k): probe NMSE 4.1e-4, F1 1.000; budget-Direct 5.0e-4.")
