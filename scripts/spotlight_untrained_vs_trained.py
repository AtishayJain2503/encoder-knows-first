"""#1b: what does TRAINING buy? Untrained vs trained probe EQUATION quality
(SINDy coeff-NMSE + support-F1), clean and at 10% noise, via the repo's exact evaluation."""
import sys,os,glob,re,warnings; warnings.filterwarnings('ignore')
import numpy as np, torch
sys.path.insert(0,os.getcwd())
from systems import get_system
from models.mlp_ode import MLPODE
from extraction.sindy_extract import extract_with_probe_finite_diff, try_pysindy
from evaluation.coefficient_error import evaluate_coefficients

sysname='lorenz'; S=get_system(sysname); d=S.state_dim
t_eval=torch.load('data/lorenz/t_eval.pt',weights_only=True); dt=float(t_eval[1]-t_eval[0])
eval_trajs=torch.load('data/lorenz/eval.pt',weights_only=True)
eval_trajs=eval_trajs['trajs'] if isinstance(eval_trajs,dict) else eval_trajs
train=torch.load('data/lorenz/train.pt',weights_only=True); train_trajs=train['trajs'] if isinstance(train,dict) else train
xi_true=S.ground_truth_coefficients(poly_degree=3)
names=S.state_names; true_rhs=S.rhs

# final trained checkpoint (highest step)
cks=glob.glob('checkpoints/lorenz/noise_0.0/*step*.pt')
trained=max(cks,key=lambda p:int(re.search(r'step(\d+)',p).group(1)))
# build & save an UNTRAINED checkpoint with train-data norm stats
nm=train_trajs.reshape(-1,d).mean(0); ns=train_trajs.reshape(-1,d).std(0).clamp(min=1e-6)
um=MLPODE(state_dim=d); torch.manual_seed(1234)
for p in um.parameters(): pass  # keep default random init
os.makedirs('checkpoints/_untrained',exist_ok=True)
torch.save({'model_state':um.state_dict(),'norm_mean':nm,'norm_std':ns,'step':0},'checkpoints/_untrained/lorenz_untrained.pt')

def noisy(trajs,eta):
    if eta==0: return trajs
    sig=trajs.reshape(-1,d).std(0)
    g=torch.Generator().manual_seed(7777); 
    return trajs+eta*sig*torch.randn(trajs.shape,generator=g)

print(f"final trained ckpt: {os.path.basename(trained)}")
print(f"\n{'model':10}{'noise':>7}{'probe_nmse':>12}{'probe_F1':>10}{'output_nmse':>13}{'output_F1':>11}")
for label,ck in [('trained',trained),('UNTRAINED','checkpoints/_untrained/lorenz_untrained.pt')]:
    for eta in [0.0,0.10]:
        ev=noisy(eval_trajs,eta)
        r=extract_with_probe_finite_diff(ck,MLPODE,d,ev,dt,true_rhs)
        xi_pr,_=try_pysindy(r['X_fd'],r['f_probe_fd'],names,degree=3)
        xi_ou,_=try_pysindy(r['X_fd'],r['f_output_fd'],names,degree=3)
        mp=evaluate_coefficients(xi_pr,xi_true); mo=evaluate_coefficients(xi_ou,xi_true)
        print(f"{label:10}{eta:7.0%}{mp['coeff_nmse']:12.2e}{mp['support_f1']:10.3f}{mo['coeff_nmse']:13.2e}{mo['support_f1']:11.3f}")
print("\nInterpretation: if UNTRAINED probe F1/NMSE (esp. under noise) is MUCH worse than trained,")
print("then TRAINING buys the correct sparse EQUATION + noise-robustness, even though raw")
print("decodability (R^2) and low effective rank are architectural priors (see #1).")
