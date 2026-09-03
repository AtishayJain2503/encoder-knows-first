"""#1 Untrained/random-init control + label-shuffled selectivity.
Decisive test: is the linear decodability + low effective rank a property of TRAINING,
or an architectural prior of a tanh MLP on a low-D state manifold?
Metrics per (system, seed): probe R^2 (FD targets, penultimate & shallow hooks),
label-shuffled selectivity (R2_real - R2_shuffled), effective rank = 64^H~ of activations."""
import sys, os, warnings; warnings.filterwarnings('ignore')
import numpy as np, torch
sys.path.insert(0, os.getcwd())
from systems import get_system
from models.mlp_ode import MLPODE

def ridge(Phi, Y, lam=1e-3):
    A = Phi.T@Phi + lam*np.eye(Phi.shape[1])
    return np.linalg.solve(A, Phi.T@Y)
def r2(pred, Y):
    ss_res = ((pred-Y)**2).sum(); ss_tot = ((Y-Y.mean(0))**2).sum()
    return float(1 - ss_res/ss_tot)
def erank(Phi):
    C = np.cov(Phi.T); w = np.linalg.eigvalsh(C); w = np.clip(w,1e-12,None); p = w/w.sum()
    H = -(p*np.log(p)).sum(); return float(np.exp(H))   # raw effective rank
def hidden(model, Xn, upto):
    with torch.no_grad(): return model.net[:upto](torch.tensor(Xn,dtype=torch.float32)).numpy()

print(f"{'system':9}{'seed':>5}{'R2_pen':>9}{'R2_shuf':>9}{'select':>9}{'R2_shal':>9}{'erank_pen':>11}{'erank_shal':>12}")
agg={}
for sysname in ['lorenz','duffing']:
    S=get_system(sysname); d=S.state_dim; t=S.t_eval; dt=float(t[1]-t[0])
    try: grid=S.generate_state_grid(400).float().numpy()
    except Exception: grid=None
    rows=[]
    for seed in range(5):
        torch.manual_seed(1234+seed); np.random.seed(1234+seed)
        ics,trajs=S.generate_dataset(10,seed=seed); trajs=trajs.float().numpy()
        X=trajs[:,1:-1,:].reshape(-1,d); F=((trajs[:,2:,:]-trajs[:,:-2,:])/(2*dt)).reshape(-1,d)
        mean=X.mean(0); std=X.std(0)+1e-6; Xn=(X-mean)/std
        model=MLPODE(d,64,3)                         # UNTRAINED random init
        Phi_pen=hidden(model,Xn,4); Phi_shal=hidden(model,Xn,2)
        W=ridge(Phi_pen,F); R2=r2(Phi_pen@W,F)
        Fsh=F[np.random.permutation(len(F))]; Wsh=ridge(Phi_pen,Fsh); R2sh=r2(Phi_pen@Wsh,Fsh)
        Wsl=ridge(Phi_shal,F); R2sl=r2(Phi_shal@Wsl,F)
        gr = grid if grid is not None else X[:400]
        gn=(gr-mean)/std
        er_pen=erank(hidden(model,gn,4)); er_sh=erank(hidden(model,gn,2))
        rows.append((R2,R2sh,R2-R2sh,R2sl,er_pen,er_sh))
        print(f"{sysname:9}{seed:>5}{R2:9.3f}{R2sh:9.3f}{R2-R2sh:9.3f}{R2sl:9.3f}{er_pen:11.2f}{er_sh:12.2f}")
    a=np.array(rows); agg[sysname]=a.mean(0)
print("\n=== UNTRAINED means (5 seeds) ===")
print(f"{'system':9}{'R2_pen':>9}{'select':>9}{'erank_pen':>11}{'erank_shal':>12}")
for s,m in agg.items(): print(f"{s:9}{m[0]:9.3f}{m[2]:9.3f}{m[4]:11.2f}{m[5]:12.2f}")
print("\nCompare to TRAINED (committed CSVs): Lorenz probe good-fit R2~0.99, F1=1.0, erank_plateau~3.4;")
print("Duffing erank~3.8. If UNTRAINED R2/erank ~ trained -> decodability+low-rank are architectural priors (honest reframe).")
