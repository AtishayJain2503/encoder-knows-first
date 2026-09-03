import sys, os, time, warnings; warnings.filterwarnings('ignore')
import torch, numpy as np
import torch.nn.functional as F
from torchdiffeq import odeint, odeint_adjoint
sys.path.insert(0, os.getcwd())
from systems import get_system
from models.mlp_ode import MLPODE
import pysindy as ps

torch.manual_seed(0); np.random.seed(0)
FULL_STEPS = 50000

def time_training(name, batched, K):
    system = get_system(name); d = system.state_dim
    ics, trajs = system.generate_dataset(10, seed=0)          # 10 training trajectories
    t_eval = system.t_eval; dt = float(t_eval[1]-t_eval[0])
    model = MLPODE(d, 64, 3)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    ss = dt
    if batched:
        bt=15; bs=32; n_times=trajs.shape[1]
        bt=min(bt,n_times); batch_t=(t_eval[:bt]-t_eval[0])
        def step():
            ti=torch.randint(0,10,(bs,)); si=torch.randint(0,max(1,n_times-bt),(bs,))
            y0=torch.stack([trajs[ti[i],si[i]] for i in range(bs)])
            yt=torch.stack([trajs[ti[i],si[i]:si[i]+bt] for i in range(bs)]).transpose(0,1)
            pred=odeint(model,y0,batch_t,method='rk4',options={'step_size':ss})
            return F.mse_loss(pred,yt)
    else:
        x0=trajs[:,0]; xt=trajs.transpose(0,1)
        def step():
            pred=odeint_adjoint(model,x0,t_eval,method='rk4',options={'step_size':ss})
            return F.mse_loss(pred,xt)
    for _ in range(10):  # warmup
        opt.zero_grad(); step().backward(); opt.step()
    t0=time.perf_counter()
    for _ in range(K):
        opt.zero_grad(); loss=step(); loss.backward(); opt.step()
    dt_per=(time.perf_counter()-t0)/K
    return model, system, trajs, dt_per

def time_extraction(model, system, trajs):
    d=system.state_dim; dt=float(system.t_eval[1]-system.t_eval[0])
    grid=system.generate_state_grid(400) if hasattr(system,'generate_state_grid') else trajs.reshape(-1,d)[:400]
    grid=grid.float()
    t0=time.perf_counter()
    with torch.no_grad():
        phi=model.net[:4](grid).numpy()                        # penultimate Tanh activations
        ydot=model.net(grid).numpy()                           # target (timing-equivalent to FD)
    W=np.linalg.solve(phi.T@phi+1e-3*np.eye(phi.shape[1]), phi.T@ydot)
    probe_field=phi@W
    m=ps.SINDy(optimizer=ps.STLSQ(threshold=0.1,alpha=1e-5), feature_library=ps.PolynomialLibrary(degree=3))
    m.fit(grid.numpy(), t=dt, x_dot=probe_field)
    return time.perf_counter()-t0

def time_direct(system, trajs, ensemble=False, nbags=20):
    d=system.state_dim; dt=float(system.t_eval[1]-system.t_eval[0])
    X=trajs[:,1:-1,:].reshape(-1,d).numpy()
    Xdot=((trajs[:,2:,:]-trajs[:,:-2,:])/(2*dt)).reshape(-1,d).numpy()
    t0=time.perf_counter()
    if not ensemble:
        m=ps.SINDy(optimizer=ps.STLSQ(threshold=0.1,alpha=1e-5), feature_library=ps.PolynomialLibrary(degree=3))
        m.fit(X, t=dt, x_dot=Xdot)
    else:
        n=X.shape[0]
        for _ in range(nbags):
            idx=np.random.choice(n,int(0.8*n),replace=True)
            m=ps.SINDy(optimizer=ps.STLSQ(threshold=0.1,alpha=1e-5), feature_library=ps.PolynomialLibrary(degree=3))
            m.fit(X[idx], t=dt, x_dot=Xdot[idx])
    return time.perf_counter()-t0

print(f"{'system':10}{'NODE/step(s)':>14}{'NODE 50k(min)':>15}{'Probe+SINDy(s)':>16}{'DirectSINDy(s)':>16}{'E-SINDy(s)':>12}")
for name,batched,K in [('lorenz',True,300),('duffing',False,150)]:
    model,system,trajs,perstep=time_training(name,batched,K)
    ext=time_extraction(model,system,trajs)
    dr=time_direct(system,trajs,ensemble=False)
    es=time_direct(system,trajs,ensemble=True,nbags=20)
    print(f"{name:10}{perstep:14.4f}{perstep*FULL_STEPS/60:15.1f}{ext:16.3f}{dr:16.4f}{es:12.3f}")
