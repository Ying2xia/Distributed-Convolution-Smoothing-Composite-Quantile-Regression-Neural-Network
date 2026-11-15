"""Worker-side Poisson sampling and exact gradient-corrected optimization.

This module emulates the submitted communication protocol in one process.
It records payload sizes; measured timings do not include real network latency.
"""
import time
import numpy as np
from baselines import fit_cscqrnn
from optimization import SolverConfig,objective_functions,optimize,as_numpy,like,synchronize


def take(X,indices):
    if hasattr(X,'detach'):
        import torch
        indices=torch.as_tensor(indices,device=X.device)
    return X[indices]


def concatenate(parts):
    if hasattr(parts[0],'detach'):
        import torch
        return torch.cat(parts,dim=0)
    return np.concatenate(parts,axis=0)


class Worker:
    def __init__(self,model,X,y):
        if len(y)<1 or len(X)!=len(y):
            raise ValueError('Workers must have nonempty, matching X and y')
        self.model,self.X,self.y,self.N_k=model,X,y,len(y)

    def gradient(self,theta):
        # Workers communicate unregularized gradients; the penalty is added once.
        return self.model.gradient(theta,self.X,self.y,include_penalty=False)

    def sample_pilot(self,ratio,rng):
        mask=rng.random(self.N_k)<ratio
        return take(self.X,mask),take(self.y,mask)


def agg_grad(workers,theta):
    if not workers:
        raise ValueError('At least one worker is required')
    total=sum(w.N_k for w in workers)
    return sum((w.N_k/total)*w.gradient(theta) for w in workers)


def surrogate_step(model,Xp,yp,theta,gN,*,config=None,return_info=False):
    gP=model.gradient(theta,Xp,yp,include_penalty=False)
    correction=gP-gN
    updated,info=optimize(objective_functions(model,Xp,yp,correction),theta,config)
    info['linear_correction_norm']=float(np.linalg.norm(as_numpy(correction)))
    info['global_unpenalized_gradient_norm']=float(np.linalg.norm(as_numpy(gN)))
    return (updated,info) if return_info else updated


class Master:
    def __init__(self,model,pilot_ratio=.05,T=1,seed=0,config=None):
        if not 0<pilot_ratio<=1 or T<1:
            raise ValueError('Invalid pilot ratio or communication rounds')
        self.model,self.pilot_ratio,self.T,self.seed=model,pilot_ratio,int(T),int(seed)
        self.config=config or SolverConfig()
        self.theta_=None
        self.diagnostics_={}

    def _sample_pilot(self,workers):
        children=np.random.SeedSequence([self.seed,100003]).spawn(len(workers))
        parts=[w.sample_pilot(self.pilot_ratio,np.random.default_rng(s)) for w,s in zip(workers,children)]
        if sum(len(y) for _,y in parts)==0:
            raise ValueError('Empty Poisson pilot; recorded as a failed replication, without fixed-size replacement')
        return concatenate([x for x,_ in parts]),concatenate([y for _,y in parts])

    def fit(self,workers,X_all=None,y_all=None,theta0=None):
        # X_all/y_all are accepted for old call compatibility, never used to sample.
        if not workers or any(w.model is not self.model for w in workers):
            raise ValueError('All workers must use the master model')
        if theta0 is None: theta0=self.model.init_theta(self.seed)
        synchronize(theta0); total_start=time.perf_counter()
        Xp,yp=self._sample_pilot(workers)
        synchronize(theta0); sample_time=time.perf_counter()-total_start
        start=time.perf_counter()
        theta,pilot_info=fit_cscqrnn(self.model,Xp,yp,theta0,config=self.config,return_info=True)
        synchronize(theta); pilot_time=time.perf_counter()-start
        gradient_time=0.; solve_time=0.; rounds=[]
        for _ in range(self.T):
            start=time.perf_counter(); gN=agg_grad(workers,theta)
            synchronize(theta); gradient_time+=time.perf_counter()-start
            start=time.perf_counter()
            theta,info=surrogate_step(self.model,Xp,yp,theta,gN,config=self.config,return_info=True)
            synchronize(theta); solve_time+=time.perf_counter()-start
            rounds.append(info)
        self.theta_=theta
        itemsize=as_numpy(theta).dtype.itemsize
        pilot_bytes=len(yp)*(self.model.p+1)*itemsize
        gradient_bytes=self.T*len(workers)*self.model.d*itemsize
        self.diagnostics_={'communication_mode':'single_process_emulation','network_seconds':None,
             'pilot_size':len(yp),'pilot_expected_size':self.pilot_ratio*sum(w.N_k for w in workers),
             'worker_count':len(workers),'gradient_rounds':self.T,'pilot_transfer_rounds':1,
             'pilot_bytes':pilot_bytes,'gradient_bytes':gradient_bytes,'broadcast_bytes':gradient_bytes,
             'total_payload_bytes':pilot_bytes+2*gradient_bytes,
             'pilot_sampling_seconds':sample_time,'pilot_fit_seconds':pilot_time,
             'gradient_aggregation_seconds':gradient_time,'surrogate_solve_seconds':solve_time,
             'total_seconds':time.perf_counter()-total_start,
             'pilot_optimization':pilot_info,'round_optimization':rounds}
        return self

    def predict(self,X):
        if self.theta_ is None: raise RuntimeError('Call fit first')
        return self.model.quantile_predictions(X,self.theta_)


def make_workers(model,X,y,K_w,strategy='sorted',seed=0):
    if not 1<=K_w<=len(y): raise ValueError('Worker count must be between 1 and N')
    if strategy=='random': perm=np.random.default_rng(seed).permutation(len(y))
    elif strategy=='sorted': perm=np.argsort(as_numpy(X[:,0]),kind='stable')
    elif strategy=='sum_sorted': perm=np.argsort(as_numpy(X).sum(axis=1),kind='stable')
    else: raise ValueError(strategy)
    return [Worker(model,take(X,idx),take(y,idx)) for idx in np.array_split(perm,K_w)]


if __name__=='__main__':
    from distributed_transport import main
    main(default_backend='numpy')
