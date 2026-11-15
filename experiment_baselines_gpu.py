"""Centralized K=3,5 and single-quantile benchmarks on identical seeded data."""
import argparse
from dataclasses import asdict
import json
import numpy as np
from tqdm.auto import tqdm
from dgp import GEN
from optimization import SolverConfig
from experiment_gpu import build_model,model_arrays,fit_and_evaluate
from experiment_utils import (evaluate_quantiles,composite_mae,composite_rmse,atomic_json,write_csv,
    start_run,summarize,record_metrics,record_convergence,result_status,add_solver_arguments,solver_from_args)


def run_one_rep(scenario,dist,N,N_test,J,h,lam,seed,config=None,backend='torch'):
    gen,p=GEN[scenario]; cfg=config or SolverConfig()
    X,y,_=gen(N,np.array([.5]),dist,np.random.default_rng(seed))
    Xt,yt,_=gen(N_test,np.array([.5]),dist,np.random.default_rng(seed+1_000_000))
    specs=[('k'+str(K),K,None,'gaussian') for K in (3,5)]
    specs += [(label+'_'+str(t).replace('.',''),1,[t],kernel) for t in (.1,.5,.9) for label,kernel in [('cs','gaussian'),('qrnn','huber')]]
    row={}; details={}
    for label,K,levels,kernel in specs:
        model=build_model(p,J,K,h,lam,backend,levels,kernel)
        Xd,yd,Xtd,ytd=model_arrays(model,X,y,Xt,yt)
        _,_,Q=gen(N_test,np.asarray(levels) if levels is not None else np.arange(1,K+1)/(K+1),dist,np.random.default_rng(seed+1_000_000))
        try:
            metrics,t,diag=fit_and_evaluate(model,Xd,yd,Xtd,ytd,Q,model.init_theta(seed+2_000_000),cfg)
            record_metrics(row,label,metrics); row['t_'+label]=t
            record_convergence(row,label,diag['converged']); details[label]=diag
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
            row['status_'+label]='failed'; details[label]={'error':repr(exc)}
    row['status']=result_status(row)
    return {'row':row,'diagnostics':details}


def run_all(scenarios=None,dists=None,n_reps=1000,N=200000,N_test=2000,J=10,h=.1,lam=.01,
            out_dir='results',config=None,backend='torch',seed=0,resume=False):
    cfg=config or SolverConfig(); scenarios=scenarios or list(GEN); dists=dists or ['N01','t3','chi2_2']
    if min(n_reps,N,N_test)<1: raise ValueError('Sample sizes and reps must be positive')
    settings=dict(scenarios=scenarios,dists=dists,n_reps=n_reps,N=N,N_test=N_test,J=J,h=h,lam=lam,backend=backend,seed=seed,solver=asdict(cfg))
    out=start_run(out_dir,'experiment_baselines_gpu',settings,resume)
    all_rows=[]
    for sc in scenarios:
        rows=[]
        for dist in dists:
            for rep in tqdm(range(n_reps),desc=f'{sc} {dist} baselines'):
                path=out/'records'/('baselines_'+backend)/sc/f'{dist}_seed{seed+rep}.json'
                if path.exists() and resume: record=json.loads(path.read_text())
                else:
                    record=run_one_rep(sc,dist,N,N_test,J,h,lam,seed+rep,cfg,backend)
                    atomic_json(path,record)
                rows.append({'scenario':sc,'dist':dist,'rep':rep+1,'seed':seed+rep,**record['row']})
            write_csv(out/(sc+'_baselines.csv'),rows)
            write_csv(out/(sc+'_baselines_summary.csv'),summarize(rows))
        all_rows.extend(rows)
    print(f'Saved {len(all_rows)} baseline rows; failures: {sum(r["status"]=="partial_failure" for r in all_rows)}; nonconverged: {sum(r["status"]=="not_converged" for r in all_rows)}')
    return all_rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenario',choices=list(GEN)); p.add_argument('--dist',choices=['N01','t3','chi2_2'])
    p.add_argument('--reps',type=int,default=1000); p.add_argument('--N',type=int,default=200000)
    p.add_argument('--N_test',type=int,default=2000); p.add_argument('--J',type=int,default=10)
    p.add_argument('--h',type=float,default=.1); p.add_argument('--lam',type=float,default=.01)
    p.add_argument('--backend',choices=['numpy','torch'],default='torch'); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--out',default='results'); p.add_argument('--resume',action='store_true'); add_solver_arguments(p)
    a=p.parse_args()
    run_all([a.scenario] if a.scenario else None,[a.dist] if a.dist else None,a.reps,a.N,a.N_test,a.J,a.h,a.lam,a.out,solver_from_args(a),a.backend,a.seed,a.resume)
