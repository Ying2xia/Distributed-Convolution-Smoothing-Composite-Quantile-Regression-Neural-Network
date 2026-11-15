"""Submitted simulation design, with saved raw timings and explicit metric scopes.

CUDA is used when available, otherwise float64 CPU. Example:
  python experiment_gpu.py --scenario ex21 --dist N01 --reps 1000 --T 1 --out results
Actual network communication is NOT benchmarked by this single-process runner.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from tqdm.auto import tqdm
from dgp import GEN
from distributed import Master,make_workers
from baselines import fit_cscqrnn,fit_csl
from optimization import SolverConfig,synchronize
from experiment_utils import (STRATEGIES,PILOTS,evaluate_quantiles,composite_mae,composite_rmse,
    atomic_json,write_csv,start_run,summarize,record_metrics,record_convergence,result_status,add_solver_arguments,solver_from_args)


def build_model(p,J,K,h,lam,backend='torch',taus=None,kernel='gaussian'):
    if backend=='numpy':
        from model import CSCQRNN
        return CSCQRNN(p,J,K,h,lam,taus=taus,kernel=kernel)
    from model_gpu import CSCQRNN
    return CSCQRNN(p,J,K,h,lam,taus=taus,kernel=kernel)


def model_arrays(model,*arrays):
    if model.backend=='numpy': return arrays
    import torch
    return tuple(torch.as_tensor(x,dtype=torch.float64,device=model.device) for x in arrays)


def fit_and_evaluate(model,X,y,Xte,yte,Q,theta0,cfg):
    synchronize(theta0); start=time.perf_counter()
    theta,diag=fit_cscqrnn(model,X,y,theta0,config=cfg,return_info=True)
    synchronize(theta); elapsed=time.perf_counter()-start
    metrics=evaluate_quantiles(yte,model.quantile_predictions(Xte,theta),model.taus,Q)
    return metrics,elapsed,diag


def run_one_rep(scenario,dist,strategies,N,N_test,K_q,K_w,J,h,lam,T,seed,
                config=None,backend='torch',hessian_diagnostics=False):
    cfg=config or SolverConfig()
    gen,p=GEN[scenario]; taus=np.arange(1,K_q+1)/(K_q+1)
    X,y,_=gen(N,taus,dist,np.random.default_rng(seed))
    Xt,yt,Q=gen(N_test,taus,dist,np.random.default_rng(seed+1_000_000))
    model=build_model(p,J,K_q,h,lam,backend)
    X,y,Xt,yt=model_arrays(model,X,y,Xt,yt)
    theta0=model.init_theta(seed+2_000_000)
    base={}; details={}
    try:
        metrics,t,info=fit_and_evaluate(model,X,y,Xt,yt,Q,theta0,cfg)
        record_metrics(base,'cs',metrics); base['t_full']=t
        record_convergence(base,'cs',info['converged']); details['centralized']=info
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        base['status_cs']='failed'; details['centralized']={'error':repr(exc)}
    rows={}
    for strategy in strategies:
        row=dict(base); model_details={}
        synchronize(theta0); start=time.perf_counter()
        workers=make_workers(model,X,y,K_w,STRATEGIES[strategy],seed)
        synchronize(theta0); row['partition_seconds']=time.perf_counter()-start
        for ratio in PILOTS:
            tag=int(100*ratio); label='dcs_'+str(tag)
            try:
                master=Master(model,ratio,T,seed,cfg).fit(workers,theta0=theta0)
                diag=master.diagnostics_
                metrics=evaluate_quantiles(yt,master.predict(Xt),model.taus,Q)
                record_metrics(row,label,metrics)
                row['t_'+label]=diag['total_seconds']
                record_convergence(row,label,diag['pilot_optimization']['converged'] and all(d['converged'] for d in diag['round_optimization']))
                row['active_bounds_'+label]=diag['round_optimization'][-1]['active_bounds']
                for key in ('pilot_size','pilot_bytes','gradient_bytes','broadcast_bytes','total_payload_bytes',
                            'pilot_sampling_seconds','pilot_fit_seconds','gradient_aggregation_seconds','surrogate_solve_seconds','gradient_rounds'):
                    row[key+'_'+str(tag)]=diag[key]
                if 't_full' in row: row['ract_'+str(tag)]=row['t_full']/diag['total_seconds']
                model_details[label]=diag
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
                row['status_'+label]='failed'; model_details[label]={'error':repr(exc)}
        try:
            synchronize(theta0); start=time.perf_counter()
            theta,info=fit_csl(model,workers,theta0,config=cfg,return_info=True,hessian_diagnostics=hessian_diagnostics)
            synchronize(theta); row['t_csl']=time.perf_counter()-start
            record_metrics(row,'csl',evaluate_quantiles(yt,model.quantile_predictions(Xt,theta),model.taus,Q))
            record_convergence(row,'csl',info['solve']['converged'] and info['local_initialization']['converged'])
            row['active_bounds_csl']=info['solve']['active_bounds']
            model_details['csl']=info
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
            row['status_csl']='failed'; model_details['csl']={'error':repr(exc)}
        row['status']=result_status(row)
        rows[strategy]=row; details[strategy]=model_details
    return {'rows':rows,'diagnostics':details}


def run_all(scenarios=None,dists=None,strategies=None,n_reps=1000,N=200_000,N_test=2000,
            K_q=9,K_w=10,J=10,h=.1,lam=.01,T=1,out_dir='results',config=None,
            backend='torch',seed=0,resume=False,hessian_diagnostics=False):
    scenarios=scenarios or list(GEN); dists=dists or ['N01','t3','chi2_2']; strategies=strategies or list(STRATEGIES)
    cfg=config or SolverConfig()
    if min(n_reps,N_test)<1 or N<K_w or not 0<=seed<2**32-3_000_000-n_reps:
        raise ValueError('Invalid sample sizes or seed')
    settings=dict(scenarios=scenarios,dists=dists,strategies=strategies,n_reps=n_reps,N=N,N_test=N_test,K_q=K_q,K_w=K_w,J=J,h=h,lam=lam,T=T,seed=seed,backend=backend,solver=asdict(cfg),hessian_diagnostics=hessian_diagnostics)
    out=start_run(out_dir,'experiment_gpu' if backend=='torch' else 'experiment',settings,resume)
    all_rows=[]
    for sc in scenarios:
        rows=[]
        for dist in dists:
            for rep in tqdm(range(n_reps),desc=f'{sc} {dist}'):
                path=out/'records'/('main_'+backend)/sc/f'{dist}_seed{seed+rep}.json'
                if path.exists() and resume:
                    record=json.loads(path.read_text())
                else:
                    record=run_one_rep(sc,dist,strategies,N,N_test,K_q,K_w,J,h,lam,T,seed+rep,cfg,backend,hessian_diagnostics)
                    atomic_json(path,record)
                for strategy,row in record['rows'].items():
                    rows.append({'scenario':sc,'dist':dist,'strategy':strategy,'rep':rep+1,'seed':seed+rep,**row})
            write_csv(out/(sc+'.csv'),rows)
            write_csv(out/(sc+'_summary.csv'),summarize(rows))
        all_rows.extend(rows)
    failures=sum(r['status']=='partial_failure' for r in all_rows)
    nonconverged=sum(r['status']=='not_converged' for r in all_rows)
    print(f'Saved {len(all_rows)} rows; failed methods in {failures} rows, nonconvergence in {nonconverged} rows. Inspect raw diagnostics before interpreting results.')
    return all_rows


def main(default_backend='torch'):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenario',choices=list(GEN)); p.add_argument('--dist',choices=['N01','t3','chi2_2'])
    p.add_argument('--strategy',choices=list(STRATEGIES)); p.add_argument('--reps',type=int,default=1000)
    p.add_argument('--N',type=int,default=200000); p.add_argument('--N_test',type=int,default=2000)
    p.add_argument('--K_q',type=int,default=9); p.add_argument('--K_w',type=int,default=10)
    p.add_argument('--J',type=int,default=10); p.add_argument('--T',type=int,default=1)
    p.add_argument('--h',type=float,default=.1); p.add_argument('--lam',type=float,default=.01)
    p.add_argument('--seed',type=int,default=0); p.add_argument('--backend',choices=['numpy','torch'],default=default_backend)
    p.add_argument('--out',default='results'); p.add_argument('--resume',action='store_true')
    p.add_argument('--hessian-diagnostics',action='store_true'); add_solver_arguments(p)
    a=p.parse_args()
    run_all([a.scenario] if a.scenario else None,[a.dist] if a.dist else None,[a.strategy] if a.strategy else None,
            a.reps,a.N,a.N_test,a.K_q,a.K_w,a.J,a.h,a.lam,a.T,a.out,solver_from_args(a),a.backend,a.seed,a.resume,a.hessian_diagnostics)


if __name__=='__main__': main()
