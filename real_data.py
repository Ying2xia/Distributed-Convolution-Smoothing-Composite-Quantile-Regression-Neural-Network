"""Real-data experiments: disjoint holdout, training-only scaling, median MAE/RMSE."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from optimization import SolverConfig,synchronize
from experiment_gpu import build_model,model_arrays
from distributed import Worker,Master,make_workers
from baselines import fit_cscqrnn,fit_csl
from experiment_utils import (STRATEGIES,PILOTS,atomic_json,start_run,write_csv,summarize,
    evaluate_quantiles,composite_mae,composite_rmse,record_metrics,record_convergence,result_status,add_solver_arguments,solver_from_args)

HOUSEHOLD_FEATURES=['Global_reactive_power','Voltage','Global_intensity','Sub_metering_1','Sub_metering_2','Sub_metering_3']
AIR_FEATURES=['PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM']
WIND_LEVELS=['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']


def _split_and_scale(X,y,train_idx,test_idx,standardize_y=False):
    if min(len(train_idx),len(test_idx))<1 or np.intersect1d(train_idx,test_idx).size:
        raise ValueError('Training and test sets must be nonempty and disjoint')
    mean=X[train_idx].mean(0); scale=X[train_idx].std(0)
    scale=np.where(scale>1e-12,scale,1.)
    ym=float(y[train_idx].mean()) if standardize_y else 0.
    ys=float(y[train_idx].std()) if standardize_y else 1.
    if ys<1e-12: ys=1.
    meta={'x_mean':mean,'x_scale':scale,'y_mean':ym,'y_scale':ys,'train_indices':train_idx,'test_indices':test_idx}
    return (X[train_idx]-mean)/scale,(y[train_idx]-ym)/ys,(X[test_idx]-mean)/scale,(y[test_idx]-ym)/ys,meta


def load_household(filepath,n_train=1000000,seed=0,return_metadata=False,standardize_y=False):
    columns=['Global_active_power']+HOUSEHOLD_FEATURES
    df=pd.read_csv(filepath,sep=';',na_values='?',usecols=columns)
    df=df.apply(pd.to_numeric,errors='coerce').dropna(subset=columns).reset_index(drop=True)
    if not 1<=n_train<len(df): raise ValueError('n_train must leave a held-out test set')
    perm=np.random.default_rng(seed).permutation(len(df)); tr,te=perm[:n_train],perm[n_train:]
    X,y=df[HOUSEHOLD_FEATURES].to_numpy(float),df['Global_active_power'].to_numpy(float)
    Xtr,ytr,Xte,yte,meta=_split_and_scale(X,y,tr,te,standardize_y)
    meta.update({'feature_names':HOUSEHOLD_FEATURES,'response_unit':'kW','clean_rows':len(df)})
    return (Xtr,ytr,Xte,yte,meta) if return_metadata else (Xtr,ytr,Xte,yte)


def load_airquality(data_dir,n_test=20000,seed=0,return_metadata=False,standardize_y=False):
    paths=sorted(Path(data_dir).rglob('PRSA_Data_*.csv'))
    if not paths: raise FileNotFoundError('No PRSA_Data_*.csv files found')
    frames=[]
    for path in paths:
        d=pd.read_csv(path)
        d[AIR_FEATURES+['PM2.5']]=d[AIR_FEATURES+['PM2.5']].apply(pd.to_numeric,errors='coerce')
        d=d.dropna(subset=AIR_FEATURES+['PM2.5','wd'])
        d=d[d.wd.isin(WIND_LEVELS)].copy(); d['_worker']=path.stem; frames.append(d)
    df=pd.concat(frames,ignore_index=True)
    wind=np.column_stack([(df.wd.to_numpy()==v).astype(float) for v in WIND_LEVELS])
    X=np.column_stack([df[AIR_FEATURES].to_numpy(float),wind]); y=df['PM2.5'].to_numpy(float)
    if not 1<=n_test<len(y): raise ValueError('n_test must leave training data')
    perm=np.random.default_rng(seed).permutation(len(y)); te,tr=perm[:n_test],perm[n_test:]
    Xtr,ytr,Xte,yte,meta=_split_and_scale(X,y,tr,te,standardize_y)
    labels=df['_worker'].to_numpy()[tr]; names=sorted(np.unique(labels))
    stations=[(Xtr[labels==name],ytr[labels==name]) for name in names]
    meta.update({'feature_names':AIR_FEATURES+['wd_'+v for v in WIND_LEVELS],
        'response_unit':'microgram/m^3','clean_rows':len(y),'worker_names':names,
        'train_worker_indices':np.array([names.index(name) for name in labels])})
    return (stations,Xte,yte,meta) if return_metadata else (stations,Xte,yte)


def evaluate_response(model,X,y,theta,meta):
    pred=model.quantile_predictions(X,theta)*meta['y_scale']+meta['y_mean']
    return evaluate_quantiles(y*meta['y_scale']+meta['y_mean'],pred,model.taus)


def run_dataset(dataset,path,out_dir='results',backend='numpy',J=10,h=.1,lam=.01,T=1,K_w=10,
                seed=0,config=None,n_train=1000000,n_test=20000,strategies=None,
                standardize_y=False,hessian_diagnostics=False,resume=False):
    cfg=config or SolverConfig(); strategies=strategies or list(STRATEGIES)
    files=[Path(path)] if dataset=='household' else sorted(Path(path).rglob('PRSA_Data_*.csv'))
    signatures=[]
    for file in files:
        digest=hashlib.sha256()
        with file.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''): digest.update(block)
        signatures.append({'path':str(file.resolve()),'sha256':digest.hexdigest()})
    settings=dict(dataset=dataset,inputs=signatures,backend=backend,J=J,h=h,lam=lam,T=T,K_w=K_w,
        seed=seed,n_train=n_train,n_test=n_test,strategies=strategies,standardize_y=standardize_y,
        hessian_diagnostics=hessian_diagnostics,solver=asdict(cfg))
    out=start_run(out_dir,'real_data_'+dataset,settings,resume)
    result_path=out/'records'/('real_'+dataset)/f'seed{seed}.json'
    if resume and result_path.exists():
        old=json.loads(result_path.read_text())
        if old.get('complete'):
            write_csv(out/(dataset+'_results.csv'),old['rows']); return old
    if dataset=='household':
        X,y,Xt,yt,meta=load_household(path,n_train,seed,True,standardize_y); stations=None
    elif dataset=='airquality':
        stations,Xt,yt,meta=load_airquality(path,n_test,seed,True,standardize_y)
        X=np.concatenate([v[0] for v in stations]); y=np.concatenate([v[1] for v in stations])
    else: raise ValueError(dataset)
    np.savez_compressed(out/(dataset+'_preprocessing.npz'),**{k:v for k,v in meta.items() if isinstance(v,np.ndarray)})
    atomic_json(out/(dataset+'_preprocessing.json'),{k:v for k,v in meta.items() if not isinstance(v,np.ndarray)})
    p=X.shape[1]; model=build_model(p,J,9,h,lam,backend)
    Xd,yd,Xtd,ytd=model_arrays(model,X,y,Xt,yt); theta0=model.init_theta(seed+2000000)
    base={}; diagnostics={'train_rows':len(y),'test_rows':len(yt),'overlap_count':0,'response_unit':meta['response_unit']}
    specs=[('cs',9,None,'gaussian'),('k3',3,None,'gaussian'),('k5',5,None,'gaussian')]
    specs += [(label+'_'+str(t).replace('.',''),1,[t],kernel) for t in (.1,.5,.9) for label,kernel in [('cs','gaussian'),('qrnn','huber')]]
    for label,K,levels,kernel in tqdm(specs,desc=dataset+' centralized'):
        m=model if label=='cs' else build_model(p,J,K,h,lam,backend,levels,kernel)
        try:
            synchronize(theta0); start=time.perf_counter()
            theta,diag=fit_cscqrnn(m,Xd,yd,m.init_theta(seed+2000000),config=cfg,return_info=True)
            synchronize(theta); base['t_full' if label=='cs' else 't_'+label]=time.perf_counter()-start
            record_metrics(base,label,evaluate_response(m,Xtd,ytd,theta,meta))
            record_convergence(base,label,diag['converged']); diagnostics[label]=diag
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
            base['status_'+label]='failed'; diagnostics[label]={'error':repr(exc)}
    rows=[]; labels=strategies if dataset=='household' else ['stations']
    for strategy in tqdm(labels,desc=dataset+' distributed'):
        row={'scenario':dataset,'strategy':strategy,'seed':seed,**base}; diag={}
        workers=make_workers(model,Xd,yd,K_w,STRATEGIES[strategy],seed) if stations is None else [Worker(model,*model_arrays(model,xk,yk)) for xk,yk in stations]
        for ratio in PILOTS:
            tag=int(ratio*100); label='dcs_'+str(tag)
            try:
                master=Master(model,ratio,T,seed,cfg).fit(workers,theta0=theta0)
                record_metrics(row,label,evaluate_response(model,Xtd,ytd,master.theta_,meta))
                d=master.diagnostics_; row['t_'+label]=d['total_seconds']; row['payload_bytes_'+str(tag)]=d['total_payload_bytes']
                record_convergence(row,label,d['pilot_optimization']['converged'] and all(v['converged'] for v in d['round_optimization']))
                if 't_full' in row: row['ract_'+str(tag)]=row['t_full']/row['t_'+label]
                diag[label]=d
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
                row['status_'+label]='failed'; diag[label]={'error':repr(exc)}
        try:
            synchronize(theta0); start=time.perf_counter()
            theta,info=fit_csl(model,workers,theta0,config=cfg,return_info=True,hessian_diagnostics=hessian_diagnostics)
            synchronize(theta); row['t_csl']=time.perf_counter()-start
            record_metrics(row,'csl',evaluate_response(model,Xtd,ytd,theta,meta))
            record_convergence(row,'csl',info['solve']['converged'] and info['local_initialization']['converged']); diag['csl']=info
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
            row['status_csl']='failed'; diag['csl']={'error':repr(exc)}
        row['status']=result_status(row)
        rows.append(row); diagnostics[strategy]=diag
        atomic_json(result_path,{'rows':rows,'diagnostics':diagnostics,'complete':len(rows)==len(labels)})
    record={'rows':rows,'diagnostics':diagnostics,'complete':True}
    atomic_json(result_path,record); write_csv(out/(dataset+'_results.csv'),rows)
    write_csv(out/(dataset+'_summary.csv'),summarize(rows))
    return record


def main(default_backend='numpy'):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['household','airquality','both'],default='both')
    p.add_argument('--household_file',default='household_power_consumption.txt'); p.add_argument('--airquality_dir',default='air')
    p.add_argument('--strategy',choices=list(STRATEGIES)); p.add_argument('--J',type=int,default=10)
    p.add_argument('--K_q',type=int,choices=[9],default=9); p.add_argument('--K_w',type=int,default=10)
    p.add_argument('--T',type=int,default=1); p.add_argument('--h',type=float,default=.1); p.add_argument('--lam',type=float,default=.01)
    p.add_argument('--seed',type=int,default=0); p.add_argument('--n-train',type=int,default=1000000); p.add_argument('--n-test',type=int,default=20000)
    p.add_argument('--backend',choices=['numpy','torch'],default=default_backend); p.add_argument('--out',default='results')
    p.add_argument('--standardize-y',action='store_true'); p.add_argument('--hessian-diagnostics',action='store_true'); p.add_argument('--resume',action='store_true')
    add_solver_arguments(p); a=p.parse_args()
    for dataset,path in [('household',a.household_file),('airquality',a.airquality_dir)]:
        if a.dataset in (dataset,'both'):
            run_dataset(dataset,path,a.out,a.backend,a.J,a.h,a.lam,a.T,a.K_w,a.seed,solver_from_args(a),a.n_train,a.n_test,
                        [a.strategy] if a.strategy else None,a.standardize_y,a.hessian_diagnostics,a.resume)


if __name__=='__main__': main()
