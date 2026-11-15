"""Explicit metrics, atomic result files and reproducible experiment metadata."""
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from optimization import as_numpy

SOURCE_COMMIT='5d4e5f7e6a8e70186eaddef32627982605dbf50f'
SUBMITTED_PDF_SHA256='6f806c412bf435d83d97f08e63b63de93f12d75a385d5e6d2d050c3fd0d5c004'
STRATEGIES={'S1':'random','S2':'sum_sorted','S3':'sorted'}
PILOTS=[.01,.05,.10]


def composite_mae(y_true,Y_pred,taus=None):
    return evaluate_quantiles(y_true,Y_pred,taus)['mae']


def composite_rmse(y_true,Y_pred,taus=None):
    return evaluate_quantiles(y_true,Y_pred,taus)['rmse']


def evaluate_quantiles(y_true,pred,taus=None,Q_true=None):
    """Primary MAE/RMSE are response errors; composite point=median output.

    qmae/qrmse are separate oracle errors. qrmse pools squared errors over
    observations AND levels before the square root. The old aggregation is
    retained only under the explicit qrmse_mean_levels diagnostic name.
    """
    y=np.asarray(as_numpy(y_true)).reshape(-1)
    P=np.asarray(as_numpy(pred))
    if P.ndim==1: P=P[:,None]
    K=P.shape[1]
    levels=np.asarray(as_numpy(taus) if taus is not None else np.arange(1,K+1)/(K+1))
    if len(y)!=len(P) or len(y)==0 or levels.shape!=(K,) or not np.isfinite(P).all() or not np.isfinite(y).all():
        raise ValueError('Invalid evaluation arrays')
    median=np.flatnonzero(np.isclose(levels,.5))
    if K==1: point=P[:,0]
    elif len(median)==1: point=P[:,median[0]]
    else: raise ValueError('Composite point prediction requires an estimated median')
    err=y-point
    out={'mae':float(np.abs(err).mean()),'rmse':float(np.sqrt((err*err).mean()))}
    residual=y[:,None]-P
    pin=np.maximum(levels*residual,(levels-1)*residual)
    out['pinball']=float(pin.mean())
    for k,tau in enumerate(levels):
        label=f'{tau:.8g}'
        out['pinball_tau_'+label]=float(pin[:,k].mean())
        out['calibration_tau_'+label]=float((y<=P[:,k]).mean())
    if K>1:
        order=np.argsort(levels)
        out['crossing_rate']=float(np.any(np.diff(P[:,order],axis=1)<0,axis=1).mean())
        out['interval_coverage']=float(((y>=P[:,order[0]])&(y<=P[:,order[-1]])).mean())
        out['interval_nominal_coverage']=float(levels[order[-1]]-levels[order[0]])
        out['interval_mean_width']=float((P[:,order[-1]]-P[:,order[0]]).mean())
    if Q_true is not None:
        Q=np.asarray(as_numpy(Q_true))
        if Q.ndim==1: Q=Q[:,None]
        if Q.shape!=P.shape or not np.isfinite(Q).all(): raise ValueError('Invalid oracle quantiles')
        e=P-Q
        out['qmae']=float(np.abs(e).mean())
        out['qrmse']=float(np.sqrt((e*e).mean()))
        out['qrmse_mean_levels']=float(np.sqrt((e*e).mean(axis=0)).mean())
        for k,tau in enumerate(levels):
            out[f'qmae_tau_{tau:.8g}']=float(np.abs(e[:,k]).mean())
            out[f'qrmse_tau_{tau:.8g}']=float(np.sqrt((e[:,k]**2).mean()))
    return out


def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def write_csv(path,rows):
    if not rows: return
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fields=sorted(set().union(*(r.keys() for r in rows)))
    first=[k for k in ('scenario','dist','strategy','rep','seed','status') if k in fields]
    fields=first+[k for k in fields if k not in first]
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def start_run(out_dir,name,settings,resume=False):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}
    identity={'settings':settings,'source_hashes':hashes}
    fp=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    path=out/(name+'.manifest.json')
    if path.exists():
        old=json.loads(path.read_text())
        if not resume: raise FileExistsError(f'{path} exists; use --resume or a new output directory')
        if old['fingerprint']!=fp: raise ValueError('Resume refused: code or configuration differs')
    else:
        versions={}
        for package in ('numpy','scipy','torch','pandas','tqdm','matplotlib'):
            try: versions[package]=importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError: versions[package]=None
        hardware={}
        try:
            import torch
            from model_gpu import DEVICE
            hardware={'device':str(DEVICE),'torch_num_threads':torch.get_num_threads(),
                      'cuda_available':torch.cuda.is_available(),
                      'cuda_name':torch.cuda.get_device_name(DEVICE) if DEVICE.type=='cuda' else None}
        except ImportError:
            pass
        atomic_json(path,{'fingerprint':fp,**identity,'source_commit':SOURCE_COMMIT,'hardware':hardware,
               'submitted_pdf_sha256':SUBMITTED_PDF_SHA256,'python':sys.version,'platform':platform.platform(),
               'packages':versions,'argv':sys.argv,'created_at':datetime.now(timezone.utc).isoformat(),
               'metric_scope':'response MAE/RMSE; median for composite; oracle diagnostics separate',
               'communication_mode':'single_process_emulation'})
    return out


def summarize(rows):
    """Each distribution/strategy is isolated; RACT is ratio of mean times."""
    groups={}
    for row in rows:
        key=(row.get('scenario'),row.get('dist'),row.get('strategy'))
        groups.setdefault(key,[]).append(row)
    summaries=[]
    for (sc,dist,strategy),group in groups.items():
        out={'scenario':sc,'dist':dist,'strategy':strategy,'n_records':len(group)}
        keys=set().union(*(r.keys() for r in group))
        for key in sorted(keys):
            if key in ('rep','seed') or key.startswith('ract_'): continue
            vals=[r[key] for r in group if isinstance(r.get(key),(int,float)) and not isinstance(r.get(key),bool) and np.isfinite(r[key])]
            if vals:
                out[key+'_mean']=float(np.mean(vals))
                out[key+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
                out[key+'_n']=len(vals)
            if key.startswith('status_'):
                out[key+'_failures']=sum(r.get(key)=='failed' for r in group)
                out[key+'_nonconverged']=sum(r.get(key)=='not_converged' for r in group)
        for tag in (1,5,10):
            paired=[r for r in group if isinstance(r.get('t_full'),(int,float)) and isinstance(r.get('t_dcs_'+str(tag)),(int,float)) and r['t_dcs_'+str(tag)]>0]
            if paired:
                out['ract_'+str(tag)]=sum(r['t_full'] for r in paired)/sum(r['t_dcs_'+str(tag)] for r in paired)
                out['ract_'+str(tag)+'_n']=len(paired)
        summaries.append(out)
    return summaries


def record_metrics(row,label,metrics):
    for key,value in metrics.items(): row[key+'_'+label]=value
    row['status_'+label]='ok'


def record_convergence(row,label,converged):
    row['converged_'+label]=int(converged)
    row['status_'+label]='ok' if converged else 'not_converged'


def result_status(row):
    states=[v for k,v in row.items() if k.startswith('status_')]
    if any(v=='failed' for v in states): return 'partial_failure'
    if any(v=='not_converged' for v in states): return 'not_converged'
    return 'ok'


def add_solver_arguments(parser):
    parser.add_argument('--adam-steps',type=int,default=200)
    parser.add_argument('--adam-lr',type=float,default=.01)
    parser.add_argument('--maxiter',type=int,default=2000)
    parser.add_argument('--tol',type=float,default=1e-7)
    parser.add_argument('--theta-bound',type=float,default=50.)


def solver_from_args(args):
    from optimization import SolverConfig
    return SolverConfig(adam_steps=args.adam_steps,adam_lr=args.adam_lr,maxiter=args.maxiter,tol=args.tol,theta_bound=args.theta_bound)
