"""Shared fitting routines; every method uses the same optimization budget."""
import numpy as np
from optimization import SolverConfig,objective_functions,optimize,as_numpy,like


def fit_cscqrnn(model,X,y,theta0,maxiter=None,tol=None,*,config=None,return_info=False):
    from dataclasses import replace
    cfg=config or SolverConfig()
    if maxiter is not None: cfg=replace(cfg,maxiter=maxiter)
    if tol is not None: cfg=replace(cfg,tol=tol)
    theta,info=optimize(objective_functions(model,X,y),theta0,cfg)
    return (theta,info) if return_info else theta


def curvature_diagnostics(model,theta,X,y):
    H=as_numpy(model.hessian(theta,X,y))
    eigenvalues=np.linalg.eigvalsh((H+H.T)/2)
    s=np.linalg.svd(H,compute_uv=False)
    return {'hessian_min_eigenvalue':float(eigenvalues[0]),'hessian_max_eigenvalue':float(eigenvalues[-1]),
            'hessian_condition_number':float(s[0]/s[-1]) if s[-1]>0 else None}


def fit_csl(model,workers,theta0,maxiter=None,*,config=None,return_info=False,
            hessian_diagnostics=False,method='surrogate',trust_radius=1.):
    """First-worker gradient-corrected surrogate, not an unguarded Newton jump.

    The default solves L1(theta)-<g1(bar)-gN(bar),theta>+lambda R(theta).
    An optional safeguarded Newton diagnostic is available for comparison with
    the former public implementation; it is explicitly recorded as another solver.
    """
    from dataclasses import replace
    from distributed import agg_grad
    cfg=config or SolverConfig()
    if maxiter is not None: cfg=replace(cfg,maxiter=maxiter)
    w=workers[0]
    bar,pilot_info=fit_cscqrnn(model,w.X,w.y,theta0,config=cfg,return_info=True)
    gN=agg_grad(workers,bar)
    g1=model.gradient(bar,w.X,w.y,include_penalty=False)
    fg=objective_functions(model,w.X,w.y,g1-gN)
    info={'reference_worker':0,'reference_size':w.N_k,'local_initialization':pilot_info,'method':method}
    if hessian_diagnostics or method=='newton':
        info.update(curvature_diagnostics(model,bar,w.X,w.y))
    if method=='surrogate':
        theta,solve_info=optimize(fg,bar,cfg)
        info['solve']=solve_info
    elif method=='newton':
        x=as_numpy(bar).copy(); H=as_numpy(model.hessian(bar,w.X,w.y)); H=(H+H.T)/2
        lo=float(np.linalg.eigvalsh(H)[0]); scale=max(1.,float(np.linalg.norm(H,ord=2)))
        shift=max(0.,1e-6*scale-lo)
        f,g=fg(x); delta=np.linalg.solve(H+shift*np.eye(len(x)),g)
        norm=float(np.linalg.norm(delta))
        if norm>trust_radius: delta*=trust_radius/norm
        if np.dot(g,np.clip(x-delta,-cfg.theta_bound,cfg.theta_bound)-x)>=0:
            delta=g*min(1.,trust_radius/max(float(np.linalg.norm(g)),1e-15))
        rate=1.; accepted=False
        for _ in range(40):
            trial=np.clip(x-rate*delta,-cfg.theta_bound,cfg.theta_bound)
            slope=float(np.dot(g,trial-x))
            if slope<=0 and fg(trial)[0]<=f+1e-4*slope:
                x=trial; accepted=True; break
            rate*=.5
        theta=like(x,bar)
        info.update({'hessian_shift':shift,'step_length':rate,'accepted':accepted,'step_norm':float(np.linalg.norm(x-as_numpy(bar)))})
        info['solve']={'converged':False,'solver_message':'One safeguarded Newton step; not a converged surrogate solve'}
    else:
        raise ValueError('method must be surrogate or newton')
    return (theta,info) if return_info else theta
