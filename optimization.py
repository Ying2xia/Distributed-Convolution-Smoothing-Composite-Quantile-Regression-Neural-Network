"""A common Adam + bounded L-BFGS solver for all competing objectives."""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.optimize import minimize


@dataclass
class SolverConfig:
    adam_steps: int=200
    adam_lr: float=.01
    maxiter: int=2000
    tol: float=1e-7
    ftol: float=1e-12
    theta_bound: float=50.

    def __post_init__(self):
        if not np.isfinite([self.adam_lr,self.tol,self.ftol,self.theta_bound]).all() or self.adam_steps<0 or self.maxiter<1 or self.adam_lr<=0 or self.tol<=0 or self.ftol<0 or self.theta_bound<=0:
            raise ValueError('Invalid solver settings')


def as_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value,'detach') else np.asarray(value)


def like(value,reference):
    if hasattr(reference,'detach'):
        import torch
        return torch.as_tensor(value,dtype=reference.dtype,device=reference.device)
    return np.asarray(value,dtype=np.float64)


def synchronize(reference):
    if hasattr(reference,'is_cuda') and reference.is_cuda:
        import torch
        torch.cuda.synchronize(reference.device)


def objective_functions(model,X,y,correction=None):
    """The linear correction is fixed throughout every Adam/L-BFGS evaluation."""
    reference=model.init_theta(0)
    correction_np=np.zeros(model.d) if correction is None else as_numpy(correction).copy()
    if model.backend=='numpy':
        def fg(v):
            return model.loss(v,X,y)-correction_np@v,model.gradient(v,X,y)-correction_np
    else:
        import torch
        c=like(correction_np,reference)
        def fg(v):
            t=like(v,reference).detach().requires_grad_(True)
            loss=model.loss(t,X,y)-torch.dot(c,t)
            grad=torch.autograd.grad(loss,t)[0]
            return float(loss.detach().cpu()),as_numpy(grad)
    return fg


def optimize(fg,theta0,config=None):
    config=config or SolverConfig()
    x=np.asarray(as_numpy(theta0),dtype=float).copy()
    B=config.theta_bound
    if not np.isfinite(x).all() or np.any(np.abs(x)>B):
        raise ValueError('Initial parameter is outside the compact parameter space')
    evaluations=0
    def checked(v):
        nonlocal evaluations
        f,g=fg(v); evaluations+=1
        f,g=float(f),np.asarray(g,dtype=float)
        if not np.isfinite(f) or not np.isfinite(g).all():
            raise FloatingPointError('Nonfinite objective or gradient')
        return f,g
    initial,g=checked(x); best_f,best_x=initial,x.copy()
    m=np.zeros_like(x); v=np.zeros_like(x)
    steps=0
    for step in range(1,config.adam_steps+1):
        if np.max(np.abs(x-np.clip(x-g,-B,B)))<=config.tol:
            break
        m=.9*m+.1*g; v=.999*v+.001*g*g
        x=np.clip(x-config.adam_lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8),-B,B)
        f,g=checked(x); steps=step
        if f<best_f:
            best_f,best_x=f,x.copy()
    result=minimize(checked,best_x,method='L-BFGS-B',jac=True,bounds=[(-B,B)]*len(x),
                    options={'maxiter':config.maxiter,'gtol':config.tol,'ftol':config.ftol,'maxls':50})
    f,g=checked(result.x)
    if f>best_f:
        x=best_x; f,g=checked(x)
    else:
        x=result.x
    projected=float(np.max(np.abs(x-np.clip(x-g,-B,B))))
    info={'initial_objective':initial,'final_objective':f,'projected_gradient_inf':projected,
          'converged':bool(result.success or projected<=config.tol),'solver_success':bool(result.success),
          'solver_status':int(result.status),'solver_message':str(result.message),
          'adam_steps':steps,'lbfgs_iterations':int(result.nit),'evaluations':evaluations,
          'active_bounds':int(np.count_nonzero(np.isclose(np.abs(x),B,atol=1e-7,rtol=0))),
          'config':asdict(config)}
    return like(x,theta0),info
