"""Float64 PyTorch implementation of the submitted multi-output CS-CQRNN."""
import math
import os
import numpy as np
import torch
from model import initial_parameters

_requested=os.environ.get('DCSCQRNN_DEVICE','auto')
DEVICE=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if _requested=='auto' else _requested)
if DEVICE.type not in ('cpu','cuda'):
    raise ValueError('Float64 runs support cpu or cuda; use cpu on Apple Silicon')
if DEVICE.type=='cuda' and not torch.cuda.is_available():
    raise RuntimeError('CUDA requested but unavailable')
DTYPE=torch.float64


def to_gpu(arr):
    return torch.as_tensor(arr,dtype=DTYPE,device=DEVICE)


def to_cpu(t):
    return t.detach().cpu().numpy()


def cs_loss_vec(e,taus,h):
    z=e/h
    return (((taus[None,:]-.5*torch.erfc(z/math.sqrt(2)))*e+h*torch.exp(-.5*z*z)/math.sqrt(2*math.pi)).sum()/e.shape[0])


def cs_score_vec(e,taus,h):
    return taus[None,:]-.5*torch.erfc(e/(h*math.sqrt(2)))


class CSCQRNN:
    backend='torch'

    def __init__(self,p,J,K=9,h=.1,lam=.01,taus=None,kernel='gaussian',device=None):
        if min(p,J,K)<1 or not np.isfinite([h,lam]).all() or h<=0 or lam<0 or kernel not in ('gaussian','huber'):
            raise ValueError('Invalid model configuration')
        self.p,self.J,self.K=p,J,K
        self.d=p*J+J*K+J+K
        self.h,self.lam,self.kernel=float(h),float(lam),kernel
        self.device=torch.device(device) if device is not None else DEVICE
        levels=np.asarray(taus if taus is not None else np.arange(1,K+1)/(K+1))
        if levels.shape!=(K,) or not np.isfinite(levels).all() or np.any((levels<=0)|(levels>=1)) or np.any(np.diff(levels)<=0):
            raise ValueError('Invalid quantiles')
        self.taus=torch.as_tensor(levels,dtype=DTYPE,device=self.device)

    def init_theta(self,seed=0):
        return torch.as_tensor(initial_parameters(self.p,self.J,self.K,seed),dtype=DTYPE,device=self.device).requires_grad_(True)

    def unpack(self,theta):
        if tuple(theta.shape)!=(self.d,):
            raise ValueError('Invalid parameter shape')
        a,b,c=self.p*self.J,self.p*self.J+self.J*self.K,self.d-self.K
        return theta[:a].reshape(self.J,self.p),theta[a:b].reshape(self.J,self.K),theta[b:c],theta[c:]

    def quantile_predictions(self,X,theta):
        Wh,Wo,bh,bo=self.unpack(theta)
        return torch.tanh(X@Wh.T+bh)@Wo+bo

    def forward(self,X,theta):
        return self.quantile_predictions(X,theta)

    def forward_f(self,X,theta):
        levels=to_cpu(self.taus)
        idx=np.flatnonzero(np.isclose(levels,.5))
        if len(idx)!=1:
            raise ValueError('Median quantile required')
        return self.quantile_predictions(X,theta)[:,int(idx[0])]

    def penalty(self,theta):
        return self.lam*theta[:self.p*self.J].square().sum()/(self.p*self.J)

    def loss(self,theta,X,y,include_penalty=True):
        if len(y)==0:
            raise ValueError('Empty data')
        e=y[:,None]-self.quantile_predictions(X,theta)
        if self.kernel=='gaussian':
            value=cs_loss_vec(e,self.taus,self.h)
        else:
            h=self.h; tau=self.taus[None,:]
            value=torch.where(e < -h,(tau-1)*e,torch.where(e>h,tau*e,(tau-.5)*e+e.square()/(4*h)+h/4)).sum()/len(y)
        return value+(self.penalty(theta) if include_penalty else 0.)

    def gradient(self,theta,X,y,include_penalty=True):
        t=theta.detach().clone().requires_grad_(True)
        return torch.autograd.grad(self.loss(t,X,y,include_penalty),t)[0].detach()

    def hessian(self,theta,X,y,include_penalty=True):
        t=theta.detach().clone().requires_grad_(True)
        return torch.autograd.functional.hessian(lambda u:self.loss(u,X,y,include_penalty),t).detach()
