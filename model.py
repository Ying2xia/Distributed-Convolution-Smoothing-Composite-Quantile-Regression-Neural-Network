"""NumPy CS-CQRNN: submission equations (17)-(24), full K-output network."""
import numpy as np
from scipy.special import ndtr


def cs_loss(e, tau, h):
    if h <= 0:
        raise ValueError('h must be positive')
    z = e / h
    return (tau - ndtr(-z)) * e + h * np.exp(-0.5*z*z)/np.sqrt(2*np.pi)


def cs_score(e, tau, h):
    return tau - ndtr(-e/h)


def cs_score_prime(e, h):
    return np.exp(-0.5*(e/h)**2)/(h*np.sqrt(2*np.pi))


def initial_parameters(p, J, K, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(0, 1/np.sqrt(p), p*J),
                           rng.normal(0, 1/np.sqrt(J), J*K),
                           np.zeros(J+K)]).astype(np.float64)


class CQRNNLayer:
    """Layout [Wh(J,p), Wo(J,K), bh(J), bo(K)]; d=pJ+JK+J+K."""
    def __init__(self, p, J, K=9):
        if min(p, J, K) < 1:
            raise ValueError('p, J and K must be positive')
        self.p, self.J, self.K = int(p), int(J), int(K)
        self.d = p*J + J*K + J + K

    def unpack(self, theta):
        if np.shape(theta) != (self.d,):
            raise ValueError(f'Expected parameter shape {(self.d,)}')
        a, b, c = self.p*self.J, self.p*self.J+self.J*self.K, self.d-self.K
        return theta[:a].reshape(self.J, self.p), theta[a:b].reshape(self.J,self.K), theta[b:c], theta[c:]

    def init(self, rng):
        return initial_parameters(self.p,self.J,self.K,int(rng.integers(0,2**32-1)))

    def forward(self, X, theta):
        Wh, Wo, bh, bo = self.unpack(theta)
        return np.tanh(np.asarray(X)@Wh.T+bh)@Wo+bo

    def forward_f(self, X, theta):
        """Compatibility helper: median output; there is no shared scalar output."""
        if self.K % 2 == 0:
            raise ValueError('A median output is required')
        return self.forward(X,theta)[:,self.K//2]


class CSCQRNN:
    backend = 'numpy'

    def __init__(self,p,J,K=9,h=0.1,lam=0.01,taus=None,kernel='gaussian'):
        self.net=CQRNNLayer(p,J,K)
        self.p,self.J,self.K,self.d=p,J,K,self.net.d
        self.taus=np.asarray(taus if taus is not None else np.arange(1,K+1)/(K+1),dtype=float)
        if self.taus.shape != (K,) or not np.isfinite(self.taus).all() or np.any((self.taus<=0)|(self.taus>=1)) or np.any(np.diff(self.taus)<=0) or not np.isfinite([h,lam]).all() or h<=0 or lam<0:
            raise ValueError('Invalid quantiles, bandwidth or regularization')
        if kernel not in ('gaussian','huber'):
            raise ValueError(kernel)
        self.h,self.lam,self.kernel=float(h),float(lam),kernel

    def init_theta(self,seed=0):
        return initial_parameters(self.p,self.J,self.K,seed)

    def unpack(self,theta):
        return self.net.unpack(theta)

    def forward(self,X,theta):
        return self.net.forward(X,theta)

    quantile_predictions=forward

    def _residual_terms(self,e):
        if self.kernel=='gaussian':
            return cs_loss(e,self.taus,self.h),cs_score(e,self.taus,self.h),cs_score_prime(e,self.h)
        h=self.h
        rho=np.where(e < -h,(self.taus-1)*e,np.where(e>h,self.taus*e,(self.taus-.5)*e+e*e/(4*h)+h/4))
        psi=np.where(e < -h,self.taus-1,np.where(e>h,self.taus,self.taus-.5+e/(2*h)))
        return rho,psi,np.where(np.abs(e)<h,1/(2*h),0.)

    def penalty(self,theta):
        return self.lam*float(theta[:self.p*self.J]@theta[:self.p*self.J])/(self.p*self.J)

    def loss(self,theta,X,y,include_penalty=True):
        if len(y)==0:
            raise ValueError('Empty data')
        e=np.asarray(y)[:,None]-self.quantile_predictions(X,theta)
        value=float(self._residual_terms(e)[0].sum()/len(y))
        return value+(self.penalty(theta) if include_penalty else 0.)

    def gradient(self,theta,X,y,include_penalty=True):
        Wh,Wo,bh,bo=self.unpack(theta)
        H=np.tanh(X@Wh.T+bh)
        psi=self._residual_terms(np.asarray(y)[:,None]-(H@Wo+bo))[1]
        A=(psi@Wo.T)*(1-H*H)
        grad=np.concatenate([(-(A.T@X)/len(y)).ravel(),(-(H.T@psi)/len(y)).ravel(),-A.mean(0),-psi.mean(0)])
        if include_penalty:
            grad[:self.p*self.J]+=2*self.lam*theta[:self.p*self.J]/(self.p*self.J)
        return grad

    def hessian(self,theta,X,y,include_penalty=True):
        """Exact Hessian, including the nonlinear network's second derivatives."""
        Wh,Wo,bh,bo=self.unpack(theta)
        n,p,J,K=len(y),self.p,self.J,self.K
        H=np.tanh(X@Wh.T+bh); D=1-H*H
        _,psi,pp=self._residual_terms(np.asarray(y)[:,None]-(H@Wo+bo))
        b0=p*J+J*K
        Hess=np.zeros((self.d,self.d))
        for k in range(K):
            G=np.zeros((n,self.d))
            G[:,:p*J]=(D[:,:,None]*Wo[None,:,k,None]*X[:,None,:]).reshape(n,p*J)
            G[:,p*J+k:p*J+J*K:K]=H
            G[:,b0:b0+J]=D*Wo[None,:,k]
            G[:,-K+k]=1
            Hess+=G.T@(pp[:,k,None]*G)/n
        # -sum_k psi_ik Hessian(f_k), which a Gauss-Newton matrix omits.
        C=(psi@Wo.T)*(-2*H*D)
        for j in range(J):
            ids=list(range(j*p,(j+1)*p))+[b0+j]
            Z=np.column_stack([X,np.ones(n)])
            Hess[np.ix_(ids,ids)]-=Z.T@(C[:,j,None]*Z)/n
            for k in range(K):
                out_id=p*J+j*K+k
                cross=-(Z.T@(psi[:,k]*D[:,j]))/n
                Hess[ids,out_id]+=cross
                Hess[out_id,ids]+=cross
        if include_penalty:
            idx=np.arange(p*J)
            Hess[idx,idx]+=2*self.lam/(p*J)
        return (Hess+Hess.T)/2
