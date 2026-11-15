"""Measure loss+gradient time on identical data; no extrapolated network speedup."""
import argparse
import time
import numpy as np
from experiment_gpu import build_model,model_arrays
from optimization import synchronize


def benchmark(backend,N,K_q=9,J=10,p=2,n_iters=10):
    rng=np.random.default_rng(42); X=rng.normal(size=(N,p)); y=rng.normal(size=N)
    model=build_model(p,J,K_q,.1,.01,backend); X,y=model_arrays(model,X,y); theta=model.init_theta(42)
    for _ in range(2): model.gradient(theta,X,y)
    synchronize(theta); start=time.perf_counter()
    for _ in range(n_iters):
        model.loss(theta,X,y); model.gradient(theta,X,y)
    synchronize(theta)
    return (time.perf_counter()-start)/n_iters


def bench_cpu(N=200000,K_q=9,J=10,p=2,n_iters=10): return benchmark('numpy',N,K_q,J,p,n_iters)
def bench_gpu(N=200000,K_q=9,J=10,p=2,n_iters=10): return benchmark('torch',N,K_q,J,p,n_iters)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--N',type=int,default=200000); parser.add_argument('--iters',type=int,default=10)
    parser.add_argument('--gpu-only',action='store_true'); a=parser.parse_args()
    if min(a.N,a.iters)<1: raise ValueError('N and iters must be positive')
    if not a.gpu_only: print(f'NumPy seconds/loss+gradient: {bench_cpu(a.N,n_iters=a.iters):.6f}')
    from model_gpu import DEVICE
    print(f'PyTorch device: {DEVICE}')
    print(f'PyTorch seconds/loss+gradient: {bench_gpu(a.N,n_iters=a.iters):.6f}')
