"""
benchmark.py  –  Compare CPU vs GPU performance
=================================================
Run this on your server to measure the actual speedup.

Usage:
    python benchmark.py              # benchmark both CPU and GPU
    python benchmark.py --gpu-only   # skip CPU (saves time)
"""

import time, argparse
import numpy as np

def bench_cpu(N=200_000, K_q=9, J=10, p=2, n_iters=10):
    """Benchmark NumPy/SciPy CPU implementation."""
    from model import CSCQRNN as CSCQRNN_CPU
    
    X = np.random.randn(N, p)
    y = np.random.randn(N)
    model = CSCQRNN_CPU(p, J, K_q, 0.1, 0.01)
    theta = model.net.init(np.random.default_rng(42))
    
    # Warm up
    model.loss(theta, X, y)
    model.gradient(theta, X, y)
    
    t0 = time.perf_counter()
    for _ in range(n_iters):
        L = model.loss(theta, X, y)
        G = model.gradient(theta, X, y)
    t_cpu = (time.perf_counter() - t0) / n_iters
    return t_cpu


def bench_gpu(N=200_000, K_q=9, J=10, p=2, n_iters=50):
    """Benchmark PyTorch GPU implementation."""
    import torch
    from model_gpu import CSCQRNN as CSCQRNN_GPU, DEVICE, DTYPE
    
    X = torch.randn(N, p, dtype=DTYPE, device=DEVICE)
    y = torch.randn(N, dtype=DTYPE, device=DEVICE)
    model = CSCQRNN_GPU(p, J, K_q, 0.1, 0.01)
    theta = model.init_theta(42)
    
    # Warm up (compile CUDA kernels)
    for _ in range(5):
        L = model.loss(theta, X, y)
        L.backward()
        theta.grad.zero_()
    torch.cuda.synchronize()
    
    t0 = time.perf_counter()
    for _ in range(n_iters):
        L = model.loss(theta, X, y)
        L.backward()
        theta.grad.zero_()
    torch.cuda.synchronize()
    t_gpu = (time.perf_counter() - t0) / n_iters
    return t_gpu


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu-only', action='store_true')
    ap.add_argument('--N', type=int, default=200_000)
    args = ap.parse_args()
    
    N = args.N
    print(f"Benchmarking with N = {N:,}\n")
    
    import torch
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB\n")
    else:
        print("⚠ No CUDA GPU detected\n")
    
    if not args.gpu_only:
        print("CPU (NumPy + SciPy) …", flush=True)
        t_cpu = bench_cpu(N=N, n_iters=5)
        print(f"  loss + grad: {t_cpu*1000:.1f} ms")
        print(f"  estimated per fit (300 iters): {t_cpu*300:.0f}s")
    
    if torch.cuda.is_available():
        print("\nGPU (PyTorch + CUDA) …", flush=True)
        t_gpu = bench_gpu(N=N, n_iters=50)
        print(f"  loss + grad: {t_gpu*1000:.2f} ms")
        print(f"  estimated per fit (300 iters): {t_gpu*300:.1f}s")
        
        if not args.gpu_only:
            speedup = t_cpu / t_gpu
            print(f"\n{'═'*50}")
            print(f"  SPEEDUP: {speedup:.0f}x")
            print(f"  CPU full experiment: ~{t_cpu*300*135000/3600/24:.0f} days")
            print(f"  GPU full experiment: ~{t_gpu*300*135000/3600/24:.0f} days")
            print(f"{'═'*50}")
    else:
        print("\n⚠ Install PyTorch with CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu121")
