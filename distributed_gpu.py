"""PyTorch worker/master API; exact surrogate, same protocol as distributed.py."""
from distributed import Worker,Master,agg_grad,surrogate_step,make_workers

__all__=['Worker','Master','agg_grad','surrogate_step','make_workers']

if __name__=='__main__':
    from distributed_transport import main
    main(default_backend='torch')
