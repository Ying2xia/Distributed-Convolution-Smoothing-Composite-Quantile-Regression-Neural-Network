"""PyTorch/CUDA entry point for the corrected real-data experiment."""
from real_data import main,load_household,load_airquality,run_dataset
from experiment_utils import composite_mae,composite_rmse

if __name__=='__main__': main(default_backend='torch')
