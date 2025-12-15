"""
Reproducibility utilities.
"""

import random
import os

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True, warn_on_cudnn: bool = True):
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
        deterministic: If True, use deterministic algorithms in PyTorch
        warn_on_cudnn: If True, show warning about CUBLAS configuration
    
    Note:
        For CUDA deterministic behavior, set CUBLAS_WORKSPACE_CONFIG environment
        variable BEFORE importing PyTorch:
        
        import os
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        import torch
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Try to set CUBLAS workspace config (may not work if PyTorch already initialized)
        if torch.cuda.is_available() and "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            if warn_on_cudnn:
                print("Warning: CUBLAS_WORKSPACE_CONFIG set after PyTorch initialization.")
                print("For full determinism, set it before importing PyTorch:")
                print('  import os')
                print('  os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"')
                print('  import torch')
        
        # PyTorch 1.8+ - use deterministic algorithms with warnings
        if hasattr(torch, "use_deterministic_algorithms"):
            try:
                # Try with warn_only mode for CUDA operations
                torch.use_deterministic_algorithms(True, warn_only=True)
            except TypeError:
                # Older PyTorch version without warn_only parameter
                try:
                    torch.use_deterministic_algorithms(True)
                except RuntimeError as e:
                    if "CUBLAS" in str(e):
                        print(f"Warning: Could not enable full deterministic mode: {e}")
                        print("Falling back to CuDNN deterministic mode only.")
                        # Keep CuDNN deterministic but don't enforce for all ops
                    else:
                        raise
    
    print(f"Random seed set to {seed}")


def get_device(prefer_cuda: bool = True) -> torch.device:
    """
    Get the best available device.
    
    Args:
        prefer_cuda: If True, prefer CUDA over MPS and CPU
        
    Returns:
        torch.device
    """
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    
    return device
