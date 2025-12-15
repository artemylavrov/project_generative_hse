"""
Helper module for setting up deterministic behavior BEFORE PyTorch import.

This module should be imported at the very beginning of your script/notebook
to ensure CUBLAS_WORKSPACE_CONFIG is set before PyTorch initialization.

Usage in scripts:
    from src.utils.deterministic_setup import setup_deterministic
    setup_deterministic()
    
    import torch  # Import PyTorch AFTER setup
    # ... rest of your code

Usage in notebooks (first cell):
    import os
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    
    # Then import PyTorch in next cells
"""

import os


def setup_deterministic(config: str = ":4096:8"):
    """
    Set up environment for deterministic PyTorch behavior.
    
    IMPORTANT: Call this BEFORE importing PyTorch!
    
    Args:
        config: CUBLAS workspace configuration
                ":4096:8" - Use 4096 bytes with 8 instances (faster, less memory)
                ":16:8" - Use 16 bytes with 8 instances (slower, more memory)
    """
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = config
    os.environ["PYTHONHASHSEED"] = "0"
    print(f"Deterministic environment configured: CUBLAS_WORKSPACE_CONFIG={config}")
    print("Now you can safely import PyTorch with deterministic algorithms enabled.")


def check_deterministic_ready():
    """
    Check if environment is properly configured for deterministic behavior.
    
    Returns:
        bool: True if configuration is correct
    """
    if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        print("ERROR: CUBLAS_WORKSPACE_CONFIG not set!")
        print("Call setup_deterministic() before importing PyTorch.")
        return False
    
    print(f"✓ CUBLAS_WORKSPACE_CONFIG = {os.environ['CUBLAS_WORKSPACE_CONFIG']}")
    
    # Check if PyTorch is already imported
    import sys
    if 'torch' in sys.modules:
        print("WARNING: PyTorch already imported. Configuration may not take effect.")
        print("For best results, call setup_deterministic() before importing PyTorch.")
        return False
    else:
        print("✓ PyTorch not yet imported. Configuration will be applied correctly.")
    
    return True
