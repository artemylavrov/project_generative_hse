"""
Deterministic forecasting metrics.

Evaluates point forecasts against actual values.
"""

from typing import Union

import numpy as np
import torch


def to_numpy(x: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Convert tensor to numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def rmse(
    predictions: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Root Mean Square Error.
    
    RMSE = sqrt(mean((predictions - targets)^2))
    
    Args:
        predictions: Predicted values
        targets: Actual values
        
    Returns:
        RMSE value
    """
    predictions = to_numpy(predictions).flatten()
    targets = to_numpy(targets).flatten()
    
    return float(np.sqrt(np.mean((predictions - targets) ** 2)))


def mae(
    predictions: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Mean Absolute Error.
    
    MAE = mean(|predictions - targets|)
    
    Args:
        predictions: Predicted values
        targets: Actual values
        
    Returns:
        MAE value
    """
    predictions = to_numpy(predictions).flatten()
    targets = to_numpy(targets).flatten()
    
    return float(np.mean(np.abs(predictions - targets)))


def mape(
    predictions: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
    epsilon: float = 1e-8,
) -> float:
    """
    Mean Absolute Percentage Error.
    
    MAPE = mean(|predictions - targets| / |targets|) * 100
    
    Args:
        predictions: Predicted values
        targets: Actual values (should be non-zero)
        epsilon: Small value to avoid division by zero
        
    Returns:
        MAPE value in percentage
    """
    predictions = to_numpy(predictions).flatten()
    targets = to_numpy(targets).flatten()
    
    # Avoid division by zero
    mask = np.abs(targets) > epsilon
    
    if not mask.any():
        return float("inf")
    
    mape_values = np.abs((predictions[mask] - targets[mask]) / (np.abs(targets[mask]) + epsilon))
    
    return float(np.mean(mape_values) * 100)


def nrmse(
    predictions: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
    normalization: str = "range",
) -> float:
    """
    Normalized Root Mean Square Error.
    
    Args:
        predictions: Predicted values
        targets: Actual values
        normalization: "range" (max-min), "mean", or "std"
        
    Returns:
        NRMSE value
    """
    predictions = to_numpy(predictions).flatten()
    targets = to_numpy(targets).flatten()
    
    rmse_val = rmse(predictions, targets)
    
    if normalization == "range":
        norm_factor = targets.max() - targets.min()
    elif normalization == "mean":
        norm_factor = np.abs(targets.mean())
    elif normalization == "std":
        norm_factor = targets.std()
    else:
        raise ValueError(f"Unknown normalization: {normalization}")
    
    if norm_factor == 0:
        return float("inf")
    
    return float(rmse_val / norm_factor)


def skill_score(
    predictions: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
    baseline: Union[np.ndarray, torch.Tensor],
    metric: str = "rmse",
) -> float:
    """
    Skill score relative to a baseline forecast.
    
    SS = 1 - error(predictions) / error(baseline)
    
    A positive skill score indicates improvement over baseline.
    
    Args:
        predictions: Predicted values
        targets: Actual values
        baseline: Baseline forecast (e.g., persistence, climatology)
        metric: Error metric to use ("rmse" or "mae")
        
    Returns:
        Skill score
    """
    if metric == "rmse":
        error_fn = rmse
    elif metric == "mae":
        error_fn = mae
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    pred_error = error_fn(predictions, targets)
    base_error = error_fn(baseline, targets)
    
    if base_error == 0:
        return 0.0 if pred_error == 0 else float("-inf")
    
    return float(1 - pred_error / base_error)


def r_squared(
    predictions: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Coefficient of determination (R²).
    
    R² = 1 - SS_res / SS_tot
    
    where SS_res = sum((targets - predictions)^2)
          SS_tot = sum((targets - mean(targets))^2)
    
    Args:
        predictions: Predicted values
        targets: Actual values
        
    Returns:
        R² value
    """
    predictions = to_numpy(predictions).flatten()
    targets = to_numpy(targets).flatten()
    
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    
    return float(1 - ss_res / ss_tot)


def bias(
    predictions: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Mean bias error.
    
    Bias = mean(predictions - targets)
    
    Positive bias means over-prediction, negative means under-prediction.
    
    Args:
        predictions: Predicted values
        targets: Actual values
        
    Returns:
        Bias value
    """
    predictions = to_numpy(predictions).flatten()
    targets = to_numpy(targets).flatten()
    
    return float(np.mean(predictions - targets))
