"""
Probabilistic forecasting metrics.

Evaluates probabilistic forecasts including quantiles, scenarios,
and full predictive distributions.
"""

from typing import Optional, Union, List

import numpy as np
import torch


def to_numpy(x: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Convert tensor to numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def pinball_score(
    quantile_forecasts: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
    quantiles: Union[np.ndarray, torch.Tensor, List[float]],
) -> float:
    """
    Pinball loss (quantile loss).
    
    For each quantile q:
    L(q, y, y_hat) = q * max(y - y_hat, 0) + (1 - q) * max(y_hat - y, 0)
    
    Args:
        quantile_forecasts: Quantile predictions (n_samples, n_quantiles) or
                           (n_samples, n_quantiles, horizon)
        targets: Actual values (n_samples,) or (n_samples, horizon)
        quantiles: Quantile levels (n_quantiles,)
        
    Returns:
        Average pinball loss
    """
    quantile_forecasts = to_numpy(quantile_forecasts)
    targets = to_numpy(targets)
    quantiles = to_numpy(quantiles)
    
    # Handle different input shapes
    if quantile_forecasts.ndim == 2 and targets.ndim == 1:
        # (n_samples, n_quantiles) and (n_samples,)
        targets = targets[:, np.newaxis]  # (n_samples, 1)
        quantiles_broadcast = quantiles[np.newaxis, :]  # (1, n_quantiles)
    elif quantile_forecasts.ndim == 3 and targets.ndim == 2:
        # (n_samples, n_quantiles, horizon) and (n_samples, horizon)
        targets = targets[:, np.newaxis, :]  # (n_samples, 1, horizon)
        quantiles_broadcast = quantiles[np.newaxis, :, np.newaxis]  # (1, n_quantiles, 1)
    else:
        quantiles_broadcast = quantiles
    
    # Compute errors
    errors = targets - quantile_forecasts
    
    # Pinball loss for each quantile
    losses = np.where(
        errors >= 0,
        quantiles_broadcast * errors,
        (quantiles_broadcast - 1) * errors
    )
    
    return float(np.mean(losses))


def crps(
    scenarios: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Continuous Ranked Probability Score (CRPS).
    
    Measures the quality of probabilistic forecasts by comparing
    the predicted cumulative distribution with the observed value.
    
    CRPS = E[|X - y|] - 0.5 * E[|X - X'|]
    
    where X, X' are independent samples from the forecast distribution.
    
    Args:
        scenarios: Generated scenarios (n_samples, n_scenarios) or 
                   (n_samples, n_scenarios, horizon)
        targets: Actual values (n_samples,) or (n_samples, horizon)
        
    Returns:
        Average CRPS
    """
    scenarios = to_numpy(scenarios)
    targets = to_numpy(targets)
    
    # Handle different input shapes
    if scenarios.ndim == 2 and targets.ndim == 1:
        # (n_samples, n_scenarios) and (n_samples,)
        pass
    elif scenarios.ndim == 3 and targets.ndim == 2:
        # (n_samples, n_scenarios, horizon) and (n_samples, horizon)
        # Flatten the horizon dimension
        n_samples, n_scenarios, horizon = scenarios.shape
        scenarios = scenarios.reshape(n_samples * horizon, n_scenarios)
        targets = targets.reshape(n_samples * horizon)
    
    n_samples, n_scenarios = scenarios.shape
    
    # E[|X - y|]: Average absolute error
    abs_errors = np.abs(scenarios - targets[:, np.newaxis])
    term1 = np.mean(abs_errors, axis=1)
    
    # E[|X - X'|]: Average pairwise difference between scenarios
    # Efficient computation using sorted scenarios
    sorted_scenarios = np.sort(scenarios, axis=1)
    
    # For uniform distribution of scenarios:
    # E[|X - X'|] = 2 * sum_{i=1}^{n} (2i - n - 1) * x_{(i)} / (n * (n-1))
    weights = 2 * np.arange(1, n_scenarios + 1) - n_scenarios - 1
    term2 = np.sum(sorted_scenarios * weights, axis=1) / (n_scenarios * (n_scenarios - 1))
    
    crps_values = term1 - term2
    
    return float(np.mean(crps_values))


def crps_ensemble(
    ensemble: Union[np.ndarray, torch.Tensor],
    target: Union[float, np.ndarray, torch.Tensor],
) -> float:
    """
    CRPS for a single ensemble forecast.
    
    Uses the exact formula for discrete ensemble:
    CRPS = (1/M) * sum_i |x_i - y| - (1/2M²) * sum_{i,j} |x_i - x_j|
    
    Args:
        ensemble: Ensemble members (M,)
        target: Observed value (scalar)
        
    Returns:
        CRPS value
    """
    ensemble = to_numpy(ensemble).flatten()
    target = float(to_numpy(target))
    
    M = len(ensemble)
    
    # First term
    term1 = np.mean(np.abs(ensemble - target))
    
    # Second term - pairwise differences
    sorted_ens = np.sort(ensemble)
    
    # Efficient computation
    weights = 2 * np.arange(1, M + 1) - M - 1
    term2 = np.sum(sorted_ens * weights) / (M * M)
    
    return float(term1 - term2)


def average_probability_deviation(
    quantile_forecasts: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
    quantiles: Union[np.ndarray, torch.Tensor, List[float]],
) -> float:
    """
    Average Probability Deviation (APD).
    
    Measures the calibration of quantile forecasts by comparing
    the nominal coverage with the actual coverage.
    
    APD = (1/K) * sum_k |observed_coverage_k - nominal_coverage_k|
    
    Args:
        quantile_forecasts: Quantile predictions (n_samples, n_quantiles)
        targets: Actual values (n_samples,)
        quantiles: Quantile levels
        
    Returns:
        APD value
    """
    quantile_forecasts = to_numpy(quantile_forecasts)
    targets = to_numpy(targets)
    quantiles = to_numpy(quantiles)
    
    if quantile_forecasts.ndim == 3:
        # Flatten to (n_samples * horizon, n_quantiles)
        n_samples, n_quantiles, horizon = quantile_forecasts.shape
        quantile_forecasts = quantile_forecasts.transpose(0, 2, 1).reshape(-1, n_quantiles)
        targets = targets.flatten()
    
    n_samples = len(targets)
    n_quantiles = len(quantiles)
    
    deviations = []
    
    for i, q in enumerate(quantiles):
        # Nominal coverage (should be q)
        nominal = q
        
        # Observed coverage (fraction of targets below quantile forecast)
        observed = np.mean(targets <= quantile_forecasts[:, i])
        
        deviations.append(np.abs(observed - nominal))
    
    return float(np.mean(deviations))


def reliability_diagram_data(
    quantile_forecasts: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
    quantiles: Union[np.ndarray, torch.Tensor, List[float]],
) -> tuple:
    """
    Compute data for reliability diagram.
    
    Returns:
        Tuple of (nominal_coverage, observed_coverage) arrays
    """
    quantile_forecasts = to_numpy(quantile_forecasts)
    targets = to_numpy(targets)
    quantiles = to_numpy(quantiles)
    
    if quantile_forecasts.ndim == 3:
        n_samples, n_quantiles, horizon = quantile_forecasts.shape
        quantile_forecasts = quantile_forecasts.transpose(0, 2, 1).reshape(-1, n_quantiles)
        targets = targets.flatten()
    
    observed = []
    
    for i, q in enumerate(quantiles):
        obs = np.mean(targets <= quantile_forecasts[:, i])
        observed.append(obs)
    
    return quantiles, np.array(observed)


def interval_coverage_probability(
    lower: Union[np.ndarray, torch.Tensor],
    upper: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Interval Coverage Probability (ICP).
    
    Measures what fraction of actual values fall within prediction intervals.
    
    Args:
        lower: Lower bound of prediction interval
        upper: Upper bound of prediction interval
        targets: Actual values
        
    Returns:
        Coverage probability (0 to 1)
    """
    lower = to_numpy(lower).flatten()
    upper = to_numpy(upper).flatten()
    targets = to_numpy(targets).flatten()
    
    within_interval = (targets >= lower) & (targets <= upper)
    
    return float(np.mean(within_interval))


def interval_width(
    lower: Union[np.ndarray, torch.Tensor],
    upper: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Average Interval Width (AIW).
    
    Measures the average width of prediction intervals.
    Narrower intervals are preferred (given adequate coverage).
    
    Args:
        lower: Lower bound of prediction interval
        upper: Upper bound of prediction interval
        
    Returns:
        Average interval width
    """
    lower = to_numpy(lower).flatten()
    upper = to_numpy(upper).flatten()
    
    return float(np.mean(upper - lower))


def winkler_score(
    lower: Union[np.ndarray, torch.Tensor],
    upper: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
    alpha: float = 0.1,
) -> float:
    """
    Winkler Score for prediction intervals.
    
    Combines interval width with coverage penalty.
    
    Args:
        lower: Lower bound of prediction interval
        upper: Upper bound of prediction interval
        targets: Actual values
        alpha: Significance level (e.g., 0.1 for 90% interval)
        
    Returns:
        Winkler score (lower is better)
    """
    lower = to_numpy(lower).flatten()
    upper = to_numpy(upper).flatten()
    targets = to_numpy(targets).flatten()
    
    width = upper - lower
    
    # Penalties for observations outside interval
    below = targets < lower
    above = targets > upper
    
    penalty_below = (2 / alpha) * (lower - targets) * below
    penalty_above = (2 / alpha) * (targets - upper) * above
    
    score = width + penalty_below + penalty_above
    
    return float(np.mean(score))


def energy_score(
    scenarios: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Energy Score for multivariate probabilistic forecasts.
    
    Generalization of CRPS to multivariate forecasts.
    
    ES = E[||X - y||] - 0.5 * E[||X - X'||]
    
    where || || is the Euclidean norm.
    
    Args:
        scenarios: Generated scenarios (n_samples, n_scenarios, d)
        targets: Actual values (n_samples, d)
        
    Returns:
        Average energy score
    """
    scenarios = to_numpy(scenarios)
    targets = to_numpy(targets)
    
    if scenarios.ndim == 2:
        scenarios = scenarios[:, :, np.newaxis]
    if targets.ndim == 1:
        targets = targets[:, np.newaxis]
    
    n_samples, n_scenarios, d = scenarios.shape
    
    # Term 1: E[||X - y||]
    diff_to_target = scenarios - targets[:, np.newaxis, :]
    term1 = np.mean(np.linalg.norm(diff_to_target, axis=2), axis=1)
    
    # Term 2: E[||X - X'||] using subsample
    n_pairs = min(n_scenarios, 100)
    term2 = np.zeros(n_samples)
    
    for i in range(n_pairs):
        for j in range(i + 1, n_pairs):
            diff = scenarios[:, i, :] - scenarios[:, j, :]
            term2 += np.linalg.norm(diff, axis=1)
    
    n_pairs_total = n_pairs * (n_pairs - 1) / 2
    term2 = term2 / n_pairs_total if n_pairs_total > 0 else 0
    
    es_values = term1 - 0.5 * term2
    
    return float(np.mean(es_values))
