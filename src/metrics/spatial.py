"""
Spatial and scenario-based metrics.

Evaluates the spatial and temporal correlation structure
of generated scenarios compared to real data.
"""

from typing import Optional, Union

import numpy as np
import torch
from scipy import stats


def to_numpy(x: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Convert tensor to numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def vk_score(
    scenarios: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
    k: int = 10,
) -> float:
    """
    Variogram Score (VKscore).
    
    Measures how well the generated scenarios capture the
    spatial/temporal correlation structure of the data.
    
    VK = (1/K) * sum_k (|γ_s(k) - γ_o(k)|)
    
    where γ_s and γ_o are the variograms of scenarios and observations.
    
    The variogram measures how the variance of differences changes
    with lag (spatial or temporal distance).
    
    Args:
        scenarios: Generated scenarios (n_samples, n_scenarios, horizon)
        targets: Actual values (n_samples, horizon)
        k: Maximum lag for variogram computation
        
    Returns:
        VK score (lower is better)
    """
    scenarios = to_numpy(scenarios)
    targets = to_numpy(targets)
    
    if scenarios.ndim == 2:
        scenarios = scenarios[:, np.newaxis, :]
    
    n_samples, n_scenarios, horizon = scenarios.shape
    
    k = min(k, horizon - 1)
    
    # Compute variogram for targets
    target_variogram = []
    for lag in range(1, k + 1):
        diff = targets[:, lag:] - targets[:, :-lag]
        gamma = 0.5 * np.mean(diff ** 2)
        target_variogram.append(gamma)
    
    target_variogram = np.array(target_variogram)
    
    # Compute variogram for scenarios (average across scenarios)
    scenario_variogram = []
    for lag in range(1, k + 1):
        diff = scenarios[:, :, lag:] - scenarios[:, :, :-lag]
        gamma = 0.5 * np.mean(diff ** 2)
        scenario_variogram.append(gamma)
    
    scenario_variogram = np.array(scenario_variogram)
    
    # Compute VK score
    vk = np.mean(np.abs(scenario_variogram - target_variogram))
    
    return float(vk)


def temporal_correlation_score(
    scenarios: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Temporal Correlation Score.
    
    Compares the autocorrelation structure of generated scenarios
    with that of real observations.
    
    Args:
        scenarios: Generated scenarios (n_samples, n_scenarios, horizon)
        targets: Actual values (n_samples, horizon)
        
    Returns:
        Correlation score (higher is better, max 1.0)
    """
    scenarios = to_numpy(scenarios)
    targets = to_numpy(targets)
    
    if scenarios.ndim == 2:
        scenarios = scenarios[:, np.newaxis, :]
    
    n_samples, n_scenarios, horizon = scenarios.shape
    
    # Compute autocorrelation for targets
    target_flat = targets.flatten()
    
    def autocorr(x, max_lag):
        result = []
        x_centered = x - np.mean(x)
        for lag in range(max_lag):
            if lag == 0:
                result.append(1.0)
            else:
                corr = np.corrcoef(x_centered[:-lag], x_centered[lag:])[0, 1]
                result.append(corr if not np.isnan(corr) else 0.0)
        return np.array(result)
    
    max_lag = min(24, horizon)
    target_acf = autocorr(target_flat, max_lag)
    
    # Compute autocorrelation for scenarios
    scenario_flat = scenarios.flatten()
    scenario_acf = autocorr(scenario_flat, max_lag)
    
    # Correlation between ACF patterns
    if len(target_acf) > 1:
        score = np.corrcoef(target_acf, scenario_acf)[0, 1]
        return float(score) if not np.isnan(score) else 0.0
    
    return 1.0


def scenario_diversity(
    scenarios: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Scenario Diversity Score.
    
    Measures the diversity of generated scenarios.
    Higher diversity indicates better uncertainty representation.
    
    Args:
        scenarios: Generated scenarios (n_samples, n_scenarios, horizon)
        
    Returns:
        Diversity score (average pairwise distance between scenarios)
    """
    scenarios = to_numpy(scenarios)
    
    if scenarios.ndim == 2:
        scenarios = scenarios[:, np.newaxis, :]
    
    n_samples, n_scenarios, horizon = scenarios.shape
    
    # Compute average pairwise distance between scenarios
    total_distance = 0
    n_pairs = 0
    
    for i in range(min(n_scenarios, 50)):
        for j in range(i + 1, min(n_scenarios, 50)):
            diff = scenarios[:, i, :] - scenarios[:, j, :]
            distance = np.mean(np.sqrt(np.mean(diff ** 2, axis=1)))
            total_distance += distance
            n_pairs += 1
    
    if n_pairs == 0:
        return 0.0
    
    return float(total_distance / n_pairs)


def energy_score(
    scenarios: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
    beta: float = 1.0,
) -> float:
    """
    Energy Score for multivariate probabilistic forecasts.
    
    Generalization of CRPS to multivariate settings.
    
    ES = E[||X - y||^β] - 0.5 * E[||X - X'||^β]
    
    Args:
        scenarios: Generated scenarios (n_samples, n_scenarios, horizon)
        targets: Actual values (n_samples, horizon)
        beta: Exponent parameter (default 1.0)
        
    Returns:
        Energy score
    """
    scenarios = to_numpy(scenarios)
    targets = to_numpy(targets)
    
    if scenarios.ndim == 2:
        scenarios = scenarios[:, np.newaxis, :]
    
    n_samples, n_scenarios, horizon = scenarios.shape
    
    # Term 1: E[||X - y||^β]
    diff_to_target = scenarios - targets[:, np.newaxis, :]
    norms = np.linalg.norm(diff_to_target, axis=2)
    term1 = np.mean(norms ** beta, axis=1)
    
    # Term 2: E[||X - X'||^β]
    # Use sampling for efficiency
    n_pairs = min(n_scenarios, 50)
    term2 = np.zeros(n_samples)
    count = 0
    
    for i in range(n_pairs):
        for j in range(i + 1, n_pairs):
            diff = scenarios[:, i, :] - scenarios[:, j, :]
            norms = np.linalg.norm(diff, axis=1)
            term2 += norms ** beta
            count += 1
    
    if count > 0:
        term2 /= count
    
    es = term1 - 0.5 * term2
    
    return float(np.mean(es))


def scenario_spread_skill(
    scenarios: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Spread-Skill Ratio.
    
    Compares the spread of scenarios (uncertainty) with forecast error.
    Ideally, spread should match RMSE (ratio = 1).
    
    Args:
        scenarios: Generated scenarios (n_samples, n_scenarios, horizon)
        targets: Actual values (n_samples, horizon)
        
    Returns:
        Spread-skill ratio
    """
    scenarios = to_numpy(scenarios)
    targets = to_numpy(targets)
    
    if scenarios.ndim == 2:
        scenarios = scenarios[:, np.newaxis, :]
    
    # Spread: average standard deviation of scenarios
    spread = np.mean(np.std(scenarios, axis=1))
    
    # Skill: RMSE of mean forecast
    mean_forecast = np.mean(scenarios, axis=1)
    rmse = np.sqrt(np.mean((mean_forecast - targets) ** 2))
    
    if rmse == 0:
        return float("inf") if spread > 0 else 1.0
    
    return float(spread / rmse)


def rank_histogram(
    scenarios: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
    n_bins: Optional[int] = None,
) -> tuple:
    """
    Compute rank histogram for calibration assessment.
    
    For a well-calibrated probabilistic forecast, the rank of the
    observation among the ensemble members should be uniform.
    
    Args:
        scenarios: Generated scenarios (n_samples, n_scenarios, horizon)
        targets: Actual values (n_samples, horizon)
        n_bins: Number of bins (default: n_scenarios + 1)
        
    Returns:
        Tuple of (bin_edges, histogram_counts)
    """
    scenarios = to_numpy(scenarios)
    targets = to_numpy(targets)
    
    if scenarios.ndim == 2:
        scenarios = scenarios[:, np.newaxis, :]
    
    n_samples, n_scenarios, horizon = scenarios.shape
    
    if n_bins is None:
        n_bins = n_scenarios + 1
    
    # Compute rank of observation in ensemble
    ranks = []
    
    for i in range(n_samples):
        for t in range(horizon):
            ens = scenarios[i, :, t]
            obs = targets[i, t]
            rank = np.sum(ens < obs)
            ranks.append(rank)
    
    ranks = np.array(ranks)
    
    # Create histogram
    hist, bin_edges = np.histogram(ranks, bins=n_bins, range=(0, n_scenarios))
    
    return bin_edges, hist


def rank_histogram_deviation(
    scenarios: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Rank Histogram Deviation from uniformity.
    
    Measures how far the rank histogram is from uniform distribution.
    Lower is better (0 = perfectly calibrated).
    
    Args:
        scenarios: Generated scenarios
        targets: Actual values
        
    Returns:
        Deviation score
    """
    bin_edges, hist = rank_histogram(scenarios, targets)
    
    # Expected uniform counts
    n_total = hist.sum()
    n_bins = len(hist)
    expected = n_total / n_bins
    
    # Chi-squared like deviation
    deviation = np.sum((hist - expected) ** 2) / expected
    
    # Normalize by number of bins
    return float(deviation / n_bins)
