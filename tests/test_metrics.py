"""
Tests for evaluation metrics.
"""

import pytest
import numpy as np
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.metrics.deterministic import (
    rmse,
    mae,
    mape,
    nrmse,
    skill_score,
    r_squared,
    bias,
)
from src.metrics.probabilistic import (
    pinball_score,
    crps,
    crps_ensemble,
    average_probability_deviation,
    reliability_diagram_data,
    interval_coverage_probability,
    interval_width,
    winkler_score,
)
from src.metrics.spatial import (
    vk_score,
    temporal_correlation_score,
    scenario_diversity,
    energy_score,
    scenario_spread_skill,
    rank_histogram,
    rank_histogram_deviation,
)


class TestDeterministicMetrics:
    """Test deterministic forecast metrics."""
    
    def test_rmse_perfect(self):
        """RMSE should be 0 for perfect predictions."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = y_true.copy()
        
        assert rmse(y_pred, y_true) == 0.0
    
    def test_rmse_numpy(self):
        """Test RMSE with numpy arrays."""
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 2.5, 3.5])
        
        expected = np.sqrt(np.mean((y_pred - y_true) ** 2))
        assert np.isclose(rmse(y_pred, y_true), expected)
    
    def test_rmse_torch(self):
        """Test RMSE with torch tensors."""
        y_true = torch.tensor([1.0, 2.0, 3.0])
        y_pred = torch.tensor([1.5, 2.5, 3.5])
        
        result = rmse(y_pred, y_true)
        assert isinstance(result, float)
        assert result > 0
    
    def test_mae(self):
        """Test MAE."""
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 3.1])
        
        assert np.isclose(mae(y_pred, y_true), 0.1)
    
    def test_mape(self):
        """Test MAPE."""
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([110.0, 220.0, 330.0])
        
        # 10% error for all
        assert np.isclose(mape(y_pred, y_true), 10.0)
    
    def test_nrmse(self):
        """Test normalized RMSE."""
        y_true = np.array([0.0, 0.5, 1.0])
        y_pred = np.array([0.1, 0.5, 0.9])
        
        result = nrmse(y_pred, y_true, normalization="range")
        assert 0 < result < 1
    
    def test_skill_score(self):
        """Test skill score."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.1, 3.1, 4.1, 5.1])  # Good prediction
        baseline = np.array([1.5, 2.5, 3.5, 4.5, 5.5])  # Worse baseline
        
        ss = skill_score(y_pred, y_true, baseline)
        assert ss > 0  # Better than baseline
    
    def test_r_squared_perfect(self):
        """R² should be 1 for perfect predictions."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = y_true.copy()
        
        assert np.isclose(r_squared(y_pred, y_true), 1.0)
    
    def test_bias(self):
        """Test bias calculation."""
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 3.1])  # Over-prediction
        
        b = bias(y_pred, y_true)
        assert np.isclose(b, 0.1)


class TestProbabilisticMetrics:
    """Test probabilistic forecast metrics."""
    
    def test_pinball_score(self):
        """Test pinball loss."""
        # Create quantile forecasts
        n_samples = 100
        n_quantiles = 9
        
        targets = np.random.rand(n_samples)
        quantiles = np.linspace(0.1, 0.9, n_quantiles)
        
        # Create forecasts around targets
        quantile_forecasts = np.zeros((n_samples, n_quantiles))
        for i, q in enumerate(quantiles):
            quantile_forecasts[:, i] = targets + (q - 0.5) * 0.5
        
        score = pinball_score(quantile_forecasts, targets, quantiles)
        
        assert score >= 0
        assert np.isfinite(score)
    
    def test_crps(self):
        """Test CRPS."""
        n_samples = 50
        n_scenarios = 100
        
        targets = np.random.rand(n_samples)
        # Scenarios centered around targets
        scenarios = targets[:, np.newaxis] + np.random.randn(n_samples, n_scenarios) * 0.1
        
        score = crps(scenarios, targets)
        
        assert score >= 0
        assert np.isfinite(score)
    
    def test_crps_perfect(self):
        """CRPS should be 0 for perfect predictions."""
        n_samples = 10
        targets = np.random.rand(n_samples)
        # All scenarios equal to target
        scenarios = np.tile(targets[:, np.newaxis], (1, 50))
        
        score = crps(scenarios, targets)
        
        assert np.isclose(score, 0.0, atol=1e-6)
    
    def test_crps_ensemble(self):
        """Test single ensemble CRPS."""
        ensemble = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        target = 0.3
        
        score = crps_ensemble(ensemble, target)
        
        assert score >= 0
        assert np.isfinite(score)
    
    def test_apd(self):
        """Test Average Probability Deviation."""
        n_samples = 100
        quantiles = np.linspace(0.1, 0.9, 9)
        
        targets = np.random.rand(n_samples)
        
        # Create well-calibrated forecasts
        quantile_forecasts = np.zeros((n_samples, len(quantiles)))
        for i, q in enumerate(quantiles):
            quantile_forecasts[:, i] = np.percentile(targets, q * 100)
        
        apd = average_probability_deviation(quantile_forecasts, targets, quantiles)
        
        assert apd >= 0
        assert apd <= 1  # Should be small for calibrated forecasts
    
    def test_reliability_diagram_data(self):
        """Test reliability diagram data computation."""
        n_samples = 100
        quantiles = np.array([0.1, 0.5, 0.9])
        
        targets = np.random.rand(n_samples)
        quantile_forecasts = np.stack([
            targets - 0.3,  # Lower than target
            targets,        # Equal to target
            targets + 0.3,  # Higher than target
        ], axis=1)
        
        nominal, observed = reliability_diagram_data(
            quantile_forecasts, targets, quantiles
        )
        
        assert len(nominal) == len(quantiles)
        assert len(observed) == len(quantiles)
        assert all(0 <= o <= 1 for o in observed)
    
    def test_interval_coverage(self):
        """Test interval coverage probability."""
        targets = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
        lower = np.array([0.4, 0.5, 0.6, 0.7, 0.8])
        upper = np.array([0.6, 0.7, 0.8, 0.9, 1.0])
        
        icp = interval_coverage_probability(lower, upper, targets)
        
        assert icp == 1.0  # All targets within intervals
    
    def test_interval_width(self):
        """Test average interval width."""
        lower = np.array([0.0, 0.1, 0.2])
        upper = np.array([0.4, 0.5, 0.6])
        
        aiw = interval_width(lower, upper)
        
        assert np.isclose(aiw, 0.4)
    
    def test_winkler_score(self):
        """Test Winkler score."""
        targets = np.array([0.5, 0.5, 0.5])
        lower = np.array([0.3, 0.3, 0.3])
        upper = np.array([0.7, 0.7, 0.7])
        
        ws = winkler_score(lower, upper, targets, alpha=0.1)
        
        # All within interval, so score equals width
        assert np.isclose(ws, 0.4)


class TestSpatialMetrics:
    """Test spatial and scenario-based metrics."""
    
    def test_vk_score(self):
        """Test variogram score."""
        n_samples = 50
        n_scenarios = 100
        horizon = 24
        
        targets = np.random.rand(n_samples, horizon)
        scenarios = targets[:, np.newaxis, :] + np.random.randn(n_samples, n_scenarios, horizon) * 0.1
        
        vk = vk_score(scenarios, targets)
        
        assert np.isfinite(vk)
    
    def test_temporal_correlation_score(self):
        """Test temporal correlation score."""
        n_samples = 50
        n_scenarios = 100
        horizon = 24
        
        targets = np.random.rand(n_samples, horizon)
        scenarios = targets[:, np.newaxis, :] + np.random.randn(n_samples, n_scenarios, horizon) * 0.1
        
        score = temporal_correlation_score(scenarios, targets)
        
        assert -1 <= score <= 1
    
    def test_scenario_diversity(self):
        """Test scenario diversity."""
        n_samples = 10
        n_scenarios = 50
        horizon = 24
        
        # Diverse scenarios
        scenarios = np.random.rand(n_samples, n_scenarios, horizon)
        
        diversity = scenario_diversity(scenarios)
        
        assert diversity > 0
    
    def test_scenario_diversity_low(self):
        """Test diversity with similar scenarios."""
        n_samples = 10
        n_scenarios = 50
        horizon = 24
        
        # Very similar scenarios
        base = np.random.rand(n_samples, 1, horizon)
        scenarios = base + np.random.randn(n_samples, n_scenarios, horizon) * 0.01
        
        diversity_low = scenario_diversity(scenarios)
        
        # Create more diverse scenarios
        scenarios_diverse = np.random.rand(n_samples, n_scenarios, horizon)
        diversity_high = scenario_diversity(scenarios_diverse)
        
        assert diversity_low < diversity_high
    
    def test_energy_score(self):
        """Test energy score."""
        n_samples = 20
        n_scenarios = 50
        horizon = 24
        
        targets = np.random.rand(n_samples, horizon)
        scenarios = targets[:, np.newaxis, :] + np.random.randn(n_samples, n_scenarios, horizon) * 0.1
        
        es = energy_score(scenarios, targets)
        
        assert np.isfinite(es)
    
    def test_spread_skill(self):
        """Test spread-skill ratio."""
        n_samples = 50
        n_scenarios = 100
        horizon = 24
        
        targets = np.random.rand(n_samples, horizon)
        scenarios = targets[:, np.newaxis, :] + np.random.randn(n_samples, n_scenarios, horizon) * 0.1
        
        ss = scenario_spread_skill(scenarios, targets)
        
        assert np.isfinite(ss)
        assert ss > 0
    
    def test_rank_histogram(self):
        """Test rank histogram computation."""
        n_samples = 50
        n_scenarios = 21
        horizon = 24
        
        targets = np.random.rand(n_samples, horizon)
        scenarios = np.random.rand(n_samples, n_scenarios, horizon)
        
        bin_edges, counts = rank_histogram(scenarios, targets)
        
        assert len(counts) == n_scenarios + 1
        assert counts.sum() == n_samples * horizon
    
    def test_rank_histogram_deviation(self):
        """Test rank histogram deviation from uniformity."""
        n_samples = 100
        n_scenarios = 21
        horizon = 24
        
        targets = np.random.rand(n_samples, horizon)
        scenarios = np.random.rand(n_samples, n_scenarios, horizon)
        
        deviation = rank_histogram_deviation(scenarios, targets)
        
        assert np.isfinite(deviation)
        assert deviation >= 0


class TestMetricConsistency:
    """Test consistency between metrics."""
    
    def test_rmse_mae_relationship(self):
        """RMSE should be >= MAE."""
        y_true = np.random.rand(100)
        y_pred = y_true + np.random.randn(100) * 0.1
        
        assert rmse(y_pred, y_true) >= mae(y_pred, y_true)
    
    def test_crps_pinball_relationship(self):
        """CRPS should be close to average pinball score."""
        n_samples = 100
        n_scenarios = 100
        
        targets = np.random.rand(n_samples)
        scenarios = targets[:, np.newaxis] + np.random.randn(n_samples, n_scenarios) * 0.1
        
        crps_val = crps(scenarios, targets)
        
        # Compute quantile forecasts from scenarios
        quantiles = np.linspace(0.01, 0.99, 99)
        quantile_forecasts = np.quantile(scenarios, quantiles, axis=1).T
        
        pinball_val = pinball_score(quantile_forecasts, targets, quantiles)
        
        # They should be related (CRPS ≈ 2 * integral of pinball)
        assert np.isclose(crps_val, 2 * pinball_val, rtol=0.3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
