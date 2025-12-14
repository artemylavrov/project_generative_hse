"""
Tests for data loading and preprocessing.
"""

import pytest
import numpy as np
import pandas as pd
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.gefcom_loader import (
    load_gefcom2014,
    GEFComDataset,
    _generate_synthetic_gefcom_data,
)
from src.data.elia_loader import (
    _generate_synthetic_elia_data,
    EliaDataset,
)
from src.data.data_processor import (
    TimeSeriesDataset,
    create_sequences,
    add_temporal_features,
    compute_wind_features,
)


class TestSyntheticDataGeneration:
    """Test synthetic data generation."""
    
    def test_gefcom_synthetic_data(self):
        """Test GEFCom2014 synthetic data generation."""
        zones = [1, 2, 3]
        n_samples = 1000
        
        datasets = _generate_synthetic_gefcom_data(zones, n_samples=n_samples)
        
        assert len(datasets) == len(zones)
        
        for zone_name, df in datasets.items():
            assert len(df) == n_samples
            assert "datetime" in df.columns
            assert "U10" in df.columns
            assert "U100" in df.columns
            assert "V10" in df.columns
            assert "V100" in df.columns
            assert "TARGETVAR" in df.columns
            
            # Check power is normalized [0, 1]
            assert df["TARGETVAR"].min() >= 0
            assert df["TARGETVAR"].max() <= 1
    
    def test_elia_synthetic_wind_data(self, tmp_path):
        """Test Elia synthetic wind data generation."""
        df = _generate_synthetic_elia_data(tmp_path, data_type="wind", n_samples=1000)
        
        assert len(df) == 1000
        assert "datetime" in df.columns
        assert "measured" in df.columns
        assert "forecasted" in df.columns
        assert "load_factor" in df.columns
        
        # Check load factor is in [0, 1]
        assert df["load_factor"].min() >= 0
        assert df["load_factor"].max() <= 1
    
    def test_elia_synthetic_solar_data(self, tmp_path):
        """Test Elia synthetic solar data generation."""
        df = _generate_synthetic_elia_data(tmp_path, data_type="solar", n_samples=1000)
        
        assert len(df) == 1000
        
        # Solar should have zero values at night
        assert (df["load_factor"] == 0).any()


class TestDataPreprocessing:
    """Test data preprocessing functions."""
    
    def test_add_temporal_features(self):
        """Test temporal feature addition."""
        df = pd.DataFrame({
            "datetime": pd.date_range("2023-01-01", periods=100, freq="h"),
            "value": np.random.randn(100),
        })
        
        result = add_temporal_features(df)
        
        assert "hour_sin" in result.columns
        assert "hour_cos" in result.columns
        assert "dow_sin" in result.columns
        assert "dow_cos" in result.columns
        assert "doy_sin" in result.columns
        assert "doy_cos" in result.columns
        
        # Check sin/cos are in [-1, 1]
        assert result["hour_sin"].abs().max() <= 1
        assert result["hour_cos"].abs().max() <= 1
    
    def test_compute_wind_features(self):
        """Test wind feature computation."""
        df = pd.DataFrame({
            "U10": np.random.randn(100),
            "V10": np.random.randn(100),
            "U100": np.random.randn(100) * 1.5,
            "V100": np.random.randn(100) * 1.5,
        })
        
        result = compute_wind_features(df)
        
        assert "wind_speed_10" in result.columns
        assert "wind_speed_100" in result.columns
        assert "wind_dir_10" in result.columns
        assert "wind_dir_100" in result.columns
        assert "wind_shear" in result.columns
        
        # Wind speed should be non-negative
        assert (result["wind_speed_10"] >= 0).all()
        assert (result["wind_speed_100"] >= 0).all()


class TestTimeSeriesDataset:
    """Test TimeSeriesDataset."""
    
    def test_dataset_creation(self):
        """Test dataset creation."""
        n_samples = 200
        n_features = 4
        lookback = 24
        horizon = 24
        
        data = np.random.randn(n_samples, n_features).astype(np.float32)
        targets = np.random.rand(n_samples).astype(np.float32)
        
        dataset = TimeSeriesDataset(data, targets, lookback=lookback, horizon=horizon)
        
        expected_len = n_samples - lookback - horizon + 1
        assert len(dataset) == expected_len
    
    def test_dataset_getitem(self):
        """Test dataset __getitem__."""
        n_samples = 200
        n_features = 4
        lookback = 24
        horizon = 24
        
        data = np.random.randn(n_samples, n_features).astype(np.float32)
        targets = np.random.rand(n_samples).astype(np.float32)
        
        dataset = TimeSeriesDataset(data, targets, lookback=lookback, horizon=horizon)
        
        sample = dataset[0]
        
        assert "history" in sample
        assert "history_power" in sample
        assert "future_features" in sample
        assert "target" in sample
        
        assert sample["history"].shape == (lookback, n_features)
        assert sample["history_power"].shape == (lookback,)
        assert sample["future_features"].shape == (horizon, n_features)
        assert sample["target"].shape == (horizon,)
    
    def test_dataset_stride(self):
        """Test dataset with stride."""
        n_samples = 200
        n_features = 4
        lookback = 24
        horizon = 24
        stride = 2
        
        data = np.random.randn(n_samples, n_features).astype(np.float32)
        targets = np.random.rand(n_samples).astype(np.float32)
        
        dataset = TimeSeriesDataset(
            data, targets, lookback=lookback, horizon=horizon, stride=stride
        )
        
        expected_len = (n_samples - lookback - horizon) // stride + 1
        assert len(dataset) == expected_len


class TestGEFComDataset:
    """Test GEFComDataset."""
    
    def test_gefcom_dataset(self):
        """Test GEFCom dataset creation."""
        # Generate synthetic data
        datasets = _generate_synthetic_gefcom_data([1], n_samples=500)
        df = datasets["zone_1"]
        
        dataset = GEFComDataset(
            df,
            lookback=24,
            horizon=24,
            normalize=True,
        )
        
        assert len(dataset) > 0
        
        sample = dataset[0]
        
        assert "history" in sample
        assert "history_power" in sample
        assert "future_features" in sample
        assert "target" in sample
    
    def test_gefcom_normalization(self):
        """Test GEFCom dataset normalization."""
        datasets = _generate_synthetic_gefcom_data([1], n_samples=500)
        df = datasets["zone_1"]
        
        dataset = GEFComDataset(df, lookback=24, horizon=24, normalize=True)
        
        params = dataset.get_normalization_params()
        
        assert "feature_mean" in params
        assert "feature_std" in params
        assert len(params["feature_mean"]) == 4  # U10, U100, V10, V100


class TestCreateSequences:
    """Test create_sequences function."""
    
    def test_create_sequences(self):
        """Test dataloader creation."""
        # Create sample DataFrame
        n_samples = 500
        df = pd.DataFrame({
            "datetime": pd.date_range("2023-01-01", periods=n_samples, freq="h"),
            "feature1": np.random.randn(n_samples),
            "feature2": np.random.randn(n_samples),
            "target": np.random.rand(n_samples),
        })
        
        train_loader, val_loader, test_loader, scalers = create_sequences(
            df,
            feature_cols=["feature1", "feature2"],
            target_col="target",
            lookback=24,
            horizon=24,
            train_ratio=0.7,
            val_ratio=0.15,
            batch_size=16,
        )
        
        assert train_loader is not None
        assert val_loader is not None
        assert test_loader is not None
        
        # Check batch
        batch = next(iter(train_loader))
        assert batch["history"].shape[0] <= 16
        assert batch["history"].shape[1] == 24  # lookback
        assert batch["history"].shape[2] == 2   # n_features
        
        # Check scalers
        assert "feature_scaler" in scalers
        assert "target_scaler" in scalers


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
