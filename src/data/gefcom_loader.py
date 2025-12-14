"""
GEFCom2014 Wind Power Dataset Loader.

The GEFCom2014 dataset contains hourly wind power data from 10 zones (wind farms)
with meteorological variables (U10, U100, V10, V100) from ECMWF forecasts.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# GEFCom2014 dataset specifications
GEFCOM_ZONES = 10
GEFCOM_FEATURES = ["U10", "U100", "V10", "V100"]  # Wind components at 10m and 100m
GEFCOM_TARGET = "TARGETVAR"  # Normalized power output (0-1)


def load_gefcom2014(
    data_path: Union[str, Path],
    zones: Optional[List[int]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Load GEFCom2014 wind power dataset.
    
    Args:
        data_path: Path to the GEFCom2014 data directory
        zones: List of zone indices to load (1-10), None for all zones
        
    Returns:
        Dictionary mapping zone names to DataFrames with columns:
        - datetime: timestamp
        - U10, U100, V10, V100: wind components
        - TARGETVAR: normalized power output
    """
    data_path = Path(data_path)
    
    if zones is None:
        zones = list(range(1, GEFCOM_ZONES + 1))
    
    datasets = {}
    
    # Try different possible file structures
    possible_files = [
        data_path / "wind" / "Task1" / "train.csv",
        data_path / "Wind_Power" / "train.csv",
        data_path / "train.csv",
        data_path / "Task 1" / "train.csv",
    ]
    
    # Find the wind data file
    data_file = None
    for pf in possible_files:
        if pf.exists():
            data_file = pf
            break
    
    if data_file is None:
        # Generate synthetic data for demonstration
        print("GEFCom2014 data not found. Generating synthetic data for demonstration...")
        return _generate_synthetic_gefcom_data(zones)
    
    # Load the actual data
    df = pd.read_csv(data_file)
    
    # Parse datetime
    if "TIMESTAMP" in df.columns:
        df["datetime"] = pd.to_datetime(df["TIMESTAMP"])
    elif "date" in df.columns and "hour" in df.columns:
        df["datetime"] = pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"], unit="h")
    
    # Split by zone
    for zone_id in zones:
        zone_name = f"zone_{zone_id}"
        if "ZONEID" in df.columns:
            zone_df = df[df["ZONEID"] == zone_id].copy()
        else:
            zone_df = df.copy()
        
        zone_df = zone_df.sort_values("datetime").reset_index(drop=True)
        datasets[zone_name] = zone_df
    
    return datasets


def _generate_synthetic_gefcom_data(
    zones: List[int],
    n_samples: int = 8760,  # 1 year of hourly data
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Generate synthetic wind power data mimicking GEFCom2014 structure.
    
    Uses realistic wind patterns with:
    - Diurnal variation
    - Seasonal variation  
    - Spatial correlation between zones
    - Realistic wind-to-power conversion
    """
    np.random.seed(seed)
    
    # Time index
    start_date = pd.Timestamp("2012-01-01")
    dates = pd.date_range(start=start_date, periods=n_samples, freq="h")
    
    # Hour and day of year for temporal patterns
    hour_of_day = dates.hour
    day_of_year = dates.dayofyear
    
    datasets = {}
    
    # Base patterns (shared across zones with correlation)
    base_seasonal = 0.3 * np.sin(2 * np.pi * day_of_year / 365) + 0.7
    base_diurnal = 0.1 * np.sin(2 * np.pi * hour_of_day / 24) + 0.05
    
    for zone_id in zones:
        zone_name = f"zone_{zone_id}"
        
        # Add zone-specific variation
        zone_offset = np.random.uniform(-0.1, 0.1)
        zone_phase = np.random.uniform(-np.pi/6, np.pi/6)
        
        # Wind components (U and V at 10m and 100m)
        # U: West-East component, V: South-North component
        base_wind = 8 + 4 * base_seasonal + np.random.randn(n_samples) * 2
        
        U10 = base_wind * np.cos(zone_phase + np.random.randn(n_samples) * 0.3)
        V10 = base_wind * np.sin(zone_phase + np.random.randn(n_samples) * 0.3)
        
        # Wind at 100m is typically stronger (power law profile)
        height_factor = (100 / 10) ** 0.14
        U100 = U10 * height_factor + np.random.randn(n_samples) * 0.5
        V100 = V10 * height_factor + np.random.randn(n_samples) * 0.5
        
        # Calculate wind speed at hub height (100m)
        wind_speed = np.sqrt(U100**2 + V100**2)
        
        # Power curve: sigmoid-like transformation
        # P = 0 for v < 3 m/s (cut-in)
        # P increases for 3 < v < 12 m/s
        # P = 1 for 12 < v < 25 m/s
        # P = 0 for v > 25 m/s (cut-out)
        
        def power_curve(v):
            """Simplified wind turbine power curve."""
            power = np.zeros_like(v)
            # Cut-in to rated
            mask1 = (v >= 3) & (v < 12)
            power[mask1] = ((v[mask1] - 3) / 9) ** 3
            # Rated power
            mask2 = (v >= 12) & (v < 25)
            power[mask2] = 1.0
            return power
        
        # Apply power curve and add noise
        power = power_curve(wind_speed)
        power = power + zone_offset + base_diurnal
        power = np.clip(power + np.random.randn(n_samples) * 0.05, 0, 1)
        
        # Create DataFrame
        df = pd.DataFrame({
            "datetime": dates,
            "U10": U10,
            "U100": U100,
            "V10": V10,
            "V100": V100,
            "TARGETVAR": power,
        })
        
        datasets[zone_name] = df
    
    return datasets


class GEFComDataset(Dataset):
    """
    PyTorch Dataset for GEFCom2014 wind power data.
    
    Prepares sequences for ScenGAN training with:
    - Historical power trajectory (lookback window)
    - Meteorological features (forecast horizon)
    - Target power scenarios
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        lookback: int = 24,
        horizon: int = 24,
        n_scenarios: int = 100,
        feature_cols: Optional[List[str]] = None,
        target_col: str = "TARGETVAR",
        normalize: bool = True,
    ):
        """
        Initialize GEFCom dataset.
        
        Args:
            data: DataFrame with datetime index and feature/target columns
            lookback: Number of historical timesteps (hours)
            horizon: Forecast horizon (hours)
            n_scenarios: Number of scenarios to generate per sample
            feature_cols: List of feature column names
            target_col: Name of target column
            normalize: Whether to normalize features
        """
        self.lookback = lookback
        self.horizon = horizon
        self.n_scenarios = n_scenarios
        self.target_col = target_col
        
        if feature_cols is None:
            feature_cols = GEFCOM_FEATURES
        self.feature_cols = feature_cols
        
        # Extract features and target
        self.features = data[feature_cols].values.astype(np.float32)
        self.target = data[target_col].values.astype(np.float32)
        
        # Normalize
        self.normalize = normalize
        if normalize:
            self.feature_mean = self.features.mean(axis=0)
            self.feature_std = self.features.std(axis=0) + 1e-8
            self.features = (self.features - self.feature_mean) / self.feature_std
        
        # Calculate valid indices
        self.n_samples = len(data) - lookback - horizon + 1
        
    def __len__(self) -> int:
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a training sample.
        
        Returns:
            Dictionary with:
            - history: (lookback, n_features) historical features
            - history_power: (lookback,) historical power
            - future_features: (horizon, n_features) future meteorological features
            - target: (horizon,) target power values
        """
        # Historical data
        hist_start = idx
        hist_end = idx + self.lookback
        
        # Future data
        fut_start = hist_end
        fut_end = hist_end + self.horizon
        
        return {
            "history": torch.from_numpy(self.features[hist_start:hist_end]),
            "history_power": torch.from_numpy(self.target[hist_start:hist_end]),
            "future_features": torch.from_numpy(self.features[fut_start:fut_end]),
            "target": torch.from_numpy(self.target[fut_start:fut_end]),
        }
    
    def get_normalization_params(self) -> Dict[str, np.ndarray]:
        """Return normalization parameters for inverse transform."""
        return {
            "feature_mean": self.feature_mean,
            "feature_std": self.feature_std,
        }


def create_dataloaders(
    datasets: Dict[str, pd.DataFrame],
    lookback: int = 24,
    horizon: int = 24,
    batch_size: int = 32,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    num_workers: int = 4,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train/val/test dataloaders from zone datasets.
    
    Args:
        datasets: Dictionary of zone DataFrames
        lookback: Historical window size
        horizon: Forecast horizon
        batch_size: Batch size for training
        train_ratio: Fraction of data for training
        val_ratio: Fraction of data for validation
        num_workers: Number of dataloader workers
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    from torch.utils.data import DataLoader, ConcatDataset
    
    all_train = []
    all_val = []
    all_test = []
    
    for zone_name, df in datasets.items():
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]
        
        if len(train_df) > lookback + horizon:
            all_train.append(GEFComDataset(train_df, lookback, horizon))
        if len(val_df) > lookback + horizon:
            all_val.append(GEFComDataset(val_df, lookback, horizon))
        if len(test_df) > lookback + horizon:
            all_test.append(GEFComDataset(test_df, lookback, horizon))
    
    train_dataset = ConcatDataset(all_train) if all_train else None
    val_dataset = ConcatDataset(all_val) if all_val else None
    test_dataset = ConcatDataset(all_test) if all_test else None
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    ) if train_dataset else None
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    ) if val_dataset else None
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    ) if test_dataset else None
    
    return train_loader, val_loader, test_loader
