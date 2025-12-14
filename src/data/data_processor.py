"""
Data preprocessing and sequence creation for ScenGAN.

This module handles:
- Data normalization and scaling
- Sequence creation for time series
- Train/val/test splitting
- Feature engineering
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class TimeSeriesDataset(Dataset):
    """
    Generic time series dataset for ScenGAN.
    
    Creates overlapping sequences from time series data with:
    - Historical window (lookback)
    - Forecast horizon
    - Multiple features and targets
    """
    
    def __init__(
        self,
        data: np.ndarray,
        targets: np.ndarray,
        lookback: int = 24,
        horizon: int = 24,
        stride: int = 1,
    ):
        """
        Initialize time series dataset.
        
        Args:
            data: Feature array of shape (n_timesteps, n_features)
            targets: Target array of shape (n_timesteps,) or (n_timesteps, n_targets)
            lookback: Number of historical timesteps
            horizon: Number of future timesteps to predict
            stride: Step size between sequences
        """
        self.data = torch.from_numpy(data.astype(np.float32))
        
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)
        self.targets = torch.from_numpy(targets.astype(np.float32))
        
        self.lookback = lookback
        self.horizon = horizon
        self.stride = stride
        
        # Calculate valid indices
        self.n_samples = (len(data) - lookback - horizon) // stride + 1
    
    def __len__(self) -> int:
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = idx * self.stride
        hist_end = start + self.lookback
        fut_end = hist_end + self.horizon
        
        return {
            "history": self.data[start:hist_end],
            "history_power": self.targets[start:hist_end].squeeze(-1),
            "future_features": self.data[hist_end:fut_end],
            "target": self.targets[hist_end:fut_end].squeeze(-1),
        }


def create_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    lookback: int = 24,
    horizon: int = 24,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    batch_size: int = 32,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """
    Create train/val/test dataloaders from a DataFrame.
    
    Args:
        df: Input DataFrame with datetime index or column
        feature_cols: List of feature column names
        target_col: Target column name
        lookback: Historical window size
        horizon: Forecast horizon
        train_ratio: Training data fraction
        val_ratio: Validation data fraction
        batch_size: Batch size for dataloaders
        num_workers: Number of dataloader workers
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader, scalers)
    """
    # Extract features and target
    features = df[feature_cols].values
    targets = df[target_col].values
    
    # Calculate split indices
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    # Split data
    train_features = features[:train_end]
    train_targets = targets[:train_end]
    
    val_features = features[train_end:val_end]
    val_targets = targets[train_end:val_end]
    
    test_features = features[val_end:]
    test_targets = targets[val_end:]
    
    # Fit scalers on training data
    feature_scaler = StandardScaler()
    target_scaler = MinMaxScaler()
    
    train_features_scaled = feature_scaler.fit_transform(train_features)
    train_targets_scaled = target_scaler.fit_transform(train_targets.reshape(-1, 1)).ravel()
    
    val_features_scaled = feature_scaler.transform(val_features)
    val_targets_scaled = target_scaler.transform(val_targets.reshape(-1, 1)).ravel()
    
    test_features_scaled = feature_scaler.transform(test_features)
    test_targets_scaled = target_scaler.transform(test_targets.reshape(-1, 1)).ravel()
    
    # Create datasets
    train_dataset = TimeSeriesDataset(
        train_features_scaled, train_targets_scaled, lookback, horizon
    )
    val_dataset = TimeSeriesDataset(
        val_features_scaled, val_targets_scaled, lookback, horizon
    )
    test_dataset = TimeSeriesDataset(
        test_features_scaled, test_targets_scaled, lookback, horizon
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    scalers = {
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
    }
    
    return train_loader, val_loader, test_loader, scalers


def add_temporal_features(df: pd.DataFrame, datetime_col: str = "datetime") -> pd.DataFrame:
    """
    Add cyclical temporal features to DataFrame.
    
    Adds sin/cos encodings for:
    - Hour of day (24-hour cycle)
    - Day of week (7-day cycle)  
    - Day of year (365-day cycle)
    """
    df = df.copy()
    
    if datetime_col in df.columns:
        dt = pd.to_datetime(df[datetime_col])
        # Access via .dt accessor for Series
        hour = dt.dt.hour
        dow = dt.dt.dayofweek
        doy = dt.dt.dayofyear
    elif isinstance(df.index, pd.DatetimeIndex):
        dt = df.index
        hour = dt.hour
        dow = dt.dayofweek
        doy = dt.dayofyear
    else:
        raise ValueError(f"Cannot find datetime in column '{datetime_col}' or index")
    
    # Hour of day (24-hour cycle)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    
    # Day of week (7-day cycle)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    
    # Day of year (365-day cycle)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365)
    
    return df


def compute_wind_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute derived wind features from U/V components.
    
    Adds:
    - Wind speed at 10m and 100m
    - Wind direction at 10m and 100m
    - Wind shear (speed ratio 100m/10m)
    """
    df = df.copy()
    
    # Wind speed: sqrt(u^2 + v^2)
    if "U10" in df.columns and "V10" in df.columns:
        df["wind_speed_10"] = np.sqrt(df["U10"]**2 + df["V10"]**2)
        df["wind_dir_10"] = np.arctan2(df["V10"], df["U10"])
    
    if "U100" in df.columns and "V100" in df.columns:
        df["wind_speed_100"] = np.sqrt(df["U100"]**2 + df["V100"]**2)
        df["wind_dir_100"] = np.arctan2(df["V100"], df["U100"])
    
    # Wind shear
    if "wind_speed_10" in df.columns and "wind_speed_100" in df.columns:
        df["wind_shear"] = df["wind_speed_100"] / (df["wind_speed_10"] + 1e-6)
    
    return df


def prepare_all_datasets(
    raw_data_path: str = "data/raw",
    processed_data_path: str = "data/processed",
) -> None:
    """
    Prepare all datasets for training.
    
    Loads raw data, applies preprocessing, and saves processed data.
    """
    from .gefcom_loader import load_gefcom2014
    from .elia_loader import load_elia_data
    
    raw_path = Path(raw_data_path)
    processed_path = Path(processed_data_path)
    processed_path.mkdir(parents=True, exist_ok=True)
    
    # Process GEFCom2014 data
    print("Processing GEFCom2014 data...")
    gefcom_path = raw_path / "gefcom2014"
    
    if gefcom_path.exists() or True:  # Generate if not exists
        gefcom_data = load_gefcom2014(gefcom_path)
        
        for zone_name, df in gefcom_data.items():
            # Add temporal features
            df = add_temporal_features(df)
            
            # Add derived wind features
            df = compute_wind_features(df)
            
            # Save processed data
            output_file = processed_path / f"gefcom2014_{zone_name}.csv"
            df.to_csv(output_file, index=False)
            print(f"  Saved {zone_name}: {len(df)} samples")
    
    # Process Elia data
    print("Processing Elia data...")
    elia_path = raw_path / "elia"
    
    for data_type in ["wind", "solar"]:
        df = load_elia_data(elia_path, data_type)
        
        if df is not None and len(df) > 0:
            # Add temporal features
            df = add_temporal_features(df)
            
            # Save processed data
            output_file = processed_path / f"elia_{data_type}.csv"
            df.to_csv(output_file, index=False)
            print(f"  Saved elia_{data_type}: {len(df)} samples")
    
    print("Data preparation complete!")


if __name__ == "__main__":
    prepare_all_datasets()
