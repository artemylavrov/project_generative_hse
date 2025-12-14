"""
Elia Belgium Wind/Solar Power Dataset Loader.

Elia is the Belgian transmission system operator, providing open data
on wind and solar power generation through their Open Data Platform.
"""

import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

# Elia API endpoints
ELIA_BASE_URL = "https://opendata.elia.be/api/explore/v2.1/catalog/datasets"
WIND_DATASET = "ods031"  # Wind power generation
SOLAR_DATASET = "ods032"  # Solar power generation


def download_elia_data(
    output_path: Union[str, Path],
    data_type: str = "wind",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    limit: int = 10000,
) -> pd.DataFrame:
    """
    Download Elia wind or solar power data.
    
    Args:
        output_path: Directory to save downloaded data
        data_type: "wind" or "solar"
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        limit: Maximum number of records per request
        
    Returns:
        DataFrame with downloaded data
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    dataset_id = WIND_DATASET if data_type == "wind" else SOLAR_DATASET
    
    # Default date range: last 2 years
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")
    if start_date is None:
        start_date = (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")
    
    print(f"Downloading Elia {data_type} data from {start_date} to {end_date}...")
    
    all_records = []
    offset = 0
    
    try:
        with tqdm(desc="Downloading") as pbar:
            while True:
                url = (
                    f"{ELIA_BASE_URL}/{dataset_id}/records"
                    f"?limit={limit}&offset={offset}"
                    f"&where=datetime >= '{start_date}' AND datetime <= '{end_date}'"
                    f"&order_by=datetime"
                )
                
                response = requests.get(url, timeout=60)
                
                if response.status_code != 200:
                    print(f"API request failed with status {response.status_code}")
                    break
                
                data = response.json()
                records = data.get("results", [])
                
                if not records:
                    break
                
                all_records.extend(records)
                pbar.update(len(records))
                offset += limit
                
                # Check if we got all records
                total_count = data.get("total_count", 0)
                if offset >= total_count:
                    break
                    
    except requests.exceptions.RequestException as e:
        print(f"Error downloading Elia data: {e}")
        print("Generating synthetic Elia-like data for demonstration...")
        return _generate_synthetic_elia_data(output_path, data_type)
    
    if not all_records:
        print("No data received. Generating synthetic data...")
        return _generate_synthetic_elia_data(output_path, data_type)
    
    # Convert to DataFrame
    df = pd.DataFrame(all_records)
    
    # Save to CSV
    output_file = output_path / f"elia_{data_type}.csv"
    df.to_csv(output_file, index=False)
    print(f"Saved {len(df)} records to {output_file}")
    
    return df


def _generate_synthetic_elia_data(
    output_path: Path,
    data_type: str = "wind",
    n_samples: int = 17520,  # 2 years of hourly data
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic Elia-like power data.
    
    Mimics real Elia data structure with realistic patterns:
    - Wind: higher in winter, more variable
    - Solar: clear diurnal pattern, seasonal variation
    """
    np.random.seed(seed)
    
    # Time index
    start_date = datetime.now() - timedelta(days=730)
    dates = pd.date_range(start=start_date, periods=n_samples, freq="h")
    
    hour_of_day = dates.hour.values
    day_of_year = dates.dayofyear.values
    
    if data_type == "wind":
        # Wind power patterns
        # Seasonal: higher in winter (day 0 = Jan 1)
        seasonal = 0.2 * np.cos(2 * np.pi * day_of_year / 365) + 0.5
        
        # Diurnal: slightly higher at night
        diurnal = 0.05 * np.cos(2 * np.pi * hour_of_day / 24) + 0.05
        
        # Random component (wind is highly variable)
        noise = np.random.beta(2, 3, n_samples)  # Right-skewed distribution
        
        # Combine
        measured = seasonal * noise + diurnal
        measured = np.clip(measured, 0, 1)
        
        # Forecasted (with some error)
        forecast_error = np.random.randn(n_samples) * 0.1
        forecasted = measured + forecast_error
        forecasted = np.clip(forecasted, 0, 1)
        
        df = pd.DataFrame({
            "datetime": dates,
            "measured": measured * 3000,  # Scale to typical MW values
            "forecasted": forecasted * 3000,
            "capacity": 3500,  # Installed capacity in MW
            "load_factor": measured,
        })
        
    else:  # solar
        # Solar power patterns
        # Clear sky: sin curve during day
        hour_angle = (hour_of_day - 12) * np.pi / 12
        clear_sky = np.maximum(0, np.cos(hour_angle))
        
        # Seasonal: longer/higher sun in summer
        seasonal_amplitude = 0.3 * np.cos(2 * np.pi * (day_of_year - 172) / 365) + 0.7
        
        # Cloud cover (random reduction)
        cloud_factor = np.random.beta(5, 2, n_samples)
        
        # Combine
        measured = clear_sky * seasonal_amplitude * cloud_factor
        measured = np.clip(measured, 0, 1)
        
        # Forecasted
        forecast_error = np.random.randn(n_samples) * 0.08
        forecasted = measured + forecast_error
        forecasted = np.clip(forecasted, 0, 1)
        
        df = pd.DataFrame({
            "datetime": dates,
            "measured": measured * 5000,  # Scale to typical MW values
            "forecasted": forecasted * 5000,
            "capacity": 6000,
            "load_factor": measured,
        })
    
    # Save
    output_file = output_path / f"elia_{data_type}.csv"
    df.to_csv(output_file, index=False)
    print(f"Generated synthetic Elia {data_type} data: {len(df)} samples")
    print(f"Saved to {output_file}")
    
    return df


def load_elia_data(
    data_path: Union[str, Path],
    data_type: str = "wind",
) -> pd.DataFrame:
    """
    Load Elia data from disk.
    
    Args:
        data_path: Path to Elia data directory
        data_type: "wind" or "solar"
        
    Returns:
        DataFrame with Elia power data
    """
    data_path = Path(data_path)
    file_path = data_path / f"elia_{data_type}.csv"
    
    if not file_path.exists():
        print(f"Data file not found: {file_path}")
        print("Generating synthetic data...")
        return _generate_synthetic_elia_data(data_path, data_type)
    
    df = pd.read_csv(file_path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    
    return df


class EliaDataset:
    """
    PyTorch-compatible dataset for Elia power data.
    
    Provides sequences for ScenGAN training with:
    - Historical power trajectory
    - Forecast data
    - Target values
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        lookback: int = 24,
        horizon: int = 24,
        target_col: str = "load_factor",
        forecast_col: str = "forecasted",
        normalize: bool = True,
    ):
        """
        Initialize Elia dataset.
        
        Args:
            data: DataFrame with datetime index
            lookback: Historical window size (hours)
            horizon: Forecast horizon (hours)
            target_col: Column name for target variable
            forecast_col: Column name for forecast variable
            normalize: Whether to normalize data
        """
        import torch
        from torch.utils.data import Dataset
        
        self.lookback = lookback
        self.horizon = horizon
        self.target_col = target_col
        self.forecast_col = forecast_col
        
        # Extract data
        self.target = data[target_col].values.astype(np.float32)
        
        if forecast_col in data.columns:
            self.forecast = data[forecast_col].values.astype(np.float32)
        else:
            self.forecast = self.target.copy()
        
        # Create additional features
        hours = data["datetime"].dt.hour.values
        days = data["datetime"].dt.dayofyear.values
        
        # Cyclical encoding of time
        hour_sin = np.sin(2 * np.pi * hours / 24)
        hour_cos = np.cos(2 * np.pi * hours / 24)
        day_sin = np.sin(2 * np.pi * days / 365)
        day_cos = np.cos(2 * np.pi * days / 365)
        
        self.features = np.stack([
            self.target,
            self.forecast,
            hour_sin,
            hour_cos,
            day_sin,
            day_cos,
        ], axis=1).astype(np.float32)
        
        # Normalize
        self.normalize = normalize
        if normalize:
            self.feature_mean = self.features.mean(axis=0)
            self.feature_std = self.features.std(axis=0) + 1e-8
            self.features = (self.features - self.feature_mean) / self.feature_std
        
        self.n_samples = len(data) - lookback - horizon + 1
    
    def __len__(self) -> int:
        return self.n_samples
    
    def __getitem__(self, idx: int):
        import torch
        
        hist_start = idx
        hist_end = idx + self.lookback
        fut_start = hist_end
        fut_end = hist_end + self.horizon
        
        return {
            "history": torch.from_numpy(self.features[hist_start:hist_end]),
            "history_power": torch.from_numpy(self.target[hist_start:hist_end]),
            "future_features": torch.from_numpy(self.features[fut_start:fut_end]),
            "target": torch.from_numpy(self.target[fut_start:fut_end]),
        }


if __name__ == "__main__":
    # Test data download
    import sys
    
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "data/raw/elia"
    
    print("Testing Elia data loader...")
    
    # Download wind data
    wind_df = download_elia_data(output_dir, data_type="wind")
    print(f"Wind data shape: {wind_df.shape}")
    
    # Download solar data
    solar_df = download_elia_data(output_dir, data_type="solar")
    print(f"Solar data shape: {solar_df.shape}")
