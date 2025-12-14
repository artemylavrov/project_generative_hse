"""
Main training script for ScenGAN.

Usage:
    python -m src.training.train_scengan --dataset gefcom2014
    python -m src.training.train_scengan --dataset elia --data-type wind
"""

import argparse
import sys
from pathlib import Path

import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.gefcom_loader import load_gefcom2014, create_dataloaders
from src.data.elia_loader import load_elia_data, EliaDataset
from src.data.data_processor import create_sequences, add_temporal_features, compute_wind_features
from src.models.scengan import create_scengan
from src.training.trainer import ScenGANTrainer
from src.utils.config import Config, get_gefcom_config, get_elia_config
from src.utils.seed import set_seed, get_device

import pandas as pd


def load_data(config: Config):
    """Load and prepare data based on configuration."""
    if config.data.dataset == "gefcom2014":
        # Load GEFCom2014 data
        data_path = Path(config.data.data_path) / "gefcom2014"
        
        # Try to load processed data, fall back to generating synthetic
        datasets = load_gefcom2014(data_path, zones=config.data.zones)
        
        # Combine all zones
        all_dfs = []
        for zone_name, df in datasets.items():
            df["zone"] = zone_name
            # Add temporal features if not present
            if "hour_sin" not in df.columns:
                df = add_temporal_features(df)
            if "wind_speed_100" not in df.columns:
                df = compute_wind_features(df)
            all_dfs.append(df)
        
        combined_df = pd.concat(all_dfs, ignore_index=True)
        
        # Define features and target
        feature_cols = ["U10", "U100", "V10", "V100"]
        target_col = "TARGETVAR"
        
    elif config.data.dataset == "elia":
        # Load Elia data
        data_path = Path(config.data.data_path) / "elia"
        combined_df = load_elia_data(data_path, data_type=config.data.data_type)
        
        if "hour_sin" not in combined_df.columns:
            combined_df = add_temporal_features(combined_df)
        
        # Define features and target
        feature_cols = ["forecasted", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
        if "load_factor" in combined_df.columns:
            target_col = "load_factor"
        else:
            target_col = "measured"
            combined_df["measured"] = combined_df["measured"] / combined_df["measured"].max()
    else:
        raise ValueError(f"Unknown dataset: {config.data.dataset}")
    
    # Filter to available columns
    available_features = [c for c in feature_cols if c in combined_df.columns]
    if len(available_features) < len(feature_cols):
        print(f"Warning: Some features not available. Using: {available_features}")
    
    # Create dataloaders
    train_loader, val_loader, test_loader, scalers = create_sequences(
        combined_df,
        feature_cols=available_features,
        target_col=target_col,
        lookback=config.data.lookback,
        horizon=config.data.horizon,
        train_ratio=config.data.train_ratio,
        val_ratio=config.data.val_ratio,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
    )
    
    return train_loader, val_loader, test_loader, scalers, len(available_features)


def main():
    parser = argparse.ArgumentParser(description="Train ScenGAN model")
    parser.add_argument(
        "--dataset",
        type=str,
        default="gefcom2014",
        choices=["gefcom2014", "elia"],
        help="Dataset to use",
    )
    parser.add_argument(
        "--data-type",
        type=str,
        default="wind",
        choices=["wind", "solar"],
        help="Data type for Elia dataset",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size",
    )
    parser.add_argument(
        "--lr-g",
        type=float,
        default=1e-4,
        help="Generator learning rate",
    )
    parser.add_argument(
        "--lr-d",
        type=float,
        default=4e-4,
        help="Discriminator learning rate",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=128,
        help="Hidden dimension",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device (cuda/mps/cpu/auto)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Get device
    if args.device == "auto":
        device = get_device()
    else:
        device = torch.device(args.device)
    
    # Get configuration
    if args.dataset == "gefcom2014":
        config = get_gefcom_config()
    else:
        config = get_elia_config()
        config.data.data_type = args.data_type
    
    # Override with command line args
    config.training.n_epochs = args.epochs
    config.data.batch_size = args.batch_size
    config.training.lr_g = args.lr_g
    config.training.lr_d = args.lr_d
    config.model.hidden_dim = args.hidden_dim
    config.seed = args.seed
    
    print("=" * 60)
    print("ScenGAN Training")
    print("=" * 60)
    print(f"Dataset: {config.data.dataset}")
    print(f"Device: {device}")
    print(f"Epochs: {config.training.n_epochs}")
    print(f"Batch size: {config.data.batch_size}")
    print(f"Hidden dim: {config.model.hidden_dim}")
    print("=" * 60)
    
    # Load data
    print("\nLoading data...")
    train_loader, val_loader, test_loader, scalers, n_features = load_data(config)
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Features: {n_features}")
    
    # Update input dim based on actual features
    config.model.input_dim = n_features
    
    # Create model
    print("\nCreating model...")
    model = create_scengan(
        config={
            "input_dim": config.model.input_dim,
            "hidden_dim": config.model.hidden_dim,
            "noise_dim": config.model.noise_dim,
            "style_dim": config.model.style_dim,
            "lookback": config.data.lookback,
            "horizon": config.data.horizon,
            "num_heads": config.model.num_heads,
            "num_layers": config.model.num_layers,
            "dropout": config.model.dropout,
            "use_patch_discriminator": config.model.use_patch_discriminator,
        },
        device=str(device),
    )
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {n_params:,}")
    print(f"Trainable parameters: {n_trainable:,}")
    
    # Create trainer
    trainer = ScenGANTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr_g=config.training.lr_g,
        lr_d=config.training.lr_d,
        n_critic=config.training.n_critic,
        lambda_adv=config.training.lambda_adv,
        lambda_fm=config.training.lambda_fm,
        lambda_rec=config.training.lambda_rec,
        device=str(device),
        checkpoint_dir=config.checkpoint_dir,
        log_dir=config.log_dir,
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    print("\nStarting training...")
    history = trainer.train(
        n_epochs=config.training.n_epochs,
        validate_every=config.training.validate_every,
        save_every=config.training.save_every,
        early_stopping_patience=config.training.early_stopping_patience,
    )
    
    print("\nTraining complete!")
    print(f"Best validation CRPS: {trainer.best_val_loss:.4f}")
    
    # Save final config
    config.to_yaml(Path(config.checkpoint_dir) / "config.yaml")
    
    return history


if __name__ == "__main__":
    main()
