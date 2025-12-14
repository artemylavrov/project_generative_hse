"""
Configuration management for ScenGAN experiments.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pathlib import Path
import yaml


@dataclass
class DataConfig:
    """Data configuration."""
    dataset: str = "gefcom2014"  # gefcom2014 or elia
    data_path: str = "data/processed"
    zones: Optional[List[int]] = None  # Zone indices for GEFCom2014
    data_type: str = "wind"  # wind or solar for Elia
    lookback: int = 24
    horizon: int = 24
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    batch_size: int = 32
    num_workers: int = 4


@dataclass
class ModelConfig:
    """Model configuration."""
    input_dim: int = 4
    hidden_dim: int = 128
    noise_dim: int = 64
    style_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1
    use_patch_discriminator: bool = True


@dataclass
class TrainingConfig:
    """Training configuration."""
    n_epochs: int = 100
    lr_g: float = 1e-4
    lr_d: float = 4e-4
    betas: tuple = (0.5, 0.999)
    n_critic: int = 1
    lambda_adv: float = 1.0
    lambda_fm: float = 10.0
    lambda_rec: float = 5.0
    lambda_gp: float = 10.0
    use_gradient_penalty: bool = False
    validate_every: int = 1
    save_every: int = 10
    early_stopping_patience: int = 20
    n_scenarios: int = 100


@dataclass
class Config:
    """Complete experiment configuration."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    # Paths
    checkpoint_dir: str = "models/checkpoints"
    log_dir: str = "runs"
    results_dir: str = "results"
    
    # Experiment
    experiment_name: str = "scengan_experiment"
    seed: int = 42
    device: str = "cuda"
    
    def __post_init__(self):
        """Create directories if they don't exist."""
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        Path(self.results_dir).mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)
        
        data_config = DataConfig(**config_dict.get("data", {}))
        model_config = ModelConfig(**config_dict.get("model", {}))
        training_config = TrainingConfig(**config_dict.get("training", {}))
        
        return cls(
            data=data_config,
            model=model_config,
            training=training_config,
            checkpoint_dir=config_dict.get("checkpoint_dir", "models/checkpoints"),
            log_dir=config_dict.get("log_dir", "runs"),
            results_dir=config_dict.get("results_dir", "results"),
            experiment_name=config_dict.get("experiment_name", "scengan_experiment"),
            seed=config_dict.get("seed", 42),
            device=config_dict.get("device", "cuda"),
        )
    
    def to_yaml(self, path: str):
        """Save configuration to YAML file."""
        config_dict = {
            "data": {
                "dataset": self.data.dataset,
                "data_path": self.data.data_path,
                "zones": self.data.zones,
                "data_type": self.data.data_type,
                "lookback": self.data.lookback,
                "horizon": self.data.horizon,
                "train_ratio": self.data.train_ratio,
                "val_ratio": self.data.val_ratio,
                "batch_size": self.data.batch_size,
                "num_workers": self.data.num_workers,
            },
            "model": {
                "input_dim": self.model.input_dim,
                "hidden_dim": self.model.hidden_dim,
                "noise_dim": self.model.noise_dim,
                "style_dim": self.model.style_dim,
                "num_heads": self.model.num_heads,
                "num_layers": self.model.num_layers,
                "dropout": self.model.dropout,
                "use_patch_discriminator": self.model.use_patch_discriminator,
            },
            "training": {
                "n_epochs": self.training.n_epochs,
                "lr_g": self.training.lr_g,
                "lr_d": self.training.lr_d,
                "betas": list(self.training.betas),
                "n_critic": self.training.n_critic,
                "lambda_adv": self.training.lambda_adv,
                "lambda_fm": self.training.lambda_fm,
                "lambda_rec": self.training.lambda_rec,
                "lambda_gp": self.training.lambda_gp,
                "use_gradient_penalty": self.training.use_gradient_penalty,
                "validate_every": self.training.validate_every,
                "save_every": self.training.save_every,
                "early_stopping_patience": self.training.early_stopping_patience,
                "n_scenarios": self.training.n_scenarios,
            },
            "checkpoint_dir": self.checkpoint_dir,
            "log_dir": self.log_dir,
            "results_dir": self.results_dir,
            "experiment_name": self.experiment_name,
            "seed": self.seed,
            "device": self.device,
        }
        
        with open(path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "data": vars(self.data),
            "model": vars(self.model),
            "training": vars(self.training),
            "checkpoint_dir": self.checkpoint_dir,
            "log_dir": self.log_dir,
            "results_dir": self.results_dir,
            "experiment_name": self.experiment_name,
            "seed": self.seed,
            "device": self.device,
        }


def get_default_config() -> Config:
    """Get default configuration."""
    return Config()


def get_gefcom_config() -> Config:
    """Get configuration for GEFCom2014 experiments."""
    config = Config()
    config.data.dataset = "gefcom2014"
    config.data.data_path = "data/processed"
    config.model.input_dim = 4  # U10, U100, V10, V100
    config.experiment_name = "scengan_gefcom"
    return config


def get_elia_config() -> Config:
    """Get configuration for Elia experiments."""
    config = Config()
    config.data.dataset = "elia"
    config.data.data_path = "data/processed"
    config.data.data_type = "wind"
    config.model.input_dim = 6  # measured, forecasted, hour_sin/cos, doy_sin/cos
    config.experiment_name = "scengan_elia"
    return config
