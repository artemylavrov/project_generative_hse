"""
ScenGAN: Complete Model for Scenario Generation.

Combines Generator and Discriminator into a unified model
with training utilities and scenario generation methods.

Reference: Wu et al., "ScenGAN: Attention-Intensive Generative Model 
for Uncertainty-Aware Renewable Scenario Forecasting", 2025
"""

from typing import Dict, Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .generator import ScenGANGenerator
from .discriminator import ScenGANDiscriminator, PatchDiscriminator


class ScenGAN(nn.Module):
    """
    ScenGAN: Generative Model for Renewable Energy Scenario Forecasting.
    
    This model generates realistic power generation scenarios that
    capture the uncertainty in renewable energy forecasting.
    
    Key features:
    - Conditional generation based on meteorological forecasts
    - Multiple scenario generation for uncertainty quantification
    - Bayesian layers for epistemic uncertainty
    - AdaIN for scenario diversity
    """
    
    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 128,
        noise_dim: int = 64,
        style_dim: int = 128,
        lookback: int = 24,
        horizon: int = 24,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_patch_discriminator: bool = True,
    ):
        """
        Initialize ScenGAN.
        
        Args:
            input_dim: Number of meteorological features
            hidden_dim: Hidden dimension for networks
            noise_dim: Dimension of noise vector for diversity
            style_dim: Dimension of style vector
            lookback: Historical window size (hours)
            horizon: Forecast horizon (hours)
            num_heads: Number of attention heads
            num_layers: Number of encoder/decoder layers
            dropout: Dropout probability
            use_patch_discriminator: Whether to use patch discriminator
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.noise_dim = noise_dim
        self.lookback = lookback
        self.horizon = horizon
        
        # Generator
        self.generator = ScenGANGenerator(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            noise_dim=noise_dim,
            style_dim=style_dim,
            lookback=lookback,
            horizon=horizon,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
        )
        
        # Discriminator
        self.discriminator = ScenGANDiscriminator(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            lookback=lookback,
            horizon=horizon,
            num_layers=num_layers,
            dropout=dropout,
        )
        
        # Optional patch discriminator
        self.use_patch_discriminator = use_patch_discriminator
        if use_patch_discriminator:
            self.patch_discriminator = PatchDiscriminator(
                input_dim=input_dim,
                hidden_dim=hidden_dim // 2,
                patch_size=max(6, horizon // 4),
                num_patches=4,
                horizon=horizon,
            )
    
    def generate(
        self,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
        z: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate a single scenario.
        
        Args:
            history: Historical features (batch, lookback, n_features)
            history_power: Historical power (batch, lookback)
            future_features: Future meteorological features (batch, horizon, n_features)
            z: Optional noise vector (batch, noise_dim)
            
        Returns:
            Generated scenario (batch, horizon)
        """
        return self.generator(history, history_power, future_features, z)
    
    def generate_scenarios(
        self,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
        n_scenarios: int = 100,
    ) -> torch.Tensor:
        """
        Generate multiple scenarios for uncertainty quantification.
        
        Args:
            history: Historical features
            history_power: Historical power
            future_features: Future meteorological features
            n_scenarios: Number of scenarios to generate
            
        Returns:
            Scenarios (batch, n_scenarios, horizon)
        """
        return self.generator.generate_scenarios(
            history, history_power, future_features, n_scenarios
        )
    
    def discriminate(
        self,
        scenario: torch.Tensor,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Discriminate scenario.
        
        Args:
            scenario: Power scenario (batch, horizon)
            history: Historical features
            history_power: Historical power
            future_features: Future features
            
        Returns:
            Dictionary with discrimination scores
        """
        main_score = self.discriminator(
            scenario, history, history_power, future_features
        )
        
        result = {"main": main_score}
        
        if self.use_patch_discriminator:
            patch_scores = self.patch_discriminator(
                scenario, history, history_power, future_features
            )
            result["patch"] = patch_scores
        
        return result
    
    def get_discriminator_features(
        self,
        scenario: torch.Tensor,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get discriminator features for feature matching loss.
        """
        return self.discriminator.get_features(
            scenario, history, history_power, future_features
        )
    
    def compute_generator_loss(
        self,
        fake_scores: Dict[str, torch.Tensor],
        real_features: torch.Tensor,
        fake_features: torch.Tensor,
        generated: torch.Tensor,
        target: torch.Tensor,
        lambda_adv: float = 1.0,
        lambda_fm: float = 10.0,
        lambda_rec: float = 5.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute generator loss.
        
        Args:
            fake_scores: Discriminator scores for fake samples
            real_features: Discriminator features for real samples
            fake_features: Discriminator features for fake samples
            generated: Generated scenarios
            target: Real target values
            lambda_adv: Weight for adversarial loss
            lambda_fm: Weight for feature matching loss
            lambda_rec: Weight for reconstruction loss
            
        Returns:
            Dictionary of loss components
        """
        losses = {}
        
        # Adversarial loss (LSGAN)
        adv_loss = F.mse_loss(fake_scores["main"], torch.ones_like(fake_scores["main"]))
        
        if "patch" in fake_scores:
            patch_adv_loss = F.mse_loss(
                fake_scores["patch"], torch.ones_like(fake_scores["patch"])
            )
            adv_loss = adv_loss + 0.5 * patch_adv_loss
        
        losses["adversarial"] = lambda_adv * adv_loss
        
        # Feature matching loss
        fm_loss = F.mse_loss(fake_features, real_features.detach())
        losses["feature_matching"] = lambda_fm * fm_loss
        
        # Reconstruction loss (optional, for supervision)
        rec_loss = F.mse_loss(generated, target)
        losses["reconstruction"] = lambda_rec * rec_loss
        
        # Total loss
        losses["total"] = losses["adversarial"] + losses["feature_matching"] + losses["reconstruction"]
        
        return losses
    
    def compute_discriminator_loss(
        self,
        real_scores: Dict[str, torch.Tensor],
        fake_scores: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute discriminator loss (LSGAN).
        
        Args:
            real_scores: Discriminator scores for real samples
            fake_scores: Discriminator scores for fake samples
            
        Returns:
            Dictionary of loss components
        """
        losses = {}
        
        # Main discriminator loss
        real_loss = F.mse_loss(real_scores["main"], torch.ones_like(real_scores["main"]))
        fake_loss = F.mse_loss(fake_scores["main"], torch.zeros_like(fake_scores["main"]))
        main_loss = 0.5 * (real_loss + fake_loss)
        
        losses["main"] = main_loss
        
        # Patch discriminator loss
        if "patch" in real_scores:
            patch_real_loss = F.mse_loss(
                real_scores["patch"], torch.ones_like(real_scores["patch"])
            )
            patch_fake_loss = F.mse_loss(
                fake_scores["patch"], torch.zeros_like(fake_scores["patch"])
            )
            losses["patch"] = 0.5 * (patch_real_loss + patch_fake_loss)
        
        # Total loss
        losses["total"] = sum(losses.values())
        
        return losses
    
    def get_quantile_forecasts(
        self,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
        n_scenarios: int = 100,
        quantiles: Optional[List[float]] = None,
    ) -> torch.Tensor:
        """
        Get quantile forecasts from generated scenarios.
        
        Args:
            history: Historical features
            history_power: Historical power
            future_features: Future features
            n_scenarios: Number of scenarios for estimation
            quantiles: List of quantile levels (default: 0.01 to 0.99)
            
        Returns:
            Quantile forecasts (batch, n_quantiles, horizon)
        """
        if quantiles is None:
            quantiles = [i / 100 for i in range(1, 100)]
        
        device = history.device
        quantile_tensor = torch.tensor(quantiles, device=device)
        
        return self.generator.get_quantiles(
            history, history_power, future_features,
            n_scenarios=n_scenarios,
            quantiles=quantile_tensor,
        )
    
    def get_mean_forecast(
        self,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
        n_scenarios: int = 100,
    ) -> torch.Tensor:
        """
        Get mean forecast from generated scenarios.
        
        Returns:
            Mean forecast (batch, horizon)
        """
        scenarios = self.generate_scenarios(
            history, history_power, future_features, n_scenarios
        )
        return scenarios.mean(dim=1)
    
    def get_prediction_intervals(
        self,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
        n_scenarios: int = 100,
        confidence_levels: Optional[List[float]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Get prediction intervals at various confidence levels.
        
        Args:
            history: Historical features
            history_power: Historical power
            future_features: Future features
            n_scenarios: Number of scenarios
            confidence_levels: List of confidence levels (default: [0.5, 0.8, 0.9, 0.95])
            
        Returns:
            Dictionary with mean, lower, and upper bounds for each level
        """
        if confidence_levels is None:
            confidence_levels = [0.5, 0.8, 0.9, 0.95]
        
        scenarios = self.generate_scenarios(
            history, history_power, future_features, n_scenarios
        )
        
        result = {
            "mean": scenarios.mean(dim=1),
            "median": scenarios.median(dim=1).values,
        }
        
        for level in confidence_levels:
            alpha = (1 - level) / 2
            lower_q = alpha
            upper_q = 1 - alpha
            
            lower = torch.quantile(scenarios, lower_q, dim=1)
            upper = torch.quantile(scenarios, upper_q, dim=1)
            
            result[f"lower_{int(level*100)}"] = lower
            result[f"upper_{int(level*100)}"] = upper
        
        return result


def create_scengan(
    config: Optional[Dict] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> ScenGAN:
    """
    Create ScenGAN model with optional configuration.
    
    Args:
        config: Optional configuration dictionary
        device: Device to create model on
        
    Returns:
        Initialized ScenGAN model
    """
    default_config = {
        "input_dim": 4,
        "hidden_dim": 128,
        "noise_dim": 64,
        "style_dim": 128,
        "lookback": 24,
        "horizon": 24,
        "num_heads": 4,
        "num_layers": 2,
        "dropout": 0.1,
        "use_patch_discriminator": True,
    }
    
    if config is not None:
        default_config.update(config)
    
    model = ScenGAN(**default_config)
    model = model.to(device)
    
    return model
