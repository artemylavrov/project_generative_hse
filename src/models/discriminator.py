"""
ScenGAN Discriminator Architecture.

The discriminator evaluates the realism of generated scenarios by:
1. Encoding the scenario sequence with CNN + attention
2. Conditioning on historical trajectory and meteorological features
3. Distinguishing real from generated scenarios

Uses spectral normalization for training stability and
self-attention for capturing temporal patterns.

Architecture based on: Wu et al., "ScenGAN: Attention-Intensive Generative Model 
for Uncertainty-Aware Renewable Scenario Forecasting", 2025
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from .layers import SelfAttention, TemporalAttention


class SpectralConv1d(nn.Module):
    """
    1D Convolution with spectral normalization.
    
    Spectral normalization stabilizes GAN training by
    constraining the Lipschitz constant of the discriminator.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()
        
        self.conv = spectral_norm(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ConvBlock(nn.Module):
    """
    Convolutional block with spectral normalization.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        activation: str = "leaky_relu",
    ):
        super().__init__()
        
        self.conv = SpectralConv1d(
            in_channels, out_channels, kernel_size, stride, padding
        )
        
        if activation == "leaky_relu":
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == "relu":
            self.activation = nn.ReLU(inplace=True)
        elif activation == "gelu":
            self.activation = nn.GELU()
        else:
            self.activation = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.conv(x))


class ScenarioEncoder(nn.Module):
    """
    Encodes power scenario with CNN and attention.
    
    Uses multiple convolutional layers with increasing
    receptive field, followed by self-attention.
    """
    
    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 128,
        num_layers: int = 4,
    ):
        super().__init__()
        
        # Initial projection
        self.input_conv = ConvBlock(input_dim, hidden_dim, kernel_size=3)
        
        # Convolutional layers with increasing channels
        channels = [hidden_dim * (2 ** i) for i in range(num_layers)]
        
        self.conv_layers = nn.ModuleList()
        for i in range(num_layers - 1):
            self.conv_layers.append(
                ConvBlock(channels[i], channels[i + 1], kernel_size=3, stride=2)
            )
        
        # Self-attention at bottleneck
        self.attention = SelfAttention(
            embed_dim=channels[-1],
            num_heads=4,
            dropout=0.1,
        )
        
        self.output_dim = channels[-1]
    
    def forward(self, scenario: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode scenario.
        
        Args:
            scenario: Power scenario (batch, horizon) or (batch, horizon, 1)
            
        Returns:
            Tuple of (sequence features, global features)
        """
        if scenario.dim() == 2:
            scenario = scenario.unsqueeze(-1)
        
        # (batch, horizon, 1) -> (batch, 1, horizon)
        x = scenario.transpose(1, 2)
        
        # Initial convolution
        x = self.input_conv(x)
        
        # Convolutional layers
        for conv in self.conv_layers:
            x = conv(x)
        
        # (batch, channels, seq_len) -> (batch, seq_len, channels)
        x = x.transpose(1, 2)
        
        # Self-attention
        x, attn_weights = self.attention(x, return_attention=True)
        
        # Global features via average pooling
        global_features = x.mean(dim=1)
        
        return x, global_features


class ConditionEncoder(nn.Module):
    """
    Encodes conditioning information (history + meteo).
    
    Provides context for the discriminator to evaluate
    whether scenarios are plausible given the conditions.
    """
    
    def __init__(
        self,
        input_dim: int = 5,  # features + power
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        
        self.output_proj = spectral_norm(
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        self.attention = TemporalAttention(hidden_dim)
    
    def forward(
        self,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode conditioning information.
        
        Args:
            history: Historical features (batch, lookback, n_features)
            history_power: Historical power (batch, lookback)
            future_features: Future features (batch, horizon, n_features)
            
        Returns:
            Condition encoding (batch, hidden_dim)
        """
        # Combine history features with power
        if history_power.dim() == 2:
            history_power = history_power.unsqueeze(-1)
        
        history_combined = torch.cat([history, history_power], dim=-1)
        
        # Pad future features to match input dim
        batch_size = future_features.size(0)
        horizon = future_features.size(1)
        padding = torch.zeros(batch_size, horizon, 1, device=future_features.device)
        future_combined = torch.cat([future_features, padding], dim=-1)
        
        # Concatenate history and future
        full_sequence = torch.cat([history_combined, future_combined], dim=1)
        
        # Encode with LSTM
        lstm_out, _ = self.lstm(full_sequence)
        
        # Project
        encoded = self.output_proj(lstm_out)
        
        # Get summary via attention
        context, _ = self.attention(encoded)
        
        return context


class ScenGANDiscriminator(nn.Module):
    """
    Complete ScenGAN Discriminator.
    
    Evaluates whether a scenario is real or generated,
    conditioned on historical trajectory and meteorological forecasts.
    
    Uses:
    - CNN with spectral normalization for scenario encoding
    - Self-attention for capturing temporal patterns
    - LSTM for condition encoding
    - Cross-attention for condition-scenario interaction
    """
    
    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 128,
        lookback: int = 24,
        horizon: int = 24,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        """
        Initialize discriminator.
        
        Args:
            input_dim: Number of input features
            hidden_dim: Hidden dimension
            lookback: Historical window size
            horizon: Forecast horizon
            num_layers: Number of layers
            dropout: Dropout probability
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # Scenario encoder
        self.scenario_encoder = ScenarioEncoder(
            input_dim=1,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )
        
        # Condition encoder
        self.condition_encoder = ConditionEncoder(
            input_dim=input_dim + 1,
            hidden_dim=hidden_dim,
            num_layers=max(1, num_layers - 1),
            dropout=dropout,
        )
        
        # Cross-attention between scenario and condition
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        
        # Final discriminator head
        scenario_features = self.scenario_encoder.output_dim
        
        self.head = nn.Sequential(
            spectral_norm(nn.Linear(scenario_features + hidden_dim, hidden_dim)),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            spectral_norm(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(hidden_dim // 2, 1)),
        )
    
    def forward(
        self,
        scenario: torch.Tensor,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Discriminate scenario.
        
        Args:
            scenario: Power scenario (batch, horizon)
            history: Historical features (batch, lookback, n_features)
            history_power: Historical power (batch, lookback)
            future_features: Future features (batch, horizon, n_features)
            
        Returns:
            Discrimination score (batch, 1)
        """
        # Encode scenario
        scenario_seq, scenario_global = self.scenario_encoder(scenario)
        
        # Encode condition
        condition = self.condition_encoder(
            history, history_power, future_features
        )
        
        # Combine features
        combined = torch.cat([scenario_global, condition], dim=-1)
        
        # Get discrimination score
        score = self.head(combined)
        
        return score
    
    def get_features(
        self,
        scenario: torch.Tensor,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get discriminator features for feature matching loss.
        
        Returns intermediate features before final classification.
        """
        scenario_seq, scenario_global = self.scenario_encoder(scenario)
        condition = self.condition_encoder(
            history, history_power, future_features
        )
        
        return torch.cat([scenario_global, condition], dim=-1)


class PatchDiscriminator(nn.Module):
    """
    Patch-based discriminator for local temporal patterns.
    
    Evaluates overlapping patches of the scenario separately,
    providing more detailed feedback to the generator.
    """
    
    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 64,
        patch_size: int = 8,
        num_patches: int = 4,
        horizon: int = 24,
    ):
        super().__init__()
        
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.stride = max(1, (horizon - patch_size) // (num_patches - 1))
        
        # Local discriminator for each patch
        self.patch_encoder = nn.Sequential(
            SpectralConv1d(1, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            SpectralConv1d(hidden_dim, hidden_dim * 2, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            SpectralConv1d(hidden_dim * 2, hidden_dim * 4, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
        )
        
        # Condition projection
        self.condition_proj = spectral_norm(
            nn.Linear(input_dim + 1, hidden_dim)
        )
        
        # Patch classifier
        self.classifier = nn.Sequential(
            spectral_norm(nn.Linear(hidden_dim * 4 + hidden_dim, hidden_dim)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(hidden_dim, 1)),
        )
    
    def forward(
        self,
        scenario: torch.Tensor,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get patch-based discrimination scores.
        
        Returns:
            Patch scores (batch, num_patches)
        """
        batch_size = scenario.size(0)
        device = scenario.device
        
        # Get condition summary
        if history_power.dim() == 2:
            history_power = history_power.unsqueeze(-1)
        
        condition = torch.cat([history, history_power], dim=-1)
        condition_mean = condition.mean(dim=1)  # (batch, input_dim + 1)
        condition_encoded = self.condition_proj(condition_mean)
        
        # Extract and classify patches
        patch_scores = []
        
        for i in range(self.num_patches):
            start = i * self.stride
            end = start + self.patch_size
            
            # Handle edge cases
            if end > scenario.size(1):
                end = scenario.size(1)
                start = end - self.patch_size
            
            patch = scenario[:, start:end].unsqueeze(1)  # (batch, 1, patch_size)
            
            # Encode patch
            patch_encoded = self.patch_encoder(patch)
            patch_features = patch_encoded.mean(dim=-1)  # (batch, hidden_dim * 4)
            
            # Combine with condition
            combined = torch.cat([patch_features, condition_encoded], dim=-1)
            
            # Classify
            score = self.classifier(combined)
            patch_scores.append(score)
        
        return torch.cat(patch_scores, dim=-1)  # (batch, num_patches)
