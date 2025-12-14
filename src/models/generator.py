"""
ScenGAN Generator Architecture.

The generator creates realistic renewable energy scenarios by:
1. Encoding historical trajectory and meteorological features
2. Applying Bayesian layers for uncertainty quantification
3. Using AdaIN for style transfer from noise to scenarios
4. Decoding to forecast horizon with attention mechanism

Architecture based on: Wu et al., "ScenGAN: Attention-Intensive Generative Model 
for Uncertainty-Aware Renewable Scenario Forecasting", 2025
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    AdaptiveInstanceNorm1d,
    BayesianLinear,
    PositionalEncoding,
    SelfAttention,
    TemporalAttention,
)


class HistoryEncoder(nn.Module):
    """
    Encodes historical power trajectory and features.
    
    Uses bidirectional LSTM with attention to capture
    temporal patterns in historical data.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        
        # Combine bidirectional outputs
        self.output_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        
        # Temporal attention for summary
        self.attention = TemporalAttention(hidden_dim)
        
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self, 
        history: torch.Tensor, 
        history_power: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode historical sequence.
        
        Args:
            history: Historical features (batch, lookback, n_features)
            history_power: Historical power values (batch, lookback)
            
        Returns:
            Tuple of (sequence encoding, context vector)
        """
        # Concatenate power with features
        if history_power.dim() == 2:
            history_power = history_power.unsqueeze(-1)
        x = torch.cat([history, history_power], dim=-1)
        
        # Project to hidden dim
        x = self.input_proj(x)
        x = self.dropout(x)
        
        # Encode with LSTM
        lstm_out, _ = self.lstm(x)
        
        # Combine bidirectional outputs
        encoded = self.output_proj(lstm_out)
        encoded = self.layer_norm(encoded)
        
        # Get context vector via attention
        context, attn_weights = self.attention(encoded)
        
        return encoded, context


class MeteoEncoder(nn.Module):
    """
    Encodes meteorological forecast features.
    
    Uses transformer-style encoding to capture relationships
    between different meteorological variables.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = PositionalEncoding(hidden_dim, dropout=dropout)
        
        # Transformer encoder layers
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            for _ in range(num_layers)
        ])
        
        self.layer_norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Encode meteorological features.
        
        Args:
            features: Future meteorological features (batch, horizon, n_features)
            
        Returns:
            Encoded features (batch, horizon, hidden_dim)
        """
        # Project and add positional encoding
        x = self.input_proj(features)
        x = self.pos_encoding(x)
        
        # Apply transformer layers
        for layer in self.layers:
            x = layer(x)
        
        return self.layer_norm(x)


class StyleMapper(nn.Module):
    """
    Maps noise vector to style parameters.
    
    Creates style vectors that control the variation in
    generated scenarios through AdaIN layers.
    """
    
    def __init__(
        self,
        noise_dim: int = 64,
        style_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 4,
    ):
        super().__init__()
        
        layers = [nn.Linear(noise_dim, hidden_dim), nn.LeakyReLU(0.2)]
        
        for _ in range(num_layers - 2):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.LeakyReLU(0.2),
            ])
        
        layers.append(nn.Linear(hidden_dim, style_dim))
        
        self.mapper = nn.Sequential(*layers)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Map noise to style vector.
        
        Args:
            z: Noise vector (batch, noise_dim)
            
        Returns:
            Style vector (batch, style_dim)
        """
        return self.mapper(z)


class ScenarioDecoder(nn.Module):
    """
    Decodes encoded features to power scenarios.
    
    Uses AdaIN for style injection and Bayesian layers
    for uncertainty quantification.
    """
    
    def __init__(
        self,
        hidden_dim: int = 128,
        style_dim: int = 128,
        output_dim: int = 1,
        horizon: int = 24,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        
        # Cross-attention between history context and future features
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        
        # AdaIN layers for style injection
        self.adain_layers = nn.ModuleList([
            AdaptiveInstanceNorm1d(hidden_dim, style_dim)
            for _ in range(num_layers)
        ])
        
        # Bayesian layers for uncertainty
        self.bayesian_layers = nn.ModuleList([
            BayesianLinear(hidden_dim, hidden_dim, dropout_rate=dropout)
            for _ in range(num_layers)
        ])
        
        # Self-attention for temporal coherence
        self.self_attention = SelfAttention(hidden_dim, num_heads=4, dropout=dropout)
        
        # Final output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Sigmoid(),  # Power output in [0, 1]
        )
        
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
    
    def forward(
        self,
        history_encoded: torch.Tensor,
        history_context: torch.Tensor,
        meteo_encoded: torch.Tensor,
        style: torch.Tensor,
    ) -> torch.Tensor:
        """
        Decode to power scenarios.
        
        Args:
            history_encoded: Encoded history (batch, lookback, hidden_dim)
            history_context: History context vector (batch, hidden_dim)
            meteo_encoded: Encoded meteo features (batch, horizon, hidden_dim)
            style: Style vector (batch, style_dim)
            
        Returns:
            Generated power scenario (batch, horizon)
        """
        # Cross-attention: meteo attends to history
        x, _ = self.cross_attention(
            query=meteo_encoded,
            key=history_encoded,
            value=history_encoded,
        )
        
        # Add history context
        x = x + history_context.unsqueeze(1)
        
        # Apply AdaIN and Bayesian layers
        for adain, bayesian, norm in zip(
            self.adain_layers, self.bayesian_layers, self.layer_norms
        ):
            # Residual connection
            residual = x
            
            # Style injection via AdaIN
            x = adain(x, style)
            
            # Reshape for bayesian linear: (batch * seq, hidden)
            batch, seq_len, _ = x.shape
            x = x.reshape(-1, self.hidden_dim)
            x = bayesian(x)
            x = x.reshape(batch, seq_len, -1)
            
            # Residual and norm
            x = norm(x + residual)
            x = F.gelu(x)
        
        # Self-attention for temporal coherence
        x, _ = self.self_attention(x)
        
        # Project to output
        output = self.output_proj(x).squeeze(-1)
        
        return output


class ScenGANGenerator(nn.Module):
    """
    Complete ScenGAN Generator.
    
    Combines history encoding, meteorological encoding,
    style mapping, and scenario decoding to generate
    realistic power scenarios.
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
    ):
        """
        Initialize generator.
        
        Args:
            input_dim: Number of input features (e.g., U10, U100, V10, V100)
            hidden_dim: Hidden dimension throughout network
            noise_dim: Dimension of noise vector for scenario variation
            style_dim: Dimension of style vectors
            lookback: Historical window size
            horizon: Forecast horizon
            num_heads: Number of attention heads
            num_layers: Number of layers in encoders/decoder
            dropout: Dropout probability
        """
        super().__init__()
        
        self.noise_dim = noise_dim
        self.lookback = lookback
        self.horizon = horizon
        
        # Encoders
        self.history_encoder = HistoryEncoder(
            input_dim=input_dim + 1,  # +1 for power
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        
        self.meteo_encoder = MeteoEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
        )
        
        # Style mapping
        self.style_mapper = StyleMapper(
            noise_dim=noise_dim,
            style_dim=style_dim,
            hidden_dim=hidden_dim * 2,
        )
        
        # Decoder
        self.decoder = ScenarioDecoder(
            hidden_dim=hidden_dim,
            style_dim=style_dim,
            output_dim=1,
            horizon=horizon,
            num_layers=num_layers + 1,
            dropout=dropout,
        )
    
    def forward(
        self,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
        z: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate power scenario.
        
        Args:
            history: Historical features (batch, lookback, n_features)
            history_power: Historical power (batch, lookback)
            future_features: Future meteorological features (batch, horizon, n_features)
            z: Optional noise vector (batch, noise_dim). If None, sampled randomly.
            
        Returns:
            Generated scenario (batch, horizon)
        """
        batch_size = history.size(0)
        device = history.device
        
        # Sample noise if not provided
        if z is None:
            z = torch.randn(batch_size, self.noise_dim, device=device)
        
        # Encode history
        history_encoded, history_context = self.history_encoder(
            history, history_power
        )
        
        # Encode meteorological features
        meteo_encoded = self.meteo_encoder(future_features)
        
        # Map noise to style
        style = self.style_mapper(z)
        
        # Decode to scenario
        scenario = self.decoder(
            history_encoded, history_context, meteo_encoded, style
        )
        
        return scenario
    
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
            history: Historical features (batch, lookback, n_features)
            history_power: Historical power (batch, lookback)
            future_features: Future meteorological features (batch, horizon, n_features)
            n_scenarios: Number of scenarios to generate
            
        Returns:
            Scenarios tensor (batch, n_scenarios, horizon)
        """
        batch_size = history.size(0)
        device = history.device
        
        scenarios = []
        
        for _ in range(n_scenarios):
            # Sample new noise for each scenario
            z = torch.randn(batch_size, self.noise_dim, device=device)
            
            scenario = self.forward(
                history, history_power, future_features, z
            )
            scenarios.append(scenario)
        
        return torch.stack(scenarios, dim=1)  # (batch, n_scenarios, horizon)
    
    def get_quantiles(
        self,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
        n_scenarios: int = 100,
        quantiles: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Get quantile forecasts from generated scenarios.
        
        Args:
            history: Historical features
            history_power: Historical power
            future_features: Future features
            n_scenarios: Number of scenarios for estimation
            quantiles: Quantile levels (default: 0.01 to 0.99)
            
        Returns:
            Quantile forecasts (batch, n_quantiles, horizon)
        """
        if quantiles is None:
            quantiles = torch.linspace(0.01, 0.99, 99, device=history.device)
        
        # Generate scenarios
        scenarios = self.generate_scenarios(
            history, history_power, future_features, n_scenarios
        )
        
        # Compute quantiles
        # scenarios: (batch, n_scenarios, horizon)
        quantile_forecasts = torch.quantile(
            scenarios, quantiles, dim=1
        )  # (n_quantiles, batch, horizon)
        
        # Transpose to (batch, n_quantiles, horizon)
        quantile_forecasts = quantile_forecasts.permute(1, 0, 2)
        
        return quantile_forecasts
