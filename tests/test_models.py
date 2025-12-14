"""
Tests for ScenGAN model architecture.

Verifies that all model components work correctly and produce
outputs of expected shapes.
"""

import pytest
import torch
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.layers import (
    AdaptiveInstanceNorm1d,
    SelfAttention,
    TemporalAttention,
    BayesianLinear,
    PositionalEncoding,
)
from src.models.generator import (
    HistoryEncoder,
    MeteoEncoder,
    StyleMapper,
    ScenarioDecoder,
    ScenGANGenerator,
)
from src.models.discriminator import (
    ScenarioEncoder,
    ConditionEncoder,
    ScenGANDiscriminator,
    PatchDiscriminator,
)
from src.models.scengan import ScenGAN, create_scengan


# Test configuration
BATCH_SIZE = 4
LOOKBACK = 24
HORIZON = 24
INPUT_DIM = 4
HIDDEN_DIM = 64
NOISE_DIM = 32
STYLE_DIM = 64
NUM_HEADS = 4


class TestLayers:
    """Test custom layers."""
    
    def test_adain(self):
        """Test Adaptive Instance Normalization."""
        adain = AdaptiveInstanceNorm1d(num_features=HIDDEN_DIM, style_dim=STYLE_DIM)
        
        x = torch.randn(BATCH_SIZE, LOOKBACK, HIDDEN_DIM)
        style = torch.randn(BATCH_SIZE, STYLE_DIM)
        
        output = adain(x, style)
        
        assert output.shape == x.shape
        assert not torch.isnan(output).any()
    
    def test_self_attention(self):
        """Test Self-Attention mechanism."""
        attention = SelfAttention(embed_dim=HIDDEN_DIM, num_heads=NUM_HEADS)
        
        x = torch.randn(BATCH_SIZE, LOOKBACK, HIDDEN_DIM)
        
        output, attn_weights = attention(x, return_attention=True)
        
        assert output.shape == x.shape
        assert attn_weights.shape == (BATCH_SIZE, NUM_HEADS, LOOKBACK, LOOKBACK)
        assert not torch.isnan(output).any()
    
    def test_temporal_attention(self):
        """Test Temporal Attention."""
        attention = TemporalAttention(hidden_dim=HIDDEN_DIM)
        
        x = torch.randn(BATCH_SIZE, LOOKBACK, HIDDEN_DIM)
        
        context, weights = attention(x)
        
        assert context.shape == (BATCH_SIZE, HIDDEN_DIM)
        assert weights.shape == (BATCH_SIZE, LOOKBACK)
        assert torch.allclose(weights.sum(dim=1), torch.ones(BATCH_SIZE), atol=1e-5)
    
    def test_bayesian_linear(self):
        """Test Bayesian Linear layer."""
        layer = BayesianLinear(HIDDEN_DIM, HIDDEN_DIM * 2, dropout_rate=0.1)
        
        x = torch.randn(BATCH_SIZE, HIDDEN_DIM)
        
        output = layer(x)
        
        assert output.shape == (BATCH_SIZE, HIDDEN_DIM * 2)
        
        # Test sampling
        samples = layer.sample(x, n_samples=10)
        assert samples.shape == (10, BATCH_SIZE, HIDDEN_DIM * 2)
    
    def test_positional_encoding(self):
        """Test Positional Encoding."""
        pe = PositionalEncoding(d_model=HIDDEN_DIM, max_len=100)
        
        x = torch.randn(BATCH_SIZE, LOOKBACK, HIDDEN_DIM)
        
        output = pe(x)
        
        assert output.shape == x.shape
        # Check that positions are different
        assert not torch.allclose(output[0, 0], output[0, 1])


class TestGeneratorComponents:
    """Test Generator components."""
    
    def test_history_encoder(self):
        """Test History Encoder."""
        encoder = HistoryEncoder(
            input_dim=INPUT_DIM + 1,
            hidden_dim=HIDDEN_DIM,
            num_layers=2,
        )
        
        history = torch.randn(BATCH_SIZE, LOOKBACK, INPUT_DIM)
        history_power = torch.randn(BATCH_SIZE, LOOKBACK)
        
        encoded, context = encoder(history, history_power)
        
        assert encoded.shape == (BATCH_SIZE, LOOKBACK, HIDDEN_DIM)
        assert context.shape == (BATCH_SIZE, HIDDEN_DIM)
    
    def test_meteo_encoder(self):
        """Test Meteorological Encoder."""
        encoder = MeteoEncoder(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            num_heads=NUM_HEADS,
        )
        
        features = torch.randn(BATCH_SIZE, HORIZON, INPUT_DIM)
        
        encoded = encoder(features)
        
        assert encoded.shape == (BATCH_SIZE, HORIZON, HIDDEN_DIM)
    
    def test_style_mapper(self):
        """Test Style Mapper."""
        mapper = StyleMapper(
            noise_dim=NOISE_DIM,
            style_dim=STYLE_DIM,
            hidden_dim=HIDDEN_DIM * 2,
        )
        
        z = torch.randn(BATCH_SIZE, NOISE_DIM)
        
        style = mapper(z)
        
        assert style.shape == (BATCH_SIZE, STYLE_DIM)
    
    def test_scenario_decoder(self):
        """Test Scenario Decoder."""
        decoder = ScenarioDecoder(
            hidden_dim=HIDDEN_DIM,
            style_dim=STYLE_DIM,
            output_dim=1,
            horizon=HORIZON,
        )
        
        history_encoded = torch.randn(BATCH_SIZE, LOOKBACK, HIDDEN_DIM)
        history_context = torch.randn(BATCH_SIZE, HIDDEN_DIM)
        meteo_encoded = torch.randn(BATCH_SIZE, HORIZON, HIDDEN_DIM)
        style = torch.randn(BATCH_SIZE, STYLE_DIM)
        
        output = decoder(history_encoded, history_context, meteo_encoded, style)
        
        assert output.shape == (BATCH_SIZE, HORIZON)
        # Output should be in [0, 1] due to sigmoid
        assert (output >= 0).all() and (output <= 1).all()


class TestGenerator:
    """Test complete Generator."""
    
    @pytest.fixture
    def generator(self):
        return ScenGANGenerator(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            noise_dim=NOISE_DIM,
            style_dim=STYLE_DIM,
            lookback=LOOKBACK,
            horizon=HORIZON,
            num_heads=NUM_HEADS,
            num_layers=2,
        )
    
    def test_forward(self, generator):
        """Test Generator forward pass."""
        history = torch.randn(BATCH_SIZE, LOOKBACK, INPUT_DIM)
        history_power = torch.randn(BATCH_SIZE, LOOKBACK)
        future_features = torch.randn(BATCH_SIZE, HORIZON, INPUT_DIM)
        
        scenario = generator(history, history_power, future_features)
        
        assert scenario.shape == (BATCH_SIZE, HORIZON)
        assert (scenario >= 0).all() and (scenario <= 1).all()
    
    def test_forward_with_noise(self, generator):
        """Test Generator with explicit noise."""
        history = torch.randn(BATCH_SIZE, LOOKBACK, INPUT_DIM)
        history_power = torch.randn(BATCH_SIZE, LOOKBACK)
        future_features = torch.randn(BATCH_SIZE, HORIZON, INPUT_DIM)
        z = torch.randn(BATCH_SIZE, NOISE_DIM)
        
        scenario = generator(history, history_power, future_features, z)
        
        assert scenario.shape == (BATCH_SIZE, HORIZON)
    
    def test_generate_scenarios(self, generator):
        """Test multiple scenario generation."""
        history = torch.randn(BATCH_SIZE, LOOKBACK, INPUT_DIM)
        history_power = torch.randn(BATCH_SIZE, LOOKBACK)
        future_features = torch.randn(BATCH_SIZE, HORIZON, INPUT_DIM)
        n_scenarios = 10
        
        scenarios = generator.generate_scenarios(
            history, history_power, future_features, n_scenarios
        )
        
        assert scenarios.shape == (BATCH_SIZE, n_scenarios, HORIZON)
    
    def test_get_quantiles(self, generator):
        """Test quantile forecast generation."""
        history = torch.randn(BATCH_SIZE, LOOKBACK, INPUT_DIM)
        history_power = torch.randn(BATCH_SIZE, LOOKBACK)
        future_features = torch.randn(BATCH_SIZE, HORIZON, INPUT_DIM)
        
        quantiles = torch.tensor([0.1, 0.5, 0.9])
        
        quantile_forecasts = generator.get_quantiles(
            history, history_power, future_features,
            n_scenarios=20, quantiles=quantiles
        )
        
        assert quantile_forecasts.shape == (BATCH_SIZE, 3, HORIZON)


class TestDiscriminator:
    """Test Discriminator components and full model."""
    
    def test_scenario_encoder(self):
        """Test Scenario Encoder."""
        encoder = ScenarioEncoder(input_dim=1, hidden_dim=HIDDEN_DIM)
        
        scenario = torch.randn(BATCH_SIZE, HORIZON)
        
        seq_features, global_features = encoder(scenario)
        
        assert global_features.shape[0] == BATCH_SIZE
        assert len(global_features.shape) == 2
    
    def test_condition_encoder(self):
        """Test Condition Encoder."""
        encoder = ConditionEncoder(
            input_dim=INPUT_DIM + 1,
            hidden_dim=HIDDEN_DIM,
        )
        
        history = torch.randn(BATCH_SIZE, LOOKBACK, INPUT_DIM)
        history_power = torch.randn(BATCH_SIZE, LOOKBACK)
        future_features = torch.randn(BATCH_SIZE, HORIZON, INPUT_DIM)
        
        condition = encoder(history, history_power, future_features)
        
        assert condition.shape == (BATCH_SIZE, HIDDEN_DIM)
    
    def test_discriminator_forward(self):
        """Test Discriminator forward pass."""
        discriminator = ScenGANDiscriminator(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            lookback=LOOKBACK,
            horizon=HORIZON,
        )
        
        scenario = torch.randn(BATCH_SIZE, HORIZON)
        history = torch.randn(BATCH_SIZE, LOOKBACK, INPUT_DIM)
        history_power = torch.randn(BATCH_SIZE, LOOKBACK)
        future_features = torch.randn(BATCH_SIZE, HORIZON, INPUT_DIM)
        
        score = discriminator(scenario, history, history_power, future_features)
        
        assert score.shape == (BATCH_SIZE, 1)
    
    def test_patch_discriminator(self):
        """Test Patch Discriminator."""
        patch_disc = PatchDiscriminator(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM // 2,
            patch_size=6,
            num_patches=4,
            horizon=HORIZON,
        )
        
        scenario = torch.randn(BATCH_SIZE, HORIZON)
        history = torch.randn(BATCH_SIZE, LOOKBACK, INPUT_DIM)
        history_power = torch.randn(BATCH_SIZE, LOOKBACK)
        future_features = torch.randn(BATCH_SIZE, HORIZON, INPUT_DIM)
        
        patch_scores = patch_disc(scenario, history, history_power, future_features)
        
        assert patch_scores.shape == (BATCH_SIZE, 4)


class TestScenGAN:
    """Test complete ScenGAN model."""
    
    @pytest.fixture
    def model(self):
        return ScenGAN(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            noise_dim=NOISE_DIM,
            style_dim=STYLE_DIM,
            lookback=LOOKBACK,
            horizon=HORIZON,
            num_heads=NUM_HEADS,
            num_layers=2,
            use_patch_discriminator=True,
        )
    
    def test_generate(self, model):
        """Test ScenGAN generation."""
        history = torch.randn(BATCH_SIZE, LOOKBACK, INPUT_DIM)
        history_power = torch.randn(BATCH_SIZE, LOOKBACK)
        future_features = torch.randn(BATCH_SIZE, HORIZON, INPUT_DIM)
        
        scenario = model.generate(history, history_power, future_features)
        
        assert scenario.shape == (BATCH_SIZE, HORIZON)
    
    def test_discriminate(self, model):
        """Test ScenGAN discrimination."""
        scenario = torch.randn(BATCH_SIZE, HORIZON)
        history = torch.randn(BATCH_SIZE, LOOKBACK, INPUT_DIM)
        history_power = torch.randn(BATCH_SIZE, LOOKBACK)
        future_features = torch.randn(BATCH_SIZE, HORIZON, INPUT_DIM)
        
        scores = model.discriminate(scenario, history, history_power, future_features)
        
        assert "main" in scores
        assert "patch" in scores
        assert scores["main"].shape == (BATCH_SIZE, 1)
        assert scores["patch"].shape == (BATCH_SIZE, 4)
    
    def test_generator_loss(self, model):
        """Test Generator loss computation."""
        history = torch.randn(BATCH_SIZE, LOOKBACK, INPUT_DIM)
        history_power = torch.randn(BATCH_SIZE, LOOKBACK)
        future_features = torch.randn(BATCH_SIZE, HORIZON, INPUT_DIM)
        target = torch.rand(BATCH_SIZE, HORIZON)
        
        # Generate fake
        fake = model.generate(history, history_power, future_features)
        
        # Get scores and features
        fake_scores = model.discriminate(fake, history, history_power, future_features)
        real_features = model.get_discriminator_features(target, history, history_power, future_features)
        fake_features = model.get_discriminator_features(fake, history, history_power, future_features)
        
        # Compute loss
        losses = model.compute_generator_loss(
            fake_scores, real_features, fake_features, fake, target
        )
        
        assert "adversarial" in losses
        assert "feature_matching" in losses
        assert "reconstruction" in losses
        assert "total" in losses
        
        # Check gradients can flow
        losses["total"].backward()
    
    def test_discriminator_loss(self, model):
        """Test Discriminator loss computation."""
        history = torch.randn(BATCH_SIZE, LOOKBACK, INPUT_DIM)
        history_power = torch.randn(BATCH_SIZE, LOOKBACK)
        future_features = torch.randn(BATCH_SIZE, HORIZON, INPUT_DIM)
        target = torch.rand(BATCH_SIZE, HORIZON)
        
        # Generate fake
        with torch.no_grad():
            fake = model.generate(history, history_power, future_features)
        
        # Get scores
        real_scores = model.discriminate(target, history, history_power, future_features)
        fake_scores = model.discriminate(fake, history, history_power, future_features)
        
        # Compute loss
        losses = model.compute_discriminator_loss(real_scores, fake_scores)
        
        assert "main" in losses
        assert "patch" in losses
        assert "total" in losses
    
    def test_prediction_intervals(self, model):
        """Test prediction interval generation."""
        history = torch.randn(BATCH_SIZE, LOOKBACK, INPUT_DIM)
        history_power = torch.randn(BATCH_SIZE, LOOKBACK)
        future_features = torch.randn(BATCH_SIZE, HORIZON, INPUT_DIM)
        
        intervals = model.get_prediction_intervals(
            history, history_power, future_features,
            n_scenarios=20,
            confidence_levels=[0.5, 0.9]
        )
        
        assert "mean" in intervals
        assert "median" in intervals
        assert "lower_50" in intervals
        assert "upper_50" in intervals
        assert "lower_90" in intervals
        assert "upper_90" in intervals
    
    def test_create_scengan(self):
        """Test model creation utility."""
        config = {
            "input_dim": INPUT_DIM,
            "hidden_dim": HIDDEN_DIM,
            "noise_dim": NOISE_DIM,
        }
        
        model = create_scengan(config, device="cpu")
        
        assert isinstance(model, ScenGAN)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
