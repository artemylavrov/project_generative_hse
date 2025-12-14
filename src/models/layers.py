"""
Custom layers for ScenGAN architecture.

Implements:
- Adaptive Instance Normalization (AdaIN)
- Self-Attention mechanism
- Bayesian Linear layers with dropout
- Temporal attention
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveInstanceNorm1d(nn.Module):
    """
    Adaptive Instance Normalization (AdaIN) for 1D sequences.
    
    Normalizes input features and applies learned scale/shift
    based on style input. Used in generator for style transfer.
    
    Reference: Huang & Belongie, "Arbitrary Style Transfer in Real-time 
    with Adaptive Instance Normalization", ICCV 2017
    """
    
    def __init__(self, num_features: int, style_dim: int):
        """
        Args:
            num_features: Number of input features
            style_dim: Dimension of style vector
        """
        super().__init__()
        
        self.num_features = num_features
        
        # Instance normalization without affine params
        self.norm = nn.InstanceNorm1d(num_features, affine=False)
        
        # Style mapping to scale (gamma) and shift (beta)
        self.style_scale = nn.Linear(style_dim, num_features)
        self.style_shift = nn.Linear(style_dim, num_features)
        
        # Initialize to identity transform
        nn.init.ones_(self.style_scale.weight)
        nn.init.zeros_(self.style_scale.bias)
        nn.init.zeros_(self.style_shift.weight)
        nn.init.zeros_(self.style_shift.bias)
    
    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        """
        Apply adaptive instance normalization.
        
        Args:
            x: Input tensor of shape (batch, seq_len, features)
            style: Style tensor of shape (batch, style_dim)
            
        Returns:
            Normalized and styled tensor of shape (batch, seq_len, features)
        """
        # Transpose for InstanceNorm1d: (batch, features, seq_len)
        x = x.transpose(1, 2)
        
        # Normalize
        x_norm = self.norm(x)
        
        # Compute style parameters
        gamma = self.style_scale(style).unsqueeze(-1)  # (batch, features, 1)
        beta = self.style_shift(style).unsqueeze(-1)   # (batch, features, 1)
        
        # Apply style
        out = gamma * x_norm + beta
        
        # Transpose back: (batch, seq_len, features)
        return out.transpose(1, 2)


class SelfAttention(nn.Module):
    """
    Multi-head self-attention for sequence modeling.
    
    Captures long-range dependencies in time series data.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        bias: bool = True,
    ):
        """
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
            bias: Whether to use bias in projections
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, \
            "embed_dim must be divisible by num_heads"
        
        self.scale = self.head_dim ** -0.5
        
        # QKV projections
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        
        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Apply self-attention.
        
        Args:
            x: Input tensor of shape (batch, seq_len, embed_dim)
            mask: Optional attention mask
            return_attention: Whether to return attention weights
            
        Returns:
            Output tensor and optional attention weights
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for multi-head attention
        q = q.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Apply mask if provided
        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, float("-inf"))
        
        # Softmax and dropout
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, self.embed_dim)
        output = self.out_proj(attn_output)
        
        if return_attention:
            return output, attn_weights
        return output, None


class TemporalAttention(nn.Module):
    """
    Temporal attention for focusing on important timesteps.
    
    Uses attention to weight historical observations based on
    their relevance to the forecast task.
    """
    
    def __init__(self, hidden_dim: int, attention_dim: int = 64):
        """
        Args:
            hidden_dim: Hidden dimension of input
            attention_dim: Dimension of attention computation
        """
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1, bias=False),
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply temporal attention.
        
        Args:
            x: Input tensor of shape (batch, seq_len, hidden_dim)
            
        Returns:
            Tuple of (weighted output, attention weights)
        """
        # Compute attention scores
        scores = self.attention(x)  # (batch, seq_len, 1)
        weights = F.softmax(scores, dim=1)  # (batch, seq_len, 1)
        
        # Weighted sum
        context = torch.sum(x * weights, dim=1)  # (batch, hidden_dim)
        
        return context, weights.squeeze(-1)


class BayesianLinear(nn.Module):
    """
    Bayesian Linear layer using Monte Carlo Dropout.
    
    Provides uncertainty estimation by keeping dropout active
    during inference and sampling multiple forward passes.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        dropout_rate: float = 0.1,
        bias: bool = True,
    ):
        """
        Args:
            in_features: Input dimension
            out_features: Output dimension
            dropout_rate: Dropout probability
            bias: Whether to use bias
        """
        super().__init__()
        
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.dropout = nn.Dropout(dropout_rate)
        self.dropout_rate = dropout_rate
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with dropout.
        
        Dropout is always applied (even during eval) for uncertainty estimation.
        """
        # Apply dropout before linear (DropConnect style)
        x = self.dropout(x)
        return self.linear(x)
    
    def sample(self, x: torch.Tensor, n_samples: int = 100) -> torch.Tensor:
        """
        Generate multiple samples for uncertainty estimation.
        
        Args:
            x: Input tensor
            n_samples: Number of forward pass samples
            
        Returns:
            Stacked samples of shape (n_samples, batch, out_features)
        """
        samples = []
        for _ in range(n_samples):
            samples.append(self.forward(x))
        return torch.stack(samples, dim=0)


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for sequences.
    
    Adds position information to embeddings using sin/cos functions.
    """
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            d_model: Model dimension
            max_len: Maximum sequence length
            dropout: Dropout probability
        """
        super().__init__()
        
        self.dropout = nn.Dropout(dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            
        Returns:
            Tensor with added positional encoding
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class ConvBlock(nn.Module):
    """
    1D Convolutional block with normalization and activation.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        activation: str = "relu",
        norm: str = "batch",
    ):
        super().__init__()
        
        layers = [
            nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding),
        ]
        
        if norm == "batch":
            layers.append(nn.BatchNorm1d(out_channels))
        elif norm == "instance":
            layers.append(nn.InstanceNorm1d(out_channels))
        elif norm == "layer":
            layers.append(nn.LayerNorm(out_channels))
        
        if activation == "relu":
            layers.append(nn.ReLU(inplace=True))
        elif activation == "leaky_relu":
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        elif activation == "gelu":
            layers.append(nn.GELU())
        
        self.block = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)
