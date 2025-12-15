"""
Visualization utilities for ScenGAN experiments.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.figure import Figure
import seaborn as sns


# Set style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


def plot_scenarios(
    scenarios: np.ndarray,
    target: Optional[np.ndarray] = None,
    timestamps: Optional[np.ndarray] = None,
    n_show: int = 50,
    figsize: Tuple[int, int] = (12, 6),
    title: str = "Generated Scenarios",
    ylabel: str = "Power Output",
    save_path: Optional[str] = None,
) -> Figure:
    """
    Plot generated scenarios with optional target.
    
    Args:
        scenarios: Generated scenarios (n_scenarios, horizon) or (horizon, n_scenarios)
        target: Optional actual values (horizon,)
        timestamps: Optional timestamps for x-axis
        n_show: Maximum number of scenarios to show
        figsize: Figure size
        title: Plot title
        ylabel: Y-axis label
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    # Ensure correct shape
    if scenarios.ndim == 2 and scenarios.shape[0] > scenarios.shape[1]:
        scenarios = scenarios.T  # (horizon, n_scenarios) -> (n_scenarios, horizon)
    
    n_scenarios, horizon = scenarios.shape
    n_show = min(n_show, n_scenarios)
    
    # Determine actual horizon from target if provided
    if target is not None:
        actual_horizon = len(target)
        # Trim scenarios if they are longer than target
        if horizon > actual_horizon:
            scenarios = scenarios[:, :actual_horizon]
            horizon = actual_horizon
    else:
        actual_horizon = horizon
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # X-axis
    if timestamps is not None:
        x = timestamps[:actual_horizon]
    else:
        x = np.arange(actual_horizon)
    
    # Plot scenarios
    for i in range(n_show):
        ax.plot(x, scenarios[i], color="steelblue", alpha=0.1, linewidth=0.8)
    
    # Plot mean and quantiles
    mean = scenarios.mean(axis=0)
    q10 = np.percentile(scenarios, 10, axis=0)
    q90 = np.percentile(scenarios, 90, axis=0)
    q25 = np.percentile(scenarios, 25, axis=0)
    q75 = np.percentile(scenarios, 75, axis=0)
    
    ax.fill_between(x, q10, q90, color="steelblue", alpha=0.2, label="10-90% PI")
    ax.fill_between(x, q25, q75, color="steelblue", alpha=0.3, label="25-75% PI")
    ax.plot(x, mean, color="darkblue", linewidth=2, label="Mean forecast")
    
    # Plot target
    if target is not None:
        ax.plot(x[:len(target)], target, color="red", linewidth=2, linestyle="--", label="Actual")
    
    ax.set_xlabel("Time Step" if timestamps is None else "Time")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    
    if timestamps is not None:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        plt.xticks(rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    
    return fig


def plot_quantiles(
    quantile_forecasts: np.ndarray,
    target: np.ndarray,
    quantiles: np.ndarray,
    timestamps: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (12, 6),
    title: str = "Quantile Forecasts",
    save_path: Optional[str] = None,
) -> Figure:
    """
    Plot quantile forecasts.
    
    Args:
        quantile_forecasts: Quantile predictions (n_quantiles, horizon)
        target: Actual values (horizon,)
        quantiles: Quantile levels (n_quantiles,)
        timestamps: Optional timestamps
        figsize: Figure size
        title: Plot title
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    horizon = target.shape[0]
    x = timestamps if timestamps is not None else np.arange(horizon)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Find symmetric quantile pairs for intervals
    mid = len(quantiles) // 2
    colors = plt.cm.Blues(np.linspace(0.2, 0.8, mid + 1))
    
    # Plot intervals from widest to narrowest
    for i in range(mid):
        lower_q = quantiles[i]
        upper_q = quantiles[-(i + 1)]
        lower = quantile_forecasts[i]
        upper = quantile_forecasts[-(i + 1)]
        
        ax.fill_between(
            x, lower, upper,
            color=colors[i],
            alpha=0.4,
            label=f"{int(lower_q*100)}-{int(upper_q*100)}% PI"
        )
    
    # Plot median
    if len(quantiles) % 2 == 1:
        median = quantile_forecasts[mid]
        ax.plot(x, median, color="darkblue", linewidth=2, label="Median")
    
    # Plot target
    ax.plot(x, target, color="red", linewidth=2, linestyle="--", label="Actual")
    
    ax.set_xlabel("Time Step" if timestamps is None else "Time")
    ax.set_ylabel("Power Output")
    ax.set_title(title)
    ax.legend(loc="upper right")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    
    return fig


def plot_training_history(
    history: Dict[str, List[float]],
    figsize: Tuple[int, int] = (14, 5),
    save_path: Optional[str] = None,
) -> Figure:
    """
    Plot training history.
    
    Args:
        history: Dictionary of training metrics
        figsize: Figure size
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Generator and Discriminator losses
    ax1 = axes[0]
    if "train_g_loss" in history:
        ax1.plot(history["train_g_loss"], label="Generator", color="blue")
    if "train_d_loss" in history:
        ax1.plot(history["train_d_loss"], label="Discriminator", color="orange")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training Losses")
    ax1.legend()
    
    # Validation RMSE
    ax2 = axes[1]
    if "val_rmse" in history:
        ax2.plot(history["val_rmse"], label="RMSE", color="green")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("RMSE")
    ax2.set_title("Validation RMSE")
    
    # Validation CRPS
    ax3 = axes[2]
    if "val_crps" in history:
        ax3.plot(history["val_crps"], label="CRPS", color="purple")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("CRPS")
    ax3.set_title("Validation CRPS")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    
    return fig


def plot_reliability_diagram(
    nominal_coverage: np.ndarray,
    observed_coverage: np.ndarray,
    figsize: Tuple[int, int] = (8, 8),
    title: str = "Reliability Diagram",
    save_path: Optional[str] = None,
) -> Figure:
    """
    Plot reliability diagram for calibration assessment.
    
    Args:
        nominal_coverage: Expected coverage levels
        observed_coverage: Actual observed coverage
        figsize: Figure size
        title: Plot title
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Perfect calibration line
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    
    # Actual calibration
    ax.plot(nominal_coverage, observed_coverage, "b-o", label="Model", markersize=3)
    
    # Fill area between
    ax.fill_between(
        nominal_coverage,
        nominal_coverage,
        observed_coverage,
        alpha=0.3,
        color="blue"
    )
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Nominal Coverage")
    ax.set_ylabel("Observed Coverage")
    ax.set_title(title)
    ax.legend()
    ax.set_aspect("equal")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    
    return fig


def plot_rank_histogram(
    bin_edges: np.ndarray,
    counts: np.ndarray,
    figsize: Tuple[int, int] = (10, 6),
    title: str = "Rank Histogram",
    save_path: Optional[str] = None,
) -> Figure:
    """
    Plot rank histogram for ensemble calibration.
    
    Args:
        bin_edges: Histogram bin edges
        counts: Histogram counts
        figsize: Figure size
        title: Plot title
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    n_bins = len(counts)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    
    # Expected uniform counts
    expected = np.mean(counts)
    
    # Plot histogram
    ax.bar(centers, counts, width=0.8 * (centers[1] - centers[0]), 
           color="steelblue", edgecolor="black", alpha=0.7)
    
    # Plot expected line
    ax.axhline(y=expected, color="red", linestyle="--", label="Expected (uniform)")
    
    ax.set_xlabel("Rank")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    
    return fig


def plot_prediction_intervals(
    mean: np.ndarray,
    lower_bounds: Dict[str, np.ndarray],
    upper_bounds: Dict[str, np.ndarray],
    target: np.ndarray,
    timestamps: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (14, 6),
    title: str = "Prediction Intervals",
    save_path: Optional[str] = None,
) -> Figure:
    """
    Plot prediction intervals at multiple confidence levels.
    
    Args:
        mean: Mean forecast (horizon,)
        lower_bounds: Dict of lower bounds {conf_level: array}
        upper_bounds: Dict of upper bounds {conf_level: array}
        target: Actual values (horizon,)
        timestamps: Optional timestamps
        figsize: Figure size
        title: Plot title
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    horizon = len(mean)
    x = timestamps if timestamps is not None else np.arange(horizon)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Sort confidence levels for proper layering
    levels = sorted(lower_bounds.keys(), reverse=True)
    colors = plt.cm.Blues(np.linspace(0.2, 0.6, len(levels)))
    
    for i, level in enumerate(levels):
        ax.fill_between(
            x,
            lower_bounds[level],
            upper_bounds[level],
            color=colors[i],
            alpha=0.5,
            label=f"{level}% PI"
        )
    
    # Plot mean and target
    ax.plot(x, mean, color="darkblue", linewidth=2, label="Mean forecast")
    ax.plot(x, target, color="red", linewidth=2, linestyle="--", label="Actual")
    
    ax.set_xlabel("Time Step" if timestamps is None else "Time")
    ax.set_ylabel("Power Output")
    ax.set_title(title)
    ax.legend(loc="upper right")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    
    return fig


def plot_metrics_comparison(
    metrics: Dict[str, Dict[str, float]],
    metric_names: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (12, 6),
    title: str = "Model Comparison",
    save_path: Optional[str] = None,
) -> Figure:
    """
    Compare metrics across multiple models.
    
    Args:
        metrics: Dict of {model_name: {metric_name: value}}
        metric_names: List of metrics to compare
        figsize: Figure size
        title: Plot title
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    models = list(metrics.keys())
    
    if metric_names is None:
        metric_names = list(metrics[models[0]].keys())
    
    n_metrics = len(metric_names)
    x = np.arange(n_metrics)
    width = 0.8 / len(models)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    for i, model in enumerate(models):
        values = [metrics[model].get(m, 0) for m in metric_names]
        ax.bar(x + i * width, values, width, label=model)
    
    ax.set_xlabel("Metric")
    ax.set_ylabel("Value")
    ax.set_title(title)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(metric_names, rotation=45, ha="right")
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    
    return fig
