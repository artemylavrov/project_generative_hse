"""
ScenGAN Training Pipeline.

Implements the training loop for ScenGAN with:
- Alternating generator/discriminator updates
- Feature matching loss
- Gradient penalty (optional)
- Learning rate scheduling
- Validation and checkpointing
"""

import os
from pathlib import Path
from typing import Dict, Optional, Tuple, List
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from ..models.scengan import ScenGAN
from ..metrics.deterministic import rmse, mae
from ..metrics.probabilistic import crps, pinball_score, average_probability_deviation
from ..metrics.spatial import vk_score, scenario_diversity


class ScenGANTrainer:
    """
    Trainer class for ScenGAN.
    
    Handles:
    - Training loop with alternating G/D updates
    - Validation and metric computation
    - Checkpointing and logging
    - Learning rate scheduling
    """
    
    def __init__(
        self,
        model: ScenGAN,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        lr_g: float = 1e-4,
        lr_d: float = 4e-4,
        betas: Tuple[float, float] = (0.5, 0.999),
        n_critic: int = 1,
        lambda_adv: float = 1.0,
        lambda_fm: float = 10.0,
        lambda_rec: float = 5.0,
        lambda_gp: float = 10.0,
        use_gradient_penalty: bool = False,
        use_amp: bool = True,
        gradient_accumulation_steps: int = 1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        checkpoint_dir: str = "models/checkpoints",
        log_dir: str = "runs",
    ):
        """
        Initialize trainer.
        
        Args:
            model: ScenGAN model
            train_loader: Training data loader
            val_loader: Validation data loader
            lr_g: Generator learning rate
            lr_d: Discriminator learning rate
            betas: Adam optimizer betas
            n_critic: Number of discriminator updates per generator update
            lambda_adv: Adversarial loss weight
            lambda_fm: Feature matching loss weight
            lambda_rec: Reconstruction loss weight
            lambda_gp: Gradient penalty weight
            use_gradient_penalty: Whether to use WGAN-GP style gradient penalty
            use_amp: Whether to use automatic mixed precision (FP16) training
            gradient_accumulation_steps: Number of steps to accumulate gradients
            device: Training device
            checkpoint_dir: Directory for saving checkpoints
            log_dir: Directory for TensorBoard logs
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Loss weights
        self.lambda_adv = lambda_adv
        self.lambda_fm = lambda_fm
        self.lambda_rec = lambda_rec
        self.lambda_gp = lambda_gp
        self.use_gradient_penalty = use_gradient_penalty
        self.n_critic = n_critic
        
        # Performance optimization
        self.use_amp = use_amp and torch.cuda.is_available()
        self.gradient_accumulation_steps = gradient_accumulation_steps
        
        # Mixed precision scaler
        if self.use_amp:
            self.scaler_g = GradScaler()
            self.scaler_d = GradScaler()
            print("Mixed Precision Training (AMP) enabled")
        else:
            self.scaler_g = None
            self.scaler_d = None
        
        # Optimizers
        self.optimizer_g = optim.Adam(
            model.generator.parameters(),
            lr=lr_g,
            betas=betas,
        )
        
        discriminator_params = list(model.discriminator.parameters())
        if model.use_patch_discriminator:
            discriminator_params += list(model.patch_discriminator.parameters())
        
        self.optimizer_d = optim.Adam(
            discriminator_params,
            lr=lr_d,
            betas=betas,
        )
        
        # Learning rate schedulers
        self.scheduler_g = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer_g, T_0=10, T_mult=2
        )
        self.scheduler_d = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer_d, T_0=10, T_mult=2
        )
        
        # Directories
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.writer = SummaryWriter(log_dir=f"{log_dir}/scengan_{timestamp}")
        
        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.history = {
            "train_g_loss": [],
            "train_d_loss": [],
            "val_loss": [],
            "val_crps": [],
            "val_rmse": [],
        }
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary of average losses for the epoch
        """
        self.model.train()
        
        epoch_losses = {
            "g_total": 0.0,
            "g_adv": 0.0,
            "g_fm": 0.0,
            "g_rec": 0.0,
            "d_total": 0.0,
        }
        n_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            history = batch["history"].to(self.device, non_blocking=True)
            history_power = batch["history_power"].to(self.device, non_blocking=True)
            future_features = batch["future_features"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)
            
            # === Discriminator update ===
            for _ in range(self.n_critic):
                # Generate fake scenarios
                with torch.no_grad():
                    if self.use_amp:
                        with autocast():
                            fake = self.model.generate(
                                history, history_power, future_features
                            )
                    else:
                        fake = self.model.generate(
                            history, history_power, future_features
                        )
                
                # Forward pass with AMP
                if self.use_amp:
                    with autocast():
                        # Discriminate real and fake
                        real_scores = self.model.discriminate(
                            target, history, history_power, future_features
                        )
                        fake_scores = self.model.discriminate(
                            fake.detach(), history, history_power, future_features
                        )
                        
                        # Discriminator loss
                        d_losses = self.model.compute_discriminator_loss(
                            real_scores, fake_scores
                        )
                        
                        # Gradient penalty (optional)
                        if self.use_gradient_penalty:
                            gp = self._gradient_penalty(
                                target, fake.detach(),
                                history, history_power, future_features
                            )
                            d_losses["total"] = d_losses["total"] + self.lambda_gp * gp
                    
                    # Backward pass with scaler
                    self.scaler_d.scale(d_losses["total"]).backward()
                    self.scaler_d.step(self.optimizer_d)
                    self.scaler_d.update()
                    self.optimizer_d.zero_grad()
                else:
                    # Discriminate real and fake
                    real_scores = self.model.discriminate(
                        target, history, history_power, future_features
                    )
                    fake_scores = self.model.discriminate(
                        fake.detach(), history, history_power, future_features
                    )
                    
                    # Discriminator loss
                    d_losses = self.model.compute_discriminator_loss(
                        real_scores, fake_scores
                    )
                    
                    # Gradient penalty (optional)
                    if self.use_gradient_penalty:
                        gp = self._gradient_penalty(
                            target, fake.detach(),
                            history, history_power, future_features
                        )
                        d_losses["total"] = d_losses["total"] + self.lambda_gp * gp
                    
                    d_losses["total"].backward()
                    self.optimizer_d.step()
                    self.optimizer_d.zero_grad()
            
            # === Generator update ===
            if self.use_amp:
                with autocast():
                    # Generate fake scenarios
                    fake = self.model.generate(
                        history, history_power, future_features
                    )
                    
                    # Get discriminator scores and features
                    fake_scores = self.model.discriminate(
                        fake, history, history_power, future_features
                    )
                    real_features = self.model.get_discriminator_features(
                        target, history, history_power, future_features
                    )
                    fake_features = self.model.get_discriminator_features(
                        fake, history, history_power, future_features
                    )
                    
                    # Generator loss
                    g_losses = self.model.compute_generator_loss(
                        fake_scores, real_features, fake_features,
                        fake, target,
                        lambda_adv=self.lambda_adv,
                        lambda_fm=self.lambda_fm,
                        lambda_rec=self.lambda_rec,
                    )
                    
                    # Scale loss for gradient accumulation
                    g_losses["total"] = g_losses["total"] / self.gradient_accumulation_steps
                
                # Backward pass with scaler
                self.scaler_g.scale(g_losses["total"]).backward()
                
                # Update weights every gradient_accumulation_steps
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    self.scaler_g.step(self.optimizer_g)
                    self.scaler_g.update()
                    self.optimizer_g.zero_grad()
            else:
                # Generate fake scenarios
                fake = self.model.generate(
                    history, history_power, future_features
                )
                
                # Get discriminator scores and features
                fake_scores = self.model.discriminate(
                    fake, history, history_power, future_features
                )
                real_features = self.model.get_discriminator_features(
                    target, history, history_power, future_features
                )
                fake_features = self.model.get_discriminator_features(
                    fake, history, history_power, future_features
                )
                
                # Generator loss
                g_losses = self.model.compute_generator_loss(
                    fake_scores, real_features, fake_features,
                    fake, target,
                    lambda_adv=self.lambda_adv,
                    lambda_fm=self.lambda_fm,
                    lambda_rec=self.lambda_rec,
                )
                
                # Scale loss for gradient accumulation
                g_losses["total"] = g_losses["total"] / self.gradient_accumulation_steps
                
                g_losses["total"].backward()
                
                # Update weights every gradient_accumulation_steps
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    self.optimizer_g.step()
                    self.optimizer_g.zero_grad()
            
            # Update epoch losses
            epoch_losses["g_total"] += g_losses["total"].item()
            epoch_losses["g_adv"] += g_losses["adversarial"].item()
            epoch_losses["g_fm"] += g_losses["feature_matching"].item()
            epoch_losses["g_rec"] += g_losses["reconstruction"].item()
            epoch_losses["d_total"] += d_losses["total"].item()
            n_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                "G": f"{g_losses['total'].item():.4f}",
                "D": f"{d_losses['total'].item():.4f}",
            })
            
            # TensorBoard logging
            if self.global_step % 100 == 0:
                self.writer.add_scalar("Train/G_Loss", g_losses["total"].item(), self.global_step)
                self.writer.add_scalar("Train/D_Loss", d_losses["total"].item(), self.global_step)
                self.writer.add_scalar("Train/G_Adv", g_losses["adversarial"].item(), self.global_step)
                self.writer.add_scalar("Train/G_FM", g_losses["feature_matching"].item(), self.global_step)
                self.writer.add_scalar("Train/G_Rec", g_losses["reconstruction"].item(), self.global_step)
            
            self.global_step += 1
        
        # Average losses
        for key in epoch_losses:
            epoch_losses[key] /= n_batches
        
        return epoch_losses
    
    def _gradient_penalty(
        self,
        real: torch.Tensor,
        fake: torch.Tensor,
        history: torch.Tensor,
        history_power: torch.Tensor,
        future_features: torch.Tensor,
    ) -> torch.Tensor:
        """Compute gradient penalty for WGAN-GP."""
        batch_size = real.size(0)
        
        # Random interpolation
        alpha = torch.rand(batch_size, 1, device=self.device)
        if real.dim() == 2:
            alpha = alpha.expand_as(real)
        
        interpolated = alpha * real + (1 - alpha) * fake
        interpolated.requires_grad_(True)
        
        # Discriminate interpolated
        scores = self.model.discriminator(
            interpolated, history, history_power, future_features
        )
        
        # Compute gradients
        gradients = torch.autograd.grad(
            outputs=scores,
            inputs=interpolated,
            grad_outputs=torch.ones_like(scores),
            create_graph=True,
            retain_graph=True,
        )[0]
        
        gradients = gradients.view(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)
        penalty = ((gradient_norm - 1) ** 2).mean()
        
        return penalty
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate model on validation set.
        
        Returns:
            Dictionary of validation metrics
        """
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        all_scenarios = []
        
        for batch in tqdm(self.val_loader, desc="Validation"):
            history = batch["history"].to(self.device)
            history_power = batch["history_power"].to(self.device)
            future_features = batch["future_features"].to(self.device)
            target = batch["target"].to(self.device)
            
            # Generate scenarios
            scenarios = self.model.generate_scenarios(
                history, history_power, future_features,
                n_scenarios=50
            )
            
            # Mean prediction
            prediction = scenarios.mean(dim=1)
            
            all_predictions.append(prediction.cpu())
            all_targets.append(target.cpu())
            all_scenarios.append(scenarios.cpu())
        
        predictions = torch.cat(all_predictions, dim=0).numpy()
        targets = torch.cat(all_targets, dim=0).numpy()
        scenarios = torch.cat(all_scenarios, dim=0).numpy()
        
        # Compute metrics
        metrics = {
            "rmse": rmse(predictions, targets),
            "mae": mae(predictions, targets),
            "crps": crps(scenarios, targets),
        }
        
        # Quantile forecasts for pinball and APD
        quantiles = np.linspace(0.01, 0.99, 99)
        quantile_forecasts = np.quantile(scenarios, quantiles, axis=1)
        quantile_forecasts = quantile_forecasts.transpose(1, 0, 2)  # (n_samples, n_quantiles, horizon)
        
        metrics["pinball"] = pinball_score(quantile_forecasts, targets, quantiles)
        metrics["apd"] = average_probability_deviation(quantile_forecasts, targets, quantiles)
        metrics["vk_score"] = vk_score(scenarios, targets)
        metrics["diversity"] = scenario_diversity(scenarios)
        
        # Log to TensorBoard
        for key, value in metrics.items():
            self.writer.add_scalar(f"Val/{key}", value, self.epoch)
        
        return metrics
    
    def train(
        self,
        n_epochs: int,
        validate_every: int = 1,
        save_every: int = 5,
        early_stopping_patience: int = 20,
    ) -> Dict[str, List[float]]:
        """
        Main training loop.
        
        Args:
            n_epochs: Number of epochs to train
            validate_every: Validate every N epochs
            save_every: Save checkpoint every N epochs
            early_stopping_patience: Stop if no improvement for N epochs
            
        Returns:
            Training history
        """
        patience_counter = 0
        
        for epoch in range(n_epochs):
            self.epoch = epoch
            
            # Train
            train_losses = self.train_epoch()
            
            self.history["train_g_loss"].append(train_losses["g_total"])
            self.history["train_d_loss"].append(train_losses["d_total"])
            
            # Update schedulers
            self.scheduler_g.step()
            self.scheduler_d.step()
            
            # Validate
            if (epoch + 1) % validate_every == 0:
                val_metrics = self.validate()
                
                if val_metrics:
                    self.history["val_loss"].append(val_metrics.get("rmse", 0))
                    self.history["val_crps"].append(val_metrics.get("crps", 0))
                    self.history["val_rmse"].append(val_metrics.get("rmse", 0))
                    
                    print(f"\nEpoch {epoch + 1}:")
                    print(f"  Train G Loss: {train_losses['g_total']:.4f}")
                    print(f"  Train D Loss: {train_losses['d_total']:.4f}")
                    print(f"  Val RMSE: {val_metrics['rmse']:.4f}")
                    print(f"  Val CRPS: {val_metrics['crps']:.4f}")
                    print(f"  Val Pinball: {val_metrics['pinball']:.4f}")
                    print(f"  Val APD: {val_metrics['apd']:.4f}")
                    
                    # Early stopping check
                    if val_metrics["crps"] < self.best_val_loss:
                        self.best_val_loss = val_metrics["crps"]
                        self.save_checkpoint("best.pt")
                        patience_counter = 0
                    else:
                        patience_counter += 1
                    
                    if patience_counter >= early_stopping_patience:
                        print(f"\nEarly stopping at epoch {epoch + 1}")
                        break
            
            # Save checkpoint
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(f"epoch_{epoch + 1}.pt")
        
        self.writer.close()
        
        return self.history
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_g_state_dict": self.optimizer_g.state_dict(),
            "optimizer_d_state_dict": self.optimizer_d.state_dict(),
            "scheduler_g_state_dict": self.scheduler_g.state_dict(),
            "scheduler_d_state_dict": self.scheduler_d.state_dict(),
            "best_val_loss": self.best_val_loss,
            "history": self.history,
        }
        
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")
    
    def load_checkpoint(self, filename: str):
        """Load model checkpoint."""
        path = self.checkpoint_dir / filename
        
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        
        checkpoint = torch.load(path, map_location=self.device)
        
        self.epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer_g.load_state_dict(checkpoint["optimizer_g_state_dict"])
        self.optimizer_d.load_state_dict(checkpoint["optimizer_d_state_dict"])
        self.scheduler_g.load_state_dict(checkpoint["scheduler_g_state_dict"])
        self.scheduler_d.load_state_dict(checkpoint["scheduler_d_state_dict"])
        self.best_val_loss = checkpoint["best_val_loss"]
        self.history = checkpoint["history"]
        
        print(f"Checkpoint loaded: {path}")
        print(f"Resuming from epoch {self.epoch + 1}")
