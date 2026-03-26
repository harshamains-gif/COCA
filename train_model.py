"""
Train Lightweight 3D U-Net for Whole-Heart Segmentation
COCA Dataset - Heart Segmentation Model

Complete training pipeline with:
- Lightweight 3D U-Net model (Conv3DBlock + encoder/decoder)
- Combined Dice + BCE loss for class-imbalanced segmentation
- AdamW optimizer with cosine annealing LR scheduler
- Mixed precision training (AMP) support
- Checkpointing, early stopping, and training history logging

Usage:
    python train_model.py
    python train_model.py --epochs 100 --batch_size 2 --device cuda
    python train_model.py --epochs 2 --device cpu --max_samples 4  # Quick test
"""

import os
import sys
import json
import time
import argparse
import platform
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast

from coca_dataset import COCAHeartDataset, create_dataloaders


# ============================================================================
# Model Definition
# ============================================================================

class Conv3DBlock(nn.Module):
    """3D Convolutional block with Instance Normalization and residual connection."""
    
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.InstanceNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.InstanceNorm3d(out_channels)
        self.activation = nn.LeakyReLU(0.01)
        self.dropout = nn.Dropout3d(dropout)
        
        # 1x1 conv for residual if channels differ
        self.residual = (
            nn.Conv3d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )
    
    def forward(self, x):
        identity = self.residual(x)
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.activation(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        
        out = out + identity
        out = self.activation(out)
        return out


class LightweightUNet3D(nn.Module):
    """
    Lightweight 3D U-Net for whole-heart segmentation.
    
    Architecture:
        Encoder: [16] -> [32] -> [64] (with MaxPool3d(2) between)
        Bottleneck: [128]
        Decoder: [64] -> [32] -> [16] (with ConvTranspose3d upsample + skip concat)
        Output: 1x1x1 Conv -> Sigmoid
    
    Total params: ~500K (vs TotalSegmentator's ~20M)
    """
    
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 16):
        super().__init__()
        
        bc = base_channels  # 16
        
        # Encoder path
        self.enc1 = Conv3DBlock(in_channels, bc)         # 1 -> 16
        self.pool1 = nn.MaxPool3d(2)
        
        self.enc2 = Conv3DBlock(bc, bc * 2)              # 16 -> 32
        self.pool2 = nn.MaxPool3d(2)
        
        self.enc3 = Conv3DBlock(bc * 2, bc * 4)          # 32 -> 64
        self.pool3 = nn.MaxPool3d(2)
        
        # Bottleneck
        self.bottleneck = Conv3DBlock(bc * 4, bc * 8)    # 64 -> 128
        
        # Decoder path
        self.upconv3 = nn.ConvTranspose3d(bc * 8, bc * 4, 2, stride=2)
        self.dec3 = Conv3DBlock(bc * 8, bc * 4)          # 128 -> 64 (after skip concat)
        
        self.upconv2 = nn.ConvTranspose3d(bc * 4, bc * 2, 2, stride=2)
        self.dec2 = Conv3DBlock(bc * 4, bc * 2)          # 64 -> 32
        
        self.upconv1 = nn.ConvTranspose3d(bc * 2, bc, 2, stride=2)
        self.dec1 = Conv3DBlock(bc * 2, bc)              # 32 -> 16
        
        # Final 1x1 output conv
        self.final = nn.Conv3d(bc, out_channels, 1)
    
    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)                    # [B, 16, D, H, W]
        enc2 = self.enc2(self.pool1(enc1))     # [B, 32, D/2, H/2, W/2]
        enc3 = self.enc3(self.pool2(enc2))     # [B, 64, D/4, H/4, W/4]
        
        # Bottleneck
        bottleneck = self.bottleneck(self.pool3(enc3))  # [B, 128, D/8, H/8, W/8]
        
        # Decoder with skip connections
        dec3 = self.upconv3(bottleneck)         # [B, 64, D/4, H/4, W/4]
        dec3 = self._pad_and_cat(dec3, enc3)
        dec3 = self.dec3(dec3)
        
        dec2 = self.upconv2(dec3)               # [B, 32, D/2, H/2, W/2]
        dec2 = self._pad_and_cat(dec2, enc2)
        dec2 = self.dec2(dec2)
        
        dec1 = self.upconv1(dec2)               # [B, 16, D, H, W]
        dec1 = self._pad_and_cat(dec1, enc1)
        dec1 = self.dec1(dec1)
        
        out = self.final(dec1)                  # [B, 1, D, H, W]
        # Return logits for BCEWithLogitsLoss (better numerical stability with AMP)
        return out
    
    def _pad_and_cat(self, upsampled, skip):
        """Handle potential size mismatch between upsampled and skip connection."""
        # Pad upsampled to match skip dimensions if needed
        diff_d = skip.size(2) - upsampled.size(2)
        diff_h = skip.size(3) - upsampled.size(3)
        diff_w = skip.size(4) - upsampled.size(4)
        
        if diff_d != 0 or diff_h != 0 or diff_w != 0:
            upsampled = F.pad(upsampled, [
                diff_w // 2, diff_w - diff_w // 2,
                diff_h // 2, diff_h - diff_h // 2,
                diff_d // 2, diff_d - diff_d // 2,
            ])
        
        return torch.cat([upsampled, skip], dim=1)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================
# Loss Functions
# ============================================================================

class DiceLoss(nn.Module):
    """Soft Dice Loss for binary segmentation."""
    
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (
            pred_flat.sum() + target_flat.sum() + self.smooth
        )
        
        return 1.0 - dice


class DiceBCELoss(nn.Module):
    """Combined Dice + Binary Cross-Entropy Loss.
    
    Dice loss handles class imbalance (tiny heart vs large background).
    BCE provides voxel-level supervision for stable gradients.
    """
    
    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss = DiceLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
    
    def forward(self, pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # BCEWithLogitsLoss takes logits directly
        bce = self.bce_loss(pred_logits, target)
        
        # DiceLoss requires probabilities (sigmoid of logits)
        pred_probs = torch.sigmoid(pred_logits)
        dice = self.dice_loss(pred_probs, target)
        
        return self.dice_weight * dice + self.bce_weight * bce


# ============================================================================
# Metrics
# ============================================================================

def compute_dice_score(pred_logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """Compute Dice coefficient from logits."""
    pred_probs = torch.sigmoid(pred_logits)
    pred_binary = (pred_probs > threshold).float()
    target_binary = (target > threshold).float()
    
    intersection = (pred_binary * target_binary).sum()
    union = pred_binary.sum() + target_binary.sum()
    
    if union == 0:
        return 1.0  # Both empty = perfect match
    
    return (2.0 * intersection / union).item()


def compute_precision_recall(pred_logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
    """Compute precision and recall from logits."""
    pred_probs = torch.sigmoid(pred_logits)
    pred_binary = (pred_probs > threshold).float()
    target_binary = (target > threshold).float()
    
    tp = (pred_binary * target_binary).sum()
    fp = (pred_binary * (1 - target_binary)).sum()
    fn = ((1 - pred_binary) * target_binary).sum()
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    
    return precision.item(), recall.item()


# ============================================================================
# Training Loop
# ============================================================================

class Trainer:
    """Complete training pipeline for 3D U-Net heart segmentation."""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Model
        self.model = LightweightUNet3D(
            in_channels=1, out_channels=1, base_channels=args.base_channels
        ).to(self.device)
        
        print(f"\nModel: LightweightUNet3D (base_channels={args.base_channels})")
        print(f"Trainable parameters: {count_parameters(self.model):,}")
        print(f"Device: {self.device}")
        
        # Loss
        self.criterion = DiceBCELoss(dice_weight=0.5, bce_weight=0.5)
        
        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay
        )
        
        # LR Scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.01
        )
        
        # Mixed precision
        self.use_amp = args.use_amp and self.device.type == 'cuda'
        # Fix for PyTorch 2.10+ AMP warnings
        if self.use_amp:
            self.scaler = torch.amp.GradScaler('cuda')
        else:
            self.scaler = None
        
        # Training state
        self.best_val_dice = 0.0
        self.epochs_without_improvement = 0
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_dice': [], 'val_dice': [],
            'train_precision': [], 'val_precision': [],
            'train_recall': [], 'val_recall': [],
            'learning_rates': [],
        }
    
    def train_epoch(self, train_loader) -> Dict[str, float]:
        """Run one training epoch."""
        self.model.train()
        
        total_loss = 0.0
        total_dice = 0.0
        total_precision = 0.0
        total_recall = 0.0
        n_batches = 0
        
        for batch_idx, (scans, masks) in enumerate(train_loader):
            scans = scans.to(self.device)
            masks = masks.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(scans)
                    loss = self.criterion(outputs, masks)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(scans)
                loss = self.criterion(outputs, masks)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
            
            # Metrics
            with torch.no_grad():
                dice = compute_dice_score(outputs, masks)
                prec, rec = compute_precision_recall(outputs, masks)
            
            total_loss += loss.item()
            total_dice += dice
            total_precision += prec
            total_recall += rec
            n_batches += 1
            
            # Progress output
            if (batch_idx + 1) % max(1, len(train_loader) // 5) == 0:
                print(f"    Batch {batch_idx+1}/{len(train_loader)} | "
                      f"Loss: {loss.item():.4f} | Dice: {dice:.4f}")
        
        return {
            'loss': total_loss / max(n_batches, 1),
            'dice': total_dice / max(n_batches, 1),
            'precision': total_precision / max(n_batches, 1),
            'recall': total_recall / max(n_batches, 1),
        }
    
    @torch.no_grad()
    def validate(self, val_loader) -> Dict[str, float]:
        """Run validation."""
        self.model.eval()
        
        total_loss = 0.0
        total_dice = 0.0
        total_precision = 0.0
        total_recall = 0.0
        n_batches = 0
        
        for scans, masks in val_loader:
            scans = scans.to(self.device)
            masks = masks.to(self.device)
            
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(scans)
                    loss = self.criterion(outputs, masks)
            else:
                outputs = self.model(scans)
                loss = self.criterion(outputs, masks)
            
            dice = compute_dice_score(outputs, masks)
            prec, rec = compute_precision_recall(outputs, masks)
            
            total_loss += loss.item()
            total_dice += dice
            total_precision += prec
            total_recall += rec
            n_batches += 1
        
        return {
            'loss': total_loss / max(n_batches, 1),
            'dice': total_dice / max(n_batches, 1),
            'precision': total_precision / max(n_batches, 1),
            'recall': total_recall / max(n_batches, 1),
        }
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_dice': self.best_val_dice,
            'args': vars(self.args),
        }
        
        # Save periodic checkpoint
        if (epoch + 1) % self.args.save_every == 0:
            path = self.output_dir / f'checkpoint_epoch_{epoch+1:03d}.pth'
            torch.save(checkpoint, path)
            print(f"  Checkpoint saved: {path}")
        
        # Save best model
        if is_best:
            path = self.output_dir / 'best_model.pth'
            torch.save(checkpoint, path)
            print(f"  ★ Best model saved: {path} (Dice={self.best_val_dice:.4f})")
        
        # Always save latest
        path = self.output_dir / 'latest_model.pth'
        torch.save(checkpoint, path)
    
    def train(self, train_loader, val_loader):
        """Full training loop."""
        print("\n" + "=" * 80)
        print("STARTING TRAINING")
        print("=" * 80)
        print(f"Epochs: {self.args.epochs}")
        print(f"Batch size: {self.args.batch_size}")
        print(f"Learning rate: {self.args.learning_rate}")
        print(f"Patch size: {self.args.patch_size}")
        print(f"AMP: {self.use_amp}")
        print(f"Early stopping patience: {self.args.patience}")
        print(f"Output dir: {self.output_dir}")
        print("=" * 80)
        
        start_time = time.time()
        
        for epoch in range(self.args.epochs):
            epoch_start = time.time()
            
            print(f"\n{'─' * 60}")
            print(f"Epoch {epoch+1}/{self.args.epochs} | "
                  f"LR: {self.optimizer.param_groups[0]['lr']:.2e}")
            print(f"{'─' * 60}")
            
            # Training
            print("  Training...")
            train_metrics = self.train_epoch(train_loader)
            
            # Validation
            print("  Validating...")
            val_metrics = self.validate(val_loader)
            
            # Update LR
            self.scheduler.step()
            
            # Record history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_dice'].append(train_metrics['dice'])
            self.history['val_dice'].append(val_metrics['dice'])
            self.history['train_precision'].append(train_metrics['precision'])
            self.history['val_precision'].append(val_metrics['precision'])
            self.history['train_recall'].append(train_metrics['recall'])
            self.history['val_recall'].append(val_metrics['recall'])
            self.history['learning_rates'].append(self.optimizer.param_groups[0]['lr'])
            
            # Print epoch summary
            epoch_time = time.time() - epoch_start
            print(f"\n  Results:")
            print(f"    Train | Loss: {train_metrics['loss']:.4f} | "
                  f"Dice: {train_metrics['dice']:.4f} | "
                  f"Prec: {train_metrics['precision']:.4f} | "
                  f"Recall: {train_metrics['recall']:.4f}")
            print(f"    Val   | Loss: {val_metrics['loss']:.4f} | "
                  f"Dice: {val_metrics['dice']:.4f} | "
                  f"Prec: {val_metrics['precision']:.4f} | "
                  f"Recall: {val_metrics['recall']:.4f}")
            print(f"    Time: {epoch_time:.1f}s")
            
            # Check for improvement
            is_best = val_metrics['dice'] > self.best_val_dice
            if is_best:
                self.best_val_dice = val_metrics['dice']
                self.epochs_without_improvement = 0
                print(f"    ★ New best validation Dice: {self.best_val_dice:.4f}")
            else:
                self.epochs_without_improvement += 1
            
            # Save checkpoint
            self.save_checkpoint(epoch, is_best)
            
            # Early stopping
            if self.epochs_without_improvement >= self.args.patience:
                print(f"\n  Early stopping after {self.args.patience} epochs without improvement")
                break
        
        # Training complete
        total_time = time.time() - start_time
        print("\n" + "=" * 80)
        print("TRAINING COMPLETE")
        print("=" * 80)
        print(f"Total time: {total_time / 60:.1f} minutes")
        print(f"Best validation Dice: {self.best_val_dice:.4f}")
        print(f"Checkpoints saved to: {self.output_dir}")
        
        # Save training history
        history_file = self.output_dir / 'training_history.json'
        with open(history_file, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved to: {history_file}")
        
        return self.history


# ============================================================================
# Main
# ============================================================================

def get_default_paths():
    """Get default data paths based on platform."""
    if platform.system() == "Linux":
        return {
            'preprocessed': "/mnt/c/Users/Kartheek Budime/OneDrive/Desktop/COCA_preprocessed/preprocessed",
            'ground_truth': "/mnt/c/Users/Kartheek Budime/OneDrive/Desktop/COCA_ground_truth",
            'output': "/mnt/c/Users/Kartheek Budime/OneDrive/Desktop/COCA_model",
        }
    else:
        return {
            'preprocessed': r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_preprocessed\preprocessed",
            'ground_truth': r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_ground_truth",
            'output': r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_model",
        }


def main():
    defaults = get_default_paths()
    
    parser = argparse.ArgumentParser(
        description='Train Lightweight 3D U-Net for Heart Segmentation'
    )
    
    # Data paths
    parser.add_argument('--preprocessed_dir', type=str, default=defaults['preprocessed'],
                        help='Directory with preprocessed .npy scans')
    parser.add_argument('--ground_truth_dir', type=str, default=defaults['ground_truth'],
                        help='Directory with ground truth .npy masks')
    parser.add_argument('--output_dir', type=str, default=defaults['output'],
                        help='Directory to save checkpoints and logs')
    
    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=2,
                        help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='Initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay for AdamW')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience (epochs)')
    
    # Model
    parser.add_argument('--base_channels', type=int, default=16,
                        help='Base feature channels (16 -> 32 -> 64 -> 128)')
    
    # Data
    parser.add_argument('--patch_size', type=int, nargs=3, default=[64, 128, 128],
                        help='3D patch size (D H W)')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='DataLoader workers')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Limit number of samples (for debugging)')
    
    # Device
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: cuda, cpu, or auto')
    parser.add_argument('--use_amp', action='store_true', default=True,
                        help='Use automatic mixed precision (GPU only)')
    
    # Checkpointing
    parser.add_argument('--save_every', type=int, default=10,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Auto-detect device
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Convert patch_size to tuple
    args.patch_size = tuple(args.patch_size)
    
    # Print configuration
    print("=" * 80)
    print("COCA HEART SEGMENTATION - MODEL TRAINING")
    print("=" * 80)
    print(f"Platform: {platform.system()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()
    
    # Create data loaders
    print("Loading dataset...")
    train_loader, val_loader, test_loader = create_dataloaders(
        preprocessed_dir=args.preprocessed_dir,
        ground_truth_dir=args.ground_truth_dir,
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
    )
    
    print(f"\nDataset splits:")
    print(f"  Train: {len(train_loader.dataset)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_loader.dataset)} samples, {len(val_loader)} batches")
    print(f"  Test:  {len(test_loader.dataset)} samples, {len(test_loader)} batches")
    
    if len(train_loader.dataset) == 0:
        print("\nERROR: No training samples found! Check data paths.")
        sys.exit(1)
    
    # Create trainer and run training
    trainer = Trainer(args)
    
    # Resume from checkpoint if specified
    if args.resume and os.path.exists(args.resume):
        print(f"\nResuming from: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=args.device)
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        trainer.best_val_dice = checkpoint.get('best_val_dice', 0.0)
        print(f"Resumed from epoch {checkpoint['epoch']+1} (best Dice={trainer.best_val_dice:.4f})")
    
    # Train
    history = trainer.train(train_loader, val_loader)
    
    # Final test evaluation
    print("\n" + "=" * 80)
    print("FINAL TEST EVALUATION")
    print("=" * 80)
    
    # Load best model for test
    best_model_path = Path(args.output_dir) / 'best_model.pth'
    if best_model_path.exists():
        checkpoint = torch.load(best_model_path, map_location=args.device)
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded best model (epoch {checkpoint['epoch']+1})")
    
    test_metrics = trainer.validate(test_loader)
    print(f"Test Results:")
    print(f"  Loss:      {test_metrics['loss']:.4f}")
    print(f"  Dice:      {test_metrics['dice']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    
    # Save final results
    results = {
        'best_val_dice': trainer.best_val_dice,
        'test_metrics': test_metrics,
        'total_parameters': count_parameters(trainer.model),
        'config': vars(args),
    }
    results_file = Path(args.output_dir) / 'training_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()
