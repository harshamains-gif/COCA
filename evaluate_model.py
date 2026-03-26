"""
Evaluate Trained 3D U-Net for Whole-Heart Segmentation
COCA Dataset - Heart Segmentation Model

Performs:
- Sliding window inference on full 3D volumes
- Dice, Hausdorff Distance (95th), Precision, Recall metrics
- Saves predicted masks and evaluation report

Usage:
    python evaluate_model.py
    python evaluate_model.py --checkpoint path/to/best_model.pth --device cuda
"""

import os
import sys
import json
import time
import argparse
import platform
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List

import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

# Import model from train script
from train_model import LightweightUNet3D, count_parameters
from coca_dataset import COCAHeartDataset


# ============================================================================
# Sliding Window Inference
# ============================================================================

def sliding_window_inference(
    model: torch.nn.Module,
    volume: np.ndarray,
    patch_size: Tuple[int, int, int] = (64, 128, 128),
    stride: Tuple[int, int, int] = (32, 64, 64),
    device: torch.device = torch.device('cpu'),
    use_amp: bool = False,
) -> np.ndarray:
    """
    Perform sliding window inference on a full 3D volume.
    
    Uses overlapping patches with averaging in overlap regions for smooth predictions.
    
    Args:
        model: Trained U-Net model
        volume: Input volume [D, H, W], float32, range [0, 1]
        patch_size: Patch size (D, H, W)
        stride: Stride between patches (D, H, W)
        device: Torch device
        use_amp: Use automatic mixed precision
        
    Returns:
        Predicted segmentation mask [D, H, W], float32
    """
    model.eval()
    
    d, h, w = volume.shape
    pd, ph, pw = patch_size
    sd, sh, sw = stride
    
    # Pad volume if smaller than patch size
    pad_d = max(pd - d, 0)
    pad_h = max(ph - h, 0)
    pad_w = max(pw - w, 0)
    
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        volume = np.pad(volume, [
            (0, pad_d), (0, pad_h), (0, pad_w)
        ], mode='constant', constant_values=0)
    
    padded_d, padded_h, padded_w = volume.shape
    
    # Output accumulation arrays
    prediction = np.zeros((padded_d, padded_h, padded_w), dtype=np.float32)
    count_map = np.zeros((padded_d, padded_h, padded_w), dtype=np.float32)
    
    # Create Gaussian importance weighting for smooth blending
    importance = _gaussian_importance_map(patch_size)
    
    # Generate patch positions
    d_starts = list(range(0, max(padded_d - pd, 0) + 1, sd))
    h_starts = list(range(0, max(padded_h - ph, 0) + 1, sh))
    w_starts = list(range(0, max(padded_w - pw, 0) + 1, sw))
    
    # Ensure last patch covers the end
    if d_starts[-1] + pd < padded_d:
        d_starts.append(padded_d - pd)
    if h_starts[-1] + ph < padded_h:
        h_starts.append(padded_h - ph)
    if w_starts[-1] + pw < padded_w:
        w_starts.append(padded_w - pw)
    
    total_patches = len(d_starts) * len(h_starts) * len(w_starts)
    patch_count = 0
    
    with torch.no_grad():
        for di in d_starts:
            for hi in h_starts:
                for wi in w_starts:
                    # Extract patch
                    patch = volume[di:di+pd, hi:hi+ph, wi:wi+pw]
                    
                    # To tensor [1, 1, D, H, W]
                    patch_tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)
                    
                    # Predict
                    if use_amp and device.type == 'cuda':
                        with torch.cuda.amp.autocast():
                            pred = model(patch_tensor)
                    else:
                        pred = model(patch_tensor)
                    
                    pred_np = pred.squeeze().cpu().numpy()
                    
                    # Accumulate with importance weighting
                    prediction[di:di+pd, hi:hi+ph, wi:wi+pw] += pred_np * importance
                    count_map[di:di+pd, hi:hi+ph, wi:wi+pw] += importance
                    
                    patch_count += 1
    
    # Average overlapping predictions
    prediction = prediction / np.maximum(count_map, 1e-8)
    
    # Remove padding
    prediction = prediction[:d, :h, :w]
    
    return prediction


def _gaussian_importance_map(patch_size: Tuple[int, int, int], sigma_scale: float = 0.125) -> np.ndarray:
    """Create Gaussian importance map for smooth patch blending."""
    importance = np.ones(patch_size, dtype=np.float32)
    
    for dim in range(3):
        shape = [1] * 3
        shape[dim] = patch_size[dim]
        center = patch_size[dim] / 2.0
        sigma = patch_size[dim] * sigma_scale
        
        coords = np.arange(patch_size[dim]).reshape(shape)
        gaussian = np.exp(-0.5 * ((coords - center) / sigma) ** 2)
        importance *= gaussian
    
    # Normalize
    importance = importance / importance.max()
    importance = np.clip(importance, 0.01, 1.0)
    
    return importance


# ============================================================================
# Metrics
# ============================================================================

def compute_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute Dice coefficient."""
    intersection = np.sum(pred * target)
    union = np.sum(pred) + np.sum(target)
    
    if union == 0:
        return 1.0
    
    return float(2.0 * intersection / union)


def compute_hausdorff_95(pred: np.ndarray, target: np.ndarray, voxel_spacing: Tuple = (2.5, 1.5, 1.5)) -> float:
    """
    Compute 95th percentile Hausdorff distance.
    
    Args:
        pred: Binary prediction [D, H, W]
        target: Binary ground truth [D, H, W]
        voxel_spacing: Voxel dimensions in mm (D, H, W)
        
    Returns:
        HD95 in mm
    """
    if np.sum(pred) == 0 and np.sum(target) == 0:
        return 0.0
    if np.sum(pred) == 0 or np.sum(target) == 0:
        return float('inf')
    
    # Surface points
    pred_border = pred.astype(bool) ^ distance_transform_edt(pred.astype(bool), sampling=voxel_spacing) <= np.min(voxel_spacing)
    target_border = target.astype(bool) ^ distance_transform_edt(target.astype(bool), sampling=voxel_spacing) <= np.min(voxel_spacing)
    
    # Distance transforms
    dt_pred = distance_transform_edt(~pred.astype(bool), sampling=voxel_spacing)
    dt_target = distance_transform_edt(~target.astype(bool), sampling=voxel_spacing)
    
    # Distances from pred surface to target, and vice versa
    d_pred_to_target = dt_target[pred.astype(bool)]
    d_target_to_pred = dt_pred[target.astype(bool)]
    
    if len(d_pred_to_target) == 0 or len(d_target_to_pred) == 0:
        return float('inf')
    
    all_distances = np.concatenate([d_pred_to_target, d_target_to_pred])
    hd95 = np.percentile(all_distances, 95)
    
    return float(hd95)


def compute_precision_recall(pred: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    """Compute precision and recall."""
    tp = np.sum(pred * target)
    fp = np.sum(pred * (1 - target))
    fn = np.sum((1 - pred) * target)
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    
    return float(precision), float(recall)


def compute_volume_stats(pred: np.ndarray, target: np.ndarray, voxel_volume_mm3: float = 5.625) -> Dict:
    """
    Compute volume statistics.
    
    Args:
        pred: Binary prediction
        target: Binary ground truth
        voxel_volume_mm3: Volume of one voxel in mm³ (1.5 * 1.5 * 2.5 = 5.625)
    """
    pred_vol = np.sum(pred) * voxel_volume_mm3 / 1000.0  # Convert to cm³
    target_vol = np.sum(target) * voxel_volume_mm3 / 1000.0
    vol_diff = abs(pred_vol - target_vol)
    vol_ratio = pred_vol / max(target_vol, 1e-8)
    
    return {
        'predicted_volume_cm3': float(round(pred_vol, 2)),
        'target_volume_cm3': float(round(target_vol, 2)),
        'volume_difference_cm3': float(round(vol_diff, 2)),
        'volume_ratio': float(round(vol_ratio, 3)),
    }


# ============================================================================
# Evaluation Pipeline
# ============================================================================

class Evaluator:
    """Evaluate trained model on test set."""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_dir = self.output_dir / 'predictions'
        self.predictions_dir.mkdir(exist_ok=True)
        
        # Load model
        self.model = LightweightUNet3D(
            in_channels=1, out_channels=1, base_channels=args.base_channels
        ).to(self.device)
        
        # Load checkpoint
        checkpoint = torch.load(args.checkpoint, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        epoch = checkpoint.get('epoch', 'unknown')
        best_dice = checkpoint.get('best_val_dice', 'unknown')
        print(f"Loaded model from epoch {epoch} (val Dice: {best_dice})")
        print(f"Parameters: {count_parameters(self.model):,}")
    
    def evaluate(self, dataset: COCAHeartDataset) -> Dict:
        """
        Evaluate model on entire dataset using sliding window inference.
        
        Args:
            dataset: Test dataset
            
        Returns:
            Evaluation results dictionary
        """
        results = {
            'num_samples': len(dataset),
            'patch_size': list(self.args.patch_size),
            'stride': list(self.args.stride),
            'per_sample': [],
            'summary': {},
        }
        
        all_dice = []
        all_hd95 = []
        all_precision = []
        all_recall = []
        total_inference_time = 0
        
        print(f"\nEvaluating {len(dataset)} volumes...")
        print(f"Patch size: {self.args.patch_size}, Stride: {self.args.stride}")
        print()
        
        for idx in range(len(dataset)):
            scan, mask, name = dataset.get_full_volume(idx)
            
            print(f"  [{idx+1}/{len(dataset)}] {name}")
            print(f"    Shape: {scan.shape}")
            
            # Sliding window inference
            start_time = time.time()
            pred_prob = sliding_window_inference(
                model=self.model,
                volume=scan,
                patch_size=tuple(self.args.patch_size),
                stride=tuple(self.args.stride),
                device=self.device,
                use_amp=self.args.use_amp,
            )
            inference_time = time.time() - start_time
            total_inference_time += inference_time
            
            # Binarize prediction
            pred_binary = (pred_prob > 0.5).astype(np.float32)
            
            # Compute metrics
            dice = compute_dice(pred_binary, mask)
            precision, recall = compute_precision_recall(pred_binary, mask)
            
            try:
                hd95 = compute_hausdorff_95(pred_binary, mask)
            except Exception:
                hd95 = float('nan')
            
            vol_stats = compute_volume_stats(pred_binary, mask)
            
            all_dice.append(dice)
            all_hd95.append(hd95)
            all_precision.append(precision)
            all_recall.append(recall)
            
            print(f"    Dice: {dice:.4f} | HD95: {hd95:.2f}mm | "
                  f"Prec: {precision:.4f} | Recall: {recall:.4f} | "
                  f"Time: {inference_time:.1f}s")
            
            # Save prediction
            if self.args.save_predictions:
                pred_file = self.predictions_dir / f'pred_{name}'
                np.save(pred_file, pred_binary.astype(np.uint8))
            
            # Record per-sample results
            results['per_sample'].append({
                'name': name,
                'shape': list(scan.shape),
                'dice': round(dice, 4),
                'hd95_mm': round(hd95, 2) if not np.isnan(hd95) else None,
                'precision': round(precision, 4),
                'recall': round(recall, 4),
                'inference_time_s': round(inference_time, 2),
                **vol_stats,
            })
        
        # Summary statistics
        valid_hd95 = [h for h in all_hd95 if not np.isnan(h) and not np.isinf(h)]
        
        results['summary'] = {
            'mean_dice': round(float(np.mean(all_dice)), 4),
            'std_dice': round(float(np.std(all_dice)), 4),
            'median_dice': round(float(np.median(all_dice)), 4),
            'min_dice': round(float(np.min(all_dice)), 4),
            'max_dice': round(float(np.max(all_dice)), 4),
            'mean_hd95_mm': round(float(np.mean(valid_hd95)), 2) if valid_hd95 else None,
            'mean_precision': round(float(np.mean(all_precision)), 4),
            'mean_recall': round(float(np.mean(all_recall)), 4),
            'total_inference_time_s': round(total_inference_time, 2),
            'avg_inference_time_s': round(total_inference_time / max(len(dataset), 1), 2),
        }
        
        return results


# ============================================================================
# Main
# ============================================================================

def main():
    if platform.system() == "Linux":
        default_pp = "/mnt/c/Users/Kartheek Budime/OneDrive/Desktop/COCA_preprocessed/preprocessed"
        default_gt = "/mnt/c/Users/Kartheek Budime/OneDrive/Desktop/COCA_ground_truth"
        default_model = "/mnt/c/Users/Kartheek Budime/OneDrive/Desktop/COCA_model"
    else:
        default_pp = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_preprocessed\preprocessed"
        default_gt = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_ground_truth"
        default_model = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_model"
    
    parser = argparse.ArgumentParser(
        description='Evaluate Trained 3D U-Net for Heart Segmentation'
    )
    
    parser.add_argument('--preprocessed_dir', type=str, default=default_pp)
    parser.add_argument('--ground_truth_dir', type=str, default=default_gt)
    parser.add_argument('--checkpoint', type=str,
                        default=os.path.join(default_model, 'best_model.pth'),
                        help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str,
                        default=os.path.join(default_model, 'evaluation'),
                        help='Directory for evaluation results')
    
    parser.add_argument('--base_channels', type=int, default=16)
    parser.add_argument('--patch_size', type=int, nargs=3, default=[64, 128, 128])
    parser.add_argument('--stride', type=int, nargs=3, default=[32, 64, 64])
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--use_amp', action='store_true', default=True)
    parser.add_argument('--save_predictions', action='store_true', default=True)
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'],
                        help='Which split to evaluate on')
    
    args = parser.parse_args()
    
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    args.patch_size = tuple(args.patch_size)
    args.stride = tuple(args.stride)
    
    print("=" * 80)
    print("COCA HEART SEGMENTATION - MODEL EVALUATION")
    print("=" * 80)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Split: {args.split}")
    print(f"Device: {args.device}")
    print()
    
    if not os.path.exists(args.checkpoint):
        print(f"ERROR: Checkpoint not found: {args.checkpoint}")
        print("Train the model first: python train_model.py")
        sys.exit(1)
    
    # Load dataset
    dataset = COCAHeartDataset(
        args.preprocessed_dir,
        args.ground_truth_dir,
        split=args.split,
        patch_size=args.patch_size,
        augment=False,
    )
    
    if len(dataset) == 0:
        print("ERROR: No samples in test set!")
        sys.exit(1)
    
    # Evaluate
    evaluator = Evaluator(args)
    results = evaluator.evaluate(dataset)
    
    # Print summary
    summary = results['summary']
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)
    print(f"Samples evaluated: {results['num_samples']}")
    print(f"Mean Dice:         {summary['mean_dice']:.4f} ± {summary['std_dice']:.4f}")
    print(f"Median Dice:       {summary['median_dice']:.4f}")
    print(f"Range:             [{summary['min_dice']:.4f}, {summary['max_dice']:.4f}]")
    if summary['mean_hd95_mm'] is not None:
        print(f"Mean HD95:         {summary['mean_hd95_mm']:.2f} mm")
    print(f"Mean Precision:    {summary['mean_precision']:.4f}")
    print(f"Mean Recall:       {summary['mean_recall']:.4f}")
    print(f"Avg Inference:     {summary['avg_inference_time_s']:.2f}s per volume")
    
    # Save results
    results_file = Path(args.output_dir) / 'evaluation_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to: {results_file}")
    
    # Target assessment
    target_dice = 0.85
    if summary['mean_dice'] >= target_dice:
        print(f"\n✓ TARGET ACHIEVED: Mean Dice {summary['mean_dice']:.4f} >= {target_dice}")
    else:
        print(f"\n✗ Target not yet reached: Mean Dice {summary['mean_dice']:.4f} < {target_dice}")
        print("  Consider: more training epochs, larger dataset, or hyperparameter tuning")
    
    print("=" * 80)


if __name__ == "__main__":
    main()
