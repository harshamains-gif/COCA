"""
COCA Heart Segmentation Dataset
PyTorch Dataset class for loading preprocessed CT volumes and ground truth masks.

Handles:
- Auto-discovery of paired scan/mask files
- Train/val/test splitting
- Random 3D patch extraction (training) / center cropping (val/test)
- On-the-fly data augmentation
- Padding for volumes smaller than patch size
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Tuple, List, Optional, Dict
import json
import re


class COCAHeartDataset(Dataset):
    """
    PyTorch Dataset for COCA whole-heart segmentation.
    
    Pairs preprocessed CT scans with TotalSegmentator ground truth masks.
    Uses patch-based training to handle varying volume sizes.
    """
    
    def __init__(self,
                 preprocessed_dir: str,
                 ground_truth_dir: str,
                 split: str = 'train',
                 patch_size: Tuple[int, int, int] = (64, 128, 128),
                 augment: bool = True,
                 train_ratio: float = 0.70,
                 val_ratio: float = 0.15,
                 test_ratio: float = 0.15,
                 random_seed: int = 42,
                 max_samples: int = None):
        """
        Initialize dataset.
        
        Args:
            preprocessed_dir: Directory with preprocessed .npy scan files
            ground_truth_dir: Directory with ground truth .npy mask files
            split: 'train', 'val', or 'test'
            patch_size: (D, H, W) size of random patches to extract
            augment: Whether to apply data augmentation (only for training)
            train_ratio: Fraction of data for training
            val_ratio: Fraction of data for validation
            test_ratio: Fraction of data for testing
            random_seed: Seed for reproducible splits
            max_samples: Limit total number of samples (for debugging)
        """
        super().__init__()
        
        self.preprocessed_dir = Path(preprocessed_dir)
        self.ground_truth_dir = Path(ground_truth_dir)
        self.split = split
        self.patch_size = patch_size
        self.augment = augment and (split == 'train')
        
        # Discover paired files
        self.pairs = self._discover_pairs()
        
        if max_samples is not None:
            self.pairs = self.pairs[:max_samples]
        
        # Split data
        self.pairs = self._get_split(
            self.pairs, split, train_ratio, val_ratio, test_ratio, random_seed
        )
        
        print(f"[{split.upper()}] Loaded {len(self.pairs)} paired scan/mask volumes")
        if len(self.pairs) > 0:
            # Load one sample to show shape info
            sample_scan = np.load(self.pairs[0]['scan'], mmap_mode='r')
            print(f"  Example volume shape: {sample_scan.shape}")
            print(f"  Patch size: {self.patch_size}")
            print(f"  Augmentation: {self.augment}")
    
    def _discover_pairs(self) -> List[Dict[str, str]]:
        """
        Auto-discover paired scan and mask files.
        
        Ground truth files follow the pattern: gt_<scan_filename>.npy
        Preprocessed scan files follow: <scan_filename>.npy
        """
        pairs = []
        
        # Get all ground truth files
        gt_files = sorted(self.ground_truth_dir.glob("gt_*.npy"))
        
        for gt_file in gt_files:
            # Extract scan name from gt filename
            # gt_scan_0000_Pro_Gated_CS_3.0_I30f_3_70%.npy -> scan_0000_Pro_Gated_CS_3.0_I30f_3_70%.npy
            scan_name = gt_file.name[3:]  # Remove 'gt_' prefix
            scan_file = self.preprocessed_dir / scan_name
            
            if scan_file.exists():
                # Verify the ground truth file is not empty (skip 128-byte stubs)
                if gt_file.stat().st_size > 256:
                    pairs.append({
                        'scan': str(scan_file),
                        'mask': str(gt_file),
                        'name': scan_name
                    })
            else:
                print(f"  Warning: No matching scan for {gt_file.name}")
        
        print(f"Discovered {len(pairs)} paired scan/mask files")
        return pairs
    
    def _get_split(self, pairs, split, train_ratio, val_ratio, test_ratio, seed):
        """Split pairs into train/val/test sets."""
        n = len(pairs)
        rng = np.random.RandomState(seed)
        indices = rng.permutation(n)
        
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        if split == 'train':
            selected = indices[:n_train]
        elif split == 'val':
            selected = indices[n_train:n_train + n_val]
        else:  # test
            selected = indices[n_train + n_val:]
        
        return [pairs[i] for i in selected]
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def _pad_volume(self, volume: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
        """Pad volume to at least target_shape with zeros."""
        pad_widths = []
        for vs, ts in zip(volume.shape, target_shape):
            if vs < ts:
                pad_before = (ts - vs) // 2
                pad_after = ts - vs - pad_before
                pad_widths.append((pad_before, pad_after))
            else:
                pad_widths.append((0, 0))
        
        if any(p[0] > 0 or p[1] > 0 for p in pad_widths):
            volume = np.pad(volume, pad_widths, mode='constant', constant_values=0)
        
        return volume
    
    def _random_crop(self, scan: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract a random patch from scan and mask."""
        d, h, w = scan.shape
        pd, ph, pw = self.patch_size
        
        # Random start indices
        sd = np.random.randint(0, max(d - pd, 0) + 1)
        sh = np.random.randint(0, max(h - ph, 0) + 1)
        sw = np.random.randint(0, max(w - pw, 0) + 1)
        
        scan_patch = scan[sd:sd+pd, sh:sh+ph, sw:sw+pw]
        mask_patch = mask[sd:sd+pd, sh:sh+ph, sw:sw+pw]
        
        return scan_patch, mask_patch
    
    def _center_crop(self, scan: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract center patch from scan and mask."""
        d, h, w = scan.shape
        pd, ph, pw = self.patch_size
        
        sd = max((d - pd) // 2, 0)
        sh = max((h - ph) // 2, 0)
        sw = max((w - pw) // 2, 0)
        
        scan_patch = scan[sd:sd+pd, sh:sh+ph, sw:sw+pw]
        mask_patch = mask[sd:sd+pd, sh:sh+ph, sw:sw+pw]
        
        return scan_patch, mask_patch
    
    def _augment(self, scan: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply on-the-fly augmentation.
        
        Augmentations applied:
        - Random horizontal flip (50%)
        - Random vertical flip (50%)
        - Random depth flip (50%)
        - Random intensity scaling (50%, ±10%)
        - Random Gaussian noise (50%, sigma=0.02)
        """
        # Random flips along each axis
        if np.random.random() > 0.5:
            scan = np.flip(scan, axis=2).copy()
            mask = np.flip(mask, axis=2).copy()
        
        if np.random.random() > 0.5:
            scan = np.flip(scan, axis=1).copy()
            mask = np.flip(mask, axis=1).copy()
        
        if np.random.random() > 0.5:
            scan = np.flip(scan, axis=0).copy()
            mask = np.flip(mask, axis=0).copy()
        
        # Random intensity scaling
        if np.random.random() > 0.5:
            scale = np.random.uniform(0.9, 1.1)
            scan = scan * scale
        
        # Random Gaussian noise
        if np.random.random() > 0.5:
            noise = np.random.normal(0, 0.02, scan.shape).astype(np.float32)
            scan = scan + noise
        
        # Random brightness shift
        if np.random.random() > 0.5:
            shift = np.random.uniform(-0.05, 0.05)
            scan = scan + shift
        
        # Clip to valid range
        scan = np.clip(scan, 0, 1)
        
        return scan, mask
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a training sample.
        
        Returns:
            Tuple of (scan_tensor, mask_tensor) with shapes [1, D, H, W]
        """
        pair = self.pairs[idx]
        
        # Load volumes
        scan = np.load(pair['scan']).astype(np.float32)
        mask = np.load(pair['mask']).astype(np.float32)
        
        # Ensure mask is binary
        mask = (mask > 0.5).astype(np.float32)
        
        # Pad if necessary
        scan = self._pad_volume(scan, self.patch_size)
        mask = self._pad_volume(mask, self.patch_size)
        
        # Extract patch
        if self.split == 'train':
            scan, mask = self._random_crop(scan, mask)
        else:
            scan, mask = self._center_crop(scan, mask)
        
        # Augmentation (training only)
        if self.augment:
            scan, mask = self._augment(scan, mask)
        
        # Convert to tensors with channel dimension [1, D, H, W]
        scan_tensor = torch.from_numpy(scan).unsqueeze(0)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0)
        
        return scan_tensor, mask_tensor
    
    def get_full_volume(self, idx: int) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Get full volume without patching (for evaluation/inference).
        
        Returns:
            Tuple of (scan_array, mask_array, name)
        """
        pair = self.pairs[idx]
        scan = np.load(pair['scan']).astype(np.float32)
        mask = np.load(pair['mask']).astype(np.float32)
        mask = (mask > 0.5).astype(np.float32)
        return scan, mask, pair['name']


def create_dataloaders(
    preprocessed_dir: str,
    ground_truth_dir: str,
    batch_size: int = 2,
    patch_size: Tuple[int, int, int] = (64, 128, 128),
    num_workers: int = 2,
    max_samples: int = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train/val/test DataLoaders.
    
    Args:
        preprocessed_dir: Directory with preprocessed scans
        ground_truth_dir: Directory with ground truth masks
        batch_size: Batch size
        patch_size: 3D patch size (D, H, W)
        num_workers: Number of data loading workers
        max_samples: Limit samples for debugging
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_ds = COCAHeartDataset(
        preprocessed_dir, ground_truth_dir,
        split='train', patch_size=patch_size, augment=True,
        max_samples=max_samples
    )
    val_ds = COCAHeartDataset(
        preprocessed_dir, ground_truth_dir,
        split='val', patch_size=patch_size, augment=False,
        max_samples=max_samples
    )
    test_ds = COCAHeartDataset(
        preprocessed_dir, ground_truth_dir,
        split='test', patch_size=patch_size, augment=False,
        max_samples=max_samples
    )
    
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=1, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    """Quick test of dataset loading."""
    import platform
    
    if platform.system() == "Linux":
        PREPROCESSED_DIR = "/mnt/c/Users/Kartheek Budime/OneDrive/Desktop/COCA_preprocessed/preprocessed"
        GT_DIR = "/mnt/c/Users/Kartheek Budime/OneDrive/Desktop/COCA_ground_truth"
    else:
        PREPROCESSED_DIR = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_preprocessed\preprocessed"
        GT_DIR = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_ground_truth"
    
    print("=" * 80)
    print("COCA HEART DATASET - TEST")
    print("=" * 80)
    
    # Create dataset
    train_ds = COCAHeartDataset(
        PREPROCESSED_DIR, GT_DIR,
        split='train', patch_size=(64, 128, 128), augment=True
    )
    
    if len(train_ds) > 0:
        # Test loading a sample
        scan, mask = train_ds[0]
        print(f"\nSample shapes:")
        print(f"  Scan: {scan.shape} (dtype={scan.dtype}, range=[{scan.min():.3f}, {scan.max():.3f}])")
        print(f"  Mask: {mask.shape} (dtype={mask.dtype}, unique={mask.unique().tolist()})")
        print(f"  Foreground ratio: {mask.mean():.4f}")
    
    # Test DataLoaders
    print("\nCreating DataLoaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        PREPROCESSED_DIR, GT_DIR,
        batch_size=2, num_workers=0
    )
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    print("\n✓ Dataset test passed!")
