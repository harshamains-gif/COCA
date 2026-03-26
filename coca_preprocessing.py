"""
COCA Dataset Preprocessing Pipeline
Google Summer of Code 2026 - PrediCT Project
Common Task: Dataset Preprocessing for Cardiac CT Segmentation

This script implements:
1. HU windowing for cardiac CT
2. Data augmentation suitable for segmentation tasks
3. Stratified train/val/test split
4. Sampling strategy for class imbalance
5. Efficient data loader optimized for segmentation
"""

import os
import numpy as np
import pydicom
import SimpleITK as sitk
from pathlib import Path
import json
from typing import Tuple, List, Dict, Optional
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings('ignore')


class COCAPreprocessor:
    """
    Preprocessor for COCA (Coronary Calcium and Chest CT) dataset.
    Optimized for cardiac segmentation tasks.
    """
    
    def __init__(self, 
                 dataset_path: str,
                 output_path: str,
                 cardiac_window: Tuple[int, int] = (-150, 350),
                 target_spacing: Tuple[float, float, float] = (1.5, 1.5, 2.5),
                 target_size: Optional[Tuple[int, int, int]] = None):
        """
        Initialize the COCA preprocessor.
        
        Args:
            dataset_path: Path to COCA dataset root
            output_path: Path to save preprocessed data
            cardiac_window: HU window (min, max) for cardiac CT visualization
                          Default (-150, 350) emphasizes cardiac structures
            target_spacing: Target voxel spacing in mm (x, y, z)
            target_size: Optional target volume size for resampling
        """
        self.dataset_path = Path(dataset_path)
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        # HU windowing parameters for cardiac CT
        self.cardiac_window = cardiac_window
        self.cardiac_center = (cardiac_window[0] + cardiac_window[1]) / 2
        self.cardiac_width = cardiac_window[1] - cardiac_window[0]
        
        self.target_spacing = target_spacing
        self.target_size = target_size
        
        # For stratification - we'll use calcium score categories
        self.calcium_categories = {
            0: "zero",           # 0 (no calcium)
            1: "minimal",        # 1-99
            2: "moderate",       # 100-399
            3: "severe"          # ≥400
        }
        
    def load_dicom_series(self, series_path: str) -> Tuple[sitk.Image, Dict]:
        """
        Load a DICOM series and extract metadata.
        
        Uses manual file discovery instead of GetGDCMSeriesFileNames to handle
        directory names containing special characters like '%'.
        
        Args:
            series_path: Path to directory containing DICOM files
            
        Returns:
            Tuple of (SimpleITK image, metadata dictionary)
        """
        # Manually find DICOM files to avoid glob issues with special characters
        # (e.g., '%' in directory names like '70%' breaks GetGDCMSeriesFileNames)
        dicom_names = []
        for f in os.listdir(series_path):
            full_path = os.path.join(series_path, f)
            if os.path.isfile(full_path) and f.lower().endswith('.dcm'):
                dicom_names.append(full_path)
        
        if not dicom_names:
            # Also try files without .dcm extension (some DICOM files have no extension)
            for f in os.listdir(series_path):
                full_path = os.path.join(series_path, f)
                if os.path.isfile(full_path):
                    try:
                        pydicom.dcmread(full_path, stop_before_pixels=True)
                        dicom_names.append(full_path)
                    except Exception:
                        continue
        
        if not dicom_names:
            raise ValueError(f"No DICOM files found in {series_path}")
        
        # Sort by Instance Number for correct slice ordering
        def get_instance_number(filepath):
            try:
                ds = pydicom.dcmread(filepath, stop_before_pixels=True)
                return int(getattr(ds, 'InstanceNumber', 0))
            except Exception:
                return 0
        
        dicom_names.sort(key=get_instance_number)
        
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(dicom_names)
        image = reader.Execute()
        
        # Extract metadata from first slice
        ds = pydicom.dcmread(dicom_names[0])
        metadata = {
            'patient_id': getattr(ds, 'PatientID', 'Unknown'),
            'study_date': getattr(ds, 'StudyDate', 'Unknown'),
            'slice_thickness': getattr(ds, 'SliceThickness', None),
            'pixel_spacing': getattr(ds, 'PixelSpacing', None),
            'series_description': getattr(ds, 'SeriesDescription', 'Unknown'),
            'num_slices': len(dicom_names)
        }
        
        return image, metadata
    
    def apply_hu_windowing(self, image: sitk.Image) -> sitk.Image:
        """
        Apply HU windowing for cardiac CT.
        
        This emphasizes cardiac structures while suppressing irrelevant tissue.
        Standard cardiac window: center ~100 HU, width 500 HU (-150 to 350 HU)
        
        Args:
            image: Input CT image in HU
            
        Returns:
            Windowed and normalized image in range [0, 1]
        """
        # Convert to numpy for processing
        img_array = sitk.GetArrayFromImage(image)
        
        # Apply windowing
        hu_min, hu_max = self.cardiac_window
        img_windowed = np.clip(img_array, hu_min, hu_max)
        
        # Normalize to [0, 1]
        img_normalized = (img_windowed - hu_min) / (hu_max - hu_min)
        
        # Convert back to SimpleITK
        windowed_image = sitk.GetImageFromArray(img_normalized.astype(np.float32))
        windowed_image.CopyInformation(image)
        
        return windowed_image
    
    def resample_image(self, 
                       image: sitk.Image,
                       is_label: bool = False) -> sitk.Image:
        """
        Resample image to target spacing and optionally target size.
        
        Args:
            image: Input image
            is_label: Whether this is a label image (use nearest neighbor)
            
        Returns:
            Resampled image
        """
        original_spacing = image.GetSpacing()
        original_size = image.GetSize()
        
        # Calculate new size based on target spacing
        new_size = [
            int(np.round(original_size[i] * (original_spacing[i] / self.target_spacing[i])))
            for i in range(3)
        ]
        
        # Use target size if specified
        if self.target_size is not None:
            new_size = self.target_size
        
        # Set up resampler
        resampler = sitk.ResampleImageFilter()
        resampler.SetOutputSpacing(self.target_spacing)
        resampler.SetSize(new_size)
        resampler.SetOutputDirection(image.GetDirection())
        resampler.SetOutputOrigin(image.GetOrigin())
        resampler.SetTransform(sitk.Transform())
        resampler.SetDefaultPixelValue(0)
        
        # Use nearest neighbor for labels, linear for images
        if is_label:
            resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        else:
            resampler.SetInterpolator(sitk.sitkLinear)
        
        return resampler.Execute(image)
    
    def extract_calcium_score(self, xml_path: str) -> Tuple[float, int]:
        """
        Extract Agatston calcium score from XML annotation.
        
        Args:
            xml_path: Path to calcium annotation XML file
            
        Returns:
            Tuple of (agatston_score, category)
            Category: 0 (zero), 1 (minimal: 1-99), 2 (moderate: 100-399), 3 (severe: ≥400)
        """
        try:
            import xml.etree.ElementTree as ET
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # Extract Agatston score (structure depends on COCA XML format)
            # This is a placeholder - adjust based on actual XML structure
            score_elem = root.find('.//AgatstonScore')
            if score_elem is not None:
                score = float(score_elem.text)
            else:
                score = 0.0
            
            # Categorize score
            if score == 0:
                category = 0
            elif score < 100:
                category = 1
            elif score < 400:
                category = 2
            else:
                category = 3
                
            return score, category
            
        except Exception as e:
            print(f"Warning: Could not extract calcium score from {xml_path}: {e}")
            return 0.0, 0
    
    def augment_volume_3d(self, 
                          image: np.ndarray,
                          label: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Apply 3D data augmentation for cardiac CT.
        
        Augmentations:
        - Random rotation (small angles to preserve anatomy)
        - Random scaling
        - Random elastic deformation (subtle)
        - Random intensity adjustment
        - Random Gaussian noise
        
        Args:
            image: Input volume [D, H, W]
            label: Optional label volume [D, H, W]
            
        Returns:
            Tuple of (augmented image, augmented label)
        """
        # This is a simplified version - for production, use MONAI transforms
        
        # Random rotation (±10 degrees)
        if np.random.random() > 0.5:
            angle = np.random.uniform(-10, 10)
            # Apply rotation using SimpleITK or scipy
            pass  # Implementation details
        
        # Random scaling (0.9 to 1.1)
        if np.random.random() > 0.5:
            scale = np.random.uniform(0.9, 1.1)
            # Apply scaling
            pass
        
        # Random intensity adjustment (±10%)
        if np.random.random() > 0.5:
            intensity_scale = np.random.uniform(0.9, 1.1)
            image = image * intensity_scale
        
        # Random Gaussian noise (sigma=0.01)
        if np.random.random() > 0.5:
            noise = np.random.normal(0, 0.01, image.shape)
            image = image + noise
        
        # Clip to [0, 1] range
        image = np.clip(image, 0, 1)
        
        return image, label
    
    def preprocess_volume(self, 
                          dicom_path: str,
                          save_path: str,
                          apply_augmentation: bool = False) -> Dict:
        """
        Full preprocessing pipeline for a single volume.
        
        Args:
            dicom_path: Path to DICOM series directory
            save_path: Path to save preprocessed volume
            apply_augmentation: Whether to apply data augmentation
            
        Returns:
            Metadata dictionary
        """
        # Load DICOM
        image, metadata = self.load_dicom_series(dicom_path)
        
        # Apply HU windowing
        image = self.apply_hu_windowing(image)
        
        # Resample to target spacing
        image = self.resample_image(image, is_label=False)
        
        # Convert to numpy for potential augmentation
        img_array = sitk.GetArrayFromImage(image)
        
        if apply_augmentation:
            img_array, _ = self.augment_volume_3d(img_array)
        
        # Save preprocessed volume
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.save(save_path, img_array.astype(np.float32))
        
        # Add preprocessing info to metadata
        metadata['preprocessed_shape'] = img_array.shape
        metadata['window'] = self.cardiac_window
        metadata['spacing'] = self.target_spacing
        
        return metadata
    
    def create_stratified_splits(self, 
                                 metadata_list: List[Dict],
                                 train_ratio: float = 0.7,
                                 val_ratio: float = 0.15,
                                 test_ratio: float = 0.15,
                                 random_seed: int = 42) -> Dict[str, List[str]]:
        """
        Create stratified train/val/test splits based on calcium score categories.
        
        Args:
            metadata_list: List of metadata dictionaries with 'calcium_category'
            train_ratio: Proportion for training set
            val_ratio: Proportion for validation set
            test_ratio: Proportion for test set
            random_seed: Random seed for reproducibility
            
        Returns:
            Dictionary with 'train', 'val', 'test' keys containing patient IDs
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Split ratios must sum to 1.0"
        
        np.random.seed(random_seed)
        
        # Extract patient IDs and categories
        patient_ids = [m['patient_id'] for m in metadata_list]
        categories = [m.get('calcium_category', 0) for m in metadata_list]
        
        # Use stratified k-fold for splitting
        # First split: train vs (val+test)
        skf = StratifiedKFold(n_splits=int(1/test_ratio), shuffle=True, random_state=random_seed)
        train_idx, temp_idx = next(skf.split(patient_ids, categories))
        
        # Second split: val vs test
        temp_ids = [patient_ids[i] for i in temp_idx]
        temp_cats = [categories[i] for i in temp_idx]
        skf2 = StratifiedKFold(n_splits=2, shuffle=True, random_state=random_seed)
        val_idx, test_idx = next(skf2.split(temp_ids, temp_cats))
        
        splits = {
            'train': [patient_ids[i] for i in train_idx],
            'val': [temp_ids[i] for i in val_idx],
            'test': [temp_ids[i] for i in test_idx]
        }
        
        return splits


class COCADataLoader:
    """
    Efficient data loader for COCA dataset optimized for segmentation tasks.
    """
    
    def __init__(self,
                 data_dir: str,
                 split_file: str,
                 split: str = 'train',
                 batch_size: int = 2,
                 shuffle: bool = True,
                 augment: bool = True,
                 class_weights: Optional[Dict[int, float]] = None):
        """
        Initialize data loader.
        
        Args:
            data_dir: Directory containing preprocessed .npy files
            split_file: Path to JSON file containing train/val/test splits
            split: Which split to load ('train', 'val', or 'test')
            batch_size: Batch size
            shuffle: Whether to shuffle data
            augment: Whether to apply augmentation (only for training)
            class_weights: Optional weights for handling class imbalance
        """
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment and (split == 'train')
        self.class_weights = class_weights or {}
        
        # Load split information
        with open(split_file, 'r') as f:
            splits = json.load(f)
        self.patient_ids = splits[split]
        
        # Create file list
        self.file_list = []
        for patient_id in self.patient_ids:
            patient_files = list(self.data_dir.glob(f"{patient_id}*.npy"))
            self.file_list.extend(patient_files)
        
        self.num_samples = len(self.file_list)
        self.indices = np.arange(self.num_samples)
        
        if self.shuffle:
            np.random.shuffle(self.indices)
    
    def __len__(self) -> int:
        """Return number of batches."""
        return int(np.ceil(self.num_samples / self.batch_size))
    
    def __iter__(self):
        """Iterate over batches."""
        if self.shuffle:
            np.random.shuffle(self.indices)
        
        for i in range(0, self.num_samples, self.batch_size):
            batch_indices = self.indices[i:i + self.batch_size]
            batch_files = [self.file_list[idx] for idx in batch_indices]
            
            # Load batch
            batch_data = []
            for file_path in batch_files:
                data = np.load(file_path)
                
                # Apply augmentation if needed
                if self.augment:
                    # Apply augmentation (simplified)
                    pass
                
                batch_data.append(data)
            
            # Stack into batch [B, D, H, W]
            batch = np.stack(batch_data, axis=0)
            
            # Add channel dimension [B, 1, D, H, W]
            batch = np.expand_dims(batch, axis=1)
            
            yield batch
    
    def get_sample_weights(self, categories: List[int]) -> np.ndarray:
        """
        Calculate sample weights for handling class imbalance.
        
        Args:
            categories: List of calcium score categories for each sample
            
        Returns:
            Array of sample weights
        """
        category_counts = np.bincount(categories)
        total_samples = len(categories)
        
        # Calculate inverse frequency weights
        weights = np.zeros(len(categories))
        for i, cat in enumerate(categories):
            weights[i] = total_samples / (len(category_counts) * category_counts[cat])
        
        return weights


def generate_dataset_statistics(metadata_list: List[Dict], 
                                 splits: Dict[str, List[str]]) -> Dict:
    """
    Generate comprehensive dataset statistics.
    
    Args:
        metadata_list: List of all metadata dictionaries
        splits: Dictionary of train/val/test splits
        
    Returns:
        Statistics dictionary
    """
    stats = {
        'total_samples': len(metadata_list),
        'splits': {
            'train': len(splits['train']),
            'val': len(splits['val']),
            'test': len(splits['test'])
        },
        'calcium_distribution': {},
        'spacing_stats': {},
        'volume_size_stats': {}
    }
    
    # Calcium score distribution
    categories = [m.get('calcium_category', 0) for m in metadata_list]
    for cat in range(4):
        count = categories.count(cat)
        stats['calcium_distribution'][f'category_{cat}'] = {
            'count': count,
            'percentage': count / len(categories) * 100
        }
    
    # Spacing statistics
    spacings = [m.get('spacing', (None, None, None)) for m in metadata_list]
    spacings = [s for s in spacings if s[0] is not None]
    if spacings:
        stats['spacing_stats'] = {
            'mean': np.mean(spacings, axis=0).tolist(),
            'std': np.std(spacings, axis=0).tolist(),
            'min': np.min(spacings, axis=0).tolist(),
            'max': np.max(spacings, axis=0).tolist()
        }
    
    # Volume size statistics
    shapes = [m.get('preprocessed_shape', None) for m in metadata_list]
    shapes = [s for s in shapes if s is not None]
    if shapes:
        stats['volume_size_stats'] = {
            'mean': np.mean(shapes, axis=0).tolist(),
            'std': np.std(shapes, axis=0).tolist(),
            'min': np.min(shapes, axis=0).tolist(),
            'max': np.max(shapes, axis=0).tolist()
        }
    
    return stats


if __name__ == "__main__":
    # Example usage
    DATASET_PATH = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_dataset\cocacoronarycalciumandchestcts-2"
    OUTPUT_PATH = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_preprocessed"
    
    print("COCA Dataset Preprocessing Pipeline")
    print("=" * 50)
    
    # Initialize preprocessor
    preprocessor = COCAPreprocessor(
        dataset_path=DATASET_PATH,
        output_path=OUTPUT_PATH,
        cardiac_window=(-150, 350),  # Standard cardiac window
        target_spacing=(1.5, 1.5, 2.5)  # Isotropic-ish spacing
    )
    
    print(f"Dataset path: {DATASET_PATH}")
    print(f"Output path: {OUTPUT_PATH}")
    print(f"Cardiac HU window: {preprocessor.cardiac_window}")
    print(f"Target spacing: {preprocessor.target_spacing} mm")
    print()
    
    # Note: This is a template - you'll need to adapt the file discovery
    # based on the actual COCA dataset structure
    print("Note: This script needs to be run on your local machine")
    print("where the COCA dataset is located.")
    print()
    print("Next steps:")
    print("1. Update the file discovery logic based on COCA structure")
    print("2. Run preprocessing on all scans")
    print("3. Generate stratified splits")
    print("4. Save metadata and statistics")
