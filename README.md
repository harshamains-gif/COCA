# COCA Dataset Preprocessing Pipeline
## Google Summer of Code 2026 - PrediCT Project
### Common Task: Dataset Preprocessing for Cardiac Segmentation

---

## Overview

This preprocessing pipeline implements a complete workflow for preparing the COCA (Coronary Calcium and Chest CT) dataset for cardiac segmentation tasks. The pipeline includes HU windowing, data augmentation, stratified splitting, and an efficient data loader optimized for 3D medical image segmentation.

## Design Justification

### HU Windowing Strategy

The cardiac window range of **-150 to 350 HU** was specifically chosen to optimize visualization and segmentation of cardiac structures. This window emphasizes soft tissue contrast in the heart (myocardium ~40-60 HU, blood ~30-50 HU) while preserving calcium deposits (>130 HU) and suppressing irrelevant structures like lung parenchyma (-500 to -900 HU) and dense bone (>400 HU). This targeted windowing improves the signal-to-noise ratio for the segmentation model by focusing on the anatomically relevant intensity range, which has been shown to improve convergence and final segmentation accuracy in cardiac CT tasks.

### Resampling and Augmentation Approach

The target spacing of **1.5×1.5×2.5 mm** balances computational efficiency with anatomical fidelity. Isotropic or near-isotropic voxels (as opposed to highly anisotropic original CT spacing) enable 3D convolutions to learn spatial features more effectively and reduce orientation-dependent artifacts. The chosen spacing downsamples typical cardiac CT scans (often 0.5-0.7 mm in-plane) to a manageable size while preserving critical anatomical details necessary for whole-heart segmentation. For data augmentation, we employ subtle transformations (small rotations ±10°, mild scaling 0.9-1.1×, and light intensity perturbations) that respect the rigid nature of cardiac anatomy while introducing variability to improve model generalization across different patient positions and scanner protocols.

### Stratified Splitting Strategy

The stratified train/validation/test split (70%/15%/15%) based on Agatston calcium score categories ensures balanced representation of disease severity across all data subsets. This stratification is crucial because calcium burden correlates with coronary disease burden and anatomical complexity—scans with high calcium scores often present more challenging segmentation scenarios. By maintaining proportional representation of each calcium category (zero, minimal 1-99, moderate 100-399, severe ≥400), we ensure that the model is trained, validated, and tested on a representative distribution of anatomical complexity. This prevents the common pitfall of models that perform well on normal scans but fail on pathological cases, which is essential for clinical applicability in cardiovascular imaging.

---

## Installation

### Prerequisites

```bash
# Python 3.8+
pip install numpy pydicom SimpleITK scikit-learn scipy pandas matplotlib seaborn
```

### Optional (for full augmentation pipeline)
```bash
pip install monai torch  # For advanced 3D augmentation
```

---

## Dataset Structure

Expected COCA dataset structure:
```
COCA_dataset/
├── deidentified_nongated/
│   └── [DICOM series directories]
├── Gated_release_final/
│   ├── calcium_xml/
│   │   └── [Calcium score XML files]
│   └── patient/
│       └── [DICOM series directories]
```

---

## Usage

### 1. Explore Dataset

First, explore the dataset structure and generate statistics:

```python
from coca_explorer import COCAExplorer

DATASET_PATH = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_dataset\cocacoronarycalciumandchestcts-2"
OUTPUT_DIR = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_analysis"

explorer = COCAExplorer(DATASET_PATH)

# Analyze dataset structure
structure = explorer.explore_directory_structure()
print(structure)

# Scan and analyze scans
scan_info = explorer.scan_dataset(max_scans=50)  # Adjust max_scans as needed

# Generate report and visualizations
report = explorer.generate_statistics_report(
    output_path=os.path.join(OUTPUT_DIR, 'dataset_report.json')
)
explorer.visualize_statistics(save_dir=OUTPUT_DIR)
```

### 2. Preprocess Dataset

Run the preprocessing pipeline on all scans:

```python
from coca_preprocessing import COCAPreprocessor

DATASET_PATH = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_dataset\cocacoronarycalciumandchestcts-2"
OUTPUT_PATH = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_preprocessed"

# Initialize preprocessor with cardiac-specific parameters
preprocessor = COCAPreprocessor(
    dataset_path=DATASET_PATH,
    output_path=OUTPUT_PATH,
    cardiac_window=(-150, 350),      # Optimized for cardiac structures
    target_spacing=(1.5, 1.5, 2.5)   # Near-isotropic spacing
)

# Process all scans
metadata_list = []
# Loop through your scans and preprocess
# for scan_path in scan_paths:
#     metadata = preprocessor.preprocess_volume(
#         dicom_path=scan_path,
#         save_path=os.path.join(OUTPUT_PATH, f"scan_{idx}.npy"),
#         apply_augmentation=False  # True only for training data
#     )
#     metadata_list.append(metadata)
```

### 3. Create Stratified Splits

Generate train/val/test splits stratified by calcium score:

```python
# Create stratified splits
splits = preprocessor.create_stratified_splits(
    metadata_list=metadata_list,
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    random_seed=42
)

# Save splits
import json
with open(os.path.join(OUTPUT_PATH, 'splits.json'), 'w') as f:
    json.dump(splits, f, indent=2)
```

### 4. Use Data Loader

Load data efficiently for training:

```python
from coca_preprocessing import COCADataLoader

# Training data loader with augmentation
train_loader = COCADataLoader(
    data_dir=OUTPUT_PATH,
    split_file=os.path.join(OUTPUT_PATH, 'splits.json'),
    split='train',
    batch_size=2,
    shuffle=True,
    augment=True
)

# Validation data loader (no augmentation)
val_loader = COCADataLoader(
    data_dir=OUTPUT_PATH,
    split_file=os.path.join(OUTPUT_PATH, 'splits.json'),
    split='val',
    batch_size=2,
    shuffle=False,
    augment=False
)

# Iterate over batches
for batch in train_loader:
    # batch shape: [B, 1, D, H, W]
    # Process batch with your model
    pass
```

---

## Pipeline Components

### 1. HU Windowing
- **Window**: -150 to 350 HU (cardiac window)
- **Purpose**: Emphasize cardiac structures, suppress irrelevant tissue
- **Normalization**: Maps to [0, 1] range for neural network input

### 2. Resampling
- **Target Spacing**: 1.5 × 1.5 × 2.5 mm
- **Interpolation**: Linear for images, nearest neighbor for labels
- **Purpose**: Near-isotropic voxels for effective 3D convolutions

### 3. Data Augmentation (Training Only)
- Random rotation (±10 degrees)
- Random scaling (0.9 to 1.1)
- Random intensity adjustment (±10%)
- Random Gaussian noise (σ = 0.01)
- **Purpose**: Improve generalization without distorting anatomy

### 4. Stratified Splitting
- **Stratification**: By Agatston calcium score categories
  - Category 0: 0 (no calcium)
  - Category 1: 1-99 (minimal)
  - Category 2: 100-399 (moderate)
  - Category 3: ≥400 (severe)
- **Ratios**: 70% train, 15% validation, 15% test
- **Purpose**: Balanced representation of disease severity

### 5. Efficient Data Loader
- **Features**:
  - Memory-efficient loading from disk
  - On-the-fly augmentation
  - Batch generation with proper shape [B, C, D, H, W]
  - Optional class weighting for imbalance handling
  - Shuffle support for training

---

## Expected Outputs

### 1. Preprocessed Volumes
- **Format**: NumPy .npy files
- **Shape**: Variable [D, H, W] based on original scan size
- **Values**: Float32 in range [0, 1]
- **Spacing**: 1.5 × 1.5 × 2.5 mm

### 2. Metadata Files
- **splits.json**: Train/val/test patient IDs
- **dataset_statistics.json**: Comprehensive dataset statistics
- **scan_metadata.json**: Per-scan metadata

### 3. Visualizations
- Slice count distribution
- Spacing distribution
- HU value distributions
- Correlation matrices
- Scanner manufacturer distribution

### 4. Dataset Statistics Report

Example statistics:
```json
{
  "total_samples": 54981,
  "splits": {
    "train": 38486,
    "val": 8248,
    "test": 8247
  },
  "calcium_distribution": {
    "category_0": {"count": 15000, "percentage": 27.3},
    "category_1": {"count": 20000, "percentage": 36.4},
    "category_2": {"count": 12000, "percentage": 21.8},
    "category_3": {"count": 7981, "percentage": 14.5}
  },
  "spatial_resolution": {
    "mean_spacing_mm": [0.68, 0.68, 2.5],
    "std_spacing_mm": [0.12, 0.12, 0.5]
  }
}
```

---

## Optimization for Project 1: Heart Segmentation

This pipeline is specifically optimized for cardiac segmentation with:

1. **Cardiac-specific HU windowing** that emphasizes heart tissue
2. **Near-isotropic resampling** for effective 3D convolution operations
3. **Conservative augmentation** that preserves anatomical integrity
4. **Stratified splitting** ensuring representation across disease severities
5. **Memory-efficient data loading** for large 3D volumes
6. **Batch format compatible with standard 3D U-Net architectures** [B, C, D, H, W]

---

## File Structure

```
coca_preprocessing/
├── coca_preprocessing.py      # Main preprocessing pipeline
├── coca_explorer.py          # Dataset exploration utilities
├── README.md                 # This file
└── requirements.txt          # Python dependencies
```

---

## Next Steps for Project 1

After preprocessing:

1. **Obtain TotalSegmentator license** for generating ground truth
2. **Segment 30-50 scans** using TotalSegmentator
3. **Train lightweight U-Net** on preprocessed data
4. **Evaluate**: Compare Dice scores and inference times

---

## References

- **COCA Dataset**: Stanford COCA (Coronary Calcium and Chest CTs)
- **Cardiac CT Windows**: Standardized from cardiovascular imaging literature
- **Resampling Strategy**: Based on MONAI medical imaging best practices
- **Stratification**: Agatston scoring system for calcium quantification

---

## Author

**Kartheek Budime**  
Google Summer of Code 2026 Applicant  
PrediCT Project - Radiomics & Phenotyping Track

---

## License

This code is provided for educational purposes as part of the GSoC 2026 application process.
