"""
COCA Dataset Explorer
Analyzes and visualizes the COCA dataset structure and statistics
"""

import os
import numpy as np
import pydicom
import SimpleITK as sitk
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import pandas as pd


class COCAExplorer:
    """Explore and analyze the COCA dataset structure."""
    
    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.scans_info = []
        
    def explore_directory_structure(self) -> Dict:
        """
        Explore the directory structure of COCA dataset.
        
        Returns:
            Dictionary with dataset structure information
        """
        structure = {
            'root': str(self.dataset_path),
            'subdirectories': [],
            'total_files': 0,
            'file_types': {}
        }
        
        for root, dirs, files in os.walk(self.dataset_path):
            rel_path = os.path.relpath(root, self.dataset_path)
            if rel_path != '.':
                structure['subdirectories'].append(rel_path)
            
            structure['total_files'] += len(files)
            
            # Count file types
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                structure['file_types'][ext] = structure['file_types'].get(ext, 0) + 1
        
        return structure
    
    def analyze_dicom_scan(self, dicom_dir: str) -> Dict:
        """
        Analyze a single DICOM scan directory.
        
        Args:
            dicom_dir: Path to directory containing DICOM files
            
        Returns:
            Dictionary with scan information
        """
        try:
            # Get list of DICOM files
            dicom_files = sorted([
                os.path.join(dicom_dir, f) 
                for f in os.listdir(dicom_dir) 
                if f.endswith('.dcm')
            ])
            
            if not dicom_files:
                return None
            
            # Read first and last slices
            first_dcm = pydicom.dcmread(dicom_files[0])
            last_dcm = pydicom.dcmread(dicom_files[-1])
            
            # Extract key information
            info = {
                'num_slices': len(dicom_files),
                'patient_id': str(getattr(first_dcm, 'PatientID', 'Unknown')),
                'study_date': str(getattr(first_dcm, 'StudyDate', 'Unknown')),
                'series_description': str(getattr(first_dcm, 'SeriesDescription', 'Unknown')),
                'manufacturer': str(getattr(first_dcm, 'Manufacturer', 'Unknown')),
                'slice_thickness': float(getattr(first_dcm, 'SliceThickness', 0)),
                'pixel_spacing': list(getattr(first_dcm, 'PixelSpacing', [0, 0])),
                'rows': int(getattr(first_dcm, 'Rows', 0)),
                'columns': int(getattr(first_dcm, 'Columns', 0)),
                'kvp': float(getattr(first_dcm, 'KVP', 0)) if hasattr(first_dcm, 'KVP') else None,
                'scan_options': str(getattr(first_dcm, 'ScanOptions', 'Unknown')) if hasattr(first_dcm, 'ScanOptions') else None,
            }
            
            # Calculate volume dimensions
            pixel_spacing = info['pixel_spacing']
            slice_thickness = info['slice_thickness']
            if len(pixel_spacing) == 2 and slice_thickness > 0:
                info['voxel_spacing_mm'] = [
                    float(pixel_spacing[0]),
                    float(pixel_spacing[1]),
                    slice_thickness
                ]
                info['volume_size_mm'] = [
                    info['rows'] * float(pixel_spacing[0]),
                    info['columns'] * float(pixel_spacing[1]),
                    info['num_slices'] * slice_thickness
                ]
            
            # Sample HU values from middle slice
            mid_idx = len(dicom_files) // 2
            mid_dcm = pydicom.dcmread(dicom_files[mid_idx])
            pixel_array = mid_dcm.pixel_array
            
            # Convert to HU
            intercept = float(getattr(mid_dcm, 'RescaleIntercept', 0))
            slope = float(getattr(mid_dcm, 'RescaleSlope', 1))
            hu_array = pixel_array * slope + intercept
            
            info['hu_stats'] = {
                'min': float(np.min(hu_array)),
                'max': float(np.max(hu_array)),
                'mean': float(np.mean(hu_array)),
                'std': float(np.std(hu_array)),
                'median': float(np.median(hu_array))
            }
            
            return info
            
        except Exception as e:
            print(f"Error analyzing {dicom_dir}: {e}")
            return None
    
    def scan_dataset(self, max_scans: int = None) -> List[Dict]:
        """
        Scan the entire dataset and collect information.
        
        Args:
            max_scans: Maximum number of scans to analyze (None for all)
            
        Returns:
            List of scan information dictionaries
        """
        scan_dirs = []
        
        # Find all DICOM directories
        # Adjust this based on actual COCA structure
        for root, dirs, files in os.walk(self.dataset_path):
            dcm_files = [f for f in files if f.endswith('.dcm')]
            if dcm_files:
                scan_dirs.append(root)
        
        print(f"Found {len(scan_dirs)} potential scan directories")
        
        if max_scans:
            scan_dirs = scan_dirs[:max_scans]
        
        scan_info = []
        for i, scan_dir in enumerate(scan_dirs):
            print(f"Analyzing scan {i+1}/{len(scan_dirs)}: {scan_dir}")
            info = self.analyze_dicom_scan(scan_dir)
            if info:
                scan_info.append(info)
        
        self.scans_info = scan_info
        return scan_info
    
    def generate_statistics_report(self, output_path: str = None):
        """
        Generate comprehensive statistics report.
        
        Args:
            output_path: Path to save report (optional)
        """
        if not self.scans_info:
            print("No scan information available. Run scan_dataset() first.")
            return
        
        df = pd.DataFrame(self.scans_info)
        
        report = {
            'dataset_summary': {
                'total_scans': len(self.scans_info),
                'unique_patients': int(df['patient_id'].nunique()) if 'patient_id' in df.columns else 0
            },
            'slice_statistics': {
                'mean_slices': float(df['num_slices'].mean()),
                'std_slices': float(df['num_slices'].std()),
                'min_slices': int(df['num_slices'].min()),
                'max_slices': int(df['num_slices'].max())
            },
            'spatial_resolution': {},
            'hu_distribution': {}
        }
        
        # Spacing statistics
        if 'voxel_spacing_mm' in df.columns:
            spacings = np.array([s for s in df['voxel_spacing_mm'].dropna()])
            if len(spacings) > 0:
                report['spatial_resolution'] = {
                    'mean_spacing_mm': spacings.mean(axis=0).tolist(),
                    'std_spacing_mm': spacings.std(axis=0).tolist(),
                    'min_spacing_mm': spacings.min(axis=0).tolist(),
                    'max_spacing_mm': spacings.max(axis=0).tolist()
                }
        
        # HU statistics
        if 'hu_stats' in df.columns:
            hu_means = [s['mean'] for s in df['hu_stats'].dropna()]
            hu_stds = [s['std'] for s in df['hu_stats'].dropna()]
            report['hu_distribution'] = {
                'mean_hu_across_scans': float(np.mean(hu_means)),
                'std_hu_across_scans': float(np.mean(hu_stds)),
                'hu_range': [
                    float(min([s['min'] for s in df['hu_stats'].dropna()])),
                    float(max([s['max'] for s in df['hu_stats'].dropna()]))
                ]
            }
        
        # Print report
        print("\n" + "="*60)
        print("COCA DATASET STATISTICS REPORT")
        print("="*60)
        print(json.dumps(report, indent=2))
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
            print(f"\nReport saved to: {output_path}")
        
        return report
    
    def visualize_statistics(self, save_dir: str = None):
        """
        Create visualization plots for dataset statistics.
        
        Args:
            save_dir: Directory to save plots (optional)
        """
        if not self.scans_info:
            print("No scan information available. Run scan_dataset() first.")
            return
        
        df = pd.DataFrame(self.scans_info)
        
        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))
        
        # 1. Slice count distribution
        plt.subplot(3, 3, 1)
        plt.hist(df['num_slices'], bins=30, edgecolor='black', alpha=0.7)
        plt.xlabel('Number of Slices')
        plt.ylabel('Frequency')
        plt.title('Distribution of Slice Counts')
        plt.grid(True, alpha=0.3)
        
        # 2. Slice thickness distribution
        if 'slice_thickness' in df.columns:
            plt.subplot(3, 3, 2)
            plt.hist(df['slice_thickness'].dropna(), bins=30, edgecolor='black', alpha=0.7)
            plt.xlabel('Slice Thickness (mm)')
            plt.ylabel('Frequency')
            plt.title('Distribution of Slice Thickness')
            plt.grid(True, alpha=0.3)
        
        # 3. Pixel spacing distribution (x)
        if 'pixel_spacing' in df.columns:
            plt.subplot(3, 3, 3)
            pixel_spacings_x = [ps[0] for ps in df['pixel_spacing'].dropna() if len(ps) >= 2]
            plt.hist(pixel_spacings_x, bins=30, edgecolor='black', alpha=0.7)
            plt.xlabel('Pixel Spacing X (mm)')
            plt.ylabel('Frequency')
            plt.title('Distribution of In-Plane Resolution')
            plt.grid(True, alpha=0.3)
        
        # 4. HU mean distribution
        if 'hu_stats' in df.columns:
            plt.subplot(3, 3, 4)
            hu_means = [s['mean'] for s in df['hu_stats'].dropna()]
            plt.hist(hu_means, bins=30, edgecolor='black', alpha=0.7)
            plt.xlabel('Mean HU')
            plt.ylabel('Frequency')
            plt.title('Distribution of Mean HU Values')
            plt.grid(True, alpha=0.3)
        
        # 5. HU std distribution
        if 'hu_stats' in df.columns:
            plt.subplot(3, 3, 5)
            hu_stds = [s['std'] for s in df['hu_stats'].dropna()]
            plt.hist(hu_stds, bins=30, edgecolor='black', alpha=0.7)
            plt.xlabel('Std HU')
            plt.ylabel('Frequency')
            plt.title('Distribution of HU Standard Deviation')
            plt.grid(True, alpha=0.3)
        
        # 6. Matrix size distribution
        plt.subplot(3, 3, 6)
        if 'rows' in df.columns and 'columns' in df.columns:
            matrix_sizes = df['rows'].astype(str) + 'x' + df['columns'].astype(str)
            size_counts = matrix_sizes.value_counts()
            plt.bar(range(len(size_counts)), size_counts.values)
            plt.xticks(range(len(size_counts)), size_counts.index, rotation=45)
            plt.xlabel('Matrix Size')
            plt.ylabel('Count')
            plt.title('Distribution of Matrix Sizes')
            plt.grid(True, alpha=0.3)
        
        # 7. Manufacturer distribution
        if 'manufacturer' in df.columns:
            plt.subplot(3, 3, 7)
            manufacturer_counts = df['manufacturer'].value_counts()
            plt.pie(manufacturer_counts.values, labels=manufacturer_counts.index, autopct='%1.1f%%')
            plt.title('Scanner Manufacturers')
        
        # 8. Volume size distribution
        if 'volume_size_mm' in df.columns:
            plt.subplot(3, 3, 8)
            volume_sizes_z = [vs[2] for vs in df['volume_size_mm'].dropna() if len(vs) >= 3]
            plt.hist(volume_sizes_z, bins=30, edgecolor='black', alpha=0.7)
            plt.xlabel('Volume Height (mm)')
            plt.ylabel('Frequency')
            plt.title('Distribution of Scan Coverage (Z-axis)')
            plt.grid(True, alpha=0.3)
        
        # 9. Correlation heatmap
        plt.subplot(3, 3, 9)
        numeric_cols = ['num_slices', 'slice_thickness', 'rows', 'columns']
        numeric_cols = [col for col in numeric_cols if col in df.columns]
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                       square=True, linewidths=1, cbar_kws={"shrink": 0.8})
            plt.title('Correlation Matrix')
        
        plt.tight_layout()
        
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            plt.savefig(os.path.join(save_dir, 'dataset_statistics.png'), dpi=300, bbox_inches='tight')
            print(f"Visualization saved to: {save_dir}")
        
        plt.show()


def main():
    """Main exploration workflow."""
    import platform
    
    # Auto-detect WSL/Linux vs Windows
    if platform.system() == "Linux":
        DATASET_PATH = "/mnt/c/Users/Kartheek Budime/OneDrive/Desktop/COCA_dataset/cocacoronarycalciumandchestcts-2"
        OUTPUT_DIR = "/mnt/c/Users/Kartheek Budime/OneDrive/Desktop/COCA_analysis"
    else:
        DATASET_PATH = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_dataset\cocacoronarycalciumandchestcts-2"
        OUTPUT_DIR = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_analysis"
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("COCA Dataset Explorer")
    print("=" * 60)
    
    explorer = COCAExplorer(DATASET_PATH)
    
    # Explore directory structure
    print("\n1. Exploring directory structure...")
    structure = explorer.explore_directory_structure()
    print(f"   Total files: {structure['total_files']}")
    print(f"   File types: {structure['file_types']}")
    
    # Scan dataset (analyze first 50 scans as sample)
    print("\n2. Scanning dataset (analyzing sample of scans)...")
    scan_info = explorer.scan_dataset(max_scans=50)
    
    # Generate statistics report
    print("\n3. Generating statistics report...")
    report = explorer.generate_statistics_report(
        output_path=os.path.join(OUTPUT_DIR, 'dataset_report.json')
    )
    
    # Create visualizations
    print("\n4. Creating visualizations...")
    explorer.visualize_statistics(save_dir=OUTPUT_DIR)
    
    print("\nExploration complete!")


if __name__ == "__main__":
    main()
