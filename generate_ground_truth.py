"""
Generate Ground Truth Heart Segmentations using TotalSegmentator
Project 1: Heart Segmentation Model

This script uses TotalSegmentator to create ground truth whole-heart segmentations
for training and evaluating a lightweight U-Net model.

Prerequisites:
1. Obtain free academic license from: https://backend.totalsegmentator.com/license-academic/
2. Install: pip install totalsegmentator
3. Set environment variable: TOTALSEG_LICENSE=<your_license_key>
"""

import os
import numpy as np
import SimpleITK as sitk
from pathlib import Path
import json
from typing import Dict, Tuple
import time
from tqdm import tqdm


class TotalSegmentatorGroundTruth:
    """
    Generate ground truth heart segmentations using TotalSegmentator.
    """
    
    def __init__(self, 
                 preprocessed_dir: str,
                 output_dir: str,
                 num_samples: int = 50):
        """
        Initialize ground truth generator.
        
        Args:
            preprocessed_dir: Directory with preprocessed .npy files
            output_dir: Directory to save ground truth masks
            num_samples: Number of samples to segment (30-50 recommended)
        """
        self.preprocessed_dir = Path(preprocessed_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_samples = num_samples
        
        # Check TotalSegmentator installation
        try:
            import totalsegmentator
            self.totalseg_available = True
        except ImportError:
            print("WARNING: TotalSegmentator not installed!")
            print("Install with: pip install totalsegmentator")
            print("Get license: https://backend.totalsegmentator.com/license-academic/")
            self.totalseg_available = False
    
    def segment_with_totalsegmentator(self, 
                                     input_image: sitk.Image,
                                     output_dir: str,
                                     task: str = "total") -> Dict[str, sitk.Image]:
        """
        Run TotalSegmentator on input image.
        
        Args:
            input_image: Input CT image (SimpleITK)
            output_dir: Temporary directory for output
            task: Segmentation task ("total" for all organs)
            
        Returns:
            Dictionary of organ name -> segmentation mask
        """
        if not self.totalseg_available:
            raise RuntimeError("TotalSegmentator not available!")
        
        from totalsegmentator.python_api import totalsegmentator
        
        # Create temp directory for output
        temp_dir = Path(output_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Save input as NIfTI (TotalSegmentator expects NIfTI)
        input_nifti = temp_dir / "input.nii.gz"
        sitk.WriteImage(input_image, str(input_nifti))
        
        # Output directory for individual organ files
        seg_output_dir = temp_dir / "segmentations"
        seg_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Run TotalSegmentator
        # ml=False: output separate NIfTI files per organ (easier to parse)
        # quiet=False: show progress for debugging
        start_time = time.time()
        
        try:
            result = totalsegmentator(
                input=str(input_nifti),
                output=str(seg_output_dir),
                ml=False,
                fast=False,
                quiet=False
            )
        except Exception as e:
            print(f"  TotalSegmentator API error: {e}")
            # Try alternative API call format
            try:
                import nibabel as nib
                result = totalsegmentator(
                    input=nib.load(str(input_nifti)),
                    output=str(seg_output_dir),
                    ml=False,
                    fast=False,
                    quiet=False
                )
            except Exception as e2:
                print(f"  Alternative API call also failed: {e2}")
                raise
        
        inference_time = time.time() - start_time
        
        # Debug: list all files in output directory
        print(f"  Files in output dir:")
        all_files = list(seg_output_dir.rglob("*"))
        for f in all_files[:20]:  # Show first 20
            print(f"    {f.relative_to(seg_output_dir)} ({f.stat().st_size} bytes)")
        if len(all_files) > 20:
            print(f"    ... and {len(all_files) - 20} more files")
        
        # Load results - individual organ NIfTI files
        segmentations = {}
        for seg_file in seg_output_dir.rglob("*.nii.gz"):
            organ_name = seg_file.stem.replace(".nii", "")
            segmentations[organ_name] = sitk.ReadImage(str(seg_file))
        
        # Also check parent temp_dir for any output files
        if not segmentations:
            print("  No files in segmentations subdir, checking temp_dir...")
            for seg_file in temp_dir.rglob("*.nii.gz"):
                if seg_file.name != "input.nii.gz":
                    organ_name = seg_file.stem.replace(".nii", "")
                    segmentations[organ_name] = sitk.ReadImage(str(seg_file))
        
        # If still empty, check if result was returned directly (newer API)
        if not segmentations and result is not None:
            print(f"  Trying to parse returned result (type: {type(result)})")
            try:
                import nibabel as nib
                if isinstance(result, nib.Nifti1Image):
                    # Multi-label result returned directly
                    label_data = np.asarray(result.dataobj)
                    unique_labels = np.unique(label_data)
                    unique_labels = unique_labels[unique_labels > 0]
                    print(f"  Multi-label result with {len(unique_labels)} unique labels")
                    
                    # Try to get label mapping from TotalSegmentator
                    try:
                        from totalsegmentator.map_to_binary import class_map
                        label_map = class_map["total"]
                    except ImportError:
                        try:
                            from totalsegmentator.config import class_map
                            label_map = class_map["total"]
                        except ImportError:
                            # Create a numeric label map as fallback
                            label_map = {int(l): f"label_{int(l)}" for l in unique_labels}
                    
                    print(f"  Label map has {len(label_map)} entries")
                    
                    # Extract individual organ masks
                    ref_image = input_image
                    for label_id, organ_name in label_map.items():
                        if label_id in unique_labels:
                            binary_mask = (label_data == label_id).astype(np.uint8)
                            mask_img = sitk.GetImageFromArray(binary_mask)
                            mask_img.CopyInformation(ref_image)
                            segmentations[organ_name] = mask_img
            except Exception as e:
                print(f"  Error parsing result: {e}")
        
        print(f"  Total structures loaded: {len(segmentations)}")
        return segmentations, inference_time
    
    def extract_whole_heart_mask(self, 
                                 segmentations: Dict[str, sitk.Image]) -> sitk.Image:
        """
        Extract whole-heart mask from TotalSegmentator output.
        
        TotalSegmentator v2 outputs structures like:
        - heart
        - heart_myocardium
        - heart_atrium_left / heart_atrium_right
        - heart_ventricle_left / heart_ventricle_right
        - aorta
        - pulmonary_artery
        - etc.
        
        Args:
            segmentations: Dictionary of organ segmentations
            
        Returns:
            Combined whole-heart binary mask
        """
        # Print all detected structures for debugging
        print(f"  TotalSegmentator found {len(segmentations)} structures:")
        for name in sorted(segmentations.keys()):
            arr = sitk.GetArrayFromImage(segmentations[name])
            nonzero = np.sum(arr > 0)
            if nonzero > 0:
                print(f"    {name}: {nonzero} non-zero voxels")
        
        # Broad list of cardiac-related keywords to match
        cardiac_keywords = [
            'heart',
            'cardiac',
            'myocardium',
            'atrium',
            'ventricle',
            'aorta',
            'pulmonary_artery',
            'pulmonary_vein',
            'coronary',
            'pericardium',
            'vena_cava',
        ]
        
        # Find matching structures
        heart_masks = []
        matched_names = []
        for organ_name, mask in segmentations.items():
            organ_lower = organ_name.lower()
            if any(keyword in organ_lower for keyword in cardiac_keywords):
                arr = sitk.GetArrayFromImage(mask)
                if np.sum(arr > 0) > 0:  # Only include non-empty masks
                    heart_masks.append(arr)
                    matched_names.append(organ_name)
        
        print(f"  Matched cardiac structures: {matched_names}")
        
        if not heart_masks:
            # Print ALL structures with non-zero voxels as a fallback debug
            print("  WARNING: No cardiac structures matched! All non-zero structures:")
            for name, mask in segmentations.items():
                arr = sitk.GetArrayFromImage(mask)
                n = np.sum(arr > 0)
                if n > 0:
                    print(f"    {name}: {n} voxels")
            raise ValueError("No cardiac structures found in segmentation!")
        
        # Combine all heart masks
        combined_mask = np.zeros_like(heart_masks[0], dtype=np.uint8)
        for mask in heart_masks:
            combined_mask = np.logical_or(combined_mask, mask > 0)
        
        # Convert back to SimpleITK
        reference_image = list(segmentations.values())[0]
        heart_mask = sitk.GetImageFromArray(combined_mask.astype(np.uint8))
        heart_mask.CopyInformation(reference_image)
        
        return heart_mask
    
    def generate_ground_truth_dataset(self, 
                                      preprocessed_files: list,
                                      metadata_file: str = None) -> Dict:
        """
        Generate ground truth for multiple scans.
        
        Args:
            preprocessed_files: List of preprocessed .npy file paths
            metadata_file: Optional metadata JSON file
            
        Returns:
            Dictionary with generation statistics
        """
        if not self.totalseg_available:
            print("Simulating TotalSegmentator (not actually installed)")
            print("In production, this would run TotalSegmentator")
            return self._simulate_ground_truth(preprocessed_files)
        
        results = {
            'total_scans': len(preprocessed_files),
            'successful': 0,
            'failed': 0,
            'total_time': 0,
            'avg_time_per_scan': 0,
            'scans': []
        }
        
        print(f"Generating ground truth for {len(preprocessed_files)} scans...")
        
        for idx, npy_file in enumerate(tqdm(preprocessed_files)):
            try:
                # Load preprocessed volume
                volume = np.load(npy_file)
                
                # CRITICAL: Reverse the [0,1] normalization back to HU values!
                # Preprocessing applied: normalized = (HU - hu_min) / (hu_max - hu_min)
                # with cardiac window (-150, 350), so: normalized = (HU + 150) / 500
                # Reverse: HU = normalized * 500 - 150
                hu_min, hu_max = -150, 350
                volume_hu = volume * (hu_max - hu_min) + hu_min
                
                # Convert to SimpleITK with proper HU values
                image = sitk.GetImageFromArray(volume_hu.astype(np.float32))
                
                # Set the spacing to match preprocessing target (x, y, z) = (1.5, 1.5, 2.5)
                image.SetSpacing((1.5, 1.5, 2.5))
                
                # Create temporary output directory
                temp_dir = self.output_dir / f"temp_{idx}"
                
                # Run TotalSegmentator
                start_time = time.time()
                segmentations, inference_time = self.segment_with_totalsegmentator(
                    input_image=image,
                    output_dir=str(temp_dir)
                )
                
                # Extract whole-heart mask
                heart_mask = self.extract_whole_heart_mask(segmentations)
                
                # Save ground truth mask
                output_file = self.output_dir / f"gt_{Path(npy_file).stem}.npy"
                mask_array = sitk.GetArrayFromImage(heart_mask)
                np.save(output_file, mask_array)
                
                # Record results
                scan_result = {
                    'scan_index': idx,
                    'input_file': str(npy_file),
                    'output_file': str(output_file),
                    'inference_time': inference_time,
                    'mask_shape': mask_array.shape,
                    'foreground_voxels': int(np.sum(mask_array > 0))
                }
                results['scans'].append(scan_result)
                results['successful'] += 1
                results['total_time'] += inference_time
                
                # Clean up temp directory
                import shutil
                if temp_dir.exists():
                    shutil.rmtree(temp_dir)
                
            except Exception as e:
                print(f"\nError processing {npy_file}: {e}")
                results['failed'] += 1
                continue
        
        results['avg_time_per_scan'] = results['total_time'] / results['successful'] if results['successful'] > 0 else 0
        
        # Save results
        results_file = self.output_dir / 'ground_truth_generation_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nGround truth generation complete!")
        print(f"Successful: {results['successful']}/{results['total_scans']}")
        print(f"Average time per scan: {results['avg_time_per_scan']:.2f} seconds")
        print(f"Results saved to: {results_file}")
        
        return results
    
    def _simulate_ground_truth(self, preprocessed_files: list) -> Dict:
        """
        Simulate ground truth generation (for when TotalSegmentator is not installed).
        
        This creates synthetic heart masks for demonstration purposes only.
        """
        print("NOTE: Simulating ground truth generation!")
        print("Install TotalSegmentator for actual ground truth.")
        print()
        
        results = {
            'total_scans': min(len(preprocessed_files), self.num_samples),
            'successful': 0,
            'simulated': True,
            'scans': []
        }
        
        for idx, npy_file in enumerate(preprocessed_files[:self.num_samples]):
            try:
                # Load volume
                volume = np.load(npy_file)
                
                # Create synthetic heart mask (centered ellipsoid)
                shape = volume.shape
                center = [s // 2 for s in shape]
                radii = [s // 6 for s in shape]  # Rough heart size
                
                mask = np.zeros(shape, dtype=np.uint8)
                for z in range(shape[0]):
                    for y in range(shape[1]):
                        for x in range(shape[2]):
                            if ((z - center[0])**2 / radii[0]**2 + 
                                (y - center[1])**2 / radii[1]**2 + 
                                (x - center[2])**2 / radii[2]**2) < 1:
                                mask[z, y, x] = 1
                
                # Save simulated mask
                output_file = self.output_dir / f"gt_{Path(npy_file).stem}.npy"
                np.save(output_file, mask)
                
                scan_result = {
                    'scan_index': idx,
                    'input_file': str(npy_file),
                    'output_file': str(output_file),
                    'simulated': True
                }
                results['scans'].append(scan_result)
                results['successful'] += 1
                
            except Exception as e:
                print(f"Error: {e}")
                continue
        
        # Save results
        results_file = self.output_dir / 'ground_truth_simulation_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Simulated {results['successful']} ground truth masks")
        return results


def main():
    """Main workflow for ground truth generation."""
    import platform
    
    # Auto-detect WSL/Linux vs Windows
    if platform.system() == "Linux":
        PREPROCESSED_DIR = "/mnt/c/Users/Kartheek Budime/OneDrive/Desktop/COCA_preprocessed/preprocessed"
        OUTPUT_DIR = "/mnt/c/Users/Kartheek Budime/OneDrive/Desktop/COCA_ground_truth"
    else:
        PREPROCESSED_DIR = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_preprocessed\preprocessed"
        OUTPUT_DIR = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_ground_truth"
    NUM_SAMPLES = 50  # Generate ground truth for 50 scans
    
    print("="*80)
    print("TOTALSSEGMENTATOR GROUND TRUTH GENERATION")
    print("="*80)
    print()
    
    # Initialize generator
    gt_generator = TotalSegmentatorGroundTruth(
        preprocessed_dir=PREPROCESSED_DIR,
        output_dir=OUTPUT_DIR,
        num_samples=NUM_SAMPLES
    )
    
    # Find preprocessed files
    preprocessed_files = sorted(list(Path(PREPROCESSED_DIR).glob("*.npy")))[:NUM_SAMPLES]
    print(f"Found {len(preprocessed_files)} preprocessed files")
    print(f"Will generate ground truth for {NUM_SAMPLES} scans")
    print()
    
    # Generate ground truth
    results = gt_generator.generate_ground_truth_dataset(preprocessed_files)
    
    print()
    print("="*80)
    print("GROUND TRUTH GENERATION COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
