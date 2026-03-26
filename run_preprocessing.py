"""
Complete COCA Preprocessing Workflow Runner
Runs the entire preprocessing pipeline end-to-end

Usage:
    python run_preprocessing.py --dataset_path <path> --output_path <path>
"""

import os
import argparse
import json
from pathlib import Path
from coca_preprocessing import COCAPreprocessor, generate_dataset_statistics
from coca_explorer import COCAExplorer
import numpy as np
from tqdm import tqdm


def find_scan_directories(dataset_path: Path) -> list:
    """
    Find all DICOM scan directories in the COCA dataset.
    
    This function needs to be adapted based on actual COCA structure.
    
    Args:
        dataset_path: Root path to COCA dataset
        
    Returns:
        List of paths to DICOM scan directories
    """
    scan_dirs = []
    
    # Method 1: Look for directories with DICOM files
    for root, dirs, files in os.walk(dataset_path):
        dcm_files = [f for f in files if f.lower().endswith('.dcm')]
        if dcm_files and len(dcm_files) > 10:  # Threshold for valid scan
            scan_dirs.append(root)
    
    # Remove subdirectories if parent is already included
    scan_dirs = sorted(set(scan_dirs))
    
    print(f"Found {len(scan_dirs)} scan directories")
    return scan_dirs


def find_calcium_xml(dataset_path: Path, patient_id: str) -> str:
    """
    Find calcium score XML file for a given patient.
    
    Args:
        dataset_path: Root path to COCA dataset
        patient_id: Patient identifier
        
    Returns:
        Path to XML file or None if not found
    """
    # Search in calcium_xml directory
    xml_dir = dataset_path / "Gated_release_final" / "calcium_xml"
    if xml_dir.exists():
        for xml_file in xml_dir.glob(f"*{patient_id}*.xml"):
            return str(xml_file)
    
    return None


def run_complete_workflow(args):
    """Run the complete preprocessing workflow."""
    
    dataset_path = Path(args.dataset_path)
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("COCA DATASET PREPROCESSING - COMPLETE WORKFLOW")
    print("="*80)
    print(f"Dataset: {dataset_path}")
    print(f"Output: {output_path}")
    print()
    
    # Step 1: Explore dataset
    print("STEP 1: Dataset Exploration")
    print("-"*80)
    explorer = COCAExplorer(str(dataset_path))
    
    structure = explorer.explore_directory_structure()
    print(f"Total files: {structure['total_files']}")
    print(f"File types: {structure['file_types']}")
    print()
    
    if args.explore_only:
        scan_info = explorer.scan_dataset(max_scans=args.max_scans)
        report = explorer.generate_statistics_report(
            output_path=str(output_path / 'initial_dataset_report.json')
        )
        explorer.visualize_statistics(save_dir=str(output_path))
        print("Exploration complete! Exiting.")
        return
    
    # Step 2: Find all scans
    print("STEP 2: Finding Scan Directories")
    print("-"*80)
    scan_dirs = find_scan_directories(dataset_path)
    
    if args.max_scans:
        scan_dirs = scan_dirs[:args.max_scans]
        print(f"Limited to {args.max_scans} scans for testing")
    
    print(f"Will process {len(scan_dirs)} scans")
    print()
    
    # Step 3: Initialize preprocessor
    print("STEP 3: Initializing Preprocessor")
    print("-"*80)
    preprocessor = COCAPreprocessor(
        dataset_path=str(dataset_path),
        output_path=str(output_path),
        cardiac_window=(args.hu_min, args.hu_max),
        target_spacing=tuple(args.target_spacing)
    )
    print(f"Cardiac window: {preprocessor.cardiac_window}")
    print(f"Target spacing: {preprocessor.target_spacing} mm")
    print()
    
    # Step 4: Process all scans
    print("STEP 4: Preprocessing Scans")
    print("-"*80)
    metadata_list = []
    failed_scans = []
    
    for idx, scan_dir in enumerate(tqdm(scan_dirs, desc="Processing scans")):
        try:
            # Generate output filename
            scan_name = Path(scan_dir).name
            output_file = output_path / "preprocessed" / f"scan_{idx:04d}_{scan_name}.npy"
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Preprocess volume
            metadata = preprocessor.preprocess_volume(
                dicom_path=scan_dir,
                save_path=str(output_file),
                apply_augmentation=False  # Will augment on-the-fly during training
            )
            
            # Try to find and extract calcium score
            patient_id = metadata.get('patient_id', '')
            xml_path = find_calcium_xml(dataset_path, patient_id)
            if xml_path:
                score, category = preprocessor.extract_calcium_score(xml_path)
                metadata['calcium_score'] = score
                metadata['calcium_category'] = category
            else:
                metadata['calcium_score'] = None
                metadata['calcium_category'] = 0  # Default to category 0
            
            metadata['scan_index'] = idx
            metadata['scan_directory'] = scan_dir
            metadata['preprocessed_file'] = str(output_file)
            
            metadata_list.append(metadata)
            
        except Exception as e:
            print(f"\nError processing {scan_dir}: {e}")
            failed_scans.append({'scan_dir': scan_dir, 'error': str(e)})
            continue
    
    print(f"\nSuccessfully processed: {len(metadata_list)}/{len(scan_dirs)} scans")
    if failed_scans:
        print(f"Failed scans: {len(failed_scans)}")
    print()
    
    # Step 5: Create stratified splits
    print("STEP 5: Creating Stratified Train/Val/Test Splits")
    print("-"*80)
    if not metadata_list:
        print("ERROR: No scans were successfully processed. Cannot create splits.")
        print("Check the error messages above for details.")
        if failed_scans:
            failed_file = output_path / 'failed_scans.json'
            with open(failed_file, 'w') as f:
                json.dump(failed_scans, f, indent=2)
            print(f"Failed scans log saved to: {failed_file}")
        return
    
    splits = preprocessor.create_stratified_splits(
        metadata_list=metadata_list,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.random_seed
    )
    
    print(f"Train: {len(splits['train'])} patients")
    print(f"Val: {len(splits['val'])} patients")
    print(f"Test: {len(splits['test'])} patients")
    print()
    
    # Save splits
    splits_file = output_path / 'splits.json'
    with open(splits_file, 'w') as f:
        json.dump(splits, f, indent=2)
    print(f"Splits saved to: {splits_file}")
    print()
    
    # Step 6: Generate statistics
    print("STEP 6: Generating Dataset Statistics")
    print("-"*80)
    stats = generate_dataset_statistics(metadata_list, splits)
    
    stats_file = output_path / 'dataset_statistics.json'
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Statistics saved to: {stats_file}")
    print()
    
    # Print summary statistics
    print("Dataset Summary:")
    print(json.dumps(stats, indent=2))
    print()
    
    # Step 7: Save complete metadata
    print("STEP 7: Saving Metadata")
    print("-"*80)
    metadata_file = output_path / 'preprocessed_metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(metadata_list, f, indent=2)
    print(f"Metadata saved to: {metadata_file}")
    print()
    
    if failed_scans:
        failed_file = output_path / 'failed_scans.json'
        with open(failed_file, 'w') as f:
            json.dump(failed_scans, f, indent=2)
        print(f"Failed scans log saved to: {failed_file}")
        print()
    
    # Step 8: Create summary report
    print("="*80)
    print("PREPROCESSING COMPLETE!")
    print("="*80)
    print(f"Preprocessed data: {output_path / 'preprocessed'}")
    print(f"Total scans processed: {len(metadata_list)}")
    print(f"Splits saved: {splits_file}")
    print(f"Statistics saved: {stats_file}")
    print(f"Metadata saved: {metadata_file}")
    print()
    print("Next steps:")
    print("1. Review dataset statistics")
    print("2. Proceed with Project 1: Train heart segmentation model")
    print("="*80)


def main():
    parser = argparse.ArgumentParser(
        description='COCA Dataset Preprocessing Pipeline'
    )
    
    # Required arguments
    parser.add_argument(
        '--dataset_path',
        type=str,
        default=r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_dataset\cocacoronarycalciumandchestcts-2",
        help='Path to COCA dataset root directory'
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default=r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_preprocessed",
        help='Path to save preprocessed data'
    )
    
    # Optional arguments
    parser.add_argument(
        '--max_scans',
        type=int,
        default=None,
        help='Maximum number of scans to process (for testing)'
    )
    parser.add_argument(
        '--hu_min',
        type=int,
        default=-150,
        help='Minimum HU value for cardiac window'
    )
    parser.add_argument(
        '--hu_max',
        type=int,
        default=350,
        help='Maximum HU value for cardiac window'
    )
    parser.add_argument(
        '--target_spacing',
        type=float,
        nargs=3,
        default=[1.5, 1.5, 2.5],
        help='Target voxel spacing in mm (x y z)'
    )
    parser.add_argument(
        '--train_ratio',
        type=float,
        default=0.70,
        help='Training set ratio'
    )
    parser.add_argument(
        '--val_ratio',
        type=float,
        default=0.15,
        help='Validation set ratio'
    )
    parser.add_argument(
        '--test_ratio',
        type=float,
        default=0.15,
        help='Test set ratio'
    )
    parser.add_argument(
        '--random_seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--explore_only',
        action='store_true',
        help='Only run dataset exploration, skip preprocessing'
    )
    
    args = parser.parse_args()
    
    # Run workflow
    run_complete_workflow(args)


if __name__ == "__main__":
    main()
