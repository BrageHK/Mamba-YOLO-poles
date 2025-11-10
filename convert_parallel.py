#!/usr/bin/env python3
"""
Convert all JPG files in a folder to PNG format using parallel processing.
"""

import os
import sys
from pathlib import Path
from PIL import Image
from multiprocessing import Pool, cpu_count
import time

def convert_single_file(args):
    """
    Convert a single JPG file to PNG.
    
    Args:
        args: Tuple of (jpg_file_path, png_file_path)
    
    Returns:
        Tuple of (success: bool, message: str)
    """
    jpg_file, png_file = args
    
    try:
        image = Image.open(jpg_file)
        image.convert("RGB").save(png_file, "PNG")
        return (True, f"✓ Converted: {jpg_file.name} -> {png_file.name}")
    except Exception as e:
        return (False, f"✗ Error converting {jpg_file.name}: {e}")

def convert_jpg_to_png_parallel(folder_path=".", num_workers=None):
    """
    Convert all JPG/JPEG files in the specified folder to PNG using parallel processing.
    
    Args:
        folder_path: Path to the folder containing JPG files (default: current directory)
        num_workers: Number of worker processes (default: CPU count)
    """
    folder = Path(folder_path)
    
    if not folder.exists():
        print(f"Error: Folder '{folder_path}' does not exist.")
        sys.exit(1)
    
    if not folder.is_dir():
        print(f"Error: '{folder_path}' is not a directory.")
        sys.exit(1)
    
    # Determine number of workers
    if num_workers is None:
        num_workers = cpu_count()
    
    # Find all JPG and JPEG files (case-insensitive)
    jpg_files = list(folder.glob("*.jpg")) + list(folder.glob("*.JPG")) + \
                list(folder.glob("*.jpeg")) + list(folder.glob("*.JPEG"))
    
    if not jpg_files:
        print(f"No JPG files found in '{folder_path}'")
        return
    
    print(f"Found {len(jpg_files)} JPG file(s).")
    print(f"Using {num_workers} worker processes.\n")
    
    # Prepare conversion tasks
    tasks = []
    for jpg_file in jpg_files:
        png_file = jpg_file.with_suffix(".PNG")
        tasks.append((jpg_file, png_file))
    
    # Start timer
    start_time = time.time()
    
    # Process files in parallel
    try:
        with Pool(processes=num_workers) as pool:
            results = pool.map(convert_single_file, tasks)
        
        # Print results
        successful = 0
        for success, message in results:
            print(message)
            if success:
                successful += 1
        
        # Print summary
        elapsed_time = time.time() - start_time
        print(f"\nConversion complete!")
        print(f"Successfully converted: {successful}/{len(jpg_files)} files")
        print(f"Time elapsed: {elapsed_time:.2f} seconds")
    
    except Exception as e:
        print(f"Error during parallel processing: {e}")
        sys.exit(1)

if __name__ == "__main__":
    # Get folder path from command line argument, or use current directory
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    
    # Get number of workers from command line argument (optional)
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else None
    
    convert_jpg_to_png_parallel(folder, num_workers)