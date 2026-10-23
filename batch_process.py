import os
import sys
import shutil
import tempfile
import subprocess
import numpy as np
from pathlib import Path
import argparse

def run_batch(csv_paths, main_py, output_npz, rated_capacity_ah):
    # Create a temporary directory for this batch
    # We use a context manager for the temp directory
    tmp_dir = tempfile.mkdtemp()
    try:
        tmp_dir_path = Path(tmp_dir)

        # Create symlinks to the CSV files in the temp directory
        for csv_path in csv_paths:
            # Ensure we use absolute paths for symlinks
            abs_csv_path = os.path.abspath(csv_path)
            os.symlink(abs_csv_path, tmp_dir_path / Path(abs_csv_path).name)

        # Run the main script
        # We run it from the current directory, so main_py is relative to it
        cmd = [
            sys.executable,
            main_py,
            "--raw-csv", str(tmp_dir_path),
            "--prepared-out", output_npz,
            "--rated-capacity-ah", str(rated_capacity_ah)
        ]
        print(f"Running command: {' '.join(cmd)}")

        # Use subprocess.run and check for errors
        result = subprocess.run(cmd, capture_output=False, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Command failed with return code {result.returncode}")

    finally:
        # Clean up the temporary directory and its symlinks
        shutil.rmtree(tmp_dir)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", help="Directory containing raw CSV files")
    parser.add_argument("main_py", help="Path to main.py")
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--output", default="hi_dataset.npz", help="Final output npz file")
    parser.add_argument("--rated_capacity_ah", type=float, default=155.0)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    csv_files = sorted(list(data_dir.glob("*.csv")))
    total_files = len(csv_files)
    print(f"Found {total_files} files in {data_dir}")

    if total_files == 0:
        print("No CSV files found.")
        return

    # Storage for lists of arrays from each batch
    collected_data = {
        'hi_map': [],
        'hi_seq': [],
        'hi_points': [],
        'soh': [],
        'vehicle_id': []
    }

    batches = [csv_files[i:i + args.batch_size] for i in range(0, total_files, args.batch_size)]

    for i, batch in enumerate(batches):
        print(f"\n--- Processing Batch {i+1}/{len(batches)} ({len(batch)} files) ---")
        temp_out = f"temp_batch_{i}.npz"

        try:
            run_batch(batch, args.main_py, temp_out, args.rated_capacity_ah)

            # Load the resulting npz file
            with np.load(temp_out, allow_pickle=True) as f:
                # We need to copy the arrays because np.load uses memory mapping
                for k in f.files:
                    collected_data[k].append(np.array(f[k]))

            print(f"Batch {i+1} completed successfully.")

        except Exception as e:
            print(f"Error in batch {i+1}: {e}")
            continue
        finally:
            if os.path.exists(temp_out):
                os.remove(temp_out)

    print("\nCombining all batches into final dataset...")

    # Final check to see what we actually collected
    # (in case some batches failed)
    if not collected_data['soh']:
        print("No data was successfully collected. Exiting.")
        return

    final_data = {}
    # Concatenate all the arrays we've collected
    for key in ['hi_map', 'hi_seq', 'hi_points', 'soh']:
        if collected_data[key]:
            final_data[key] = np.concatenate(collected_data[key], axis=0)

    if collected_data['vehicle_id']:
        final_data['vehicle_id'] = np.concatenate(collected_data['vehicle_id'], axis=0)

    np.savez_compressed(args.output, **final_data)
    print(f"Successfully saved combined dataset to {args.output}")

if __name__ == "__main__":
    main()
