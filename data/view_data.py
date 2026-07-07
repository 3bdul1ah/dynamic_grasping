from pathlib import Path
import numpy as np

script_dir = Path(__file__).parent

for file_path in sorted(script_dir.rglob("ep*.npz")):
    print(f"\n=== {file_path} ===")

    with np.load(file_path, allow_pickle=True) as data:
        print("Keys:", data.files)

        for key in data.files:
            arr = data[key]
            print(f"  {key:20} shape={arr.shape} dtype={arr.dtype}")