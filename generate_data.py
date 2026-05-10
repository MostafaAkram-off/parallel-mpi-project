"""
generate_data.py
────────────────
Generates large matrix files for the Matrix Multiplication big-data demo.
Run this once before using option 3 or `make matmul_big`.

Usage:
    python3 generate_data.py [rows_A cols_A cols_B]

Defaults: A = 800x600,  B = 600x800
"""

import random
import sys
import os
import time

def generate(filename, rows, cols, seed=42):
    rng = random.Random(seed)
    os.makedirs("data", exist_ok=True)
    path = os.path.join("data", filename)
    t0 = time.time()
    with open(path, "w") as f:
        f.write(f"{rows} {cols}\n")
        for i in range(rows):
            row = " ".join(f"{rng.uniform(0, 10):.4f}" for _ in range(cols))
            f.write(row + "\n")
    elapsed = time.time() - t0
    size_mb = os.path.getsize(path) / 1e6
    print(f"Generated {path}  ({rows}x{cols})  {size_mb:.1f} MB  in {elapsed:.2f}s")

if __name__ == "__main__":
    rows_A = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    cols_A = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    cols_B = int(sys.argv[3]) if len(sys.argv) > 3 else 800

    print(f"Generating A({rows_A}x{cols_A}) and B({cols_A}x{cols_B}) ...")
    generate("matrix_A.txt", rows_A, cols_A, seed=1)
    generate("matrix_B.txt", cols_A, cols_B, seed=2)
    print("Done! Run: mpirun -np 4 ./parallel_grid 3")
