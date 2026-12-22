"""
Count points per class across all .npz blocks.

Always shows all 7 classes (including aguada), even if a class has 0 points,
so you can explicitly see which classes are absent from the current data.

Usage:
    python scripts\class_stats.py --blocks .\blocks
    python scripts\class_stats.py --blocks .\blocks --per_block
"""
import argparse
import glob
import os

import numpy as np

# Always show all 7 classes for inspection, regardless of what dataset.py uses.
CLASS_NAMES = [
    "ground",     # 0  (ASPRS 2)
    "low_veg",    # 1  (ASPRS 3)
    "med_veg",    # 2  (ASPRS 4)
    "high_veg",   # 3  (ASPRS 5)
    "platform",   # 4  (ASPRS 13)
    "building",   # 5  (ASPRS 14)
    "aguada",     # 6  (ASPRS 15)
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", required=True, help="folder with .npz blocks")
    ap.add_argument("--per_block", action="store_true",
                    help="also print a summary per block file")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.blocks, "*.npz")))
    if not files:
        print(f"No .npz files in {args.blocks}")
        return

    num_classes = len(CLASS_NAMES)
    counts = np.zeros(num_classes, dtype=np.int64)
    blocks_with_class = np.zeros(num_classes, dtype=np.int64)
    n_points_total = 0

    for f in files:
        labels = np.load(f)["labels"]
        n_points_total += len(labels)
        present_here = np.zeros(num_classes, dtype=bool)
        for c in range(num_classes):
            n = int((labels == c).sum())
            counts[c] += n
            if n > 0:
                present_here[c] = True
        blocks_with_class += present_here.astype(np.int64)

        if args.per_block:
            cc = {CLASS_NAMES[c]: int((labels == c).sum()) for c in range(num_classes)}
            print(f"{os.path.basename(f)}: {cc}")

    print(f"\nBlocks: {len(files)}")
    print(f"Total points: {n_points_total:,}\n")
    header = (f"{'class':<10}{'id':>3}{'points':>14}"
              f"{'% of points':>14}{'blocks w/ class':>18}")
    print(header)
    print("-" * len(header))
    for c, name in enumerate(CLASS_NAMES):
        pct = 100.0 * counts[c] / max(n_points_total, 1)
        print(f"{name:<10}{c:>3}{counts[c]:>14,}{pct:>13.4f}%{blocks_with_class[c]:>18}")


if __name__ == "__main__":
    main()