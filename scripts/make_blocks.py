import laspy
import numpy as np
import os
import argparse
from pathlib import Path

# ASPRS -> our 6 classes (0..5). Anything else -> -1 (dropped).
CLASS_MAP = {
    2: 0,   # ground
    3: 1,   # low veg
    4: 2,   # medium veg
    5: 3,   # high veg
    13: 4,  # platform
    14: 5,  # building
    15: 6,  # aguada
}
NUM_CLASSES = 7
IGNORE = -1

def load_laz(path):
    las = laspy.read(path)
    xyz = np.vstack((las.x, las.y, las.z)).T.astype(np.float32)
    cls = np.array(las.classification).astype(np.int64)
    labels = np.full_like(cls, IGNORE, dtype=np.int64)
    for asprs, new in CLASS_MAP.items():
        labels[cls == asprs] = new
    return xyz, labels

def block_sample(xyz, labels, block=10.0, stride=5.0, n_points=8192, min_points=256):
    xmin, ymin = xyz[:, 0].min(), xyz[:, 1].min()
    xmax, ymax = xyz[:, 0].max(), xyz[:, 1].max()
    out = []
    bx = 0
    x = xmin
    while x < xmax:
        y = ymin
        by = 0
        while y < ymax:
            m = (xyz[:, 0] >= x) & (xyz[:, 0] < x + block) & \
                (xyz[:, 1] >= y) & (xyz[:, 1] < y + block)
            idx = np.where(m)[0]
            if len(idx) >= min_points:
                # drop points that have no mapped label
                idx = idx[labels[idx] != IGNORE]
                if len(idx) >= min_points:
                    if len(idx) >= n_points:
                        sel = np.random.choice(idx, n_points, replace=False)
                    else:
                        sel = np.random.choice(idx, n_points, replace=True)
                    out.append(((x, y), xyz[sel], labels[sel]))
            y += stride
            by += 1
        x += stride
        bx += 1
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--no_arch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=float, default=10.0)
    ap.add_argument("--stride", type=float, default=5.0)
    ap.add_argument("--n_points", type=int, default=8192)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    for tag, path in [("arch", args.arch), ("no_arch", args.no_arch)]:
        print(f"Loading {tag}: {path}")
        xyz, labels = load_laz(path)
        print(f"  {len(xyz):,} points")
        blocks = block_sample(xyz, labels, args.block, args.stride, args.n_points)
        print(f"  -> {len(blocks)} blocks")
        for i, ((bx, by), p, l) in enumerate(blocks):
            fn = os.path.join(args.out, f"{tag}_{bx:07.1f}_{by:07.1f}.npz".replace(".", "p"))
            np.savez_compressed(fn, points=p, labels=l)
        print(f"  saved {len(blocks)} blocks to {args.out}")

if __name__ == "__main__":
    main()