import laspy
import numpy as np
import os
import argparse
import glob as _glob

CLASS_MAP = {
    2: 0, 3: 1, 4: 2, 5: 3, 13: 4, 14: 5, 15: 6,
}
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
    # Assign each point to its grid cell once (instead of re-masking per cell)
    cx = np.floor(xyz[:, 0] / block).astype(np.int64)
    cy = np.floor(xyz[:, 1] / block).astype(np.int64)

    # Drop unlabelled points early
    keep = labels != IGNORE
    xyz = xyz[keep]; labels = labels[keep]
    cx = cx[keep]; cy = cy[keep]

    # Group points by cell using lexsort (fast, no per-cell masking)
    key = cx * 1_000_000 + cy
    order = np.argsort(key, kind="stable")
    key = key[order]
    xyz = xyz[order]; labels = labels[order]

    # Find cell boundaries
    uniq, starts = np.unique(key, return_index=True)
    ends = np.append(starts[1:], len(key))

    out = []
    for i, (start, end) in enumerate(zip(starts, ends)):
        cnt = end - start
        if cnt < min_points:
            continue
        idx = np.arange(start, end)
        if cnt >= n_points:
            sel = np.random.choice(idx, n_points, replace=False)
        else:
            sel = np.random.choice(idx, n_points, replace=True)
        cell_x = cx[order[start]] * block
        cell_y = cy[order[start]] * block
        out.append(((cell_x, cell_y), xyz[sel], labels[sel]))
    return out


def process_file(path, out_dir, block, stride, n_points):
    src = os.path.splitext(os.path.basename(path))[0]
    print(f"Loading {src}: {path}", flush=True)
    xyz, labels = load_laz(path)
    print(f"  {len(xyz):,} points", flush=True)
    blocks = block_sample(xyz, labels, block, stride, n_points)
    print(f"  -> {len(blocks)} blocks", flush=True)
    for (bx, by), p, l in blocks:
        fn = os.path.join(out_dir, f"{src}_{bx:07.1f}_{by:07.1f}.npz".replace(".", "p"))
        np.savez_compressed(fn, points=p, labels=l)
    print(f"  saved {len(blocks)} blocks", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--laz", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=float, default=10.0)
    ap.add_argument("--stride", type=float, default=5.0)
    ap.add_argument("--n_points", type=int, default=8192)
    ap.add_argument("--min_points", type=int, default=256)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = []
    for pat in args.laz:
        files.extend(sorted(_glob.glob(pat)))
    files = sorted(set(files))
    if not files:
        raise SystemExit(f"No files matched: {args.laz}")
    print(f"Processing {len(files)} files", flush=True)

    for i, f in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}]", flush=True)
        try:
            process_file(f, args.out, args.block, args.stride, args.n_points)
        except Exception as e:
            print(f"  ERROR on {f}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()