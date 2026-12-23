import glob, os, sys
import laspy
import numpy as np

DATA_DIR = "/storage/anjap/mayan_ruins_copy"
files = sorted(glob.glob(os.path.join(DATA_DIR, "**", "*.laz"), recursive=True))
print(f"Found {len(files)} LAZ files")

for f in files[:10]:
    try:
        las = laspy.read(f)
        xyz = np.vstack((las.x, las.y, las.z)).T
        cls = np.asarray(las.classification)
        uniq, cnt = np.unique(cls, return_counts=True)
        print(f"\n{os.path.basename(f)}")
        print(f"  points: {len(xyz):,}")
        print(f"  x: {xyz[:,0].min():.1f} .. {xyz[:,0].max():.1f}")
        print(f"  y: {xyz[:,1].min():.1f} .. {xyz[:,1].max():.1f}")
        print(f"  z: {xyz[:,2].min():.1f} .. {xyz[:,2].max():.1f}")
        print(f"  classes: {dict(zip(uniq.tolist(), cnt.tolist()))}")
        print(f"  fields: {[d.name for d in las.point_format.dimensions]}")
    except Exception as e:
        print(f"\n{os.path.basename(f)}  ->  ERROR: {type(e).__name__}: {e}")