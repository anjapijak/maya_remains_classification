import laspy
import numpy as np
import sys

path = sys.argv[1]
las = laspy.read(path)

print("File:", path)
print("Point count:", len(las.points))
print("Dimensions:", list(las.point_format.dimension_names))
print("X range:", las.x.min(), "->", las.x.max())
print("Y range:", las.y.min(), "->", las.y.max())
print("Z range:", las.z.min(), "->", las.z.max())

if hasattr(las, "classification"):
    vals, counts = np.unique(np.array(las.classification), return_counts=True)
    print("Classification values / counts:")
    for v, c in zip(vals, counts):
        print(f"  {v}: {c}")
else:
    print("No classification field.")