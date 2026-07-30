import numpy as np
from plyfile import PlyData

path1 = '/home/nero/code/real-ty/outputs/nerfbaseline/materials/checkpoint/point_cloud/iteration_30000/point_cloud.ply'
path2 = '/home/nero/code/real-ty/2DGS/output/materials_chair_0-04_0-1/point_cloud/iteration_30000/point_cloud.ply'

p1 = PlyData.read(path1)
p2 = PlyData.read(path2)

props1 = [p.name for p in p1.elements[0].properties]
props2 = [p.name for p in p2.elements[0].properties]

print("=== Nerfbaseline PLY ===")
print("Properties count:", len(props1))
print("Properties list:", props1)

print("\n=== 2DGS PLY ===")
print("Properties count:", len(props2))
print("Properties list:", props2)

# Check scale values and beta values
s1 = np.stack([np.asarray(p1.elements[0][n]) for n in props1 if 'scale' in n], axis=1)
s2 = np.stack([np.asarray(p2.elements[0][n]) for n in props2 if 'scale' in n], axis=1)

print("\n--- Scaling stats ---")
print("Nerfbaseline scale shape:", s1.shape, "mean:", s1.mean(axis=0), "min:", s1.min(axis=0), "max:", s1.max(axis=0))
print("2DGS scale shape:", s2.shape, "mean:", s2.mean(axis=0), "min:", s2.min(axis=0), "max:", s2.max(axis=0))

if "beta" in props1:
    b1 = np.asarray(p1.elements[0]["beta"])
    print("Nerfbaseline beta mean:", b1.mean(), "min:", b1.min(), "max:", b1.max())

if "beta" in props2:
    b2 = np.asarray(p2.elements[0]["beta"])
    print("2DGS beta mean:", b2.mean(), "min:", b2.min(), "max:", b2.max())
