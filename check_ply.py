import numpy as np
from plyfile import PlyData

ply = PlyData.read("output/cbd44beb_2dgh/point_cloud/iteration_30000/point_cloud.ply")
vertex = ply['vertex']
print("Num vertices:", len(vertex))
u_cols = [p.name for p in vertex.properties if p.name.startswith("hermite_u_")]
v_cols = [p.name for p in vertex.properties if p.name.startswith("hermite_v_")]
print("Hermite U props:", u_cols)

if len(u_cols) > 0:
    u_vals = np.stack([np.asarray(vertex[c]) for c in u_cols], axis=1)
    v_vals = np.stack([np.asarray(vertex[c]) for c in v_cols], axis=1)
    print("Hermite U mean:", np.mean(u_vals, axis=0))
    print("Hermite U min:", np.min(u_vals, axis=0))
    print("Hermite U max:", np.max(u_vals, axis=0))
    print("Hermite V mean:", np.mean(v_vals, axis=0))
    print("Hermite V min:", np.min(v_vals, axis=0))
    print("Hermite V max:", np.max(v_vals, axis=0))
