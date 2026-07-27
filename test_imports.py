import sys
from diff_surfel_rasterization import GaussianRasterizer, GaussianRasterizationSettings
from scene import GaussianModel

print("Importing diff_surfel_rasterization and scene.gaussian_model successful!")
g = GaussianModel(3)
print("GaussianModel instantiated successfully!")
print("Hermite properties:", g.active_hermite_rank, g.max_hermite_rank)
