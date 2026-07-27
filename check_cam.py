from scene.colmap_loader import read_intrinsics_binary

intr = read_intrinsics_binary('/home/nero/code/real-ty/recordings/dl3dv_sample/cbd44beb04f9c98f2d2c5affff89a6e0a72c25f1aa0c6f660fbd9e4d26702f8b/colmap/sparse/0/cameras.bin')
for k, v in intr.items():
    print(f"Camera ID: {k}, Model: {v.model}, Width: {v.width}, Height: {v.height}, Params: {v.params}")
