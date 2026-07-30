import torch
from scene.gaussian_model import GaussianModel
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer

try:
    m = GaussianModel(3)
    print('Successfully imported and initialized GaussianModel')
    
    # Test tensor shapes and initialization
    # mock setup
    import math
    import numpy as np
    
    settings = GaussianRasterizationSettings(
        image_height=256,
        image_width=256,
        tanfovx=math.tan(0.5 * math.pi / 2),
        tanfovy=math.tan(0.5 * math.pi / 2),
        bg=torch.tensor([0,0,0], dtype=torch.float32, device="cuda"),
        scale_modifier=1.0,
        viewmatrix=torch.eye(4, dtype=torch.float32, device="cuda"),
        projmatrix=torch.eye(4, dtype=torch.float32, device="cuda"),
        sh_degree=0,
        campos=torch.zeros(3, dtype=torch.float32, device="cuda"),
        prefiltered=False,
        debug=False
    )
    
    rasterizer = GaussianRasterizer(raster_settings=settings)
    print('Successfully initialized GaussianRasterizer')
    
    # Check that it runs forward pass without crashing (mock data)
    num_points = 100
    means3D = torch.rand((num_points, 3), dtype=torch.float32, device="cuda", requires_grad=True)
    means2D = torch.zeros((num_points, 3), dtype=torch.float32, device="cuda", requires_grad=True)
    opacities = torch.rand((num_points, 1), dtype=torch.float32, device="cuda", requires_grad=True)
    scales = torch.rand((num_points, 2), dtype=torch.float32, device="cuda", requires_grad=True)
    rotations = torch.rand((num_points, 4), dtype=torch.float32, device="cuda")
    rotations[:, 0] = 1.0
    rotations[:, 1:] = 0.0
    rotations.requires_grad = True
    colors_precomp = torch.rand((num_points, 3), dtype=torch.float32, device="cuda", requires_grad=True)
    shs = None
    cov3D_precomp = None
    betas = torch.ones((num_points, 1), dtype=torch.float32, device="cuda", requires_grad=True) * 2.0
    
    outputs = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacities,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
        betas=betas
    )
    print('Successfully ran forward pass!')
    
    out_color = outputs[0]
    loss = out_color.sum()
    loss.backward()
    print('Successfully ran backward pass!')
    
except Exception as e:
    import traceback
    traceback.print_exc()
