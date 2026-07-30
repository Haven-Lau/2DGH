import torch
import torch.nn as nn
from utils.loss_utils import contrast_edge_loss
from utils.image_utils import apply_sharpening
from arguments import OptimizationParams
from argparse import ArgumentParser

def test_contrast_edge_loss():
    print("Testing contrast_edge_loss...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img1 = torch.rand((3, 256, 256), requires_grad=True, device=device)
    img2 = torch.rand((3, 256, 256), device=device)

    loss = contrast_edge_loss(img1, img2)
    assert loss.dim() == 0, f"Expected scalar loss, got shape {loss.shape}"
    assert loss.item() >= 0.0, f"Loss should be non-negative, got {loss.item()}"

    # Test backprop
    loss.backward()
    assert img1.grad is not None, "Gradients were not computed for img1!"
    print(f"  [PASS] contrast_edge_loss = {loss.item():.6f}, grad norm = {img1.grad.norm().item():.6f}")

def test_apply_sharpening():
    print("Testing apply_sharpening...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Create an image with a sharp edge in center
    img = torch.zeros((3, 64, 64), device=device)
    img[:, 16:48, 16:48] = 0.5

    sharpened = apply_sharpening(img, factor=0.5)
    assert sharpened.shape == img.shape, f"Shape mismatch: {sharpened.shape} vs {img.shape}"
    assert sharpened.min() >= 0.0 and sharpened.max() <= 1.0, f"Values out of bounds: min={sharpened.min()}, max={sharpened.max()}"

    print(f"  [PASS] apply_sharpening: original range [{img.min():.2f}, {img.max():.2f}], sharpened range [{sharpened.min():.2f}, {sharpened.max():.2f}]")

def test_optimization_params():
    print("Testing OptimizationParams & ModelParams CLI flags...")
    from arguments import ModelParams
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    args = parser.parse_args(["--lambda_contrast_edge", "0.05", "--sharpen_factor", "4.0"])
    opt = op.extract(args)
    dataset = lp.extract(args)

    assert hasattr(opt, "lambda_contrast_edge"), "Missing lambda_contrast_edge in opt!"
    assert hasattr(dataset, "sharpen_factor"), "Missing sharpen_factor in dataset!"
    assert opt.lambda_contrast_edge == 0.05, f"Expected 0.05, got {opt.lambda_contrast_edge}"
    assert dataset.sharpen_factor == 4.0, f"Expected 4.0, got {dataset.sharpen_factor}"

    print(f"  [PASS] opt.lambda_contrast_edge = {opt.lambda_contrast_edge}, dataset.sharpen_factor = {dataset.sharpen_factor}")


if __name__ == "__main__":
    test_contrast_edge_loss()
    test_apply_sharpening()
    test_optimization_params()
    print("All unit tests passed successfully!")

