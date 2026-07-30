import os
import torch
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
from utils.image_utils import apply_sharpening
from utils.general_utils import PILtoTorch

def main():
    ficus_dir = "/home/nero/code/real-ty/recordings/nerf_synthetic/ficus"
    train_dir = os.path.join(ficus_dir, "train")

    # Pick a representative training image from ficus
    image_files = sorted([f for f in os.listdir(train_dir) if f.endswith(".png")])
    if not image_files:
        raise FileNotFoundError(f"No PNG images found in {train_dir}")
    
    img_name = image_files[0]
    img_path = os.path.join(train_dir, img_name)
    print(f"Loading image: {img_path}")

    pil_img = Image.open(img_path)
    # Convert RGBA to RGB with white background if alpha exists
    if pil_img.mode == "RGBA":
        bg = Image.new("RGB", pil_img.size, (255, 255, 255))
        bg.paste(pil_img, mask=pil_img.split()[3])
        pil_img = bg
    elif pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    # Convert to tensor [3, H, W] in [0, 1] range
    tensor_img = PILtoTorch(pil_img, resolution=(pil_img.size[0], pil_img.size[1]))

    # Apply sharpening with factor 4.0
    sharpen_factor = 4.0
    tensor_sharpened = apply_sharpening(tensor_img, factor=sharpen_factor)

    # Convert back to numpy HWC for plotting
    orig_np = tensor_img.permute(1, 2, 0).cpu().numpy()
    sharp_np = tensor_sharpened.permute(1, 2, 0).cpu().numpy()

    # Create high quality side-by-side figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), dpi=150)
    fig.patch.set_facecolor('#0f172a') # sleek dark theme

    axes[0].imshow(orig_np)
    axes[0].set_title("Original Training Image (Before)", color='white', fontsize=14, fontweight='bold', pad=12)
    axes[0].axis('off')

    axes[1].imshow(sharp_np)
    axes[1].set_title(f"Sharpened Image (After, Factor = {sharpen_factor})", color='#38bdf8', fontsize=14, fontweight='bold', pad=12)
    axes[1].axis('off')

    plt.tight_layout()

    # Save to artifacts directory in Windows path (via WSL /mnt/c or windows path)
    out_dir_wsl = "/mnt/c/Users/26/.gemini/antigravity/brain/bc4af1ca-c7b0-44c4-b41d-0204504b59f2"
    os.makedirs(out_dir_wsl, exist_ok=True)
    out_path_wsl = os.path.join(out_dir_wsl, "ficus_sharpen_comparison.png")

    plt.savefig(out_path_wsl, bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close(fig)
    print(f"Saved side-by-side comparison to {out_path_wsl}")

if __name__ == "__main__":
    main()
