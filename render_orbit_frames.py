import os
import sys
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from argparse import ArgumentParser
import mediapy as media

from scene import Scene
from gaussian_renderer import GaussianModel, render
from arguments import ModelParams, PipelineParams, get_combined_args
from utils.graphics_utils import getProjectionMatrix
from utils.render_utils import transform_poses_pca, pad_poses, generate_orbit_12frames, generate_spiral_orbit_path

def embed_iteration_text(img, iteration, font_scale=0.025, margin_scale=0.02):
    w, h = img.size
    font_size = max(14, int(h * font_scale))
    margin = max(10, int(h * margin_scale))
    text = f"Iter: {iteration}"

    font = None
    for font_name in ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "arial.ttf", "LiberationSans-Bold.ttf"]:
        try:
            font = ImageFont.truetype(font_name, font_size)
            break
        except IOError:
            pass

    if font is None:
        try:
            font = ImageFont.load_default(size=font_size)
        except TypeError:
            font = ImageFont.load_default()

    draw = ImageDraw.Draw(img)

    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        text_h = bbox[3] - bbox[1]
    except AttributeError:
        _, text_h = draw.textsize(text, font=font)

    x = margin
    y = h - margin - text_h

    stroke_w = max(1, font_size // 14)
    draw.text((x, y), text, font=font, fill=(255, 255, 255), stroke_width=stroke_w, stroke_fill=(0, 0, 0))
    return img

def main():
    parser = ArgumentParser(description="Render orbit frames or smooth spiral orbit video")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--mode", default="orbit", choices=["orbit", "video"], help="Mode: 'orbit' for discrete frames or 'video' for smooth spiral video")
    parser.add_argument("--iteration", default=10000, type=int)
    parser.add_argument("--res", default=4000, type=int)
    parser.add_argument("--zoom", default=1.5, type=float)
    parser.add_argument("--output_dir", default="", type=str)
    
    # Orbit mode options
    parser.add_argument("--n_az", default=4, type=int, help="Number of azimuth angles evenly spaced around 360 deg")
    parser.add_argument("--n_elev", default=3, type=int, help="Number of elevation steps")
    
    # Common elevation & video options
    parser.add_argument("--min_elev", default=0.0, type=float, help="Minimum elevation angle in degrees")
    parser.add_argument("--max_elev", default=60.0, type=float, help="Maximum elevation angle in degrees")
    parser.add_argument("--fps", default=30, type=int, help="Video frame rate (default: 30)")
    parser.add_argument("--revolutions", default=2.0, type=float, help="Number of 360 deg revolutions for spiral video (default: 2.0)")
    parser.add_argument("--duration", default=10.0, type=float, help="Video duration in seconds (default: 10.0)")
    
    args = get_combined_args(parser)
    dataset = model.extract(args)
    iteration = args.iteration
    pipe = pipeline.extract(args)
    
    print(f"Loading model from {args.model_path} at iteration {iteration}...")
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    out_dir = args.output_dir if args.output_dir else os.path.join(args.model_path, "orbit_frames" if args.mode == "orbit" else "orbit_video")
    os.makedirs(out_dir, exist_ok=True)
    
    base_cam = scene.getTrainCameras()[0]
    fovx = base_cam.FoVx
    fovy = base_cam.FoVy
    proj_matrix = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).cuda()
    
    c2ws = np.array([np.linalg.inv(np.asarray((cam.world_view_transform.T).cpu().numpy())) for cam in scene.getTrainCameras()])
    pose = c2ws[:, :3, :] @ np.diag([1, -1, -1, 1])
    pose_recenter, colmap_to_world_transform = transform_poses_pca(pose)
    
    if args.mode == "orbit":
        azimuths_deg = np.linspace(0.0, 360.0, args.n_az, endpoint=False).tolist()
        if args.n_elev == 1:
            elevations_deg = [args.min_elev]
        else:
            elevations_deg = np.linspace(args.min_elev, args.max_elev, args.n_elev, endpoint=True).tolist()
        
        new_poses, meta_info = generate_orbit_12frames(
            poses=pose_recenter, 
            elevations_deg=elevations_deg, 
            azimuths_deg=azimuths_deg, 
            zoom=args.zoom
        )
    else:
        # Video mode: compute spiral path
        n_frames = int(args.fps * args.duration)
        print(f"Generating spiral video path: {n_frames} frames ({args.fps} FPS, {args.duration}s, {args.revolutions} revs, elev {args.min_elev}° to {args.max_elev}°)...")
        new_poses, meta_info = generate_spiral_orbit_path(
            poses=pose_recenter,
            min_elev=args.min_elev,
            max_elev=args.max_elev,
            revolutions=args.revolutions,
            n_frames=n_frames,
            zoom=args.zoom
        )

    new_poses = np.linalg.inv(colmap_to_world_transform) @ pad_poses(new_poses)
    
    target_res = args.res
    total_frames = len(new_poses)
    renders_dir = os.path.join(out_dir, "renders") if args.mode == "video" else out_dir
    os.makedirs(renders_dir, exist_ok=True)

    print(f"Rendering {total_frames} frames at {target_res}x{target_res} resolution to {renders_dir}...")
    
    with torch.no_grad():
        for i, (c2w, meta) in enumerate(zip(new_poses, meta_info)):
            c2w_mat = c2w @ np.diag([1, -1, -1, 1])
            
            base_cam.image_height = target_res
            base_cam.image_width = target_res
            base_cam.world_view_transform = torch.from_numpy(np.linalg.inv(c2w_mat).T).float().cuda()
            base_cam.projection_matrix = proj_matrix
            base_cam.full_proj_transform = (base_cam.world_view_transform.unsqueeze(0).bmm(proj_matrix.unsqueeze(0))).squeeze(0)
            base_cam.camera_center = base_cam.world_view_transform.inverse()[3, :3]
            
            render_pkg = render(base_cam, gaussians, pipe, background)
            rgb = render_pkg['render']
            
            rgb_np = (torch.clamp(rgb, 0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy() * 255.0).astype(np.uint8)
            img_pil = Image.fromarray(rgb_np)
            img_pil = embed_iteration_text(img_pil, iteration=scene.loaded_iter)
            
            if args.mode == "orbit":
                filename = f"iter_{scene.loaded_iter:06d}_frame_{i:03d}_elev{meta['elev']}_az{meta['az']}.jpg"
            else:
                filename = f"{i:05d}.jpg"

            save_path = os.path.join(renders_dir, filename)
            img_pil.save(save_path, "JPEG", quality=95)
            
            if args.mode == "orbit" or i % 30 == 0 or i == total_frames - 1:
                print(f"Rendered [{i+1}/{total_frames}]: {filename} ({target_res}x{target_res})")
            
            del render_pkg, rgb, rgb_np
            torch.cuda.empty_cache()

    if args.mode == "video":
        video_filename = f"iter_{scene.loaded_iter:06d}_spiral_orbit_{args.fps}fps.mp4"
        video_file = os.path.join(out_dir, video_filename)
        print(f"\nEncoding {total_frames} frames into video: {video_file} at {args.fps} FPS...")
        
        with media.VideoWriter(video_file, shape=(target_res, target_res), fps=args.fps, codec='h264', crf=18) as writer:
            for i in tqdm(range(total_frames), desc="Encoding MP4"):
                img_path = os.path.join(renders_dir, f"{i:05d}.jpg")
                frame = np.array(Image.open(img_path))
                writer.add_image(frame)
                
        print(f"\nFinished rendering video! Output MP4 saved to: {video_file}")
    else:
        print(f"\nFinished rendering {total_frames} orbit frames to: {out_dir}")

if __name__ == "__main__":
    main()
