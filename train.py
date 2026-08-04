#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim, contrast_edge_loss
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr, render_net_image
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, beta_param=getattr(opt, "beta_param", "direct"))
    if hasattr(opt, 'sharpen_factor'):
        dataset.sharpen_factor = opt.sharpen_factor
    scene = Scene(dataset, gaussians)

    if checkpoint:
        if checkpoint.endswith(".ply"):
            print(f"Loading point cloud checkpoint from {checkpoint}")
            gaussians.load_ply(checkpoint)
            import re
            match = re.search(r'iteration_(\d+)', checkpoint)
            if match:
                first_iter = int(match.group(1))
                print(f"Resuming training from iteration {first_iter}")
            # Must come AFTER load_ply: load_ply rebinds _xyz/_scaling/... to fresh
            # nn.Parameters, so an optimizer built before it would still be holding the
            # tensors create_from_pcd made and would silently train nothing.
            gaussians.training_setup(opt)
        else:
            (model_params, first_iter) = torch.load(checkpoint)
            gaussians.restore(model_params, opt)   # calls training_setup itself
    else:
        gaussians.training_setup(opt)


    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_psnr_for_log = 0.0
    ema_dist_for_log = 0.0
    ema_normal_for_log = 0.0
    ema_edge_for_log = 0.0

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):        

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))
        
        render_pkg = render(viewpoint_cam, gaussians, pipe, background)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # DIAG (DIAG_TILES=1): estimate the tile-instance total the rasterizer is about to
        # sum into a uint32. num_rendered is read back as a signed int in rasterizer_impl.cu,
        # so crossing 2**31 undersizes the binning buffer and duplicateWithKeys writes OOB.
        if os.environ.get("DIAG_TILES"):
            with torch.no_grad():
                gx = (int(viewpoint_cam.image_width) + 15) // 16
                gy = (int(viewpoint_cam.image_height) + 15) // 16
                r = radii.to(torch.int64)
                # per-splat span in tiles, clamped to the grid exactly as getRect does
                tx = torch.clamp(torch.div(2 * r, 16, rounding_mode='floor') + 2, max=gx)
                ty = torch.clamp(torch.div(2 * r, 16, rounding_mode='floor') + 2, max=gy)
                tiles = torch.where(r > 0, tx * ty, torch.zeros_like(r)).sum().item()
                frac = tiles / 2**31
                rmax, rmin = int(r.max()), int(r.min())
                n_neg = int((radii < 0).sum())          # negative => (int) cast already overflowed
                n_huge = int((r > 10_000_000).sum())    # absurd for a 1245x825 frame
                if n_neg or rmax > 2**30:
                    tqdm.write("[DIAG {}] *** NEGATIVE/NEAR-OVERFLOW RADIUS *** n_neg={} max={} ({:.2f}x INT_MAX)".format(
                        iteration, n_neg, rmax, rmax / 2**31))
                if iteration % 50 == 0 or n_neg:
                    tqdm.write("[DIAG {}] pts={} tiles={:,} ({:.2%} of 2^31) r_max={} r_min={} n_neg={} n_huge={}".format(
                        iteration, r.numel(), tiles, frac, rmax, rmin, n_neg, n_huge))

        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        current_psnr = psnr(image, gt_image).mean().double()
        
        # regularization
        if iteration <= opt.normal_from_iter:
            lambda_normal = 0.0
        elif opt.normal_ramp_iters > 0:
            ramp = min(1.0, (iteration - opt.normal_from_iter) / float(opt.normal_ramp_iters))
            lambda_normal = opt.lambda_normal * ramp
        else:
            lambda_normal = opt.lambda_normal
        if opt.normal_until_iter > 0 and iteration > opt.normal_until_iter:
            lambda_normal = 0.0
        lambda_dist = opt.lambda_dist if iteration > 3000 else 0.0

        rend_dist = render_pkg["rend_dist"]
        rend_normal  = render_pkg['rend_normal']
        surf_normal = render_pkg['surf_normal']
        normal_error = (1 - (rend_normal * surf_normal).sum(dim=0))[None]
        if getattr(opt, 'normal_mask_alpha', 0.0) > 0.0:
            # Only supervise normals where there is a surface. Empty pixels score
            # normal_error = 1 and can only be "fixed" by filling them with splats.
            mask = (render_pkg['rend_alpha'] > opt.normal_mask_alpha).float().detach()
            normal_loss = lambda_normal * (normal_error * mask).sum() / mask.sum().clamp_min(1.0)
        else:
            normal_loss = lambda_normal * (normal_error).mean()
        dist_loss = lambda_dist * (rend_dist).mean()

        edge_loss = torch.tensor(0.0, device="cuda")
        if getattr(opt, 'lambda_contrast_edge', 0.0) > 0.0:
            edge_loss = contrast_edge_loss(image, gt_image,
                                           pad_mode=getattr(dataset, 'border_pad_mode', 'zero'))
            contrast_edge_term = opt.lambda_contrast_edge * edge_loss
        else:
            contrast_edge_term = 0.0

        # loss
        total_loss = loss + dist_loss + normal_loss + contrast_edge_term
        
        total_loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_psnr_for_log = 0.4 * current_psnr.item() + 0.6 * ema_psnr_for_log
            ema_dist_for_log = 0.4 * dist_loss.item() + 0.6 * ema_dist_for_log
            ema_normal_for_log = 0.4 * normal_loss.item() + 0.6 * ema_normal_for_log
            ema_edge_for_log = 0.4 * edge_loss.item() + 0.6 * ema_edge_for_log

            if iteration % 10 == 0:
                loss_dict = {
                    "PSNR": f"{ema_psnr_for_log:.{2}f}",
                    "Loss": f"{ema_loss_for_log:.{5}f}",
                    "Points": f"{len(gaussians.get_xyz)}"
                }
                progress_bar.set_postfix(loss_dict)

                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            if tb_writer is not None:
                tb_writer.add_scalar('train_loss_patches/dist_loss', ema_dist_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/normal_loss', ema_normal_for_log, iteration)
                if getattr(opt, 'lambda_contrast_edge', 0.0) > 0.0:
                    tb_writer.add_scalar('train_loss_patches/contrast_edge_loss', ema_edge_for_log, iteration)

                # Population health: catches runaway scale/opacity/beta while it is happening
                # instead of at the end, in the viewer.
                if iteration % 100 == 0:
                    scaling = gaussians.get_scaling
                    max_scale = scaling.max(dim=1).values
                    aniso = max_scale / scaling.min(dim=1).values.clamp_min(1e-12)
                    tb_writer.add_scalar('health/max_scale', max_scale.max().item(), iteration)
                    tb_writer.add_scalar('health/n_oversized',
                                         (max_scale > 0.1 * scene.cameras_extent).sum().item(), iteration)
                    tb_writer.add_scalar('health/max_aniso', aniso.max().item(), iteration)
                    beta = gaussians.get_beta
                    tb_writer.add_scalar('health/max_beta', beta.max().item(), iteration)
                    tb_writer.add_scalar('health/min_beta', beta.min().item(), iteration)
                    tb_writer.add_scalar('health/n_beta_lt1', (beta < 1.0).sum().item(), iteration)
                    tb_writer.add_scalar('health/max_opacity_raw', gaussians._opacity.max().item(), iteration)
                    tb_writer.add_scalar('health/mean_opacity', gaussians.get_opacity.mean().item(), iteration)


            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background))
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                # Cull before writing, not after: saving happens earlier in the loop than
                # the late prune, so otherwise the artifact carries a whole prune interval
                # of unpruned regrowth -- enough to put 50x-threshold splats in the file
                # even though the training population was under control.
                if opt.late_prune_interval > 0 and iteration >= opt.densify_until_iter:
                    n_pruned = gaussians.prune_late(opt.late_prune_opacity, scene.cameras_extent,
                                                    opt.late_prune_size_factor, opt.late_prune_aniso)
                    if n_pruned:
                        tqdm.write("[ITER {}] pre-save prune removed {} Gaussians".format(
                            iteration, n_pruned))
                scene.save(iteration)


            # Densification
            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.opacity_cull, scene.cameras_extent, size_threshold)
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            else:
                if opt.late_prune_interval > 0 and iteration % opt.late_prune_interval == 0:
                    n_pruned = gaussians.prune_late(opt.late_prune_opacity, scene.cameras_extent,
                                                    opt.late_prune_size_factor, opt.late_prune_aniso)
                    if n_pruned:
                        tqdm.write("[ITER {}] late prune removed {} Gaussians -> {}".format(
                            iteration, n_pruned, len(gaussians.get_xyz)))
                    if tb_writer is not None:
                        tb_writer.add_scalar('late_prune/removed', n_pruned, iteration)

                if opt.late_split_interval > 0 and iteration % opt.late_split_interval == 0:
                    n_split = gaussians.split_oversized(scene.cameras_extent,
                                                        opt.late_split_size_factor,
                                                        beta_reset=opt.late_split_beta_reset)
                    if n_split:
                        tqdm.write("[ITER {}] late split subdivided {} oversized Gaussians -> {}".format(
                            iteration, n_split, len(gaussians.get_xyz)))
                    if tb_writer is not None:
                        tb_writer.add_scalar('late_prune/split', n_split, iteration)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

                # Projection step: beta below 1 inverts the kernel, above ~64 overflows
                # powf(rho, beta/2 - 1) in the backward. Neither is a state we want to
                # reach by gradient descent.
                if opt.beta_clamp_max > 0:
                    gaussians.clamp_beta(opt.beta_clamp_min, opt.beta_clamp_max)

                if opt.late_clamp_scale > 0 and iteration >= opt.densify_until_iter:
                    n_clamped = gaussians.clamp_scaling(opt.late_clamp_scale * scene.cameras_extent)
                    if tb_writer is not None and iteration % 100 == 0:
                        tb_writer.add_scalar('late_prune/clamped', n_clamped, iteration)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

        with torch.no_grad():        
            if network_gui.conn == None:
                network_gui.try_connect(dataset.render_items)
            while network_gui.conn != None:
                try:
                    net_image_bytes = None
                    custom_cam, do_training, keep_alive, scaling_modifer, render_mode = network_gui.receive()
                    if custom_cam != None:
                        render_pkg = render(custom_cam, gaussians, pipe, background, scaling_modifer)   
                        net_image = render_net_image(render_pkg, dataset.render_items, render_mode, custom_cam)
                        net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                    metrics_dict = {
                        "#": gaussians.get_opacity.shape[0],
                        "loss": ema_loss_for_log,
                        "psnr": ema_psnr_for_log
                        # Add more metrics as needed
                    }
                    # Send the data
                    network_gui.send(net_image_bytes, dataset.source_path, metrics_dict)
                    if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                        break
                except Exception as e:
                    # raise e
                    network_gui.conn = None

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

@torch.no_grad()
def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/reg_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs)
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0).to("cuda")
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        from utils.general_utils import colormap
                        depth = render_pkg["surf_depth"]
                        norm = depth.max()
                        depth = depth / norm
                        depth = colormap(depth.cpu().numpy()[0], cmap='turbo')
                        tb_writer.add_images(config['name'] + "_view_{}/depth".format(viewpoint.image_name), depth[None], global_step=iteration)
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)

                        try:
                            rend_alpha = render_pkg['rend_alpha']
                            rend_normal = render_pkg["rend_normal"] * 0.5 + 0.5
                            surf_normal = render_pkg["surf_normal"] * 0.5 + 0.5
                            tb_writer.add_images(config['name'] + "_view_{}/rend_normal".format(viewpoint.image_name), rend_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/surf_normal".format(viewpoint.image_name), surf_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/rend_alpha".format(viewpoint.image_name), rend_alpha[None], global_step=iteration)

                            rend_dist = render_pkg["rend_dist"]
                            rend_dist = colormap(rend_dist.cpu().numpy()[0])
                            tb_writer.add_images(config['name'] + "_view_{}/rend_dist".format(viewpoint.image_name), rend_dist[None], global_step=iteration)
                        except:
                            pass

                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)

                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()

                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[5_000, 10_000, 15_000, 20_000, 25_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[5_000, 10_000, 20_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint)

    # All done
    print("\nTraining complete.")
