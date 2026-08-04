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

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        self.render_items = ['RGB', 'Alpha', 'Normal', 'Depth', 'Edge', 'Curvature']
        self.sharpen_factor = 0.0
        # contrast_edge_loss and apply_sharpening both use zero-padded 3x3 convs,
        # which invent an edge around the whole frame wherever the image is non-zero
        # at the border (measured 37-50x the interior edge magnitude on white
        # backgrounds). 'replicate' removes it. 'zero' = original behaviour.
        self.border_pad_mode = 'zero'
        super().__init__(parser, "Loading Parameters", sentinel)


    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.depth_ratio = 0.0
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.beta_lr = 0.001 
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.lambda_dist = 0.0
        self.lambda_normal = 0.05
        # lambda_normal was a step function: 0 until iteration 7000, then 0.05. Adam's
        # second-moment estimate is stale for a term that did not exist, so m/sqrt(v)
        # is transiently many times lr and scale/beta overshoot hard in the ~300
        # iterations after the switch. Ramping the weight in removes the transient.
        self.normal_from_iter = 7000
        self.normal_ramp_iters = 0          # 0 = step change (original behaviour)
        # Window the normal term instead of leaving it on forever. It supplies the
        # surfel orientation early, then becomes pure growth pressure with nothing
        # opposing it in uniform regions. Switching it off at 20k measured better than
        # beta clamping + late pruning on 7 of 8 nerf_synthetic scenes, with the giant
        # splats left in place - the harm is the ongoing pressure, not the accumulated
        # size. 0 = never switch off (original behaviour).
        self.normal_until_iter = 0
        # In an empty pixel both rend_normal and surf_normal are ~0, so normal_error is
        # 1.0 - the maximum - and the only way to reduce it is to put a splat there. In a
        # uniform background region that is photometrically free, so the normal term pays
        # for background fill. Setting this restricts the term to pixels that actually
        # have a surface (rend_alpha above the threshold). 0 = original behaviour.
        self.normal_mask_alpha = 0.0
        self.lambda_contrast_edge = 0.0
        self.opacity_cull = 0.05

        # get_beta applies no activation, so nothing stops _beta crossing zero -- and
        # exp(-0.5*rho^(beta/2)) with beta<0 inverts the kernel into a transparent core
        # with an opaque halo. Measured across nerf_synthetic: clamping to [1, 64] is
        # worth +11.8 dB on lego and +3.7 dB on drums, and is neutral on every other
        # scene. The upper bound must NOT be tightened to 8 -- chair and mic legitimately
        # use beta above that and lose ~1.3 dB if it is clipped.
        self.beta_clamp_min = 1.0
        self.beta_clamp_max = 64.0
        # "direct" optimizes beta; "inv" optimizes gamma = 1/beta. The kernel's
        # support radius is c = (2*ln(255*opa))^(1/beta), so ln(c) is linear in gamma
        # but wildly nonlinear in beta: a 0.01 step moves c by 0.0005 at beta=8 and by
        # 11.7 at beta=0.5, a ~23000x spread that Adam does not absorb (it holds the
        # step size constant in parameter units, which is the wrong uniformity here).
        # Under "inv" the clamp becomes gamma in [1/64, 1] and beta cannot reach 0 or
        # go negative by gradient descent at all.
        self.beta_param = "direct"
        # Anchored so that at beta = 2 (the init value) a step moves ln(c) by the same
        # amount beta_lr = 0.01 does: d(ln c)/d(beta) at beta=2 is 0.0060 per 0.01 step,
        # and d(ln c)/d(gamma) = ln(2*ln(255*0.99)) = 2.403, so 0.0060/2.403 = 0.0025.
        self.beta_gamma_lr = 0.00025 #0.0025<-initial calc #0.0001<-correct

        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002

        # Culling past densify_until_iter. Nothing prunes after that iteration in stock
        # 2DGS, which is how giant needle-shaped surfels survive to the end of training.
        self.late_prune_interval = 0        # 0 = off (stock behaviour)
        self.late_prune_size_factor = 0.05  # cull if max scale > factor * cameras_extent
        self.late_prune_aniso = 0.0         # 0 = off; e.g. 50.0 culls 50:1 ribbons
        self.late_prune_opacity = 0.0       # 0 = off. Enabling this late removes stacks of
                                            # low-opacity splats that nothing will replace,
                                            # which turns dark regions transparent.
        self.late_clamp_scale = 0.0         # 0 = off; bound scale to factor * extent every
                                            # iteration instead of deleting the offender
        self.late_split_interval = 0        # 0 = off; subdivide oversized splats instead
        self.late_split_size_factor = 0.1
        self.late_split_beta_reset = 0.0    # 0 = inherit parent beta; else clamp children to this
        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
