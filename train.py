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
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import torch
from torch import nn
from utils.dual_training import (ArtiFixerStats, DualTraining, ViewResult, check_smoke_gradients, check_smoke_texture,
                                 check_smoke_update, real_view_stats, require_dual_t4, smoke_pair, write_smoke_receipt)
from utils.video_options import ARTIFIXER, DIRECT, ENHANCED, geometry_options, gpu_profile, production_options, training_options

# Reject unsupported hardware before the CLI imports and builds the rasterizer.
_cli_peer = require_dual_t4() if __name__ == "__main__" and gpu_profile() == "dual-t4" else None

from utils.loss_utils import (artifixer_losses, enhanced_texture_loss, generated_rgb_losses, l1_loss, ssim, PerceptualLoss,
                              queue_second_target, wan_texture_loss)
from utils.general_utils import get_expon_lr_func
from gaussian_renderer import differentiable_render_with_hexplane
import sys
from scene import Scene, MixGaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from torchvision.utils import make_grid
import numpy as np
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig
from utils.data_utils import DeviceImageCache, generate_dataloader, training_batches
from utils import checkpoints
from utils.video_training import (adjust_training_memory, densifying, restore_training_state, retire_video_state,
                                  set_trainable, training_phase, training_state)
from utils.log_utils import TimeLogger
import json
import torchvision
from multiprocessing.pool import ThreadPool
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

import datetime
from loguru import logger
time_logger = TimeLogger()
time_logger.enabled(False)

def save_pose(path, train_differentiable_cameras, transformsfile):
    with torch.no_grad():
        assert os.path.exists(transformsfile)
        with open(transformsfile) as json_file:
            contents = json.load(json_file)
        if "frames" in contents:
            frames = contents["frames"]
        else:
            frames = contents

        tbar = tqdm(range(len(frames)))
        def update_cam_pose(frame):
            camera_id = int(frame['id'])
            camera_info = deepcopy(frame)
            differentiable_cam = train_differentiable_cameras.get_camera(camera_id)
            if differentiable_cam is not None:
                R = differentiable_cam.R.detach().cpu().numpy()
                T = differentiable_cam.T.detach().cpu().numpy()
                w2c = np.eye(4)
                w2c[:3,:3] = R.T
                w2c[:3, 3] = T
                c2w = np.linalg.inv(w2c)

                camera_info["width"] = differentiable_cam.width
                camera_info["height"] = differentiable_cam.height
                camera_info["transform_matrix"] = c2w.tolist()
                camera_info["position"] = c2w[:3, 3].tolist()
                camera_info["rotation"] = c2w[:3,:3].tolist()
                camera_info["fx"] = differentiable_cam.fl_x.item()
                camera_info["fy"] = differentiable_cam.fl_y.item()
                camera_info["cx"] = differentiable_cam.cx.item()
                camera_info["cy"] = differentiable_cam.cy.item()

            tbar.update(1)

            return camera_info
        with ThreadPool() as pool:
            cam_infos = pool.map(update_cam_pose, frames)
            pool.close()
            pool.join()

        cam_infos = [cam_info for cam_info in cam_infos if cam_info is not None]
        cam_infos = sorted(cam_infos, key = lambda x: int(x["id"]))
        tbar.close()
        logger.info(f"Save {len(cam_infos)} poses")
        with checkpoints.atomic_output(path) as tmp, tmp.open("w") as f:
            json.dump(cam_infos, f, indent=4)

def initialize_gaussians(gaussians, scene, opt, hyper, target_ts_train):
    if hyper.train_distortion:
        # Virtual-only fields must not advance the real-only baseline's Gaussian RNG.
        with torch.random.fork_rng(enabled=scene.args.video_recovery and scene.args.matched_video):
            gaussians.setup_distortion_fields(target_ts_train, piece_length=50)
    logger.info(f"Initialize {len(gaussians._distortion_list)} distortion fields.")
    gaussians.create_from_pcd(scene.scene_info.point_cloud, scene.cameras_extent)
    xyz = gaussians._xyz.detach().cpu().numpy()
    xyz_max, xyz_min = xyz.max(axis=0), xyz.min(axis=0)
    center = (xyz_max + xyz_min) / 2.0
    expanded_half_diag = xyz_max - xyz_min
    for distortion in gaussians._distortion_list:
        distortion.deformation_net.set_aabb(center + expanded_half_diag, center - expanded_half_diag)
        extent = torch.tensor(scene.cameras_extent)
        distortion.deformation_net.set_max_delta(extent, extent, torch.tensor(1.0))
    gaussians.training_setup(opt, scene.getTrainDifferentiableCameras())


def backward_with_stats(loss, points, times):
    # Capture just this sample's contribution before accumulation into the shared leaf.
    incoming = []
    hook = times.register_hook(lambda grad: incoming.append(grad[:, 0].detach().clone()))
    try:
        loss.backward()
    finally:
        hook.remove()
    time_grad, = incoming
    return points.grad[:, :2].norm(dim=-1), time_grad


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint, resume_training, debug_from,
             gaussian_dim, time_duration, num_pts, num_pts_ratio, rot_4d, force_sh_3d, batch_size,
             target_cam, target_ts_train, target_ts_test, hyper):

    #! Time Duration Normalization
    time_duration = [time_duration[0] / dataset.frame_ratio,  time_duration[1] / dataset.frame_ratio]

    first_iter = 1
    continuation = None
    scene_id = None
    peer_device = None
    smoke = False
    direct = False
    mixed = dataset.artifixer_views
    if mixed and not dataset.video_recovery:
        raise ValueError("ArtiFixer training requires a verified video capture")
    evaluation = None
    if dataset.video_recovery:
        capture = json.loads((Path(dataset.source_path) / "capture.json").read_text())
        if mixed != (capture.get("virtual_supervision") == ARTIFIXER):
            raise ValueError("ArtiFixer capture and training configuration disagree")
        if mixed:
            production_options(capture)
            if (dataset.Ntime != capture["frames"] or dataset.resolution != 1 or dataset.camera_downsample != 1
                    or dataset.scene_scale_ratio != 1 or dataset.wan_appearance or hyper.train_distortion
                    or opt.lambda_pose or opt.lambda_lpips or target_cam or list(target_ts_train) != [0, dataset.Ntime - 1]):
                raise ValueError("ArtiFixer requires the complete synchronized fixed rig with native masked targets")
        if "evaluation" in capture:
            from scripts.pp02_real import RealEvaluation

            evaluation = RealEvaluation(capture, dataset, opt, hyper, checkpoint)
        direct = capture.get("virtual_supervision") == DIRECT
        if direct:
            geometry_options(capture)
            if (not dataset.matched_video or dataset.wan_appearance or not dataset.dataloader or not rot_4d
                    or pipe.convert_SHs_python or pipe.compute_cov3D_python or dataset.scene_scale_ratio != 1
                    or opt.iterations != checkpoints.MILESTONES[-1]):
                raise ValueError("Direct texture requires the matched native 4D consensus configuration")
    if gpu_profile() == "dual-t4":
        peer_device = _cli_peer or require_dual_t4()
        if (not dataset.video_recovery or not dataset.matched_video or not dataset.dataloader
                or not rot_4d or pipe.convert_SHs_python or pipe.compute_cov3D_python
                or any((opt.lambda_depth, opt.lambda_flow, opt.lambda_motion, opt.lambda_lifespan))):
            raise ValueError("dual-t4 requires the matched video native 4D RGB configuration")
        supervision = geometry_options(capture)["virtual_supervision"]
        smoke = capture.get("smoke") is True
        if smoke:
            from preprocess.runtime import CLIP_FRAMES, SMOKE_STEPS

            if (checkpoint or supervision != ENHANCED or not dataset.wan_enhanced
                    or capture.get("frames") != CLIP_FRAMES or dataset.Ntime != CLIP_FRAMES or opt.iterations != SMOKE_STEPS
                    or opt.cam_optim_from_iter != 1 or hyper.distortion_optim_from_iter != 1):
                raise ValueError("Smoke training requires fresh 17-frame Wan Enhanced, four steps and one warmup step")
            (Path(dataset.model_path) / "smoke.json").unlink(missing_ok=True)
            smoke_updates = 0
            smoke_wan = None
    options = training_options() if dataset.video_recovery else {}
    if dataset.video_recovery:
        if gaussian_dim != 4 or not dataset.weighted_sample or dataset.loader_workers or pipe.env_map_res:
            raise ValueError("Video recovery requires the generated 4D scene, stratified sampler and in-process loader")
        if dataset.matched_video and (batch_size != 2 or not dataset.consensus_views):
            raise ValueError("Matched video requires masked supervision and pairs of two training images")
        if dataset.wan_appearance and not (dataset.matched_video and hyper.train_distortion and dataset.lpips_spatial):
            raise ValueError("Wan appearance requires matched video, distortion fields and spatial LPIPS")
        if dataset.wan_enhanced and not dataset.wan_appearance:
            raise ValueError("Enhanced Wan requires graded appearance supervision")
        scene_id = (Path(dataset.source_path) / checkpoints.PREPARED).read_text().strip()
        if mixed and scene_id != checkpoints.stage_digest(Path(dataset.source_path), checkpoints.PREPARED):
            raise ValueError("Changed ArtiFixer training inputs")
    tb_writer = prepare_output_and_logger(dataset)
    #! Backup Config File
    cfg_bkp_path = os.path.join(args.model_path, 'configs.yaml')
    if os.path.realpath(args.config) != os.path.realpath(cfg_bkp_path):
        shutil.copyfile(args.config, cfg_bkp_path)

    #! Initialize Scene
    min_timestep = 1.0/dataset.Ntime/dataset.frame_ratio
    scene = Scene(dataset, num_pts=num_pts, num_pts_ratio=num_pts_ratio, time_duration=time_duration, target_cam=target_cam,
                  target_time_train=[ts*min_timestep for ts in target_ts_train], target_time_test=[ts*min_timestep for ts in target_ts_test])
    #! Initialize 4D-Gaussians with Distortion Fields
    gaussians = MixGaussianModel(dataset.sh_degree, gaussian_dim=gaussian_dim, time_duration=time_duration, rot_4d=rot_4d, force_sh_3d=force_sh_3d,
                                 sh_degree_t=2 if pipe.eval_shfs_4d else 0, distortion_args=hyper, frame_ratio=dataset.frame_ratio,
                                 Ntime=dataset.Ntime, video_training=dataset.video_recovery)
    training_differentiable_cams = scene.getTrainDifferentiableCameras()
    if checkpoint:
        if dataset.video_recovery:
            # Older checkpoints also tagged frozen Adam state as CUDA storage.
            model_params, saved_step = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        else:
            model_params, saved_step = torch.load(checkpoint)
        continuation = gaussians.restore(model_params, opt, training_differentiable_cams,
                                         iteration=saved_step, resume_training=resume_training)
        del model_params
        if dataset.video_recovery != (continuation is not None) or (dataset.video_recovery and not resume_training):
            raise ValueError("Checkpoint and training configuration disagree about video recovery")
        # Legacy snapshots were written before densification and the optimizer step.
        first_iter = saved_step + 1 if dataset.video_recovery else max(1, saved_step)
        logger.info(f"Loaded {checkpoint} at iteration {saved_step}")
    else:
        initialize_gaussians(gaussians, scene, opt, hyper, target_ts_train)

    #! set background color
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    #! set event for timing
    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    #! set ema for logging
    ema = torch.zeros(3, device=peer_device) if peer_device is not None else background.new_zeros(3)
    zero = background.new_zeros(())

    #! set progress bar
    progress_bar = tqdm(total=opt.iterations, initial=first_iter - 1, desc="Training progress")
    logger.info(f"Training from {first_iter} iteration")

    if pipe.env_map_res:
        env_map = nn.Parameter(torch.zeros((3,pipe.env_map_res, pipe.env_map_res),dtype=torch.float, device="cuda").requires_grad_(True))
        env_map_optimizer = torch.optim.Adam([env_map], lr=opt.feature_lr, eps=1e-15)
    else:
        env_map = None
    gaussians.env_map = env_map

    training_dataset, testing_dataset, training_dataloader, sampler = generate_dataloader(
        dataset, scene, gaussians, batch_size,
        train_target_time=[ts*min_timestep for ts in target_ts_train], test_target_time=[ts*min_timestep for ts in target_ts_test])

    #! Init Loss Function and Loss Weight
    consensus = dataset.video_recovery and dataset.consensus_views
    appearance = dataset.video_recovery and dataset.wan_appearance
    perceptual_loss = None
    if not consensus or appearance:
        logger.info(f"Init Perceptual Loss with {dataset.lpips_net}")
        with torch.random.fork_rng(enabled=appearance):
            perceptual_loss = PerceptualLoss(dataset.lpips_net, device=peer_device or 'cuda:0', spatial=dataset.lpips_spatial,
                                             compile_head=options.get("compile", False) and not appearance)
        if dataset.video_recovery:
            # Neither the AlexNet trunk nor the linear scoring heads are optimized.
            perceptual_loss.requires_grad_(False)
    flow_l1_weight = get_expon_lr_func(opt.flow_l1_weight_init, opt.flow_l1_weight_final, max_steps=opt.iterations)     # initialized but not used
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)  # initialized but not used
    if dataset.lpips_decay: # disabled by default setting
        lpips_weight_init = 0.2
        lpips_weight_final = 0.02
        lpips_weight = get_expon_lr_func(lpips_weight_init, lpips_weight_final, max_steps=opt.iterations)
        logger.info(f"Enable Llpips Weights Decay")

    #! Setup Pose Optimization
    pose_path = os.path.join(scene.model_path, 'pose')
    os.makedirs(pose_path, exist_ok=True)
    if continuation is None:
        save_pose(os.path.join(pose_path, 'pose_org.json'), training_differentiable_cams,
                  os.path.join(dataset.source_path, dataset.transforms_file))

    epoch, offset = 0, 0
    contributions = ArtiFixerStats(peer_device, continuation) if mixed else None
    if continuation is not None:
        epoch, offset = restore_training_state(continuation, scene_id, saved_step, training_differentiable_cams,
                                               training_dataloader, sampler)
        del continuation

    cache = peer_cache = dual = None
    if dataset.video_recovery:
        logger.info(f"Video training options: {options}")
        retire_video_state(gaussians, first_iter, opt)
        views = training_dataset.viewpoint_stack
        cache_options = dict(ssim=bool(opt.lambda_dssim), consensus=consensus, wan_appearance=appearance,
                             wan_enhanced=dataset.wan_enhanced, prefetch=options["prefetch"],
                             lpips=opt.lambda_lpips > 0 and dataset.lpips_net == "alex" and dataset.lpips_spatial)
        if peer_device is not None:
            logger.info("dual-t4: one real anchor on cuda:0, one real or virtual partner on cuda:1; Adam on cuda:0")
            dual = DualTraining(gaussians, training_differentiable_cams, background, peer_device)
            if evaluation:
                evaluation.start(dual, views, pipe, differentiable_render_with_hexplane)
            peer_zero = dual.background.new_zeros(())
            peer_cache = DeviceImageCache(peer_device, views, **cache_options)
            views = [v for v in views if v.is_true_image]
        cache = training_dataset.device_cache = DeviceImageCache(
            gaussians.get_xyz.device, views, concurrent=not dual and options["concurrent_views"], **cache_options)

        def plan_memory(phase, warmup):
            if dual:
                dual.record_peaks()
                adjust_training_memory(dual.peer, peer_cache, phase, warmup=warmup)
            adjust_training_memory(gaussians, cache, phase, warmup=warmup)

        phase = training_phase(first_iter, len(gaussians.get_xyz), opt, hyper)
        plan_memory(phase, warmup=True)
        timed_from = first_iter + 9
    # Only the standard video objective uses the one-pass RGB rasterizer.
    # Pose regularization is independent of the screen-space and time coordinates.
    reuse_backward = dataset.video_recovery and not any(
        (opt.lambda_depth, opt.lambda_flow, opt.lambda_motion, opt.lambda_lifespan))
    bounded_video = dataset.video_recovery and opt.densify_until_num_points > 0
    frozen_tv = None

    switches = {first_iter, opt.cam_optim_from_iter + 1, opt.cam_optim_until_iter + 1,
                hyper.distortion_optim_from_iter + 1, opt.densify_until_iter}
    iteration = first_iter
    #! Training Loop
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-1") if dual else nullcontext()
    with worker as pool, training_batches(training_dataloader, sampler, epoch, offset, max(0, opt.iterations + 1 - first_iter),
                                          options.get("prefetch", False), peer_cache=peer_cache) as batches:
        for batch_data in batches:
            if smoke and iteration == 2:
                batch_data[:] = smoke_pair(sampler, training_dataset, (cache, peer_cache))
            if iteration in switches:
                set_trainable(iteration, gaussians, training_differentiable_cams, opt, hyper)

            report = tb_writer or iteration in testing_iterations
            if report:
                iter_start.record()
            update_lr_dict = gaussians.update_learning_rate(iteration)
            if tb_writer:
                for key, value in update_lr_dict.items():
                    tb_writer.add_scalar(f"lr/{key}", value, iteration)

            #! Every 1000 its we increase the levels of SH up to a maximum degree
            if iteration % opt.sh_increase_interval == 0:
                gaussians.oneupSHdegree()

            #! Debug Mode Switcher
            if (iteration - 1) == debug_from:
                pipe.debug = True

            grow = densifying(iteration, len(gaussians.get_xyz), opt, video=dataset.video_recovery)
            single_stats = batch_size == 1 and (not bounded_video or batch_data[0][1].is_true_image)
            time_logger.update('before_batch_iter')
            regularize = (opt.lambda_hexplane > 0 and len(gaussians._distortion_list) > 0
                          and iteration > hyper.distortion_optim_from_iter)
            tv_count = sum(not view.is_true_image for _, view, _ in batch_data) if regularize and dataset.video_recovery else 0
            shared_tv = None

            def backward_sample(batch_idx, sample, gaussians, cameras, background):
                nonlocal shared_tv, frozen_tv, smoke_wan
                device_cache = peer_cache if dual and batch_idx else cache
                local_zero = peer_zero if dual and batch_idx else zero
                #! Load Data
                gt_image, viewpoint_cam, alpha_mask = sample
                if dual:
                    if not viewpoint_cam.meta_only or gt_image.device != background.device or alpha_mask.device != background.device:
                        raise RuntimeError("Expected a video target on its assigned rendering device")
                    if smoke and iteration == 2 and batch_idx == 1 and (viewpoint_cam.is_true_image or not alpha_mask[0].any()):
                        raise RuntimeError("Smoke training requires a measured virtual partner at step two")
                elif not dataset.video_recovery or not gt_image.is_cuda:
                    gt_image = gt_image.cuda(non_blocking=True)
                    alpha_mask = alpha_mask.cuda(non_blocking=True)
                if not dataset.video_recovery or not viewpoint_cam.meta_only:
                    viewpoint_cam = viewpoint_cam.cuda()
                differentiable_cam = cameras.get_camera(viewpoint_cam.camera_id)
                time_logger.update(f"{batch_idx} - load data")

                #! Render with Distortion Fields
                collect = grow and viewpoint_cam.is_true_image
                midpoint = mixed and not viewpoint_cam.is_true_image
                render_pkg = differentiable_render_with_hexplane(
                    viewpoint_cam, differentiable_cam, gaussians, pipe, background,
                    apply_distortion=(iteration >= hyper.distortion_optim_from_iter), # apply distortion fields after warmup stage
                    rgb_only=reuse_backward and not midpoint,
                    screen_grad=not dataset.video_recovery or collect or (grow and single_stats),
                    time_logger=time_logger, batch_idx=batch_idx
                )
                #! Get Render Results
                image, viewspace_point_tensor, visibility_filter, radii = \
                    render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
                time_logger.update(f"{batch_idx} - render")

                #* RGB Loss *#
                Ll1 = Lssim = Llpips = Ldepth = local_zero
                if viewpoint_cam.is_true_image:
                    Ll1 = (1.0 - opt.lambda_dssim) * l1_loss(image, gt_image) # (3, h, w)
                    if opt.lambda_dssim:
                        Lssim = opt.lambda_dssim * (1.0 - ssim(image, gt_image, cache=device_cache, view=viewpoint_cam))
                elif midpoint:
                    Ll1, Ldepth = artifixer_losses(image, gt_image, alpha_mask, render_pkg["depth"],
                                                   render_pkg["alpha"], viewpoint_cam.depth)
                elif consensus:
                    # Full-frame normalization keeps sparse support weak and empty masks at zero.
                    Ll1 = 0.02 * (1.0 - opt.lambda_dssim) * ((image - gt_image).abs() * alpha_mask[:1]).mean()
                    if appearance and iteration > hyper.distortion_optim_from_iter and (
                            dataset.wan_enhanced or alpha_mask[1:].any()):
                        if dataset.wan_enhanced:
                            texture = enhanced_texture_loss(image, gt_image, alpha_mask, perceptual_loss,
                                                            opt.lambda_lpips, 1.0 - opt.lambda_dssim)
                            if smoke and iteration == 2:
                                smoke_wan = check_smoke_texture(texture / batch_size, image, alpha_mask,
                                                                gaussians._features_dc)
                        else:
                            texture = wan_texture_loss(image, gt_image, alpha_mask[1:], perceptual_loss, opt.lambda_lpips)
                        # Use the STDF render, but never let generated RGB update
                        # motion, view-dependent SH, cameras, opacity or the field.
                        (texture / batch_size).backward(inputs=(gaussians._features_dc,), retain_graph=True)
                        if smoke and iteration == 2 and (
                                gaussians._features_dc.grad is None or not gaussians._features_dc.grad.any()):
                            raise RuntimeError("Smoke training: no Enhanced texture gradient on the virtual view")
                        Llpips = texture.detach()
                        del texture
                else:
                    if opt.lambda_lpips > 0:
                        weight = lpips_weight(iteration) if dataset.lpips_decay else opt.lambda_lpips
                        rgb_l1, Llpips = generated_rgb_losses(
                            image, gt_image, alpha_mask, perceptual_loss, weight, device_cache, viewpoint_cam)
                        Llpips *= 0.5
                        Ll1 = 0.02 * (1.0 - opt.lambda_dssim) * rgb_l1
                        del rgb_l1
                    else:
                        Ll1 = (1.0 - opt.lambda_dssim) * l1_loss(image, gt_image, mask=alpha_mask) # (3, h, w)
                        if opt.lambda_dssim:
                            Lssim = opt.lambda_dssim * (1.0 - ssim(image, gt_image, mask=alpha_mask))
                loss = Ll1 + Lssim + Llpips + Ldepth
                time_logger.update(f"{batch_idx} - rgb loss")

                #* Distortion Field Loss *#
                tv_loss = Lhexplane = local_zero
                # Evaluate scene-wide TV on the owner, concurrently with the partner's
                # STDF. Only the selected field's view gradients need to cross devices.
                grid_penalty = (batch_idx == 0 and tv_count > 0) if dual else not viewpoint_cam.is_true_image
                if regularize and grid_penalty:
                    if frozen_tv is not None:
                        tv_loss = frozen_tv
                    elif shared_tv is None:
                        tv_loss = gaussians.compute_regulation(hyper.time_smoothness_weight, hyper.l1_time_planes, hyper.plane_tv_weight)[0]
                        if dataset.video_recovery and not tv_loss.requires_grad:
                            # Once the grids freeze, their penalty stays constant for the rest of this run.
                            frozen_tv = tv_loss
                        elif tv_count > 1:
                            shared_tv = tv_loss.detach()
                            tv_loss = tv_loss * tv_count
                    if dual:
                        shared_tv = tv_loss.detach()
                if regularize and not viewpoint_cam.is_true_image:
                    #* Hexplane TV Loss (Canonical) *#
                    if hyper.zero_canonical_weight > 0:
                        dx = render_pkg["distort_dx"]
                        Lhexplane = dx.square().mean() if dx is not None else local_zero
                        for name in ("distort_ds", "distort_dr", "distort_do"):
                            if render_pkg[name] is not None:
                                Lhexplane = Lhexplane + render_pkg[name].abs().mean()
                        Lhexplane = hyper.zero_canonical_weight * Lhexplane
                        del dx
                    loss += Lhexplane + tv_loss
                elif dual and grid_penalty:
                    loss += tv_loss
                time_logger.update(f"{batch_idx} - distortion loss")

                #* Pose Optimization Regularization *#
                Lpose = local_zero
                if opt.lambda_pose > 0:
                    if iteration > opt.cam_optim_from_iter and iteration <= opt.cam_optim_until_iter:
                        Lpose = opt.lambda_pose * (
                                    torch.abs(differentiable_cam.T - differentiable_cam.T_origin).mean() +
                                    torch.abs(differentiable_cam.q - differentiable_cam.q_origin).mean()
                                )
                        loss += Lpose
                time_logger.update(f"{batch_idx} - pose loss")

                #* depth loss
                if iteration > opt.densify_from_iter and opt.lambda_depth > 0 and viewpoint_cam.depth is not None:
                    gt_depth = viewpoint_cam.depth.cuda().squeeze()
                    depth = render_pkg["depth"].squeeze()
                    depth_mask = torch.logical_and(depth > 1e-10, gt_depth > 1e-10)
                    gt_depth = 1.0 / (gt_depth + 1e-6)
                    depth = 1.0 / (depth + 1e-6)
                    valid_d_gt = gt_depth[depth_mask]
                    mean = valid_d_gt.mean()
                    std = valid_d_gt.std() + 1e-6
                    gt_depth_norm = (gt_depth - mean) / std
                    depth_norm = (depth - mean) / std
                    diff = depth_norm[depth_mask] - gt_depth_norm[depth_mask]
                    Ldepth = depth_l1_weight(iteration) * diff.abs().mean()
                    loss += Ldepth
                time_logger.update(f"{batch_idx} - depth loss")

                # flow loss - not used
                if opt.lambda_flow > 0 and viewpoint_cam.flow is not None:
                    render_flow = render_pkg["flow"] # (2,h,w)
                    gt_flow = viewpoint_cam.flow.cuda()
                    large_motion_threshold = 0.2
                    large_motion_mask = torch.norm(gt_flow, p=2, dim=-1) > large_motion_threshold
                    if large_motion_mask.sum() != 0:
                        render_flow = render_flow.permute(1,2,0) # (h,w,2)
                        loss += flow_l1_weight(iteration) * torch.norm((gt_flow - render_flow)[large_motion_mask], p=2, dim=-1).mean()
                time_logger.update(f"{batch_idx} - flow loss")

                # motion loss - not used
                if gaussians.gaussian_dim == 4 and opt.lambda_motion > 0:
                    if iteration <= opt.densify_from_iter or opt.lambda_rigid <= 0:
                        _, velocity = gaussians.get_current_covariance_and_mean_offset(1.0, gaussians.get_t + 0.1)
                    loss += opt.lambda_motion * velocity.norm(p=2, dim=1).mean()
                time_logger.update(f"{batch_idx} - motion loss")

                # Gaussian LifeSpan Regularization: Longer, Better - not used
                if opt.lambda_lifespan > 0:
                    lifespan = gaussians.get_lifespan()
                    loss += opt.lambda_lifespan * l1_loss(1.0 / (lifespan+1e-6), torch.zeros_like(lifespan))
                time_logger.update(f"{batch_idx} - lifespan loss")

                #! Draw Grad from Real Image Only (for densification)
                loss = loss / batch_size
                point_grad = t_grad = None
                if midpoint:
                    # Never let generated views alter poses, opacity, temporal parameters, higher SH or growth stats.
                    loss.backward(inputs=(gaussians._features_dc, gaussians._xyz))
                    if iteration < opt.iterations:
                        contributions.observe(gaussians, loss, Ldepth)
                elif collect and (batch_size > 1 or not dataset.video_recovery):
                    if reuse_backward:
                        point_grad, t_grad = backward_with_stats(loss, viewspace_point_tensor, gaussians._t)
                    else:
                        loss_real = (Ll1 + Lssim + Llpips) / batch_size
                        grad, t_grad = torch.autograd.grad(loss_real, [viewspace_point_tensor, gaussians._t], retain_graph=True)
                        point_grad = grad[:, :2].norm(dim=-1)
                        t_grad = t_grad[:, 0].detach() if gaussians.gaussian_dim == 4 else None
                        loss.backward()
                        del grad, loss_real
                else:
                    loss.backward()

                time_logger.update(f"{batch_idx} - loss backward")
                losses = {"Ll1": Ll1.detach(), "Lssim": Lssim.detach(), "Llpips": Llpips.detach(),
                          "Lhexplane": Lhexplane.detach(), "Ltv": tv_loss.detach(),
                          "Lpose": Lpose.detach(), "Ldepth": Ldepth.detach()}
                return ViewResult(loss.detach(), losses, image.detach(), gt_image, visibility_filter, radii,
                                  viewspace_point_tensor, point_grad, t_grad)

            if dual:
                results = dual.backward(pool, backward_sample, batch_data, smoke_step=iteration if smoke else None)
                if smoke:
                    previous = check_smoke_gradients(gaussians)
            else:
                queue_second_target(batch_data, cache, None if consensus else perceptual_loss)
                results = [backward_sample(i, batch_data[i], gaussians, training_differentiable_cams, background)
                           for i in range(batch_size)]
            stats = real_view_stats(results, background.device) if grow and batch_size > 1 else None
            last = results[-1]
            loss, loss_dict = last.loss, last.losses
            viewpoint_cam = batch_data[-1][1]
            time_logger.update(f"Batch Grad")

            if report:
                iter_end.record()

            if shared_tv is not None and not viewpoint_cam.is_true_image:
                # Report the last sample's original penalty, not its batch weighting.
                loss_dict["Ltv"] = shared_tv.to(loss.device, non_blocking=True)
                loss = loss + loss_dict["Ltv"] / batch_size

            with torch.no_grad():
                #! Calculate EMA Losses
                ema.mul_(0.6).add_(torch.stack((loss, loss_dict["Ll1"], loss_dict["Llpips"])), alpha=0.4)

                if iteration % 10 == 0:
                    metrics = ema
                    if not consensus or viewpoint_cam.is_true_image:
                        metrics = torch.cat((ema, psnr(last.image, last.gt).mean().reshape(1)))
                    ema_loss_for_log, ema_l1loss_for_log, ema_lpipsloss_for_log, *quality = metrics.tolist()
                    postfix = {
                        "Loss": f"{ema_loss_for_log:.{7}f}",
                        "N": f"{gaussians.get_xyz.shape[0]}",
                        "PSNR": f"{quality[0]:.2f}" if quality else "-",
                        "Ll1": f"{ema_l1loss_for_log:.{4}f}",
                        "Llpips": f"{ema_lpipsloss_for_log:.{4}f}",
                    }
                    progress_bar.set_postfix(postfix)
                    progress_bar.update(10)
                if iteration == opt.iterations:
                    progress_bar.close()

                #! Log
                if report:
                    iter_end.synchronize()
                    training_report(tb_writer, iteration, loss, l1_loss, iter_start.elapsed_time(iter_end),
                                    testing_iterations, scene, gaussians, differentiable_render_with_hexplane, (pipe, background),
                                    training_dataset, testing_dataset, perceptual_loss, loss_dict)
                time_logger.update(f"Log")
                #! Save
                if not dataset.video_recovery and (iteration in saving_iterations or iteration == opt.cam_optim_until_iter):
                    scene.save(gaussians, iteration)
                    if (iteration in saving_iterations and iteration < opt.cam_optim_until_iter):
                        save_pose(os.path.join(pose_path, f'pose_{iteration}.json'), training_differentiable_cams,
                                    os.path.join(dataset.source_path, dataset.transforms_file))
                    if (iteration == opt.cam_optim_until_iter):
                        save_pose(os.path.join(pose_path, f'pose_{opt.cam_optim_until_iter}_final.json'), training_differentiable_cams,
                                    os.path.join(dataset.source_path, dataset.transforms_file))
                time_logger.update(f"Save")
                if dataset.video_recovery:
                    # The suspended loader also holds this list until the next iteration.
                    batch_data.clear()
                    del loss, loss_dict
                #! Densification
                if grow:
                    # Keep track of max radii in image-space for pruning
                    if single_stats or stats is not None or not dataset.video_recovery:
                        visibility_filter, radii = stats[:2] if stats is not None else (last.visible, last.radii)
                        maxima = gaussians.max_radii2D
                        maxima.copy_(torch.where(visibility_filter, torch.maximum(maxima, radii), maxima))
                        del maxima, visibility_filter, radii
                    if single_stats:
                        gaussians.add_densification_stats(last.points, last.visible, gaussians._t.grad if gaussians.gaussian_dim == 4 else None)
                    elif stats is not None:
                        gaussians.add_densification_stats_grad(stats[2], stats[0], stats[3], denom=stats[4])
                del stats, results, last
                if grow:
                    if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                        gaussians.densify_and_prune(opt.densify_grad_threshold, opt.thresh_opa_prune, scene.cameras_extent, size_threshold, opt.densify_grad_t_threshold)

                    if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                        logger.info(f"reset opacity")
                        gaussians.reset_opacity()
                time_logger.update(f"Densification")

            #! Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                if smoke:
                    check_smoke_update(gaussians, previous)
                    smoke_updates += 1
                if dual:
                    dual.after_step()
                gaussians.optimizer.zero_grad(set_to_none = True)
                if pipe.env_map_res and iteration < pipe.env_optimize_until:
                    env_map_optimizer.step()
                    env_map_optimizer.zero_grad(set_to_none = True)
                time_logger.update(f"Optimize")
            elif dataset.video_recovery:
                gaussians.optimizer.zero_grad(set_to_none=True)

            if dataset.video_recovery:
                phase = training_phase(iteration + 1, len(gaussians.get_xyz), opt, hyper)
                if phase != cache.phase:
                    retire_video_state(gaussians, iteration + 1, opt)

            if dataset.video_recovery and not smoke and not evaluation and iteration in checkpoints.MILESTONES:
                if dual:
                    dual.synchronize()
                if iteration == opt.cam_optim_until_iter:
                    save_pose(os.path.join(pose_path, f'pose_{iteration}_final.json'), training_differentiable_cams,
                              os.path.join(dataset.source_path, dataset.transforms_file))
                state = training_state(scene_id, iteration, training_differentiable_cams, training_dataloader, sampler)
                if mixed:
                    state["artifixer"] = contributions.report()
                if direct and iteration == opt.iterations:
                    from preprocess.direct import transfer

                    cache.resize(0)
                    state["direct_texture"] = transfer(training_dataset.viewpoint_stack, training_differentiable_cams,
                                                       gaussians, pipe, background, differentiable_render_with_hexplane)
                scene.save(gaussians, iteration, state)
                del state

            #! Efficiency Analysis
            if dataset.video_recovery:
                end_window = iteration == timed_from + 50
                if dual and (iteration in (first_iter, opt.iterations) or end_window):
                    dual.report(iteration, (cache, peer_cache))
                if end_window:
                    torch.cuda.synchronize()
                    rate = 50 / (perf_counter() - start)
                    peak = torch.cuda.max_memory_allocated() / 1024**3
                    reserved = torch.cuda.max_memory_reserved() / 1024**3
                    logger.info(f"Gaussian steps {timed_from + 1}-{iteration} ({len(gaussians.get_xyz)} points): "
                                f"{rate:.2f} steps/s, PyTorch peak {peak:.2f} GiB allocated, {reserved:.2f} GiB reserved, "
                                f"{cache.report(hits, misses)}")
                if (iteration == timed_from or end_window or iteration % 100 == 0 or phase != cache.phase
                        or len(gaussians.get_xyz) != cache.points):
                    plan_memory(phase, warmup=iteration < first_iter + 9)
                if iteration == timed_from:
                    if dual:
                        dual.synchronize()
                    else:
                        torch.cuda.synchronize()
                    hits, misses = cache.hits.copy(), cache.misses.copy()
                    start = perf_counter()
                elif end_window:
                    timed_from = (iteration // 1000 + 1) * 1000 + 10
            if iteration % 500 == 0:
                time_logger.show()
            time_logger.reset()

            #! update iteration
            iteration += 1

    if not dataset.video_recovery:
        scene.save(gaussians, opt.iterations)
    if tb_writer:
        tb_writer.close()
    if smoke:
        write_smoke_receipt(dataset.model_path, scene_id, dual, smoke_updates, smoke_wan)
    if evaluation:
        evaluation.finish(dual)

def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    # Set up output folder
    logger.info("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        # Set up tensorboard folder
        tb_folder = os.path.join(args.model_path, 'runs')
        assert len(args.experiment_name)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = os.path.join(tb_folder, f"{args.experiment_name}_{timestamp}")
        tb_writer = SummaryWriter(log_dir=log_dir)
    else:
        logger.warning("Tensorboard not available: not logging progress")
    return tb_writer

def prepare_logger(model_path):
    # Set up logger
    log_foldername = os.path.join(model_path, 'log')
    os.makedirs(log_foldername, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_filename = os.path.join(log_foldername, f"log_{timestamp}.log")
    logger.info(f"Training Log save to {log_filename}")

    logger.add(log_filename, level="DEBUG", backtrace=True, diagnose=True)
    # 将未捕获异常输出到日志文件
    def log_exception(exc_type, exc_value, exc_traceback):
        logger.opt(exception=(exc_type, exc_value, exc_traceback)).error("Unhandled exception")
    sys.excepthook = log_exception

    return log_filename


def training_report(tb_writer, iteration, loss, l1_loss, elapsed, testing_iterations, scene : Scene, gaussians, renderFunc, renderArgs,
                    training_dataset, testing_dataset, lpipsFunc, loss_dict=None):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        tb_writer.add_scalar('total_points', gaussians.get_xyz.shape[0], iteration)
        if loss_dict is not None:
            for key, value in loss_dict.items():
                tb_writer.add_scalar(f'train_loss_patches/{key}', value.item(), iteration)

    psnr_test_iter = 0.0
    psnr_train_iter = 0.0
    # Report test and samples of training set
    if iteration in testing_iterations:
        validation_configs = (
            {
                'name'    : 'train',
                'cameras' : [training_dataset[idx % len(training_dataset)] for idx in range(5, 30, 5)],
                'differentiable_cameras': scene.getTrainDifferentiableCameras(),
            },
            {
                'name'    : 'test',
                'cameras' : [testing_dataset[idx % len(testing_dataset)] for idx in range(5, 30, 5)],
                'differentiable_cameras': scene.getTestDifferentiableCameras(),
            }
        )

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                ssim_test = 0.0

                differentiable_cams = config['differentiable_cameras']
                for idx, batch_data in enumerate(tqdm(config['cameras'])):
                    gt_image, viewpoint, _ = batch_data
                    gt_image = gt_image.cuda()
                    viewpoint = viewpoint.cuda()
                    differentiable_cam = differentiable_cams.get_camera(viewpoint.camera_id)
                    render_pkg = renderFunc(viewpoint, differentiable_cam, gaussians, *renderArgs, apply_distortion=False)
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0)

                    if idx < 5:
                        grid = [gt_image, image]
                        grid = make_grid(grid, nrow=1)
                        log_dir = os.path.join(scene.model_path, f"log/{config['name']}")
                        os.makedirs(log_dir, exist_ok=True)
                        image_name = viewpoint.image_name.split('.')[0]
                        if 'frame' in image_name:
                            timestamp = viewpoint.file_path.split('/')[1].split('_')[-1] # "preprocess/time_0030/diffusion_rcm3/frame_00036.png"
                            for i_distort, distortion_meta in enumerate(gaussians._distortion_meta):
                                if viewpoint.timestamp >= distortion_meta["start"] and viewpoint.timestamp < distortion_meta["end"]:
                                    break
                            try:
                                image_name = image_name + '_' + timestamp + '_' + str(i_distort)
                            except:
                                image_name = image_name + '_' + timestamp
                        torchvision.utils.save_image(grid[None], os.path.join(log_dir, f"{iteration}_"+image_name+f".png"))

                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    ssim_test += ssim(image, gt_image).mean().double()

                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                ssim_test /= len(config['cameras'])

                logger.info(f"[ITER {iteration}] Evaluating {config['name']}: L1 {l1_test} PSNR {psnr_test}")
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - ssim', ssim_test, iteration)
                if config['name'] == 'test':
                    psnr_test_iter = psnr_test.item()
                elif config['name'] == 'train':
                    psnr_train_iter = psnr_test.item()

        torch.cuda.empty_cache()
    return psnr_test_iter, psnr_train_iter

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)
    parser.add_argument("--config", type=str,
                        help="Path to YAML config file. Values override argparse defaults.")
    parser.add_argument('--debug_from', type=int, default=-1,
                        help="Enable pipeline debug mode starting from this iteration. -1 to disable.")
    parser.add_argument('--detect_anomaly', action='store_true', default=False,
                        help="Enable torch autograd anomaly detection (slow, use for debugging NaNs).")
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[10, 1_000, 3_000, 7_000, 10_000, 15_000, 30_000],
                        help="Iterations at which to run evaluation and save visualizations.")
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000],
                        help="Iterations at which to save a point cloud checkpoint. Final iteration is always appended.")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-iteration stdout output.")
    parser.add_argument("--start_checkpoint", type=str, default=None,
                        help="Resume from a .pth checkpoint.")
    parser.add_argument("--resume_training", type=bool, default=True,
                        help="When loading a checkpoint, restore optimizer state and continue from saved iteration.")

    # These parameters are typically set via config; defaults here are only
    # used when running without a config file (e.g. quick CLI experiments).
    # action='store_true' flags cannot be None, so they default to False.
    parser.add_argument("--gaussian_dim", type=int, default=None,
                        help="Gaussian dimension: 3 for static 3DGS, 4 for dynamic 4DGS (adds temporal coordinate t).")
    parser.add_argument("--time_duration", nargs=2, type=float, default=None,
                        help="Time range [t_start, t_end] of the sequence before frame_ratio scaling.")
    parser.add_argument('--num_pts', type=int, default=None,
                        help="Number of initial Gaussian points sampled from the point cloud.")
    parser.add_argument('--num_pts_ratio', type=float, default=None,
                        help="Fraction of num_pts to actually use (useful for ablations).")
    parser.add_argument("--rot_4d", action="store_true",
                        help="Use 4D rotations (6DOF) for dynamic Gaussians. Only effective when gaussian_dim=4.")
    parser.add_argument("--force_sh_3d", action="store_true",
                        help="Force 3D spherical harmonics even in 4D mode (disables temporal SH).")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Number of views rendered per gradient step. Gradients are averaged across the batch.")
    parser.add_argument("--seed", type=int, default=6666,
                        help="Random seed for reproducibility.")
    parser.add_argument("--target_cam", nargs="+", type=str, default=[],
                        help="Restrict training/testing to these camera names. Empty means all cameras.")
    parser.add_argument("--target_ts_train", nargs="+", type=int, default=None,
                        help="Target timestamp indices for training views. -1 loads all timestamps. "
                             "Two values [start_frame_id, end_frame_id] define a range; multiple values select specific frames.")
    parser.add_argument("--target_ts_test", nargs="+", type=int, default=None,
                        help="Target timestamp indices for test views. Same format as target_ts_train.")

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    #! Merge Config
    cfg = OmegaConf.load(args.config)
    def recursive_merge(key, host):
        if key == "kplanes_config" or key == "start_checkpoint":
            setattr(args, key, host[key])
        elif isinstance(host[key], DictConfig):
            for key1 in host[key].keys():
                recursive_merge(key1, host[key])
        else:
            assert hasattr(args, key), key
            setattr(args, key, host[key])
    for k in cfg.keys():
        recursive_merge(k, cfg)

    # Apply fallback defaults for config-driven params if neither config nor
    # CLI provided a value (e.g. running without a full config file).
    _DEFAULTS = {
        "gaussian_dim":    4,
        "time_duration":   [0.0, 1.0],
        "num_pts":         300_000,
        "num_pts_ratio":   1.0,
        "batch_size":      1,
        "target_ts_train": [-1],
        "target_ts_test":  [0],
    }
    for _k, _v in _DEFAULTS.items():
        if getattr(args, _k) is None:
            setattr(args, _k, _v)

    setup_seed(args.seed)

    logger.info("Optimizing " + args.model_path)
    prepare_logger(args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)
    TENSORBOARD_FOUND = False

    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    try:
        logger.info("Training started.")
        training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.start_checkpoint, args.resume_training, args.debug_from,
                args.gaussian_dim, args.time_duration, args.num_pts, args.num_pts_ratio, args.rot_4d, args.force_sh_3d, args.batch_size,
                args.target_cam, args.target_ts_train, args.target_ts_test, hyper=hp.extract(args))
    except torch.cuda.OutOfMemoryError as error:
        raise SystemExit(f"GPU memory exhausted during Gaussian training. Free other GPU workloads or use a "
                         f"larger GPU. For video runs retry with --resume.\n{error}") from error
    except KeyboardInterrupt:
        logger.warning("Program interrupted by user (Ctrl+C).")
        raise
    logger.info("Training complete; log file retained.")
