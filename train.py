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
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import NamedTuple
import torch
from torch import nn
from utils.loss_utils import CompiledSSIM, l1_loss, ssim, PerceptualLoss, l2_loss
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
from utils.data_utils import DeviceImageCache, generate_dataloader
from utils import checkpoints
from utils.video_training import (adjust_training_memory, can_grow, restore_training_state, retire_training_state,
                                  set_trainable, training_phase, training_state)
from utils.dual_training import DualTraining
from preprocess.runtime import training_flag, training_memory_mode, training_workers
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


class SampleResult(NamedTuple):
    loss: torch.Tensor
    losses: dict
    image: torch.Tensor
    gt: torch.Tensor
    visible: torch.Tensor
    radii: torch.Tensor
    points: torch.Tensor
    point_grad: torch.Tensor | None
    time_grad: torch.Tensor | None


@torch.no_grad()
def real_view_stats(results, device):
    real = [r for r in results if r.point_grad is not None]
    if not real:
        return None
    radii = torch.stack([r.radii.to(device, non_blocking=True) for r in real])
    count = (radii > 0).sum(0)

    def normalized(gradients):
        total = torch.stack([g.to(device, non_blocking=True) for g in gradients]).sum(0)
        return (total * len(results) / count.clamp_min(1)).unsqueeze(1)

    point_grad = normalized([r.point_grad for r in real])
    time_grad = normalized([r.time_grad for r in real]) if real[0].time_grad is not None else None
    return count > 0, radii.amax(0), point_grad, time_grad, len(real)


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


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint, resume_training, debug_from,
             gaussian_dim, time_duration, num_pts, num_pts_ratio, rot_4d, force_sh_3d, batch_size,
             target_cam, target_ts_train, target_ts_test, hyper):

    #! Time Duration Normalization
    time_duration = [time_duration[0] / dataset.frame_ratio,  time_duration[1] / dataset.frame_ratio]

    first_iter = 1
    continuation = None
    scene_id = None
    if dataset.video_recovery:
        if gaussian_dim != 4 or not dataset.weighted_sample or dataset.loader_workers or pipe.env_map_res:
            raise ValueError("Video recovery requires the generated 4D scene, stratified sampler and in-process loader")
        scene_id = (Path(dataset.source_path) / checkpoints.PREPARED).read_text().strip()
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
                                 sh_degree_t=2 if pipe.eval_shfs_4d else 0, distortion_args=hyper, frame_ratio=dataset.frame_ratio, Ntime=dataset.Ntime)
    training_differentiable_cams = scene.getTrainDifferentiableCameras()
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    if checkpoint:
        if dataset.video_recovery:
            # Legacy saves can tag even frozen state as CUDA storage.
            model_params, saved_step = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        else:
            model_params, saved_step = torch.load(checkpoint)
        continuation = gaussians.restore(model_params, opt, training_differentiable_cams,
                                         iteration=saved_step, resume_training=resume_training,
                                         video_device=background.device if dataset.video_recovery else None)
        del model_params
        if dataset.video_recovery != (continuation is not None) or (dataset.video_recovery and not resume_training):
            raise ValueError("Checkpoint and training configuration disagree about video recovery")
        # Legacy snapshots were written before densification and the optimizer step.
        first_iter = saved_step + 1 if dataset.video_recovery else max(1, saved_step)
        logger.info(f"Loaded {checkpoint} at iteration {saved_step}")
    else:
        initialize_gaussians(gaussians, scene, opt, hyper, target_ts_train)
        if dataset.video_recovery:
            retire_training_state(gaussians, first_iter, opt)
            gaussians.pack_sh()

    #! set event for timing
    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    #! set ema for logging
    ema = None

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
    if not len(training_dataloader):
        raise ValueError("Not enough training samples for a complete camera batch")

    #! Init Loss Function and Loss Weight
    logger.info(f"Init Perceptual Loss with {dataset.lpips_net}")
    perceptual_loss = PerceptualLoss(dataset.lpips_net, device=background.device, spatial=dataset.lpips_spatial)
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
    if continuation is not None:
        epoch, offset = restore_training_state(continuation, scene_id, saved_step, training_differentiable_cams,
                                               training_dataloader, sampler)
        del continuation

    switches = {first_iter, opt.cam_optim_from_iter + 1, opt.cam_optim_until_iter + 1,
                hyper.distortion_optim_from_iter + 1, opt.densify_until_iter}

    def batches():
        nonlocal epoch, offset
        while True:
            if sampler is not None:
                sampler.set_epoch(epoch, offset)
                offset = 0
            epoch += 1
            yield from training_dataloader

    workers = training_workers() if dataset.video_recovery else 1
    prefetch = dataset.video_recovery and training_flag("PREFETCH", default=True)
    compile_ssim = dataset.video_recovery and training_flag("COMPILE") and opt.lambda_dssim > 0
    ssim_kernels = [CompiledSSIM() if compile_ssim else None for _ in range(workers)]
    overlap = workers == 2 and training_flag("OVERLAP")
    if workers == 2 and (batch_size != 2 or not rot_4d or pipe.convert_SHs_python or pipe.compute_cov3D_python):
        raise ValueError("Dual T4 training requires the generated two-view native 4D rasterizer configuration")
    logger.info(f"Gaussian training: {workers} device(s), {batch_size} views per step, one scene")
    if dataset.video_recovery:
        logger.info(f"Training prefetch={prefetch}, compile SSIM={compile_ssim}, gradient overlap={overlap}")
    with (ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-1") as pool,
          ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-read") as reads):
        dual = None
        if workers == 2:
            device = torch.device("cuda:1") if background.is_cuda else background.device
            dual = DualTraining(pool, gaussians, training_differentiable_cams, background, perceptual_loss, device,
                                overlap=overlap)
        models = [gaussians, dual.peer] if dual else [gaussians]
        caches = []
        if dataset.video_recovery:
            mode = training_memory_mode()
            logger.info(f"Gaussian training memory: {mode} (configured chunk {hyper.distortion_chunk_size})")
            if mode == "auto":
                caches = [DeviceImageCache(
                    model.get_xyz.device, training_dataset.viewpoint_stack, ssim=bool(opt.lambda_dssim),
                    lpips=opt.lambda_lpips > 0 and dataset.lpips_net == "alex" and dataset.lpips_spatial,
                    rank=rank, workers=workers) for rank, model in enumerate(models)]
                training_dataset.device_caches = caches
                training_dataloader.pin_memory = False  # Cached batches already contain device tensors.
        warmup_end = timed_from = first_iter + 9

        def plan_memory(step):
            phase = training_phase(step + 1, opt, hyper)
            growing = can_grow(step + 1, len(gaussians.get_xyz), opt)
            for rank, cache in enumerate(caches):
                adjust_training_memory(models[rank], cache, hyper.distortion_chunk_size, warmup=step < warmup_end,
                                       phase=phase, growing=growing)
                # A topology change can trigger replanning inside a measured window.
                if not timed_from < step < timed_from + 50:
                    torch.cuda.reset_peak_memory_stats(rank)
            return len(gaussians.get_xyz)

        memory_points = plan_memory(first_iter - 1) if caches else None
        stream = batches()
        frozen_tv = None
        for iteration in range(first_iter, opt.iterations + 1):
            batch_data = next(stream)
            if prefetch and iteration < opt.iterations:
                # The sampler's order already excludes the restored epoch prefix.
                next_slot = ((iteration - 1) % len(training_dataloader) + 1) * batch_size - sampler.offset
                training_dataset.prefetch(sampler.order[next_slot:next_slot + batch_size], reads)
            if iteration in switches:
                set_trainable(iteration, gaussians, training_differentiable_cams, opt, hyper)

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

            densifying = can_grow(iteration, len(gaussians.get_xyz), opt)
            time_logger.update('before_batch_iter')
            regularize = (opt.lambda_hexplane > 0 and len(gaussians._distortion_list) > 0
                          and iteration > hyper.distortion_optim_from_iter)
            swapped = dual and training_dataset.swap_for_cache(batch_data[0][1], batch_data[1][1])
            shared_count = sum(not view.is_true_image for _, view, _ in batch_data) if dual and regularize else 0
            shared_tv = None

            def backward_sample(batch_idx, sample, gaussians, cameras, background, perceptual_loss):
                nonlocal shared_tv, frozen_tv
                #! Load Data
                cache = caches[batch_idx % workers] if caches else None
                gt_image, viewpoint_cam, alpha_mask = sample
                if not dataset.video_recovery or not gt_image.is_cuda:
                    gt_image = gt_image.cuda(non_blocking=True)
                    alpha_mask = alpha_mask.cuda(non_blocking=True)
                if not dataset.video_recovery:
                    viewpoint_cam = viewpoint_cam.cuda()
                differentiable_cam = cameras.get_camera(viewpoint_cam.camera_id)
                time_logger.update(f"{batch_idx} - load data")

                #! Render with Distortion Fields
                render_pkg = differentiable_render_with_hexplane(
                    viewpoint_cam, differentiable_cam, gaussians, pipe, background,
                    apply_distortion=(iteration >= hyper.distortion_optim_from_iter), # apply distortion fields after warmup stage
                    time_logger=time_logger, batch_idx=batch_idx
                )
                #! Get Render Results
                image, viewspace_point_tensor, visibility_filter, radii = \
                    render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
                time_logger.update(f"{batch_idx} - render")

                #! Init Loss
                loss = background.new_zeros(())

                #* RGB Loss *#
                Ll1 = Lssim = Llpips = loss.new_zeros(())
                if viewpoint_cam.is_true_image:
                    Ll1 = (1.0 - opt.lambda_dssim) * l1_loss(image, gt_image) # (3, h, w)
                    if opt.lambda_dssim:
                        Lssim = opt.lambda_dssim * (1.0 - ssim(image, gt_image, cache=cache, view=viewpoint_cam,
                                                              kernel=ssim_kernels[batch_idx % workers]))
                else:
                    if opt.lambda_lpips > 0:
                        weight = lpips_weight(iteration) if dataset.lpips_decay else opt.lambda_lpips
                        Llpips = weight * perceptual_loss(image[None].float(), gt_image[None].float(), normalize=True,
                                                         mask=alpha_mask, cache=cache, view=viewpoint_cam).sum()/alpha_mask.sum()
                        Llpips *= 0.5
                        Ll1 = 0.02 * (1.0 - opt.lambda_dssim) * l1_loss(image, gt_image, mask=alpha_mask)
                    else:
                        Ll1 = (1.0 - opt.lambda_dssim) * l1_loss(image, gt_image, mask=alpha_mask) # (3, h, w)
                        if opt.lambda_dssim:
                            Lssim = opt.lambda_dssim * (1.0 - ssim(image, gt_image, mask=alpha_mask))
                loss += Ll1 + Lssim + Llpips
                time_logger.update(f"{batch_idx} - rgb loss")

                #* Distortion Field Loss *#
                batch_tv = None
                tv_loss = loss.new_zeros(())
                Lhexplane = loss.new_zeros(())
                if regularize and ((shared_count and batch_idx == 0) or (not dual and not viewpoint_cam.is_true_image)):
                    if frozen_tv is None:
                        tv_loss, _ = gaussians.compute_regulation(hyper.time_smoothness_weight, hyper.l1_time_planes, hyper.plane_tv_weight)
                        if dataset.video_recovery and 0 <= opt.densify_until_iter <= iteration:
                            frozen_tv = tv_loss.detach()
                    else:
                        tv_loss = frozen_tv
                    if shared_count:
                        shared_tv = tv_loss.detach()
                        tv_loss = tv_loss * shared_count
                        if swapped:
                            # The primary now renders the reported sample. Keep
                            # its scene-wide penalty out of the per-view metric.
                            batch_tv, tv_loss = tv_loss, loss.new_zeros(())
                if regularize and not viewpoint_cam.is_true_image:
                    #* Hexplane TV Loss (Canonical) *#
                    if hyper.zero_canonical_weight > 0:
                        dx, ds, dr, do = render_pkg["distort_dx"], render_pkg["distort_ds"], render_pkg["distort_dr"], render_pkg["distort_do"]
                        zero_tensor = loss.new_zeros(())
                        Lhexplane += l2_loss(dx, torch.zeros_like(dx)) if dx is not None else zero_tensor
                        Lhexplane += l1_loss(ds, torch.zeros_like(ds)) if ds is not None else zero_tensor
                        Lhexplane += l1_loss(dr, torch.zeros_like(dr)) if dr is not None else zero_tensor
                        Lhexplane += l1_loss(do, torch.zeros_like(do)) if do is not None else zero_tensor
                        Lhexplane = hyper.zero_canonical_weight * Lhexplane
                loss += Lhexplane + tv_loss
                time_logger.update(f"{batch_idx} - distortion loss")

                #* Pose Optimization Regularization *#
                Lpose = loss.new_zeros(())
                if opt.lambda_pose > 0:
                    if iteration > opt.cam_optim_from_iter and iteration <= opt.cam_optim_until_iter:
                        Lpose = opt.lambda_pose * (
                                    torch.abs(differentiable_cam.T - differentiable_cam.T_origin).mean() +
                                    torch.abs(differentiable_cam.q - differentiable_cam.q_origin).mean()
                                )
                loss += Lpose
                time_logger.update(f"{batch_idx} - pose loss")

                #* depth loss
                Ldepth = loss.new_zeros(())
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
                Lflow = loss.new_zeros(())
                if opt.lambda_flow > 0 and viewpoint_cam.flow is not None:
                    render_flow = render_pkg["flow"].cuda() # (2,h,w)
                    gt_flow = viewpoint_cam.flow.cuda()
                    large_motion_threshold = 0.2
                    large_motion_mask = torch.norm(gt_flow, p=2, dim=-1) > large_motion_threshold
                    if large_motion_mask.sum() != 0:
                        render_flow = render_flow.permute(1,2,0) # (h,w,2)
                        Lflow = flow_l1_weight(iteration) * torch.norm((gt_flow - render_flow)[large_motion_mask], p=2, dim=-1).mean()
                loss += Lflow
                time_logger.update(f"{batch_idx} - flow loss")

                # motion loss - not used
                Lmotion = loss.new_zeros(())
                if gaussians.gaussian_dim == 4 and opt.lambda_motion > 0:
                    if iteration <= opt.densify_from_iter or opt.lambda_rigid <= 0:
                        _, velocity = gaussians.get_current_covariance_and_mean_offset(1.0, gaussians.get_t + 0.1)
                    Lmotion = opt.lambda_motion * velocity.norm(p=2, dim=1).mean()
                loss += Lmotion
                time_logger.update(f"{batch_idx} - motion loss")

                # Gaussian LifeSpan Regularization: Longer, Better - not used
                Llifespan = loss.new_zeros(())
                if opt.lambda_lifespan > 0:
                    lifespan = gaussians.get_lifespan()
                    Llifespan = opt.lambda_lifespan * l1_loss(1.0 / (lifespan+1e-6), torch.zeros_like(lifespan))
                loss += Llifespan
                time_logger.update(f"{batch_idx} - lifespan loss")

                #! Draw Grad from Real Image Only (for densification)
                point_grad = t_grad = None
                collect = densifying and viewpoint_cam.is_true_image
                # Real video samples have RGB + independent pose regularization.
                # Capture the incoming time gradient before leaf accumulation, not
                # the previous sample's gradient or a second rasterizer backward.
                reuse = (collect and dataset.video_recovery and not any(
                    (opt.lambda_depth, opt.lambda_flow, opt.lambda_motion, opt.lambda_lifespan)))
                if reuse:
                    viewspace_point_tensor.retain_grad()
                    incoming = []
                    hook = gaussians._t.register_hook(lambda grad: incoming.append(grad[:, 0].detach().clone()))
                elif collect:
                    loss_real = (Ll1+Lssim+Llpips) / batch_size
                    viewspace_point_tensor_grad, t_grad = torch.autograd.grad(loss_real, [viewspace_point_tensor, gaussians._t], retain_graph=True)
                    point_grad = torch.norm(viewspace_point_tensor_grad[:, :2], dim=-1)
                    t_grad = t_grad[:, 0].detach() if gaussians.gaussian_dim == 4 else None
                time_logger.update(f"{batch_idx} - autograd")

                #! Batched Loss Backward
                loss = loss / batch_size
                sample_loss = loss.detach()
                if batch_tv is not None:
                    loss = loss + batch_tv / batch_size
                try:
                    loss.backward()
                finally:
                    if reuse:
                        hook.remove()
                if reuse:
                    point_grad = torch.norm(viewspace_point_tensor.grad[:, :2], dim=-1)
                    t_grad, = incoming

                time_logger.update(f"{batch_idx} - loss backward")
                losses = {"Ll1": Ll1.detach(), "Lssim": Lssim.detach(), "Llpips": Llpips.detach(),
                          "Lhexplane": Lhexplane.detach(), "Ltv": tv_loss.detach(), "Lpose": Lpose.detach(),
                          "Ldepth": Ldepth.detach()}
                return SampleResult(sample_loss, losses, image.detach(), gt_image, visibility_filter, radii,
                                    viewspace_point_tensor, point_grad, t_grad)

            if dual:
                results = dual.backward(backward_sample, batch_data[::-1] if swapped else batch_data)
                if swapped:
                    results = results[::-1]
            else:
                results = [backward_sample(i, sample, gaussians, training_differentiable_cams, background, perceptual_loss)
                           for i, sample in enumerate(batch_data)]
            stats = real_view_stats(results, background.device) if densifying and batch_size > 1 else None
            last = results[-1]
            loss, loss_dict = last.loss, last.losses
            if shared_tv is not None and not batch_data[-1][1].is_true_image:
                # Report the last sample as before, not the owner's batch penalty.
                loss_dict["Ltv"] = shared_tv.to(loss.device, non_blocking=True)
                loss = loss + loss_dict["Ltv"] / batch_size
            time_logger.update(f"Batch Grad")

            iter_end.record()

            with torch.no_grad():
                metrics = torch.stack((loss, loss_dict["Ll1"], loss_dict["Llpips"]))
                if swapped:
                    # Keep the running average on the usual second device.
                    metrics = metrics.to(dual.device, non_blocking=True)
                ema = 0.4 * metrics if ema is None else 0.4 * metrics + 0.6 * ema

                if iteration % 10 == 0:
                    psnr_for_log = psnr(last.image, last.gt).mean().double()
                    ema_loss_for_log, ema_l1loss_for_log, ema_lpipsloss_for_log = ema.tolist()
                    postfix = {
                        "Loss": f"{ema_loss_for_log:.{7}f}",
                        "N": f"{gaussians.get_xyz.shape[0]}",
                        "PSNR": f"{psnr_for_log:.{2}f}",
                        "Ll1": f"{ema_l1loss_for_log:.{4}f}",
                        "Llpips": f"{ema_lpipsloss_for_log:.{4}f}",
                    }
                    progress_bar.set_postfix(postfix)
                    progress_bar.update(10)
                if iteration == opt.iterations:
                    progress_bar.close()

                #! Log
                if tb_writer or iteration in testing_iterations:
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
                #! Densification
                if densifying:
                    # Keep track of max radii in image-space for pruning
                    if batch_size == 1:
                        gaussians.max_radii2D[last.visible] = torch.maximum(gaussians.max_radii2D[last.visible], last.radii[last.visible])
                        gaussians.add_densification_stats(last.points, last.visible, gaussians._t.grad if gaussian_dim == 4 else None)
                    elif stats is not None:
                        visible, radii, point_grad, t_grad, count = stats
                        maxima = gaussians.max_radii2D
                        maxima.copy_(torch.where(visible, torch.maximum(maxima, radii), maxima))
                        gaussians.add_densification_stats_grad(point_grad, visible, t_grad, denom=count)
                        del maxima, visible, radii, point_grad, t_grad

                del stats, results, last, batch_data

                if densifying:
                    if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                        if dual and iteration < opt.iterations:
                            dual.before_topology_change()
                        gaussians.densify_and_prune(opt.densify_grad_threshold, opt.thresh_opa_prune, scene.cameras_extent, size_threshold, opt.densify_grad_t_threshold)

                    if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                        logger.info(f"reset opacity")
                        gaussians.reset_opacity()
                time_logger.update(f"Densification")

            #! Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                if dual:
                    dual.after_step()
                gaussians.optimizer.zero_grad(set_to_none = True)
                if pipe.env_map_res and iteration < pipe.env_optimize_until:
                    env_map_optimizer.step()
                    env_map_optimizer.zero_grad(set_to_none = True)
                time_logger.update(f"Optimize")
            elif dataset.video_recovery:
                gaussians.optimizer.zero_grad(set_to_none=True)
                if dual:
                    dual.sh_adam.zero_grad(set_to_none=True)

            if dataset.video_recovery and (iteration == opt.cam_optim_until_iter
                    or iteration + 1 == opt.densify_until_iter
                    or (densifying and not can_grow(iteration + 1, len(gaussians.get_xyz), opt))):
                retire_training_state(gaussians, iteration + 1, opt)

            if dataset.video_recovery and iteration in checkpoints.MILESTONES:
                if dual:
                    dual.verify()
                if iteration == opt.cam_optim_until_iter:
                    save_pose(os.path.join(pose_path, f'pose_{iteration}_final.json'), training_differentiable_cams,
                              os.path.join(dataset.source_path, dataset.transforms_file))
                state = training_state(scene_id, iteration, training_differentiable_cams, training_dataloader, sampler)
                scene.save(gaussians, iteration, state)
                del state

            #! Efficiency Analysis
            if iteration % 500 == 0:
                time_logger.show()
            time_logger.reset()

            if not dataset.video_recovery:
                continue
            start_window = iteration == timed_from
            end_window = iteration == timed_from + 50
            if start_window or end_window:
                for rank in range(workers):
                    torch.cuda.synchronize(rank)
            if end_window:
                rate = 50 / (perf_counter() - start)
                logger.info(f"Gaussian throughput ({workers} device(s), steps {timed_from + 1}-{iteration}, "
                            f"{len(gaussians.get_xyz)} points): {rate:.2f} steps/s")
                for rank in range(workers):
                    peak = torch.cuda.max_memory_allocated(rank) / 1024**3
                    reserved = torch.cuda.max_memory_reserved(rank) / 1024**3
                    details = f", {caches[rank].report(*cache_start[rank])}" if caches else ""
                    logger.info(f"cuda:{rank} PyTorch peak {peak:.2f} GiB allocated, {reserved:.2f} GiB reserved{details}")
                if dual and timed_from == warmup_end:
                    dual.verify()
                    logger.info("Replica SH coefficients and Adam state match")
            if caches and (start_window or end_window or iteration % 100 == 0
                           or training_phase(iteration + 1, opt, hyper) != caches[0].phase
                           or len(gaussians.get_xyz) != memory_points):
                memory_points = plan_memory(iteration)
            if start_window:
                if not caches:
                    for rank in range(workers):
                        torch.cuda.reset_peak_memory_stats(rank)
                cache_start = [(c.hits.copy(), c.misses.copy()) for c in caches]
                start = perf_counter()
            elif end_window:
                timed_from = (iteration // 1000 + 1) * 1000 + 10

    if not dataset.video_recovery:
        scene.save(gaussians, opt.iterations)
    if tb_writer:
        tb_writer.close()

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
