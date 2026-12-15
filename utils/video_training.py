"""Memory budgeting and continuation state for a prepared video scene."""
import random

import numpy as np
import torch
from loguru import logger


def training_memory_plan(points, available):
    """Prefer a full FP32 forward, then cache images using the remaining headroom."""
    # Budget for Adam, rasterization, allocator fragmentation and topology changes.
    # The 600k densification threshold can be exceeded by the last split.
    per_point = 10 * 1024
    budget = available - 5 * 1024**3 - max(0, points - 600_000) * per_point
    if points * per_point > budget:
        return (262144 if budget >= 262144 * per_point else 131072), 0
    block = 128 * 1024**2
    remaining = budget - points * per_point
    return 0, min(2304 * 1024**2, remaining // block * block)


def adjust_training_memory(model, cache):
    device = cache.device
    free, _ = torch.cuda.mem_get_info(device)
    # The allocator's idle blocks and the image cache can both be reclaimed.
    available = free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device) + cache.used
    points = len(model.get_xyz)
    chunk, limit = training_memory_plan(points, available)
    fields = model._distortion_list
    if limit != cache.limit or (fields and chunk != fields[0].chunk_size):
        mode = f"recompute in chunks of {chunk}" if chunk else "full cloud"
        logger.info(f"{device}: {points} Gaussians, {mode}, image cache <= {limit // 1024**2} MiB")
    cache.resize(limit)
    for field in fields:
        field.chunk_size = chunk


def training_state(scene_id, step, cameras, loader, sampler):
    epoch, offset = divmod(step, len(loader))
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "scene": scene_id,
        "poses": {cid: (cam.q.detach(), cam.T.detach()) for cid, cam in cameras.cameras.items()},
        "sampling": (sampler.seed, loader.batch_size, len(loader), epoch, offset),
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


@torch.no_grad()
def restore_training_state(state, scene_id, step, cameras, loader, sampler):
    epoch, offset = divmod(step, len(loader))
    if (state["scene"] != scene_id or list(state["poses"]) != list(cameras.cameras)
            or state["sampling"] != (sampler.seed, loader.batch_size, len(loader), epoch, offset)):
        raise ValueError("Checkpoint scene, camera order or training sampler does not match this run")
    for cid, (q, translation) in state["poses"].items():
        cam = cameras.get_camera(cid)
        cam.q.copy_(q)
        cam.T.copy_(translation)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    return epoch, offset * loader.batch_size


def set_trainable(step, gaussians, cameras, opt, hyper):
    pose = opt.lambda_pose > 0 and opt.cam_optim_from_iter < step <= opt.cam_optim_until_iter
    for camera in cameras.cameras.values():
        camera.requires_grad_(pose)
    active = step > hyper.distortion_optim_from_iter and (opt.densify_until_iter < 0 or step < opt.densify_until_iter)
    for distortion in gaussians._distortion_list:
        distortion.requires_grad_(active)
        # The fixed normalization bounds are calibration, not a trainable grid.
        distortion.deformation_net.grid.aabb.requires_grad_(False)
    logger.info(f"[ITER {step}] Optimize poses: {pose}, distortion: {active}")
