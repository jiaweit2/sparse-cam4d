"""Memory budgeting and continuation state for a prepared video scene."""
import random

import numpy as np
import torch
from loguru import logger


def training_memory_plan(points, available, demand, peak_workspace=0):
    """Prefer a full FP32 forward, then cache images using the remaining headroom."""
    # Budget for Adam, rasterization, allocator fragmentation and topology changes.
    # The 600k densification threshold can be exceeded by the last split.
    per_point = 10 * 1024
    budget = available - 5 * 1024**3 - max(0, points - 600_000) * per_point
    workspace = max(points * per_point, peak_workspace)
    if workspace > budget:
        return (262144 if budget >= 262144 * per_point else 131072), 0
    block = 128 * 1024**2
    remaining = budget - workspace
    return 0, min(demand, remaining // block * block)


def adjust_training_memory(model, cache, *, warmup=False):
    device = cache.device
    free, total = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    # Driver free excludes reserved memory. Don't count pending frees or split
    # fragments as reusable, and add back only live, evictable cache storage.
    allocated = stats["allocated_bytes.all.current"]
    active = max(stats["active_bytes.all.current"], allocated)
    idle = max(0, stats["reserved_bytes.all.current"] - active - stats["inactive_split_bytes.all.current"])
    available = min(free + idle, total - active) + min(allocated, cache.used)
    peak = max(stats["active_bytes.all.peak"], stats["allocated_bytes.all.peak"])
    workspace = 0 if warmup else max(0, peak - active)
    points = len(model.get_xyz)
    demand = cache.rgb_demand if warmup else cache.demand
    chunk, limit = training_memory_plan(points, available, demand, workspace)
    if cache.concurrent:
        # Reserve transient AlexNet activations and stream workspaces without
        # trading away a full-cloud forward or the RGB working set.
        parallel_chunk, parallel_limit = training_memory_plan(points, available - 1024**3, demand, workspace)
        overlap = not warmup and not parallel_chunk and parallel_limit >= cache.rgb_demand
        if overlap != cache.overlap:
            logger.info(f"Second-view CUDA target overlap: {'enabled' if overlap else 'sequential (memory pressure)'}")
        cache.overlap = overlap
        if overlap:
            limit = parallel_limit
    fields = model._distortion_list
    if limit != cache.limit or (fields and chunk != fields[0].chunk_size):
        mode = f"recompute in chunks of {chunk}" if chunk else "full cloud"
        logger.info(f"{device}: {points} Gaussians, {mode}, cache budget {limit // 1024**2} MiB "
                    f"of {cache.demand // 1024**2} MiB useful, {available / 1024**3:.2f} GiB usable")
    cache.resize(limit)
    torch.cuda.reset_peak_memory_stats(device)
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
