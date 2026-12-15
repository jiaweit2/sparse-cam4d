"""Training memory policy and continuation state for a prepared video scene."""
import random

import numpy as np
import torch
from loguru import logger


def training_memory_plan(points, available, original_chunk, demand, peak_workspace=0):
    """Budget the generated FP32 video field, not arbitrary benchmark networks."""
    # Allow for rasterization, Adam, topology/replica changes and checkpoint spikes.
    # 10 KiB per point allows for the two HexPlane scales, 128-wide MLP and backward.
    per_point = 10 * 1024
    budget = available - 5 * 1024**3
    # One split can carry the cloud past the 600k densification threshold.
    # Reserve extra workspace for that growth rather than assuming a hard cap.
    budget -= max(0, points - 600_000) * per_point
    if budget < 0 or not original_chunk:
        return original_chunk, 0
    if max(points * per_point, peak_workspace) <= budget:
        chunk = 0  # Full cloud: keep activations for backward.
    elif 2 * original_chunk * per_point <= budget:
        chunk = 2 * original_chunk
    else:
        return original_chunk, 0
    remaining = max(0, budget - max((chunk or points) * per_point, peak_workspace))
    block = 128 * 1024**2
    return chunk, min(demand, remaining // block * block)


def adjust_training_memory(model, cache, original_chunk, *, warmup=False):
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
    chunk, limit = training_memory_plan(points, available, original_chunk, demand, workspace)
    fields = model._distortion_list
    if warmup or limit != cache.limit or (fields and chunk != fields[0].chunk_size):
        mode = f"recompute in chunks of {chunk}" if chunk else "full cloud, no recompute"
        logger.info(f"Gaussian memory {device}: {points} points, {mode}, cache budget {limit // 1024**2} MiB "
                    f"of {cache.demand // 1024**2} MiB useful, {available / 1024**3:.2f} GiB usable")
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
