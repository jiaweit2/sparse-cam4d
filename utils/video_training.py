"""Memory budgeting and continuation state for a prepared video scene."""
from dataclasses import dataclass
import random

import numpy as np
import torch
from loguru import logger


MIB = 1024**2


@dataclass(frozen=True)
class TrainingPhase:
    poses: bool
    distortion: bool
    growth: bool


def densifying(step, points, opt, *, video=False):
    # A positive video budget limits additions, not pruning or its statistics.
    limit = opt.densify_until_num_points
    return ((opt.densify_until_iter < 0 or step < opt.densify_until_iter)
            and (limit < 0 or points < limit or (video and limit > 0)))


def training_phase(step, points, opt, hyper):
    # The first distorted render precedes the first distortion weight update by one step.
    return TrainingPhase(
        opt.lambda_pose > 0 and opt.cam_optim_from_iter < step <= opt.cam_optim_until_iter,
        hyper.train_distortion and step >= hyper.distortion_optim_from_iter
        and (opt.densify_until_iter < 0 or step < opt.densify_until_iter),
        densifying(step, points, opt, video=True),
    )


def retired_group(name, step, opt):
    if name in ("cam_rotation", "cam_translation"):
        return step > opt.cam_optim_until_iter
    return name.startswith(("grid_", "deformation_")) and 0 <= opt.densify_until_iter <= step


def restore_video_optimizer(optimizer, saved, step, opt):
    # Adam.load_state_dict normally moves *all* moments to their parameters' device.
    # Keep retired groups out of that cast, including when resuming a legacy save.
    live = saved["state"].copy()
    retired = {}
    for group, stored in zip(optimizer.param_groups, saved["param_groups"], strict=True):
        if retired_group(group["name"], step, opt):
            for param, key in zip(group["params"], stored["params"], strict=True):
                if key in live:
                    retired[param] = live.pop(key)
    optimizer.load_state_dict({**saved, "state": live})
    optimizer.state.update(retired)


@torch.no_grad()
def retire_video_state(model, step, opt):
    """Keep the complete checkpoint payload, not device allocations with no future consumer."""
    released = 0
    for group in model.optimizer.param_groups:
        if not retired_group(group["name"], step, opt):
            continue
        for param in group["params"]:
            param.grad = None
            state = model.optimizer.state.get(param, {})
            for key, value in state.items():
                if torch.is_tensor(value) and value.is_cuda:
                    released += value.nbytes
                    state[key] = value.cpu()
    if not densifying(step, len(model.get_xyz), opt, video=True):
        for name in ("max_radii2D", "xyz_gradient_accum", "t_gradient_accum", "denom"):
            value = getattr(model, name)
            if value.is_cuda:
                released += value.nbytes
                setattr(model, name, value.cpu())
    if released:
        logger.info(f"[ITER {step}] Moved {released / MIB:.2f} MiB of retired training state to CPU")


def pending_adam_bytes(optimizer, phase):
    # Adam allocates two moments on the first update, potentially for all grids
    # at once when the scene-wide regularizer starts after warmup.
    pending = 0
    for group in optimizer.param_groups:
        name = group["name"]
        if name.startswith("cam_") and not phase.poses:
            continue
        if name.startswith(("grid_", "deformation_")) and not phase.distortion:
            continue
        pending += sum(2 * p.nbytes for p in group["params"] if not optimizer.state.get(p))
    return pending


def training_memory_plan(points, available, demand, peak_workspace=0, *,
                         phase=TrainingPhase(True, True, True), growth=0, chunked=False):
    """Reserve transient work before optional storage, using the next step's actual phase."""
    # Even frozen fields differentiate through xyz. Keep a per-point floor when
    # recent batches were real-only or used recomputation, and scale for observed spikes.
    per_point = (10 if phase.distortion else 8) * 1024
    workspace = max(points * per_point, peak_workspace)
    reserve = max(768 * MIB, workspace // 6)
    if phase.growth:
        # Topology replacement may coexist with the old cloud, Adam and new split points.
        reserve += max(384 * MIB, points * 4096, growth * per_point)
    if phase.poses:
        reserve += 128 * MIB
    budget = available - reserve
    # Don't oscillate between full and chunked forwards at the allocation threshold.
    if chunked:
        budget -= 256 * MIB
    if workspace > budget:
        return (262144 if budget >= 262144 * per_point else 131072), 0
    block = 128 * MIB
    remaining = budget - workspace
    return 0, min(demand, remaining // block * block)


def adjust_training_memory(model, cache, phase, *, warmup=False):
    device = cache.device
    free, total = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    # Driver free excludes reserved memory. Don't count pending frees or split
    # fragments as reusable, and add back only live, evictable cache storage.
    allocated = stats["allocated_bytes.all.current"]
    active = max(stats["active_bytes.all.current"], allocated)
    idle = max(0, stats["reserved_bytes.all.current"] - active - stats["inactive_split_bytes.all.current"])
    available = min(free + idle, total - active) + min(allocated, cache.used)
    if model.optimizer is not None:
        available = max(0, available - pending_adam_bytes(model.optimizer, phase))
    peak = max(stats["active_bytes.all.peak"], stats["allocated_bytes.all.peak"])
    points = len(model.get_xyz)
    # Shrink immediately on pressure; decay the high-water mark over several windows.
    cache.workspace = max(peak - active if cache.phase is not None else 0, cache.workspace * 7 // 8)
    growth = max(0, points - cache.points) if cache.points else 0
    cache.points = points
    demand = cache.rgb_demand if warmup else cache.demand
    fields = model._distortion_list

    def plan(extra=0):
        return training_memory_plan(points, available - extra, demand, cache.workspace,
                                    phase=phase, growth=growth, chunked=bool(fields and fields[0].chunk_size))

    # At most two 720p FP32 RGBA targets can be in transit (normally compact RGB).
    transfer = 32 * MIB if cache.prefetch and not cache.transfer_failed else 0
    chunk, limit = plan(transfer)
    if chunk and transfer:
        transfer = 0
        chunk, limit = plan()
    cache.transfer_budget = transfer
    if cache.concurrent:
        # Reserve transient AlexNet activations and stream workspaces without
        # trading away a full-cloud forward or the RGB working set.
        parallel_chunk, parallel_limit = plan(transfer + 1024**3)
        overlap = not warmup and not parallel_chunk and parallel_limit >= cache.rgb_demand
        if overlap != cache.overlap:
            logger.info(f"Second-view CUDA target overlap: {'enabled' if overlap else 'sequential (memory pressure)'}")
        cache.overlap = overlap
        if overlap:
            limit = parallel_limit
    if cache.limit < limit < cache.limit + 256 * MIB and limit != demand and phase == cache.phase:
        limit = cache.limit
    if limit != cache.limit or phase != cache.phase or (fields and chunk != fields[0].chunk_size):
        mode = f"recompute in chunks of {chunk}" if chunk else "full cloud"
        logger.info(f"{device}: {points} Gaussians, {phase}, {mode}, cache budget {limit // MIB} MiB "
                    f"of {cache.demand // MIB} MiB useful, {available / 1024**3:.2f} GiB usable, "
                    f"recent workspace {cache.workspace // MIB} MiB, staging {transfer // MIB} MiB")
    cache.phase = phase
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
    active = bool(gaussians._distortion_list) and step > hyper.distortion_optim_from_iter and (
        opt.densify_until_iter < 0 or step < opt.densify_until_iter)
    for distortion in gaussians._distortion_list:
        distortion.requires_grad_(active)
        # The fixed normalization bounds are calibration, not a trainable grid.
        distortion.deformation_net.grid.aabb.requires_grad_(False)
    logger.info(f"[ITER {step}] Optimize poses: {pose}, distortion: {active}")
