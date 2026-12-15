"""Training memory policy and continuation state for a prepared video scene."""
import random

import numpy as np
import torch
from loguru import logger


MIB = 1024**2
BLOCK = 128 * MIB
DENSIFICATION_BUFFERS = ("max_radii2D", "xyz_gradient_accum", "t_gradient_accum", "denom")


def can_grow(step, points, opt):
    return ((opt.densify_until_iter < 0 or step < opt.densify_until_iter) and
            (opt.densify_until_num_points < 0 or points < opt.densify_until_num_points))


def training_phase(step, opt, hyper):
    if 0 <= opt.densify_until_iter <= step:
        return "final"
    if step < hyper.distortion_optim_from_iter:
        return "initial"
    return "joint" if step <= opt.cam_optim_until_iter else "pose-frozen"


def retired_group(name, step, opt):
    if name in ("cam_rotation", "cam_translation"):
        return step > opt.cam_optim_until_iter
    return name.startswith(("grid_", "deformation_")) and 0 <= opt.densify_until_iter <= step


def restore_video_optimizer(optimizer, saved, step, opt):
    # Adam casts every supplied moment to its parameter's device. Reattach
    # retired state directly from the CPU mapping, preserving the checkpoint IDs.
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
def retire_training_state(model, step, opt):
    """Offload only state that cannot participate in another update. Keep checkpoint indices intact."""
    for group in model.optimizer.param_groups:
        if not retired_group(group["name"], step, opt):
            continue
        for leaf in group["params"]:
            state = model.optimizer.state.get(leaf, {})
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.is_cuda:
                    state[key] = value.cpu()
    if not can_grow(step, len(model.get_xyz), opt):
        for name in DENSIFICATION_BUFFERS:
            setattr(model, name, getattr(model, name).cpu())


def training_memory_plan(points, available, original_chunk, demand, peak_workspace=0, *,
                         total=15 * 1024**3, phase="joint", growing=True, growth=0, warmup=False):
    """Reserve transient space separately from measured/render workspace on each T4."""
    # Rasterization, uploads and checkpoint verification need slack even for
    # small clouds. Increase it with recent spikes and still-unseen Adam state.
    reserve = max(768 * MIB, total // 12) + peak_workspace // 6
    if warmup:
        reserve += max(512 * MIB, points * 1536)
    if phase == "joint":
        reserve += 512 * MIB
    if growing:
        # Old and new parameters, gradients and moments can coexist at a split.
        reserve += points * 3072 + max(16_384, growth) * 12 * 1024
    # A single split can overshoot the 600k video threshold. Chunking only
    # bounds distortion, not the full rasterizer and optimizer working sets.
    reserve += max(0, points - 600_000) * 10 * 1024
    budget = available - reserve
    # Frozen fields still backpropagate through Gaussian inputs. Only the
    # initial, pre-distortion phase omits the two-scale HexPlane activations.
    per_point = (3 if phase == "initial" else 10) * 1024
    if not original_chunk or budget < peak_workspace:
        return original_chunk, 0
    for chunk in (0, 2 * original_chunk):
        workspace = max((chunk or points) * per_point, peak_workspace)
        if workspace <= budget:
            return chunk, min(demand, (budget - workspace) // BLOCK * BLOCK)
    return original_chunk, 0


def adjust_training_memory(model, cache, original_chunk, *, warmup=False, phase="joint", growing=True):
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
    points = len(model.get_xyz)
    # Respond immediately to pressure, but release a spike gradually. Crossing
    # a phase boundary starts a fresh observation window for the new workload.
    recent = cache.workspace if phase == cache.phase else 0
    cache.workspace = max(0, peak - active, recent - max(BLOCK, recent // 8))
    growth = max(0, points - cache.last_points) if cache.last_points is not None else 0
    cache.last_points = points
    demand = cache.rgb_demand if warmup else cache.demand
    chunk, limit = training_memory_plan(points, available, original_chunk, demand, cache.workspace,
                                        total=total, phase=phase, growing=growing, growth=growth, warmup=warmup)
    fields = model._distortion_list
    if cache.phase == phase and 0 < limit - cache.limit < 2 * BLOCK and limit != demand:
        limit = cache.limit
    if warmup or cache.phase != phase or limit != cache.limit or (fields and chunk != fields[0].chunk_size):
        mode = f"recompute in chunks of {chunk}" if chunk else "full cloud, no recompute"
        logger.info(f"Gaussian memory {device}: {phase}, {points} points, {mode}, cache budget {limit // MIB} MiB "
                    f"of {cache.demand // MIB} MiB useful, {available / 1024**3:.2f} GiB usable, "
                    f"recent workspace {cache.workspace // MIB} MiB, growth reserve={'on' if growing else 'off'}")
    cache.phase = phase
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
