"""Continuation state and live-model playback for a prepared video scene."""
from fractions import Fraction
import json
from pathlib import Path
import random

import numpy as np
import torch
from loguru import logger

from utils.checkpoints import PREVIEW, atomic_output


def training_memory_plan(points, available, original_chunk):
    """Budget the generated FP32 video field, not arbitrary benchmark networks."""
    # Leave room for the rasterizer, Adam/topology changes and allocator fragmentation.
    # 10 KiB per point allows for the two HexPlane scales, 128-wide MLP and backward.
    budget = available - 5 * 1024**3
    # One split can carry the cloud past the 600k densification threshold.
    # Reserve extra workspace for that growth rather than assuming a hard cap.
    budget -= max(0, points - 600_000) * 10 * 1024
    if budget < 0 or not original_chunk:
        return original_chunk, 0
    if points * 10 * 1024 <= budget:
        chunk = 0  # Full cloud: keep activations for backward.
    elif 2 * original_chunk * 10 * 1024 <= budget:
        chunk = 2 * original_chunk
    else:
        return original_chunk, 0
    remaining = budget - (chunk or points) * 10 * 1024
    block = 128 * 1024**2
    return chunk, min(2304 * 1024**2, remaining // block * block)


def adjust_training_memory(model, cache, original_chunk):
    device = cache.device
    free, _ = torch.cuda.mem_get_info(device)
    # Driver free excludes our allocator's reusable blocks and the evictable cache.
    available = free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device) + cache.used
    points = len(model.get_xyz)
    chunk, limit = training_memory_plan(points, available, original_chunk)
    fields = model._distortion_list
    if fields and (chunk != fields[0].chunk_size or limit != cache.limit):
        mode = f"recompute in chunks of {chunk}" if chunk else "full cloud, no recompute"
        logger.info(f"Gaussian memory {device}: {points} points, {mode}, image cache <= {limit // 1024**2} MiB")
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


@torch.no_grad()
def render_preview(scene, dataset, cameras, gaussians, pipe, background, render):
    import av

    capture = json.loads((Path(scene) / "capture.json").read_text())
    fps = Fraction(capture["fps"])
    ids = sorted({v.camera_id for v in dataset.viewpoint_stack if v.is_true_image})
    if not ids or fps <= 0:
        raise ValueError("Playback requires a calibrated real camera and positive capture FPS")
    cid = ids[len(ids) // 2]
    camera = cameras.get_camera(cid)
    views = sorted((v for v in dataset.viewpoint_stack if v.is_true_image and v.camera_id == cid),
                   key=lambda v: v.timestamp)
    if (len(views) != capture["frames"] or len(views) < 2
            or not np.allclose([v.timestamp for v in views], np.arange(len(views)) * gaussians.min_timestep)):
        raise ValueError(f"Incomplete playback timeline for camera {cid}")

    path = Path(scene) / "model" / PREVIEW
    height, width = camera.height, camera.width
    logger.info(f"Rendering {len(views)} timestamps to {path}; retry with --resume if interrupted")
    with atomic_output(path) as tmp:
        with av.open(str(tmp), "w", format="mp4", options={"movflags": "+faststart"}) as video:
            stream = video.add_stream("libx264", rate=fps)
            stream.width, stream.height = width + width % 2, height + height % 2
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "fast"}
            for index, view in enumerate(views):
                image = render(view, camera, gaussians, pipe, background, apply_distortion=False)["render"]
                if image.shape != (3, height, width) or not torch.isfinite(image).all():
                    raise ValueError(f"Invalid preview render at frame {index}, camera {cid}")
                rgb = image.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()
                if width % 2 or height % 2:
                    rgb = np.pad(rgb, ((0, height % 2), (0, width % 2), (0, 0)), mode="edge")
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                frame.pts, frame.time_base = index, 1 / fps
                video.mux(stream.encode(frame))
            video.mux(stream.encode())
        with av.open(str(tmp)) as video:
            encoded = video.streams.video[0]
            if encoded.frames != len(views) or encoded.average_rate != fps:
                raise RuntimeError(f"Incomplete or mistimed playback: {path}. Retry with --resume.")
    logger.info(f"Playback ready: {path} ({len(views)} frames, {fps} fps, camera {cid})")
