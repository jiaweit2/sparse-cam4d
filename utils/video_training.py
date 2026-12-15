"""Continuation state and live-model playback for a prepared video scene."""
from fractions import Fraction
import json
from pathlib import Path
import random

import numpy as np
import torch
from loguru import logger

from utils.checkpoints import PREVIEW, atomic_output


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
