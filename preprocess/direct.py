"""One optional color correction from real evidence, after the last reconstruction step."""
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from utils.sh_utils import C0
from utils.video_options import direct_path
from . import views
from .spatial import agreement_margin


@dataclass
class Evidence:
    reference: np.ndarray
    observed: np.ndarray
    hints: np.ndarray
    pixels: np.ndarray
    keys: np.ndarray
    stationary: np.ndarray
    depth: np.ndarray


def _evidence(view, sources):
    path = Path(view.image_path)
    if view.is_true_image or path.parent.name != "projected":
        raise ValueError(f"Expected a virtual consensus projection: {path}")
    rgb, observed = views._read_rgba(path, dict(width=view.image_width, height=view.image_height))
    if observed.mean() < views.MIN_COVERAGE:
        raise ValueError(f"Insufficient corroborated coverage for direct texture: {path}")
    if rgb[~observed].any():
        raise ValueError(f"Unexpected color outside the consensus mask: {path}")
    with np.load(direct_path(path), allow_pickle=False) as data:
        pixels, keys, stationary, colors, depth = (data[k] for k in ("pixels", "keys", "stationary", "rgb", "depth"))
    if (pixels.ndim != 1 or pixels.dtype != np.int32 or keys.shape != pixels.shape or keys.dtype != np.int32
            or stationary.shape != pixels.shape or stationary.dtype != bool
            or colors.shape != (len(pixels), 3) or colors.dtype != np.uint8
            or depth.shape != observed.shape or depth.dtype != np.float32 or not np.isfinite(depth).all()
            or np.any((pixels < 0) | (pixels >= observed.size)) or np.any(np.diff(pixels) <= 0)
            or np.any((keys < 0) | (keys >= sources * observed.size)) or len(np.unique(keys)) != len(keys)
            or observed.ravel()[pixels].any()):
        raise ValueError(f"Invalid direct texture correspondences: {direct_path(path)}")
    hints = np.zeros_like(observed)
    hints.ravel()[pixels] = True
    if (depth < 0).any() or not np.array_equal(depth > 0, observed | hints):
        raise ValueError(f"Surface depth differs from real support: {direct_path(path)}")
    reference = rgb.copy()
    reference.reshape(-1, 3)[pixels] = colors
    return Evidence(reference, observed, hints, pixels, keys, stationary, depth)


def _prediction(evidence, rendered):
    depth = evidence.depth
    rgb = rendered["render"].detach().permute(1, 2, 0).cpu().numpy()
    alpha = rendered["alpha"].detach().squeeze(0).cpu().numpy()
    weighted_z = rendered["depth"].detach().squeeze(0).cpu().numpy()
    if (rgb.shape != evidence.reference.shape or alpha.shape != depth.shape or weighted_z.shape != depth.shape
            or not all(np.isfinite(x).all() for x in (rgb, alpha, weighted_z))):
        raise ValueError("Invalid frozen RGB, alpha or depth for direct texture")
    # The rasterizer emits sum(T * opacity * camera-Z), not normalized depth.
    visible = (alpha >= .95) & (alpha <= 1) & (rgb >= 0).all(2) & (rgb <= 1).all(2)
    visible &= np.abs(weighted_z - alpha * depth) <= views.DEPTH_TOLERANCE * alpha * depth
    prediction = np.rint(rgb.clip(0, 1) * 255).astype(np.uint8)
    return views.TextureFrame(prediction, evidence.reference, evidence.observed & visible, evidence.hints & visible,
                              evidence.pixels, evidence.keys)


def _candidates(clip, t, evidence, sources, render):
    center = _prediction(evidence, render(clip[t], rgb_only=False))
    pixels, stationary = center.pixels, evidence.stationary
    margin = agreement_margin(center.prediction, center.reference, center.hints)
    error = np.abs(center.prediction.reshape(-1, 3)[pixels].astype(np.int16)
                   - center.reference.reshape(-1, 3)[pixels]).max(1)
    confidence = np.maximum(0, margin.ravel()[pixels]) * center.hints.ravel()[pixels]
    confidence *= np.maximum(0, 1 - error / (views.COLOR_TOLERANCE + 1))

    def neighbor(dt):
        view = clip[t + dt]
        return _prediction(_evidence(view, sources), render(view, rgb_only=False))

    return views.check_texture(center, stationary, confidence, neighbor, track=np.any(~stationary & (confidence > 0)))


@torch.enable_grad()
def _accumulate(view, candidates, render, dc, total, mass):
    keep = candidates.admitted
    if not keep.any():
        return 0, 0
    image = render(view, rgb_only=True)["render"]
    pixels = torch.as_tensor(candidates.pixels[keep], device=image.device)
    prediction = image.flatten(1).index_select(1, pixels).T
    checked = image.new_tensor(candidates.colors[keep])
    if not torch.all((prediction.detach() * 255 - checked).abs() <= .501):
        raise ValueError("The direct texture render changed after verification")
    target = image.new_tensor(candidates.anchors[keep]) / 255
    weight = image.new_tensor(candidates.confidence[keep])
    moving = candidates.moving[keep]
    weight[torch.as_tensor(moving, device=image.device)] *= .5
    # Only DC derivatives are requested. Normalize by the *unweighted* visible
    # contribution so a lone, low-confidence sample cannot get full strength.
    residual = (target - prediction.detach()) * weight[:, None]
    total.add_(torch.autograd.grad(prediction, dc, residual, retain_graph=True)[0])
    mass.add_(torch.autograd.grad(prediction, dc, torch.ones_like(residual))[0])
    return int((~moving).sum()), int(moving.sum())


@torch.no_grad()
def transfer(viewpoints, cameras, gaussians, pipe, background, renderer):
    """Stream temporal triplets and adjacent virtual poses against one frozen scene."""
    real = {view.camera_id for view in viewpoints if view.is_true_image}
    times = sorted({view.timestamp for view in viewpoints if view.is_true_image})
    virtual = {}
    for view in viewpoints:
        if not view.is_true_image:
            virtual.setdefault(view.camera_id, []).append(view)
    clips = []
    nominal = {}
    for cid, clip in sorted(virtual.items()):
        clip.sort(key=lambda view: view.timestamp)
        if cid in real or [view.timestamp for view in clip] != times:
            raise ValueError(f"Misaligned direct texture trajectory at camera {cid}")
        clips.append(clip)
        camera = copy(cameras.get_camera(cid))
        camera.q, camera.T = camera.q_origin, camera.T_origin
        # Projection hints use integer pixel centers; CUDA ndc2Pix subtracts half a pixel.
        camera.projection_matrix = camera.projection_matrix.clone()
        camera.projection_matrix[2, 0] += 1 / camera.width
        camera.projection_matrix[2, 1] += 1 / camera.height
        nominal[cid] = camera
    if len(clips) < 2:
        raise ValueError("Direct texture requires adjacent virtual poses")

    def render(view, *, rgb_only):
        return renderer(view, nominal[view.camera_id], gaussians, pipe, background,
                        apply_distortion=False, rgb_only=rgb_only, screen_grad=False)

    dc = gaussians._features_dc
    total, mass = torch.zeros_like(dc), torch.zeros_like(dc)
    hints = static = moving = 0
    for t in tqdm(range(len(times)), desc="Checking real texture against frozen renders"):
        previous = None
        for i, clip in enumerate(clips):
            evidence = _evidence(clip[t], len(real))
            hints += len(evidence.pixels)
            if t in (0, len(times) - 1):
                continue
            current = _candidates(clip, t, evidence, len(real), render)
            if previous is not None:
                views.match_poses(previous, current)
                s, m = _accumulate(clips[i - 1][t], previous, render, dc, total, mass)
                static += s
                moving += m
            previous = current
        if previous is not None:
            s, m = _accumulate(clips[-1][t], previous, render, dc, total, mass)
            static += s
            moving += m

    # Native SH DC has slope C0. Require at least one opaque pixel's worth of
    # mass for a full correction and cap the change at three RGB levels.
    delta = total / mass.clamp_min(C0) / (2 * C0)
    if not torch.isfinite(delta).all() or not torch.isfinite(mass).all() or (mass < 0).any():
        raise FloatingPointError("Invalid direct texture contribution")
    delta.clamp_(-3 / (255 * C0), 3 / (255 * C0))
    result = dict(hints=hints, static=static, moving=moving, rejected=hints - static - moving,
                  baseline_dc=dc.detach().to("cpu", copy=True))
    if static or moving:
        dc.add_(delta)
    result["changed_dc"] = int(torch.count_nonzero(dc.cpu() != result["baseline_dc"]))
    print(f"Direct texture: {static:,} static + {moving:,} moving, {result['rejected']:,} rejected hints; "
          f"{result['changed_dc']:,} changed DC entries", flush=True)
    return result
