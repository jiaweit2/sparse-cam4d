"""One real-only metric calibration for ArtiFixer camera conditioning."""
from contextlib import contextmanager
import math
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import torch

from download_models import (
    MOGE_ASSETS, MOGE_CHECKPOINT, MOGE_CODE, MOGE_REPO, MOGE_REVISION, MOGE_SOURCE,
    UTILS3D_CODE, UTILS3D_SOURCE, download_assets,
)
from . import feedback
from .parallel import device_map, devices


TOKENS = 1200


class UnreliableScale(ValueError):
    """Real-camera depth evidence does not establish a single metric scale."""


def _minimum_pixels(size):
    return max(512, math.ceil(.01 * size))


def source(scene_id, base_sha256, frames, real):
    if not 2 <= len(real) <= 6 or any(c["id"] != i or not c["is_true_image"] for i, c in enumerate(real)):
        raise ValueError("Metric calibration needs distinct real cameras")
    return dict(method="moge2-camera-z-median-v1", scene=scene_id, base_sha256=base_sha256,
                frame=frames // 2, cameras=[c["id"] for c in real], tokens=TOKENS,
                model=MOGE_REPO, revision=MOGE_REVISION, moge_code=MOGE_CODE, utils3d_code=UTILS3D_CODE,
                assets_sha256=[asset.sha256 for asset in MOGE_ASSETS])


@contextmanager
def _private_imports():
    """A later scene must not import modules from a prior, now-removed extraction."""
    def owned(name):
        return name.partition(".")[0] in ("moge", "utils3d")

    if any(map(owned, sys.modules)):
        raise RuntimeError("Run automatic scale in a fresh process without other moge or utils3d packages")
    try:
        yield
    finally:
        for name in tuple(sys.modules):
            if owned(name):
                del sys.modules[name]


def predict(cameras, photos, workers):
    """Load only the verified inference modules, not the demo or training stack."""
    from accelerate import init_empty_weights

    with _private_imports(), TemporaryDirectory() as tmp:
        download_assets(MOGE_ASSETS)
        for asset in (MOGE_SOURCE, UTILS3D_SOURCE):
            with tarfile.open(asset.path) as archive:
                archive.extractall(tmp, filter="data")
        roots = [str(p) for p in Path(tmp).iterdir()]
        sys.path[:0] = roots
        try:
            from moge.model.v2 import MoGeModel
        finally:
            del sys.path[:len(roots)]

        checkpoint = torch.load(MOGE_CHECKPOINT.path, weights_only=True, mmap=True, map_location="cpu")
        replicas = {}
        for device in workers:
            with init_empty_weights(include_buffers=False):
                model = MoGeModel(**checkpoint["model_config"])
            model.load_state_dict(checkpoint["model"], strict=True, assign=True)
            if not hasattr(model, "scale_head"):
                raise ValueError("Expected MoGe-2 with a metric scale head")
            replicas[device] = model.eval().requires_grad_(False).to(device)

        def one(device, item):
            camera, photo = item
            image = torch.tensor(photo, device=device, dtype=torch.float32).permute(2, 0, 1) / 255
            fov = math.degrees(2 * math.atan(camera["width"] / (2 * camera["fx"])))
            result = replicas[device].infer(image, fov_x=fov, num_tokens=TOKENS, use_fp16=False,
                                           force_projection=False)
            return result["depth"].cpu().numpy(), result["mask"].cpu().numpy()

        return list(device_map(workers, one, zip(cameras, photos, strict=True)))


def fit(depth, trusted, predictions):
    """Give each camera one vote, regardless of its visible pixel count."""
    if len(depth) < 2 or not np.isfinite(depth).all():
        raise UnreliableScale("Insufficient or nonfinite real-camera geometry")
    views = []
    for i, (z, reliable, (metric, mask)) in enumerate(zip(depth, trusted, predictions, strict=True)):
        # The release uses +inf outside its binary mask. Never turn an empty mask into unit weights.
        if metric.shape != z.shape or mask.shape != z.shape or mask.dtype != np.bool_:
            raise ValueError(f"Invalid MoGe metric depth or mask for camera {i}")
        if not np.isfinite(metric[mask]).all() or (metric[mask] <= 0).any():
            raise UnreliableScale(f"Invalid MoGe metric depth for camera {i}")
        y, x = np.nonzero(reliable & mask & (z > 0))
        minimum = _minimum_pixels(z.size)
        if len(y) < minimum:
            raise UnreliableScale(f"Insufficient aligned depth in camera {i}: {len(y)} pixels, need {minimum}")
        ratios = metric[y, x].astype(np.float64) / z[y, x]
        if not np.isfinite(ratios).all() or (ratios <= 0).any():
            raise UnreliableScale(f"Invalid metric depth ratios for camera {i}")
        scale = float(np.median(ratios))
        errors = np.abs(ratios / scale - 1)
        keep = errors <= .20
        inliers = int(keep.sum())
        if inliers < minimum or inliers < .6 * len(y):
            raise UnreliableScale(f"Inconsistent metric depth in camera {i}: {inliers}/{len(y)} inliers")
        y, x = y[keep], x[keep]
        h, w = z.shape
        cells = int((np.bincount((4 * y // h) * 4 + 4 * x // w) >= 32).sum())
        near, far = np.percentile([z[y, x], metric[y, x]], [10, 90], axis=1)
        if cells < 4 or (far <= 1.02 * near).any():
            raise UnreliableScale(f"Degenerate spatial or depth support in camera {i}")
        views.append(dict(camera=i, pixels=len(ratios), inliers=inliers, cells=cells, meters_per_unit=scale,
                          median_relative_error=float(np.median(errors))))
    scales = [v["meters_per_unit"] for v in views]
    spread = max(scales) / min(scales) - 1
    if spread > .25:
        raise UnreliableScale(f"Real cameras disagree on metric scale: {scales}")
    return dict(meters_per_unit=float(np.median(scales)), relative_spread=spread, views=views)


def estimate(scene, original, frames, real, frame, device):
    # Both inputs use the full, uncropped training grid and the same synchronized instant.
    photos = np.stack([feedback.photograph(scene, camera, frame) for camera in real])
    native = feedback.native_scenes(original, frames, real, device)
    rgb, alpha, depth = feedback.render_sweep(native, real, frame)
    trusted = feedback.trusted_depth(rgb, alpha, depth, photos)
    del native, rgb, alpha
    feedback.release_models()
    if np.any(trusted.sum(axis=(1, 2)) < _minimum_pixels(depth[0].size)):
        raise UnreliableScale("Insufficient opaque, photo-consistent depth in the original scene")
    predictions = predict(real, photos, devices(device))
    feedback.release_models()
    return fit(depth, trusted, predictions)
