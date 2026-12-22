"""Frozen-time Wan sweeps. Pose and depth cues come from the projections, not a camera-trained adapter."""
import cv2
import numpy as np

from .runtime import CLIP_FRAMES


def _sweep(refine, cameras, t, load):
    clip = [load(t, cam) for cam in cameras]
    rgb, observed, hints = (np.stack(parts) for parts in zip(*clip, strict=True))
    del clip
    length, height, width = observed.shape
    if not observed[0].all() or not observed[-1].all():
        raise ValueError(f"Spatial Wan sweeps require fully observed real endpoints at time {t}")

    # OpenCV camera-to-world forward axes. Reverse hard sweeps so the causal
    # VAE also sees the other anchor alone in its first latent, with fresh noise.
    left, right = (np.asarray(cam["rotation"])[:, 2] for cam in (cameras[0], cameras[-1]))
    wide = left @ right < 0.5  # More than 60 degrees.
    retry = wide or (observed[1:-1] | hints[1:-1]).mean() < 0.5
    pad = ((0, (1 - length) % 4), (0, -height % 32), (0, -width % 32))
    results = []
    for step in (1, -1) if retry else (1,):
        video = np.pad(rgb[::step], (*pad, (0, 0)), mode="edge")
        result = refine(video, np.pad(observed[::step], pad), hints=np.pad(hints[::step], pad), spatial=True)
        if not isinstance(result, np.ndarray) or result.shape != video.shape or result.dtype != np.uint8:
            raise RuntimeError(f"Invalid Wan2.2 spatial output at time {t}, camera {cameras[1]['id']}")
        results.append(result[1:length - 1, :height, :width][::step])
    return results


def spatial_candidates(refine, cameras, t, load):
    """Yield one or two time-t RGB predictions per virtual camera in path order."""
    anchors = [i for i, cam in enumerate(cameras) if cam["is_true_image"]]
    if len(anchors) < 2 or anchors[0] != 0 or anchors[-1] != len(cameras) - 1:
        raise ValueError("Spatial Wan sweeps need real cameras at both ends of the path")
    for left, right in zip(anchors, anchors[1:]):
        start = emit = left + 1
        while emit < right:
            stop = min(start + CLIP_FRAMES - 2, right)
            chunk = [cameras[left], *cameras[start:stop], cameras[right]]
            results = _sweep(refine, chunk, t, load)
            # Share three projected poses (12-pose stride, aligned to the VAE)
            # and take each seam prediction from the side with more context.
            until = stop if stop == right else stop - 1
            for i in range(emit, until):
                yield cameras[i], tuple(result[i - start].copy() for result in results)
            del results
            start, emit = stop - 3, until


def _patch_sum(values):
    return cv2.boxFilter(values, cv2.CV_32F, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)


def agreement_margin(rgb, reference, hints, *, temporal=None):
    """Positive only when both the pixel and the surrounding hint patch agree."""
    error = cv2.absdiff(rgb, reference)
    if temporal is not None:
        np.maximum(error, cv2.absdiff(rgb, temporal), out=error)
    error = error.max(axis=2).astype(np.float32)
    count = np.maximum(_patch_sum(hints.astype(np.float32)), 1)
    rms = np.sqrt(_patch_sum(error * error * hints) / count)
    # Allow more variation in sharp detail than in the patch as a whole.
    return 1 - np.maximum(error / 32, rms / 24)


def select_candidate(temporal, rgb, observed, hints, candidates):
    """Keep the best supported detail, without averaging incompatible edges or promoting holes."""
    if (observed.ndim != 2 or observed.dtype != bool or hints.shape != observed.shape or hints.dtype != bool
            or (observed & hints).any() or not 1 <= len(candidates) <= 2
            or any(image.shape != (*observed.shape, 3) or image.dtype != np.uint8
                   for image in (rgb, temporal, *candidates))):
        raise ValueError("Expected aligned uint8 RGB, disjoint boolean masks and one or two spatial candidates")
    selected = np.where(observed[..., None], rgb, temporal)
    best = np.zeros(observed.shape, dtype=np.float32)
    if not hints.any():
        return selected, best

    for candidate in candidates:
        score = agreement_margin(candidate, rgb, hints, temporal=temporal)
        keep = hints & (score > best)
        selected[keep] = candidate[keep]
        best[keep] = score[keep]
    return selected, best
