"""Conservative three-frame motion evidence for a single fixed virtual camera."""

import cv2
import numpy as np


FLOW_TOLERANCE = .8  # Full-resolution pixels, for round trips and between streams.


def _mean(image):
    return cv2.boxFilter(image, cv2.CV_32F, (7, 7), borderType=cv2.BORDER_CONSTANT)


def _difference(a, b):
    return cv2.transform(cv2.absdiff(a, b), np.full((1, 3), 1 / 3, np.float32))


def _textured(gray, interior):
    # Only take derivatives with a fully measured stencil. A hole boundary
    # must not turn a flat patch or a single edge into a trackable corner.
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1 / 8) * interior
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1 / 8) * interior
    xx, yy, xy = _mean(dx * dx), _mean(dy * dy), _mean(dx * dy)
    trace = xx + yy
    small = (trace - cv2.magnitude(xx - yy, 2 * xy)) / 2
    return small > 9 + .04 * trace


def _visible(real, synthetic, supported):
    mask = supported.astype(np.uint8)
    count = cv2.boxFilter(mask, cv2.CV_16U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    interior = count == 9
    valid = supported & (count >= 8) & (_mean(mask) >= .8)
    return valid & _textured(real, interior) & _textured(synthetic, interior)


def _distinct(gray):
    # Round trips can agree on the wrong tile of a repeating texture. Veto
    # near-duplicates along the axes and diagonals within two DIS patches.
    unique = np.ones(gray.shape, bool)

    def compare(a, b):
        different = _mean(cv2.absdiff(gray[a], gray[b])) > 3
        unique[a] &= different
        unique[b] &= different

    for offset in range(2, 17):
        low, high = slice(None, -offset), slice(offset, None)
        compare((low, ...), (high, ...))
        compare((..., low), (..., high))
        compare((low, low), (high, high))
        compare((low, high), (high, low))
    return unique


def _length(flow):
    return cv2.magnitude(*cv2.split(flow))


def _track(dis, center, neighbor, grid):
    flow = dis.calc(center, neighbor, None)
    endpoint = grid + flow
    reverse = dis.calc(neighbor, center, None)
    residual = flow + cv2.remap(reverse, endpoint, None, cv2.INTER_LINEAR)
    quality = 1 - _length(residual) / FLOW_TOLERANCE
    quality[_length(flow) < .9] = 0
    return flow, endpoint, quality


def _same_source(ids, other, visible, endpoint):
    # Check the bilinear footprint, including the zero border. Only the
    # camera index is sampled nearest, without narrowing its integer type.
    valid = cv2.remap(visible.astype(np.float32), endpoint, None, cv2.INTER_LINEAR) > .99
    xy = cv2.convertMaps(endpoint, None, cv2.CV_16SC2, nninterpolation=True)[0]
    xy[~valid] = 0
    return valid & (other[xy[..., 1], xy[..., 0]] == ids)


def _alignment(center, neighbor, endpoint):
    # Measure both streams along the REAL track, even if the generated flow
    # found a slightly better match elsewhere. Require a gain over no motion
    # at the hint itself as well as in its surrounding patch.
    warped = cv2.remap(neighbor, endpoint, None, cv2.INTER_LINEAR)
    error = _difference(center, warped)
    stationary = _difference(center, neighbor)
    local = _mean(error)
    score = np.minimum(1 - local / 18, (.75 * _mean(stationary) - local - 3) / 12)
    score[(error > 36) | (stationary <= error.astype(np.float32) + 2)] = 0
    return score, cv2.subtract(center, warped, dtype=cv2.CV_16S)


def motion_confidence(reference, supported, generated, source_ids):
    """Score moving single-source hints at t, using t-1, t, t+1 in that order.

    RGB stacks are uint8 (3, H, W, 3). The bool support and integer camera
    IDs are (3, H, W); -1 denotes a non-hint. Return float32 (H, W) in [0, 1].
    Phase comparisons require support at the original pixel in all three
    frames. Images smaller than 32 pixels on either axis return zeros.
    This is temporal evidence only, not a depth or cross-pose visibility test.
    """
    reference, supported, generated, source_ids = map(np.asarray, (reference, supported, generated, source_ids))
    if (reference.ndim != 4 or reference.shape[0] != 3 or reference.shape[-1] != 3
            or reference.dtype != np.uint8 or generated.shape != reference.shape or generated.dtype != np.uint8):
        raise ValueError("Expected three matching uint8 RGB frames per stream")
    if (supported.shape != reference.shape[:3] or supported.dtype != np.bool_
            or source_ids.shape != supported.shape or not np.issubdtype(source_ids.dtype, np.integer)
            or np.any(source_ids < -1)):
        raise ValueError("Expected matching boolean support and integer source IDs (-1 or camera index)")

    height, width = supported.shape[1:]
    score = np.zeros((height, width), np.float32)
    hints = (source_ids[1] >= 0) & supported.all(axis=0)
    if min(height, width) < 32 or not hints.any():
        return score

    if not supported.all():
        # DIS and patch comparisons use context beyond the scored pixels.
        holes = ~supported
        reference = reference.copy()
        generated = generated.copy()
        reference[holes] = generated[holes] = 128
    real = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in reference]
    synthetic = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in generated]

    eligible = hints & _visible(real[1], synthetic[1], supported[1])
    same = _difference(reference[1], generated[1]).astype(np.float32)
    local = _mean(same)
    eligible &= (same <= 48) & (local < 28)
    # Equal velocities don't rule out a one-frame lag. Test phase at the
    # pixel and among nearby hints, not the copied multiview measurements.
    for t in (0, 2):
        margin = _difference(reference[t], generated[1]) - same * 1.2 - 3
        margin[~hints] = 0
        nearby = cv2.boxFilter(margin, -1, (9, 9), borderType=cv2.BORDER_CONSTANT)
        eligible &= (margin > 0) & (nearby > 0)
        eligible &= _mean(supported[t].astype(np.uint8)) >= .8
    if not eligible.any():
        return score
    eligible &= _distinct(real[1])
    score[eligible] = 1 - local[eligible] / 28

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    dis.setFinestScale(0 if min(height, width) < 96 else 1)
    grid = cv2.merge(np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)))
    for t in (0, 2):
        if not (score > 0).any():
            break
        flow, endpoint, quality = _track(dis, real[1], real[t], grid)
        visible = _visible(real[t], synthetic[t], supported[t])
        appearance = _difference(reference[t], generated[t])
        visible &= (appearance <= 48) & (_mean(appearance) < 28)
        quality[~_same_source(source_ids[1], source_ids[t], visible, endpoint)] = 0
        np.minimum(score, quality, out=score)
        alignment, real_delta = _alignment(reference[1], reference[t], endpoint)
        np.minimum(score, alignment, out=score)
        if not (score > 0).any():
            break

        candidate, target, quality = _track(dis, synthetic[1], synthetic[t], grid)
        quality[~_same_source(source_ids[1], source_ids[t], visible, target)] = 0
        np.minimum(score, quality, out=score)
        np.minimum(score, 1 - _length(candidate - flow) / FLOW_TOLERANCE, out=score)
        alignment, generated_delta = _alignment(generated[1], generated[t], endpoint)
        np.minimum(score, alignment, out=score)
        # Even with correct bulk flow, the added detail itself can be frozen
        # or flicker. Compare signed temporal changes along the real track.
        drift = _difference(real_delta, generated_delta)
        score[drift > 16] = 0
        np.minimum(score, 1 - _mean(drift) / 9, out=score)
    return np.clip(score, 0, 1)
