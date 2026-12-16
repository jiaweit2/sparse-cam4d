"""Fixed, holdout-verified camera color matching for virtual guidance only."""
from numbers import Integral

import numpy as np


def apply_photometric(rgb, model):
    """Return corrected uint8 RGB without modifying the real observations."""
    rgb, model = np.asarray(rgb), np.asarray(model)
    if rgb.dtype != np.uint8 or rgb.shape[-1:] != (3,):
        raise ValueError("Expected uint8 RGB")
    if model.shape != (2, 3) or not np.isfinite(model).all():
        raise ValueError("Expected finite RGB gains and offsets")
    lut = np.arange(256)[:, None] * model[0] + model[1]
    return np.rint(lut).clip(0, 255).astype(np.uint8)[rgb, np.arange(3)]


def _pairs(samples, count):
    pairs = {}
    for (i, j), (a, b) in samples.items():
        if i == j or not all(isinstance(k, Integral) and 0 <= k < count for k in (i, j)):
            raise ValueError("Expected two distinct camera indices in range")
        a, b = np.asarray(a), np.asarray(b)
        if a.ndim != 2 or a.shape[1] != 3 or a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8:
            raise ValueError("Expected paired M x 3 uint8 RGB samples")
        if i > j:
            i, j, a, b = j, i, b, a
        if (i, j) in pairs:
            raise ValueError("Supply each camera pair only once")
        pairs[int(i), int(j)] = a, b
    return pairs


def _interior(a, b):
    return ((a > 4) & (a < 251) & (b > 4) & (b < 251)).all(axis=1)


def _spans(a, b):
    # Compare the same dark and bright patches in each channel. Ordering by
    # joint brightness avoids treating either noisy camera as ground truth.
    midpoint = (a + b) / 2
    order = np.argsort(midpoint, axis=0)
    half = len(order) // 2

    def span(rgb):
        sorted_rgb = np.take_along_axis(rgb, order, axis=0)
        return np.median(sorted_rgb[-half:], axis=0) - np.median(sorted_rgb[:half], axis=0)

    # Take the median of *paired* differences, not differences of medians.
    common, change = span(midpoint), span((b - a) / 2)
    return common - change, common + change


def _training_pairs(train):
    for pair, (a, b) in sorted(train.items()):
        mask = _interior(a, b)
        if mask.sum() < 32:
            continue
        a, b = a[mask].astype(float), b[mask].astype(float)
        delta = b - a
        keep = (np.abs(delta - np.median(delta, axis=0)) <= 32).all(axis=1)
        if keep.sum() < max(32, len(a) / 2):
            continue
        a, b = a[keep], b[keep]
        left, right = _spans(a, b)
        if np.minimum(left, right).min() >= 32:
            yield pair, (a, b, np.log(right / left))


def _graph(pairs, count):
    if len(pairs) < count - 1:
        return None
    i, j = np.asarray(list(pairs)).T
    edges = np.eye(count)[i] - np.eye(count)[j]
    return edges if np.linalg.matrix_rank(edges) == count - 1 else None


def _solve(pairs, edges):
    # One vote per edge, not per feature. Solve relative log gains first:
    # minimizing raw RGB differences jointly could drive all gains to zero.
    ratios = [ratio for _, _, ratio in pairs.values()]
    gains = np.exp(np.linalg.lstsq(edges, ratios, rcond=None)[0])
    differences = [np.median(b * gains[j] - a * gains[i], axis=0)
                   for (i, j), (a, b, _) in pairs.items()]
    offsets = np.linalg.lstsq(edges, differences, rcond=None)[0]
    # Rebase the minimum-norm solution on the real camera nearest the center.
    shifts = np.maximum(np.abs(offsets), np.abs(255 * (gains - 1) + offsets))
    ref = int(shifts.max(axis=1).argmin())
    return np.stack((gains, offsets - offsets[ref]), axis=1) / gains[ref], ref


def _errors(a, b):
    difference = np.abs(a.astype(np.int16) - b)
    worst = difference.max(axis=1)
    # Match the all-channel consensus gate; cap the influence of mismatches.
    return float(worst.clip(max=48).mean()), float((worst <= 24).mean()), difference.mean(axis=0)


def fit_photometric(train_rgb, valid_rgb, camera_count):
    """Fit one (camera_count, 2, 3) RGB gain/offset array or return identity.

    Supply disjoint train and holdout matches as {(i, j): (rgb_i, rgb_j)}
    with paired M x 3 uint8 static patch colors. Offsets are in byte units.
    Only train determines the model and reference; holdout can only veto it.
    """
    if not isinstance(camera_count, Integral) or not 3 <= camera_count <= 6:
        raise ValueError("Expected 3 to 6 cameras")
    identity = np.zeros((camera_count, 2, 3))
    identity[:, 0] = 1
    train = _pairs(train_rgb, camera_count)
    valid = _pairs(valid_rgb, camera_count)
    pairs = dict(_training_pairs(train))
    report = dict(train_pairs=len(pairs), holdout=[])

    def reject(reason):
        return identity, dict(report, accepted=False, reason=reason)

    edges = _graph(pairs, camera_count)
    if edges is None:
        return reject("insufficient_training_support")
    model, ref = _solve(pairs, edges)
    gain_delta, offset = model[:, 0] - 1, model[:, 1]
    shift = np.maximum(np.abs(offset), np.abs(255 * gain_delta + offset))
    report.update(reference=ref, max_shift=float(shift.max()), max_gain_change=float(np.abs(gain_delta).max()))
    if report["max_shift"] > 32 or report["max_gain_change"] > .15:
        return reject("unsafe_correction")

    supported = {}
    for pair, (a, b) in sorted(valid.items()):
        if len(a) < 16:
            continue
        if pair in train and all(np.shares_memory(x, y) or np.array_equal(x, y)
                                 for x, y in zip(train[pair], (a, b))):
            return reject("reused_holdout")
        i, j = pair
        x, y = apply_photometric(a, model[i]), apply_photometric(b, model[j])
        clipping = max(((raw > 0) & (raw < 255) & ((out == 0) | (out == 255))).mean(axis=0).max()
                       for raw, out in ((a, x), (b, y)))
        if clipping > .02:
            report.update(clipping_pair=[i, j], new_clipping=float(clipping))
            return reject("excess_clipping")
        mask = _interior(a, b)
        if mask.sum() < 16:
            continue
        before, pass_before, channels = _errors(a[mask], b[mask])
        after, pass_after, corrected = _errors(x[mask], y[mask])
        # Weak pairs may veto a regression, but cannot justify a correction.
        usable = pass_after >= .6 and np.min(_spans(a[mask].astype(float), b[mask].astype(float))) >= 24
        channel_change = float((corrected - channels).max())
        evidence = dict(cameras=[i, j], samples=int(mask.sum()), before=before, after=after,
                        pass_before=pass_before, pass_after=pass_after, new_clipping=float(clipping),
                        max_channel_error_change=channel_change, supported=bool(usable))
        report["holdout"].append(evidence)
        if after > before + 1 or channel_change > 1 or pass_after < pass_before - .02:
            return reject("pair_regression")
        if usable:
            supported[pair] = evidence

    if _graph(supported, camera_count) is None:
        return reject("insufficient_holdout_support")
    before = float(np.mean([p["before"] for p in supported.values()]))
    after = float(np.mean([p["after"] for p in supported.values()]))
    report.update(before=before, after=after)
    if before - after < max(2, .15 * before):
        return reject("insufficient_improvement")
    return model, dict(report, accepted=True, reason="verified")
