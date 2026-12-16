"""Scoring only. No held-out imagery or derived masks are used to make predictions."""
import cv2
import numpy as np
from PIL import Image, ImageDraw


# Fixed from camera 03 at t=42, before the action. Includes the dog and lifting mat.
SUBJECT = (520, 100, 1080, 490)
MIN_CHANGED = 512
MIN_FRAMES = 5
MIN_PAIRS = 512


def sheet(path, headings, rows, width):
    """One common crop/scale per column; no per-image contrast adjustment."""
    height = round(width * rows[0][1].shape[0] / rows[0][1].shape[1])
    canvas = Image.new("RGB", (52 + width * len(headings), 20 + height * len(rows)))
    draw = ImageDraw.Draw(canvas)
    for i, title in enumerate(headings):
        draw.text((52 + width * i, 3), title)
    for j, (label, *images) in enumerate(rows):
        y = 20 + height * j
        draw.text((2, y + 3), label)
        for i, image in enumerate(images):
            canvas.paste(Image.fromarray(image).resize((width, height), Image.Resampling.BOX), (52 + width * i, y))
    canvas.save(path)


def regions(truth):
    """Independent evaluation strata, not the pipeline's stationary/motion labels."""
    x0, y0, x1, y1 = SUBJECT
    roi = np.zeros(truth.shape[1:3], bool)
    roi[y0:y1, x0:x1] = True
    blurred = np.stack([cv2.GaussianBlur(frame, (5, 5), 1) for frame in truth])
    difference = np.abs(np.diff(blurred.astype(np.int16), axis=0)).max(axis=3)
    activity = np.zeros(truth.shape[:3], np.int16)
    activity[:-1] = difference
    np.maximum(activity[1:], difference, out=activity[1:])
    return {"subject_motion": roi & (activity > 12), "quiet_background": ~roi & (activity <= 4)}


def _mean(values):
    return round(float(np.abs(values).mean()), 5) if values.size else None


def support_masks(mask):
    """Count eligible pixels and return the exact derivative masks used for scoring."""
    counts = mask.sum(axis=(1, 2))
    temporal = mask[1:] & mask[:-1]
    horizontal = mask[:, :, 1:] & mask[:, :, :-1]
    vertical = mask[:, 1:] & mask[:, :-1]
    result = dict(pixels=int(counts.sum()), by_frame=counts.tolist(), lag_pixels=int(mask[1:-1].sum()),
                  edge_pairs=int(horizontal.sum() + vertical.sum()), temporal_pairs=int(temporal.sum()))
    return result, temporal, horizontal, vertical


def enough_support(result, counts):
    return (sum(n >= MIN_CHANGED for n in counts) >= MIN_FRAMES
            and min(result["edge_pairs"], result["temporal_pairs"], result["lag_pixels"]) >= MIN_PAIRS)


def compare(truth, evidence, proposal, mask):
    """Both derivative endpoints must be masked. Lag order: truth at t-1, t, t+1."""
    if (mask.dtype != bool or mask.shape != truth.shape[:3] or truth.shape[-1:] != (3,)
            or any(x.shape != truth.shape or x.dtype != np.uint8 for x in (truth, evidence, proposal))):
        raise ValueError("Expected aligned uint8 RGB clips and a boolean time/pixel mask")
    result, pairs, horizontal, vertical = support_masks(mask)
    result["changed_by_frame"] = ((proposal != evidence).any(axis=3) & mask).sum(axis=(1, 2)).tolist()
    edge_count = result["edge_pairs"]
    interior = mask[1:-1]
    for label, clip in (("evidence", evidence), ("proposal", proposal)):
        error = clip.astype(np.int16) - truth
        # Difference of signed gradients, not a reward for additional high frequencies.
        edge_sum = (np.abs(np.diff(error, axis=2)[horizontal]).sum()
                    + np.abs(np.diff(error, axis=1)[vertical]).sum())
        result[label] = dict(
            rgb=_mean(error[mask]),
            rgb_by_frame=[_mean(frame[m]) for frame, m in zip(error, mask, strict=True)],
            edge=round(float(edge_sum) / (3 * edge_count), 5) if edge_count else None,
            drift=_mean(np.diff(error, axis=0)[pairs]),
            lag_rgb=[_mean(clip[1:-1][interior].astype(np.int16) - target[interior])
                     for target in (truth[:-2], truth[1:-1], truth[2:])],
        )
    return result


def review_blockers(scores):
    """Conservative diagnostic floors, never generation thresholds or approval for training."""
    reasons = []
    for name in ("subject_motion", "quiet_background"):
        group = scores[name]
        result = group["admitted"]
        base, pred = result["evidence"], result["proposal"]
        changed = np.array(result["changed_by_frame"])
        if not enough_support(result, changed) or changed.sum() < .01 * group["pixels"]:
            reasons.append(f"{name}: inadequate changed, spatial or temporal support")
            continue
        improvements = sum(n >= MIN_CHANGED and a < b for n, a, b in
                           zip(changed, pred["rgb_by_frame"], base["rgb_by_frame"], strict=True))
        if (improvements < MIN_FRAMES or pred["rgb"] > base["rgb"] - 1
                or pred["edge"] > base["edge"] - 1 or pred["drift"] > base["drift"]):
            reasons.append(f"{name}: no reliable matched RGB and edge gain without extra drift")
        if name == "subject_motion":
            early, same, late = pred["lag_rgb"]
            if same >= min(early, late):
                reasons.append("subject_motion: zero lag does not beat both one-frame controls")
    return reasons


def score(output, times, truth, seed, observed, hints, temporal, spatial, selected, confidence, appearance):
    """Score full clips before selecting any examples for display."""
    static, moving = (appearance[..., i] > 0 for i in range(2))
    admitted = static | moving
    holes = ~(observed | hints)
    if ((static & moving).any() or (observed & hints).any() or (confidence & ~hints).any()
            or (admitted & ~confidence).any() or admitted[[0, -1]].any()):
        raise ValueError("Invalid appearance support or admission at a temporal endpoint")
    if any(not np.array_equal(x[observed], seed[observed]) for x in (temporal, selected)):
        raise ValueError("Observed RGB changed")
    strata = regions(truth)
    scores = {}
    for name, region in {"all": np.ones_like(observed), **strata}.items():
        group = scores[name] = dict(pixels=int(region.sum()), holes=int((holes & region).sum()))
        for label, prediction, mask in (
            ("observed", selected, observed), ("raw_temporal", temporal, hints),
            ("pre_verification", selected, hints), ("spatial_supported", selected, confidence),
            ("admitted", selected, admitted), ("native_static", selected, static), ("native_moving", selected, moving),
        ):
            group[label] = compare(truth, seed, prediction, mask & region)
        for direction, (predictions, available) in spatial.items():
            group[direction] = compare(truth, seed, predictions, hints & region & available[:, None, None])
        # No projected reference exists here. Never compare to black or neutral fill.
        missing = region & holes
        group["unsupported_rgb_only"] = _mean(selected[missing].astype(np.int16) - truth[missing])

    x0, y0, x1, y1 = SUBJECT
    rows = []
    for i, t in enumerate(times):
        crop = np.s_[y0:y1, x0:x1]
        visibility = np.zeros_like(truth[i])
        visibility[observed[i]] = (60, 110, 255)
        visibility[hints[i]] = (130, 130, 130)
        visibility[static[i]] = (0, 255, 80)
        visibility[moving[i]] = (255, 100, 0)
        rows.append((f"t={t}", *(frame[crop] for frame in (
            truth[i], seed[i], temporal[i], spatial["raw_forward"][0][i], selected[i],
            np.where(admitted[i, ..., None], selected[i], seed[i]), visibility))))
    sheet(output / "subject.png", ("03 truth", "evidence", "temporal", "spatial fwd", "pre-check",
                                   "admitted on evidence", "support"), rows, 224)
    return scores
