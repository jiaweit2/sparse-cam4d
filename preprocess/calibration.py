"""Bounded fixed-rig refinement from synchronized, static real-image tracks."""
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass
class Tracks:
    xy: np.ndarray   # (landmarks, two cameras, xy)
    rgb: np.ndarray  # corresponding real patch means

    def take(self, keep):
        return Tracks(self.xy[keep], self.rgb[keep])


def _read(path, size):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != size:
            raise ValueError(f"Invalid calibration frame: {path}")
        return np.asarray(image)


def _static(paths, times, size):
    # Compute the envelope separately on each side of the time split. A subject
    # passing over an otherwise static corner should disqualify that patch.
    for n, t in enumerate(times):
        blurred = cv2.GaussianBlur(_read(paths[t], size), (7, 7), 1.4)
        if not n:
            low, high = blurred.copy(), blurred.copy()
        else:
            np.minimum(low, blurred, out=low)
            np.maximum(high, blurred, out=high)
    stable = ((high - low).max(axis=2) <= 22).astype(np.uint8)
    return cv2.erode(stable, np.ones((11, 11), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _features(image, mask, detector):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    points, descriptors = detector.detectAndCompute(gray, mask)
    if len(points) < 2:
        return None
    xy = np.array([p.pt for p in points])
    x, y = xy.round().astype(int).T
    rgb = cv2.blur(image, (7, 7))[y, x]
    root = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1))
    return xy, rgb, root


def _recurring(rows, duration):
    """Collapse repeated detections to one vote per spatial landmark, not one per frame."""
    if not rows:
        return Tracks(np.empty((0, 2, 2)), np.empty((0, 2, 3), np.uint8))
    xy, colors, times = map(np.array, zip(*rows))
    tree = cKDTree(xy.reshape(len(xy), 4))
    used = np.zeros(len(rows), bool)
    keep = []
    for i in range(len(rows)):
        if used[i]:
            continue
        near = [j for j in tree.query_ball_point(xy[i].ravel(), 3.) if not used[j]]
        used[near] = True
        if np.ptp(times[near]) < duration / 3:
            continue
        # Retain an actual synchronized observation, not a synthetic mean pair.
        delta = xy[near] - np.median(xy[near], axis=0)
        keep.append(near[np.argmin(np.square(delta).sum(axis=(1, 2)))])
    return Tracks(xy[keep], colors[keep])


def _collect(paths, times, size):
    masks = [_static(camera, times, size) for camera in paths]
    detector = cv2.SIFT_create(nfeatures=2400, contrastThreshold=.016)
    matcher = cv2.BFMatcher()
    rows = {pair: [] for pair in combinations(range(len(paths)), 2)}
    for t in times:
        features = [_features(_read(camera[t], size), mask, detector)
                    for camera, mask in zip(paths, masks, strict=True)]
        for (i, j), matches in rows.items():
            if features[i] is None or features[j] is None:
                continue
            a, ca, da = features[i]
            b, cb, db = features[j]
            reverse = matcher.match(db, da)
            for first, second in matcher.knnMatch(da, db, k=2):
                u, v = first.queryIdx, first.trainIdx
                if first.distance < .8 * second.distance and reverse[v].trainIdx == u:
                    matches.append(((a[u], b[v]), (ca[u], cb[v]), t))
    return {pair: _recurring(values, times[-1] - times[0]) for pair, values in rows.items()}


def _separate(fit, test, count):
    # Reserve spatial tracks across ALL pairs. A corner visible in three
    # cameras must not reappear in the fit via a different pair or octave.
    reserved = [[] for _ in range(count)]
    validation = {}
    for pair, tracks in test.items():
        x, y = np.floor(tracks.xy / 16).astype(int).transpose(2, 0, 1)
        hold = ((3 * x + 7 * y + pair) % 9 == 0).any(axis=1)
        validation[pair] = tracks.take(hold)
        for side, camera in enumerate(pair):
            reserved[camera].extend(tracks.xy[hold, side])
    trees = [cKDTree(points) if points else None for points in reserved]
    train = {}
    for pair, tracks in fit.items():
        keep = np.ones(len(tracks.xy), bool)
        for side, camera in enumerate(pair):
            if trees[camera] is not None:
                keep &= trees[camera].query(tracks.xy[:, side])[0] > 6
        train[pair] = tracks.take(keep)
    return train, validation


def _triangulate(poses, k, pair, xy):
    """DLT in the VGGT gauge; use the same pixels on both sides of a comparison."""
    if not len(xy):
        return np.empty((0, 3)), np.empty((0, 2)), np.empty(0, bool)
    rotations = poses[list(pair), :3, :3].transpose(0, 2, 1)
    centers = poses[list(pair), :3, 3]
    projection = k[list(pair)] @ rotations
    matrices = np.concatenate((projection, -projection @ centers[..., None]), axis=2)
    homogeneous = cv2.triangulatePoints(*matrices, xy[:, 0].T, xy[:, 1].T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz = homogeneous[:, :3] / homogeneous[:, 3:]
        rays = xyz[:, None] - centers
        projected = np.einsum("ijk,nik->nij", projection, rays)
        error = np.linalg.norm(projected[..., :2] / projected[..., 2:] - xy, axis=2)
        directions = rays / np.linalg.norm(rays, axis=2, keepdims=True)
        cosine = (directions[:, 0] * directions[:, 1]).sum(axis=1)
    valid = ((projected[..., 2] > 0).all(1) & np.isfinite(error).all(1)
             & (np.abs(cosine) < np.cos(np.deg2rad(2.))))
    return xyz, error, valid


def _screen(poses, k, pairs, *, training):
    screened = {}
    for pair, tracks in pairs.items():
        _, error, valid = _triangulate(poses, k, pair, tracks.xy)
        tracks = tracks.take(valid & (error.max(axis=1) <= 24))
        if training and len(tracks.xy) >= 12:
            # Fit the outlier model only on training frames. Never filter
            # validation errors against a fundamental matrix estimated here.
            _, mask = cv2.findFundamentalMat(tracks.xy[:, 0], tracks.xy[:, 1],
                                             cv2.USAC_MAGSAC, 2., .999, 5000)
            if mask is None or mask.sum() < .5 * len(tracks.xy):
                tracks = tracks.take(slice(0))
            else:
                tracks = tracks.take(mask.ravel() != 0)
        screened[pair] = tracks
    return screened


def _distributed(xy, size):
    return all(cv2.contourArea(cv2.convexHull(points.astype(np.float32))) >= .03 * np.prod(size)
               for points in xy.transpose(1, 0, 2))


def _bundle(poses, k, train):
    """Robust sparse two-view landmark BA with one shared parameter block per camera."""
    count = len(poses)
    centers = poses[:, :3, 3]
    scale = np.median(np.linalg.norm(np.diff(centers, axis=0), axis=1))
    cameras, pixels, points = [], [], []
    rng = np.random.default_rng(42)
    for pair, tracks in train.items():
        xy = tracks.xy
        if len(xy) > 192:
            xy = xy[rng.choice(len(xy), 192, replace=False)]
        xyz, _, _ = _triangulate(poses, k, pair, xy)
        cameras.extend([pair] * len(xy))
        pixels.extend(xy)
        points.extend(xyz)
    ids = np.array(cameras).ravel()
    observed = np.array(pixels).reshape(-1, 2)
    landmark = np.arange(len(points)).repeat(2)
    # Camera zero fixes the world frame. Parameterize the first baseline
    # on a sphere to remove the similarity scale ambiguity exactly.
    prior = np.array([.015] * 3 + [np.deg2rad(.6)] * 3 + [.015])
    n = count * 7

    def unpack(x):
        delta = x[:n].reshape(count, 7) * prior
        delta[0, :6] = 0
        p, intrinsics = poses.copy(), k.copy()
        p[:, :3, 3] += scale * delta[:, :3]
        direction = p[1, :3, 3] - centers[0]
        p[1, :3, 3] = centers[0] + direction * np.linalg.norm(centers[1] - centers[0]) / np.linalg.norm(direction)
        p[:, :3, :3] = poses[:, :3, :3] @ Rotation.from_rotvec(delta[:, 3:6]).as_matrix()
        intrinsics[:, (0, 1), (0, 1)] *= 1 + delta[:, 6:]
        return p, intrinsics

    def residual(x):
        p, intrinsics = unpack(x)
        xyz = x[n:].reshape(-1, 3)
        rays = xyz[landmark] - p[ids, :3, 3]
        projection = intrinsics @ p[:, :3, :3].transpose(0, 2, 1)
        projected = np.einsum("nij,nj->ni", projection[ids], rays)
        prediction = projected[:, :2] / np.maximum(projected[:, 2:], 1e-8 * scale)
        return np.r_[(prediction - observed).ravel(), x[:n]]

    initial = np.r_[np.zeros(n), np.ravel(points)]
    columns = np.column_stack((7 * ids[:, None] + np.arange(7), n + 3 * landmark[:, None] + np.arange(3)))
    rows = np.r_[np.arange(observed.size).repeat(10), observed.size + np.arange(n)]
    cols = np.r_[columns.repeat(2, axis=0).ravel(), np.arange(n)]
    sparsity = coo_matrix((np.ones_like(rows), (rows, cols)), shape=(observed.size + n, len(initial))).tocsr()
    limits = np.r_[np.full(n, 3.), np.full(len(initial) - n, np.inf)]
    result = least_squares(residual, initial, jac_sparsity=sparsity, loss="soft_l1", x_scale="jac",
                           bounds=(-limits, limits), max_nfev=60, ftol=1e-5)
    if not result.success or not np.isfinite(result.x).all() or np.max(np.abs(result.x[:n])) >= 2.99:
        return None
    return unpack(result.x)


def _metrics(errors, count):
    def summarize(values):
        return np.percentile(np.concatenate(values), [50, 90]).tolist()

    result = {"overall": summarize([e.ravel() for e in errors.values()])}
    for (i, j), e in errors.items():
        result[f"pair_{i}_{j}"] = summarize([e.ravel()])
    for i in range(count):
        result[f"camera_{i}"] = summarize([e[:, pair.index(i)] for pair, e in errors.items() if i in pair])
    return result


def _evaluate(poses, k, train, valid, size, report, subject_arc):
    active = {}
    for pair, fit in train.items():
        test = valid[pair]
        if (len(fit.xy) < 24 or len(test.xy) < 10 or not _distributed(fit.xy, size)
                or not _distributed(test.xy, size)):
            if pair[1] == pair[0] + 1:
                report["reason"] = f"insufficient distributed static support for adjacent cameras {pair}"
                return None
            continue
        xyz, _, _ = _triangulate(poses, k, pair, fit.xy)
        singular = np.linalg.svd(xyz - xyz.mean(axis=0), compute_uv=False)
        if singular[-1] < .015 * singular[0]:
            report["reason"] = f"nearly planar landmarks for cameras {pair}"
            return None
        active[pair] = fit
    try:
        candidate = _bundle(poses, k, active)
    except (np.linalg.LinAlgError, FloatingPointError) as error:
        report["reason"] = f"numerical failure during bundle adjustment: {error}"
        return None
    if candidate is None:
        report["reason"] = "bundle adjustment did not converge inside the trust region"
        return None
    new, intrinsics = candidate
    if not np.isfinite(new).all() or not np.isfinite(intrinsics).all():
        report["reason"] = "non-finite camera solution"
        return None
    baseline = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    lengths = np.linalg.norm(np.diff(new[:, :3, 3], axis=0), axis=1)
    shift = np.linalg.norm(new[:, :3, 3] - poses[:, :3, 3], axis=1) / np.median(baseline)
    delta = poses[:, :3, :3].transpose(0, 2, 1) @ new[:, :3, :3]
    angles = np.rad2deg(Rotation.from_matrix(delta).magnitude())
    focal = intrinsics[:, 0, 0] / k[:, 0, 0] - 1
    report.update(translation_in_baselines=shift.tolist(), rotation_degrees=angles.tolist(),
                  focal_change=focal.tolist(), baseline_ratio=(lengths / baseline).tolist())
    if (np.any(shift > .04) or np.any(angles > 2) or np.any(np.abs(focal) > .04)
            or np.any(np.abs(lengths / baseline - 1) > .04)):
        report["reason"] = "pose, focal length or baseline change exceeds limits"
        return None
    if subject_arc:
        from .arc import arc_path

        try:
            arc_path(new, intrinsics, 1)
        except ValueError as error:
            report["reason"] = f"refinement would invalidate the open arc: {error}"
            return None
    before, after = {}, {}
    for pair, tracks in valid.items():
        if not len(tracks.xy):
            continue
        _, before[pair], _ = _triangulate(poses, k, pair, tracks.xy)
        _, after[pair], visible = _triangulate(new, intrinsics, pair, tracks.xy)
        if not visible.all():
            report["reason"] = f"lost held-out visibility or parallax for cameras {pair}"
            return None
    old, proposed = _metrics(before, len(poses)), _metrics(after, len(poses))
    report.update(before_px=old, candidate_px=proposed)
    median = old["overall"][0]
    if median - proposed["overall"][0] < max(.25, .10 * median):
        report["reason"] = "insufficient held-out median improvement"
        return None
    for key in old:
        if np.any(np.subtract(proposed[key], old[key]) > .1):
            report["reason"] = f"held-out median or p90 regression: {key}"
            return None
    report["reason"] = "held-out improvement passed all camera and pair checks"
    return candidate


def _colors(poses, k, pairs):
    colors = {}
    for pair, tracks in pairs.items():
        _, error, visible = _triangulate(poses, k, pair, tracks.xy)
        samples = tracks.rgb[visible & (error.max(axis=1) <= 2.)]
        if len(samples):
            colors[pair] = (samples[:, 0], samples[:, 1])
    return colors


def refine_rig(files, poses, k, size, *, subject_arc=False, photometric=False):
    """Use full-resolution OpenCV intrinsics. Never modify inputs or incorporate generated RGB."""
    poses, k = np.asarray(poses, dtype=float), np.asarray(k, dtype=float)
    paths = list(files.values())
    frames = len(paths[0])
    if len(paths) != len(poses) or any(len(camera) != frames for camera in paths):
        raise ValueError("Rig calibration requires one synchronized recording per pose")
    if subject_arc:
        from .arc import arc_path

        arc_path(poses, k, 1)
    report = {"accepted": False, "prior_poses": poses.tolist(), "prior_intrinsics": k.tolist()}
    train, valid = {}, {}
    if frames < 15:
        report["reason"] = "fewer than 15 synchronized frames"
    else:
        times = np.linspace(0, frames - 1, min(frames, 20)).round().astype(int).tolist()
        held = times[2::4]
        fit = [t for t in times if t not in held]
        report.update(fit_frames=fit, validation_frames=held)
        train, valid = _separate(_collect(paths, fit, size), _collect(paths, held, size), len(paths))
        train = _screen(poses, k, train, training=True)
        valid = _screen(poses, k, valid, training=False)
        report["pair_counts"] = {f"{i}_{j}": [len(train[i, j].xy), len(valid[i, j].xy)] for i, j in train}
        candidate = _evaluate(poses, k, train, valid, size, report, subject_arc)
        if candidate is not None:
            poses, k = candidate
            report["accepted"] = True
    report.update(poses=poses.tolist(), intrinsics=k.tolist())
    model = None
    if photometric:
        from .photometric import fit_photometric

        model, color_report = fit_photometric(_colors(poses, k, train), _colors(poses, k, valid), len(paths))
        report.update(photometric=color_report, color_model=model.tolist())
    return poses, k, model, report
