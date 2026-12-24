"""Check post-fit repairs against real photographs before changing the native scene."""
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import gc
from itertools import chain
import json
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageOps
from scipy.ndimage import maximum_filter, minimum_filter
import torch

from utils.dual_training import POINTS
from utils.general_utils import inverse_sigmoid
from utils.sh_utils import C0, RGB2SH
from utils.video_options import ARTIFIXER_SIZE as SIZE, ARTIFIXER_VIEWS as VIEWS
from . import views
from .parallel import device_map, devices
from .runtime import TRAIN_ITERATIONS
from .spatial import agreement_margin


PROBES = range(3, VIEWS - 3, 3)
KEPT = [0, *PROBES, VIEWS - 1]
MAX_ADDITIONS = 32  # Per requested instant, not per pose.


def camera_rig(scene, capture, poses, left):
    """Use the fitted checkpoint extrinsics, not the nominal VGGT initialization."""
    from scene.differentiable_cameras import DifferentiableCamera

    config = OmegaConf.load(scene / "train.yaml")
    model = config.ModelParams
    count, frames = len(capture["videos"]), capture["frames"]
    records = json.loads((scene / views.TRANSFORMS_FILE).read_text())
    if (not model.matched_video or not model.video_recovery or model.wan_appearance
            or model.Ntime != frames or model.frame_ratio != .1 or model.resolution != 1
            or model.transforms_file != views.TRANSFORMS_FILE or model.get("white_background", False)
            or model.get("scene_scale_ratio", 1) != 1 or model.get("sh_degree", 3) != 3
            or config.gaussian_dim != 4 or not config.rot_4d or list(config.time_duration) != [0, 1]
            or config.ModelHiddenParams.train_distortion or not config.PipelineParams.eval_shfs_4d
            or config.OptimizationParams.iterations != TRAIN_ITERATIONS or len(records) != count * frames
            or set(poses) != set(range(count)) or left not in range(count - 1)):
        raise ValueError("ArtiFixer requires the native matched real-only 4DGS rig and an adjacent camera pair")
    size = records[0]["width"], records[0]["height"]
    c2w = np.tile(np.eye(4), (count, 1, 1))
    k = np.tile(np.eye(3), (count, 1, 1))
    for i in range(count):
        first = records[i * frames]
        for t in range(frames):
            row = records[i * frames + t]
            if (row["id"] != i or row["is_true_image"] != 1 or row["time"] != t / frames
                    or row["file_path"] != f"images/cam{i:02d}_{t:04d}.png" or (row["width"], row["height"]) != size
                    or any(row[key] != first[key] for key in ("fx", "fy", "cx", "cy", "transform_matrix"))):
                raise ValueError(f"Not a synchronized real camera: {i}, frame {t}")
        q, translation = poses[i]
        r = DifferentiableCamera.quaternion_to_matrix(q).numpy()
        c2w[i, :3, :3] = r
        c2w[i, :3, 3] = -r @ translation.numpy()
        k[i, 0] = [first["fx"], 0, first["cx"]]
        k[i, 1] = [0, first["fy"], first["cy"]]
    views.camera_poses(np.linalg.inv(c2w)[:, :3], k)
    real = views.camera_path(c2w, k, size, size, 0)
    path = sweep_path(c2w, k, size, subject_arc=capture["trajectory"] == "arc150")
    start = left * (VIEWS - 1)
    return real, path[start:start + VIEWS]


def sweep_path(c2w, k, size, *, subject_arc):
    # Match ImageOps.fit: scale uniformly, then center-crop to the model grid.
    scale = max(SIZE[0] / size[0], SIZE[1] / size[1])
    k = k.copy()
    k[:, :2] *= scale
    k[:, :2, 2] += (np.array(SIZE) - np.array(size) * scale) / 2
    if (k[:, 0, 2] <= 0).any():
        # DifferentiableCamera would silently use a centered projection in this case.
        raise ValueError("The cropped principal point is outside the native shifted-projection convention")
    return views.camera_path(c2w, k, SIZE, SIZE, VIEWS - 2, subject_arc=subject_arc)


def photograph(scene, camera, frame, *, crop=False):
    path = scene / f"images/cam{camera['id']:02d}_{frame:04d}.png"
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (camera["width"], camera["height"]):
            raise ValueError(f"Unexpected real training image: {path}")
        if crop:
            image = ImageOps.fit(image, SIZE, method=Image.Resampling.LANCZOS)
        return np.asarray(image)


class NativeScene:
    """Restore render state without creating a training Scene or touching its output files."""

    def __init__(self, parameters, frames, cameras, device):
        from gaussian_renderer import differentiable_render_with_hexplane
        from scene.differentiable_cameras import DifferentiableCamera
        from scene.mix_gaussian_model import MixGaussianModel

        if (len(parameters) != 21 or not parameters[16] or parameters[17] is not None or parameters[19]
                or parameters[2].shape != (len(parameters[1]), 1, 3)
                or parameters[3].shape != (len(parameters[1]), 47, 3)):
            raise ValueError("Expected a real-only native checkpoint with 4D spherical harmonics and no distortion")
        self.render = differentiable_render_with_hexplane
        self.cameras = {}
        for c in cameras:
            w2c = np.linalg.inv(c["transform_matrix"])
            self.cameras[id(c)] = DifferentiableCamera(
                c["id"], w2c[:3, :3].T, w2c[:3, 3], c["width"], c["height"],
                c["cx"], c["cy"], c["fx"], c["fy"], data_device=device,
            )
        self.frames = frames
        self.background = torch.zeros(3, device=device)
        self.pipe = SimpleNamespace(env_map_res=0, debug=False, convert_SHs_python=False, compute_cov3D_python=False)
        self.model = MixGaussianModel(3, gaussian_dim=4, time_duration=[0., 10.], rot_4d=True, sh_degree_t=2,
                                      frame_ratio=.1, Ntime=frames, video_training=True)
        self.model.restore(parameters, None, self, iteration=TRAIN_ITERATIONS, resume_training=False)
        for name in (*POINTS, "_features_rest"):
            getattr(self.model, name).requires_grad_(False)

    def __call__(self, camera, frame, *, rgb_only):
        if frame not in range(self.frames):
            raise ValueError(f"Frame {frame} outside the fitted scene")
        view = SimpleNamespace(timestamp=(frame / self.frames) / self.model.frame_ratio,
                               image_width=camera["width"], image_height=camera["height"],
                               is_true_image=bool(camera["is_true_image"]), distort_time=None)
        return self.render(view, self.cameras[id(camera)], self.model, self.pipe, self.background,
                           apply_distortion=False, rgb_only=rgb_only, screen_grad=False)


def native_scenes(parameters, frames, cameras, primary):
    return {d: NativeScene(parameters, frames, cameras, d) for d in devices(primary)}


def release_models():
    gc.collect()
    torch.cuda.empty_cache()


def render_sweep(renders, cameras, frame, *, rgb_only=False):
    """Distribute poses, not the Gaussian set. Restore camera order before model conditioning."""
    @torch.no_grad()
    def one(device, camera):
        output = renders[device](camera, frame, rgb_only=rgb_only)
        color = output["render"]
        h, w = camera["height"], camera["width"]
        if color.shape != (3, h, w) or not torch.isfinite(color).all():
            raise ValueError(f"Invalid 4DGS RGB at frame {frame}, pose {camera['id']}")
        rgb = color.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        if rgb_only:
            return rgb
        a, z = output["alpha"], output["depth"]
        if (a.shape != (1, h, w) or z.shape != a.shape or not torch.isfinite(a).all()
                or not torch.isfinite(z).all() or a.min() < 0 or a.max() > 1):
            raise ValueError(f"Invalid 4DGS opacity/depth at frame {frame}, pose {camera['id']}")
        # CUDA returns alpha-weighted camera Z, not range or normalized depth.
        return rgb, a[0].cpu().numpy(), torch.where(a > 0, z / a, 0)[0].cpu().numpy()

    results = list(device_map(renders, one, cameras))
    if rgb_only:
        return np.stack(results)
    return tuple(np.stack(channel) for channel in zip(*results, strict=True))


def trusted_depth(rgb, alpha, z, photos):
    """Opaque, locally continuous camera Z corroborated by the corresponding real pixels."""
    trusted = (alpha >= .95) & (z > 0)
    trusted &= maximum_filter(z, (1, 3, 3)) <= minimum_filter(z, (1, 3, 3)) * (1 + views.DEPTH_TOLERANCE)
    residual = rgb.astype(np.int16) - photos
    return trusted & (np.abs(residual).max(3) <= 2 * views.COLOR_TOLERANCE)


@dataclass
class Sweep:
    """Native endpoints around seven probes; only the probes have generated evidence."""
    rgb: np.ndarray
    alpha: np.ndarray
    depth: np.ndarray
    photos: np.ndarray
    repaired: np.ndarray | None = None

    def __post_init__(self):
        # Also read, but never rewrite, checksummed 25-pose v1 sweeps.
        if len(self.rgb) == VIEWS:
            self.rgb, self.alpha, self.depth = (a[KEPT] for a in (self.rgb, self.alpha, self.depth))
            if self.repaired is not None:
                self.repaired = self.repaired[PROBES]
        shape = self.photos.shape[1:]
        if (self.photos.ndim != 4 or shape[-1] != 3 or len(self.photos) != 2
                or self.rgb.shape != (len(KEPT), *shape) or self.alpha.shape != self.rgb.shape[:-1]
                or self.depth.shape != self.alpha.shape or self.rgb.dtype != np.uint8 or self.photos.dtype != np.uint8
                or self.alpha.dtype != np.float32 or self.depth.dtype != np.float32
                or not np.isfinite(self.depth).all() or not np.all((self.alpha >= 0) & (self.alpha <= 1))
                or (self.repaired is not None and (self.repaired.shape != (len(PROBES), *shape)
                                                  or self.repaired.dtype != np.uint8))):
            raise ValueError("Invalid ArtiFixer sweep geometry, photographs or predictions")

    def anchors(self):
        z = self.depth[[0, -1]]
        trusted = trusted_depth(self.rgb[[0, -1]], self.alpha[[0, -1]], z, self.photos)
        return views.RigFrame((), list(self.photos), self.photos, z, trusted)

    def targets(self, frame, cameras, weights, *, surfaces):
        if self.repaired is None:
            raise ValueError("Missing ArtiFixer prediction")
        for i, (pose, weight) in enumerate(zip(PROBES, weights, strict=True)):
            target = self.repaired[i].astype(np.float32) / 255
            if not surfaces:
                target *= self.alpha[i + 1, ..., None]
            yield Target(frame, cameras[pose], target, weight)


@dataclass
class Target:
    frame: int
    camera: dict
    rgb: np.ndarray
    confidence: np.ndarray | None = None


@dataclass
class TargetBatch:
    """Re-readable targets; normalization includes views skipped for zero support."""
    views: int
    read: Callable[[], Iterable[Target]]


def pixel_camera(camera):
    # The rasterizer and model use half-integer centers. The projection
    # helpers index pixels from (0, 0) at the center of the top-left pixel.
    return dict(camera, cx=camera["cx"] - .5, cy=camera["cy"] - .5)


def _project(camera, sources, clouds, sweep, index, *, surfaces):
    measured, hint, keys, z = views.project_consensus(
        pixel_camera(camera), clouds, sources=sources, return_hints=True, return_depth=True,
        include_measured_keys=True,
    )
    reference = np.where(measured[..., 3:] > 0, measured[..., :3], hint[..., :3])
    aligned = np.abs(sweep.depth[index] - z) <= views.DEPTH_TOLERANCE * z
    if surfaces:
        # An empty ray has no target depth to compare. Require both real
        # footprints. Retain conflicting keys so they can veto other poses.
        corroborated = measured[..., 3] > 0
        supported = corroborated & ((sweep.alpha[index] == 0) | aligned)
        pixels = np.flatnonzero(corroborated)
    else:
        supported = (z > 0) & (sweep.alpha[index] > 0) & aligned
        pixels = np.flatnonzero(supported)
    return reference, supported, pixels, keys[pixels]


def _geometry(sweeps, cameras, workers, *, surfaces):
    """Unproject each real camera once; each device depth-tests its own subset of probes."""
    sources = [pixel_camera(cameras[i]) for i in (0, -1)]
    rigs = [s.anchors() for s in sweeps]

    def source_clouds(device, i):
        group = []
        for t, rig in enumerate(rigs):
            trusted = rig.trusted[i]
            if t == 1:
                trusted, stable = views.temporal_trust(*rigs, i)
                if surfaces:
                    trusted = stable
            group.append(views._unproject(sources[i], rig.images[i], rig.depth[i], trusted, device))
        return group, stable

    groups, stable = zip(*device_map(workers, source_clouds, range(2)), strict=True)
    clouds = {d: [[tuple(x.to(d) for x in cloud) for cloud in pair] for pair in zip(*groups, strict=True)]
              for d in workers}

    def project(device, i, dt):
        return _project(cameras[PROBES[i]], sources, clouds[device][1 + dt], sweeps[1 + dt], i + 1,
                        surfaces=surfaces)

    return project, np.stack(stable).ravel(), groups[0][1][0]


def _color_error(center, index, pixels, anchors):
    # Remove half a byte of rounding uncertainty before unpremultiplying.
    a = center.alpha[index].ravel()[pixels, None]
    raw = center.rgb[index].reshape(-1, 3)[pixels]
    return (np.abs(raw - a * anchors).max(1) - .5) / a[:, 0]


def has_support(sweeps, cameras, device, *, surfaces):
    """Necessary conditions only. A confirming pose need not itself need repair."""
    workers = devices(device)
    project, stationary, _ = _geometry(sweeps, cameras, workers, surfaces=surfaces)
    center = sweeps[1]

    def potential(worker, i):
        reference, mask, pixels, keys = project(worker, i, 0)
        anchors = reference.reshape(-1, 3)[pixels].astype(np.int16)
        if surfaces:
            raw = center.rgb[i + 1].reshape(-1, 3)[pixels]
            weak = center.alpha[i + 1].ravel()[pixels] < .75
            gap = weak & (np.abs(raw - anchors).max(1) > 4)
        else:
            gap = _color_error(center, i + 1, pixels, anchors) > 4
        # Motion tracks need support at all three instants, but not the
        # identical source pixel or a stationary depth neighborhood.
        possible = mask.ravel()[pixels].copy()
        static = stationary[keys]
        possible &= ~static | minimum_filter(mask, 3, mode="constant").ravel()[pixels]
        for dt in (-1, 1):
            if not possible.any():
                break
            ref, support, other, ids = project(worker, i, dt)
            possible &= support.ravel()[pixels]
            same = np.full(mask.size, -1, np.int32)
            same[other] = ids
            aligned = minimum_filter(support, 3, mode="constant").ravel()[pixels] & (same[pixels] == keys)
            aligned &= (np.abs(ref.reshape(-1, 3)[pixels] - anchors) <= views.STATIC_COLOR_TOLERANCE).all(1)
            possible &= ~static | aligned
        return keys[possible], gap[possible], anchors[possible]

    previous = None
    for keys, gap, anchors in device_map(workers, potential, range(len(PROBES))):
        if previous is not None:
            ids, weak, refs = previous
            _, left, right = np.intersect1d(ids, keys, assume_unique=True, return_indices=True)
            agree = (np.abs(refs[left] - anchors[right]) <= views.COLOR_TOLERANCE).all(1)
            if np.any(agree & (weak[left] | gap[right])):
                return True
        previous = keys, gap, anchors
    return False


def _tracks(sweeps, cameras, device, *, surfaces):
    """Track the same z-tested real samples across three instants and neighboring angles."""
    if any(s.repaired is None for s in sweeps):
        raise ValueError("Verification requires three independently repaired instants")
    workers = devices(device)
    project, stationary, points = _geometry(sweeps, cameras, workers, surfaces=surfaces)

    def evaluate(worker, i):
        def read(dt):
            reference, supported, pixels, keys = project(worker, i, dt)
            return views.TextureFrame(sweeps[1 + dt].repaired[i], reference, np.zeros_like(supported),
                                      supported, pixels, keys)

        sample = read(0)
        stable = stationary[sample.keys]
        scores = agreement_margin(sample.prediction, sample.reference, sample.hints)
        confidence = np.maximum(0, scores.ravel()[sample.pixels])
        track = not surfaces and np.any(~stable & (confidence > 0))
        return views.check_texture(sample, stable, confidence, read, track=track)

    candidates = []
    for current in device_map(workers, evaluate, range(len(PROBES))):
        if candidates:
            views.match_poses(candidates[-1], current)
        candidates.append(current)
    return candidates, points


def screen(sweeps, cameras, frame, device):
    candidates, _ = _tracks(sweeps, cameras, device, surfaces=False)
    center = sweeps[1]
    weights = []
    total = len(PROBES) * center.alpha[0].size
    stats = dict(frame=frame, total=total, supported=0, accepted=0, moving=0, partial=0)
    for i, candidate in enumerate(candidates, 1):
        pixels = candidate.pixels
        alpha = center.alpha[i]
        old = _color_error(center, i, pixels, candidate.anchors)
        new = np.abs(candidate.colors - candidate.anchors).max(1)
        gain = old - new
        keep = candidate.admitted & (old > 4) & (gain > 2) & (new <= views.COLOR_TOLERANCE)
        stats["supported"] += len(pixels)
        stats["accepted"] += int(keep.sum())
        stats["moving"] += int(candidate.moving[keep].sum())
        stats["partial"] += int((alpha.ravel()[pixels[keep]] < .95).sum())
        weight = np.zeros_like(alpha)
        score = candidate.confidence * np.clip(gain / 16, 0, 1)
        score[candidate.moving] *= .5
        weight.ravel()[pixels[keep]] = score[keep]
        weights.append(weight)
    stats["rejected"] = total - stats["accepted"]
    return weights, stats


@dataclass
class SurfaceSeed:
    frame: int
    xyz: np.ndarray
    radius: float
    rgb: np.ndarray
    weight: float


def _real_support(points, low, high, frame, real, original):
    """Veto a new foreground or a conflicting photograph in any visible real view."""
    keep = np.ones(len(points), dtype=bool)
    seen = np.zeros(len(points), dtype=np.int32)
    if not len(points):
        return keep

    def project(device, sample):
        camera = pixel_camera(sample.camera)
        pose = np.asarray(camera["transform_matrix"])
        x, y, z = ((points - pose[:3, 3]) @ pose[:3, :3]).T
        idx = np.flatnonzero(z > 0)
        u = np.rint(camera["fx"] * x[idx] / z[idx] + camera["cx"])
        v = np.rint(camera["fy"] * y[idx] / z[idx] + camera["cy"])
        inside = (u >= 0) & (v >= 0) & (u < camera["width"]) & (v < camera["height"])
        if not inside.any():
            return None
        idx, u, v = idx[inside], u[inside].astype(int), v[inside].astype(int)
        _, alpha, depth = render_sweep({device: original[device]}, [sample.camera], frame)
        a, surface = alpha[0, v, u], depth[0, v, u]
        opaque = a >= .95
        aligned = np.abs(surface - z[idx]) <= views.DEPTH_TOLERANCE * z[idx]
        hidden = opaque & ~aligned & (surface > 0) & (surface < z[idx])
        photo = np.rint(sample.rgb[v[~hidden], u[~hidden]] * 255).astype(np.int16)
        return idx, hidden | aligned | (a == 0), opaque & aligned, idx[~hidden], photo

    for result in device_map(original, project, (s for s in real if s.frame == frame)):
        if result is None:
            continue
        idx, valid, measured, visible, photo = result
        keep[idx] &= valid
        seen[idx] += measured
        # A prediction halfway between disagreeing photographs must not pass.
        low[visible] = np.minimum(low[visible], photo)
        high[visible] = np.maximum(high[visible], photo)
    return keep & (seen >= 2) & (high - low <= views.COLOR_TOLERANCE).all(1)


def screen_surfaces(sweeps, cameras, frame, device, real, original):
    """Fit one color per corroborated real point, not one new splat per generated ray."""
    candidates, points = _tracks(sweeps, cameras, device, surfaces=True)
    center = sweeps[1]
    height, width = center.alpha.shape[1:]
    # Two-source hits always carry the first camera's z-buffer key. Pool
    # predictions in that camera's grid, vetoing conflicts even at distant poses.
    n = height * width
    consistent = np.ones(n, bool)
    count = np.zeros(n, np.int32)
    color = np.zeros((n, 3), np.float32)
    low, high = np.full((n, 3), 255, np.int16), np.zeros((n, 3), np.int16)
    best = np.zeros(n, np.float32)
    scores = []
    for i, c in enumerate(candidates, 1):
        k = c.keys
        alpha = center.alpha[i].ravel()[c.pixels]
        raw = center.rgb[i].reshape(-1, 3)[c.pixels]
        error = np.abs(c.colors - c.anchors).max(1)
        gain = np.abs(raw - c.anchors).max(1) - error
        consistent[k] &= c.valid & ~c.conflict & (error <= views.STATIC_COLOR_TOLERANCE)
        low[k], high[k] = np.minimum(low[k], c.colors), np.maximum(high[k], c.colors)
        # Least-squares color with three times the weight on real observations.
        admitted = c.admitted
        color[k[admitted]] += 3 * c.anchors[admitted] + c.colors[admitted]
        count[k[admitted]] += 1
        score = c.confidence * (1 - alpha) * np.clip(gain / 16, 0, 1)
        score[~admitted | (alpha >= .75) | (gain <= 4) | (score < .1)] = 0
        scores.append(score)
        best[k] = np.maximum(best[k], score)

    consistent &= (high - low <= views.STATIC_COLOR_TOLERANCE).all(1)
    keys = np.flatnonzero(consistent & (best > 0))
    color[keys] /= (4 * 255 * count[keys, None])
    xyz = points.cpu().numpy()
    keys = keys[_real_support(xyz[keys], low[keys], high[keys], frame, real, original)]
    seeds = []
    selected = np.zeros(n, bool)
    occupied = np.zeros((height, width), bool)
    poses = np.asarray([c["transform_matrix"] for c in cameras])
    focal = np.asarray([max(c["fx"], c["fy"]) for c in cameras])
    for k in keys[np.argsort(-best[keys], kind="stable")]:
        y, x = divmod(k, width)
        if occupied[y, x]:
            continue
        z = ((xyz[k] - poses[:, :3, 3]) * poses[:, :3, 2]).sum(1)
        if (z <= 0).any():
            continue
        occupied[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2] = True
        selected[k] = True
        radius = .5 * np.min(z / focal)
        seeds.append(SurfaceSeed(frame, xyz[k].copy(), radius, color[k].copy(), best[k]))
        if len(seeds) == MAX_ADDITIONS:
            break

    weights = []
    stats = dict(frame=frame, total=n * len(PROBES), supported=0, accepted=0, empty=0, seeds=len(seeds))
    for i, (c, score) in enumerate(zip(candidates, scores, strict=True), 1):
        weight = np.zeros_like(center.alpha[i])
        weight.ravel()[c.pixels] = score * selected[c.keys]
        stats["supported"] += len(c.pixels)
        stats["accepted"] += int(np.count_nonzero(weight))
        stats["empty"] += int(np.count_nonzero((weight > 0) & (center.alpha[i] == 0)))
        weights.append(weight)
    stats["rejected"] = stats["total"] - stats["accepted"]
    return weights, stats, seeds


@torch.no_grad()
def append_surfaces(parameters, model, seeds):
    """Append render-only rows to the CPU checkpoint, without an optimizer or motion updates."""
    if not seeds:
        raise ValueError("Cannot add surfaces without verified real points")
    saved = list(parameters)
    xyz = parameters[1].new_tensor(np.stack([s.xyz for s in seeds]))
    rgb = xyz.new_tensor(np.stack([s.rgb for s in seeds]))
    radius = xyz.new_tensor([s.radius for s in seeds])[:, None]
    opacity = .5 * xyz.new_tensor([s.weight for s in seeds])[:, None]
    time = xyz.new_tensor([s.frame for s in seeds])[:, None] * model.min_timestep
    identity = xyz.new_zeros((len(seeds), 4))
    identity[:, 0] = 1
    # Identity 4D rotations give zero velocity. A quarter-frame sigma puts
    # both adjacent recorded instants below the rasterizer's .05 time cutoff.
    temporal = torch.full_like(time, model.min_timestep / 4)
    rows = {
        1: xyz, 2: RGB2SH(rgb)[:, None], 4: model.scaling_inverse_activation(radius.expand_as(xyz)),
        5: identity, 6: inverse_sigmoid(opacity), 13: time, 14: model.scaling_inverse_activation(temporal),
        15: identity,
    }
    for i in (3, 7, 8, 9, 10):  # Higher SH and per-point density statistics.
        rows[i] = saved[i].new_zeros((len(seeds), *saved[i].shape[1:]))
    for i, extra in rows.items():
        if len(saved[i]) != len(parameters[1]) or not torch.isfinite(extra).all():
            raise ValueError(f"Invalid 4DGS surface rows for checkpoint field {i}")
        saved[i] = torch.cat((saved[i], extra))
    return saved


def _checked(batch, measured):
    for sample in batch.read():
        if (sample.confidence is None) != measured or bool(sample.camera["is_true_image"]) != measured:
            raise ValueError("Expected real anchors and separately masked virtual targets")
        if not measured and not sample.confidence.any():
            continue
        yield sample


def verify_surfaces(before, after, real, repairs):
    """Compare the parent and reloaded scene concurrently, retaining just one image pair."""
    def jobs():
        for sample in chain(_checked(real, True), _checked(repairs, False)):
            yield before, sample
            yield after, sample

    @torch.no_grad()
    def measure(device, job):
        render, sample = job
        measured = sample.confidence is None
        output = render(sample.camera, sample.frame, rgb_only=measured)
        image = output["render"].permute(1, 2, 0)
        target = torch.as_tensor(sample.rgb, device=image.device)
        if image.shape != target.shape:
            raise ValueError("Unexpected surface fitting image size")
        error = ((image - target) * 255).square().mean(2).cpu().numpy()
        if not np.isfinite(error).all():
            raise ValueError("Invalid surface fitting render")
        if measured:
            return error, None, None
        mask = sample.confidence > 0
        alpha = output["alpha"][0].cpu().numpy()
        if not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1:
            raise ValueError("Invalid surface fitting opacity")
        return error[mask], alpha[mask], sample.confidence[mask]

    workers = tuple(dict.fromkeys((before.background.device, after.background.device)))
    results = device_map(workers, measure, jobs())
    anchor, gap, alpha = np.zeros((3, 2), np.float64)
    images = rays = 0
    weight = 0.
    for (old, a, weights), (new, b, _) in zip(results, results, strict=True):
        if weights is None:
            if new.sum(dtype=np.float64) > old.sum(dtype=np.float64) or (np.sqrt(new) > np.sqrt(old) + 2).any():
                raise RuntimeError("Rejected surface refinement: real-camera RGB error increased")
            anchor += old.mean(dtype=np.float64), new.mean(dtype=np.float64)
            images += 1
        else:
            if (b - a < 1 / 255).any() or (new >= old).any():
                raise RuntimeError("Rejected surface refinement: a verified ray did not gain coverage and improve RGB")
            gap += (old * weights).sum(dtype=np.float64), (new * weights).sum(dtype=np.float64)
            alpha += a.sum(dtype=np.float64), b.sum(dtype=np.float64)
            weight += weights.sum(dtype=np.float64)
            rays += len(a)
    if images != real.views or not images or not weight:
        raise RuntimeError("Missing real-camera or verified ArtiFixer surface targets")
    errors = [dict(real=float(np.sqrt(x / images)), repair=float(np.sqrt(y / weight)))
              for x, y in zip(anchor, gap, strict=True)]
    return dict(rmse_before=errors[0], rmse_after=errors[1],
                mean_alpha_before=float(alpha[0] / rays), mean_alpha_after=float(alpha[1] / rays))


@torch.no_grad()
def _batch(render, dc, targets, *, measured, backward):
    """Accumulate weighted squared-error derivatives, one native render at a time."""
    gradient, mass = torch.zeros_like(dc), torch.zeros_like(dc)
    sse = dc.new_zeros(())
    count = 0.
    seen = 0
    for sample in _checked(targets, measured):
        seen += 1
        target = torch.as_tensor(sample.rgb, device=dc.device).permute(2, 0, 1)
        with torch.set_grad_enabled(backward):
            image = render(sample.camera, sample.frame, rgb_only=True)["render"]
        if image.shape != target.shape or not torch.isfinite(image).all():
            raise ValueError("Invalid 4DGS color-training render")
        residual = image.detach() - target
        if sample.confidence is None:
            weighted = residual
            count += image.numel()
        else:
            weighted = residual * torch.as_tensor(sample.confidence, device=dc.device)
            count += 3 * float(sample.confidence.sum())
        sse += (residual * weighted).sum()
        if backward:
            # Normalize by the entire view, never by the accepted pixel count.
            scale = SIZE[0] * SIZE[1] * 3 / (image.numel() * targets.views)
            derivative, = torch.autograd.grad(image, dc, weighted, retain_graph=True)
            gradient.add_(derivative, alpha=scale)
            contribution, = torch.autograd.grad(image, dc, torch.ones_like(image))
            mass.add_(contribution, alpha=scale)
    if (not count or (measured and seen != targets.views) or not torch.isfinite(sse) or not torch.isfinite(gradient).all()
            or not torch.isfinite(mass).all() or (mass < 0).any()):
        raise ValueError("Missing or non-finite ArtiFixer training support")
    return float((sse / count).sqrt() * 255), gradient, mass


@torch.no_grad()
def fit(render, dc, real, repairs, *, peer=None):
    """Four projected gradient steps on DC; real images veto opposing repair gradients."""
    secondary, local = (render, dc) if peer is None else (peer, peer.model._features_dc)
    workers = (dc.device,) if peer is None else (dc.device, local.device)

    def evaluate(backward):
        if peer is not None:
            local.copy_(dc)

        def batch(device, measured):
            if measured:
                return _batch(render, dc, real, measured=True, backward=backward)
            return _batch(secondary, local, repairs, measured=False, backward=backward)

        return tuple(device_map(workers, batch, (True, False)))

    initial = dc.detach().clone()
    limit = 4 / (255 * C0)
    influenced = torch.zeros_like(dc, dtype=torch.bool)
    for step in range(4):
        (real_rmse, anchor, mass), (repair_rmse, generated, coverage) = evaluate(True)
        generated, coverage = generated.to(dc.device), coverage.to(dc.device)
        if step == 0:
            before = dict(real=real_rmse, repair=repair_rmse)
        # DC's RGB derivative is C0 times visibility. Keep the denominator
        # unweighted, with at least one full pixel of mass for a full step.
        scale = .5 / C0 / (mass + coverage).clamp_min(C0)
        agree = (generated != 0) & (anchor * generated >= 0)
        base = dc - initial - scale * anchor
        joint = (base - .1 * scale * generated).clamp(-limit, limit)
        proposed = initial + joint
        influenced |= agree & (proposed != initial + base.clamp(-limit, limit))
        dc.copy_(torch.where(agree, proposed, dc))
    changed = int(torch.count_nonzero(influenced & (dc != initial)))
    if not changed or not torch.isfinite(dc).all():
        raise RuntimeError("No finite, nonzero generated contribution to the 4DGS color update")
    original, updated = evaluate(False)
    after = dict(real=original[0], repair=updated[0])
    if after["real"] > before["real"] or after["repair"] >= before["repair"]:
        raise RuntimeError(f"Rejected refinement: real/repair RGB RMSE before {before}, after {after}")
    return dict(steps=4, generated_dc_entries=changed, rmse_before=before, rmse_after=after)
