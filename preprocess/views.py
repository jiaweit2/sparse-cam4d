"""Fixed-rig projection and temporal completion for native SparseCam4D."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from threading import Event

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm

from download_models import LORA_REPO, LORA_REVISION, VGGT_DIR, WAN_REPO, WAN_REVISION
from utils.checkpoints import CALIBRATION, PREPARED, PROJECTED, SPATIAL, TEMPORAL, finish_stage
from utils.video_options import ENHANCED, VIDEO_POLICY, WAN_REFINEMENTS, appearance_path, geometry_options, gpu_profile
from .runtime import CLIP_FRAMES, SMOKE_STEPS, TRAIN_ITERATIONS, check_capture_size
from .utils.sfm_utils import store_ply_with_time
from .utils.transforms_utils import extend_anchor_to_all_timestamps


ANCHOR_FILE = "preprocess/time_0000/sfm_transforms.json"
TRANSFORMS_FILE = "sfm_transforms_extend.json"
CLOUD_FILE = "vggt.ply"
MAX_POINTS = 120_000
MIN_COVERAGE = 0.2
EMPTY = 0xffffffff
DEPTH_TOLERANCE = 0.02
COLOR_TOLERANCE = 24
STATIC_COLOR_TOLERANCE = 12
TEMPORAL_JUMP = 0.08
# Share a VAE endpoint and one four-frame group, keeping the stride aligned.
CLIP_OVERLAP = 5


def camera_poses(extrinsics, intrinsics):
    w2c = np.tile(np.eye(4), (len(extrinsics), 1, 1))
    w2c[:, :3] = extrinsics
    rotations = w2c[:, :3, :3]
    if (not np.isfinite(w2c).all() or not np.isfinite(intrinsics).all()
            or not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4)
            or (intrinsics[:, (0, 1), (0, 1)] <= 0).any()):
        raise ValueError("Invalid VGGT calibration; check camera overlap and sharpness")
    c2w = np.linalg.inv(w2c)
    centers = c2w[:, :3, 3]
    if np.any(np.linalg.norm(np.diff(centers, axis=0), axis=1) < 1e-6):
        raise ValueError("Degenerate VGGT baseline between adjacent cameras")
    return c2w


def camera_path(c2w, intrinsics, prediction_size, size, views_per_gap, *, subject_arc=False):
    """Interleave fixed OpenCV camera-to-world poses, interpolating centers and rotations."""
    count = len(c2w)
    stride = views_per_gap + 1
    centers = c2w[:, :3, 3]
    width, height = size
    k = np.diag([width / prediction_size[0], height / prediction_size[1], 1]) @ intrinsics
    if subject_arc:
        from .arc import arc_path

        poses, matrices, span = arc_path(c2w, k, views_per_gap, max_degrees=150.)
        print(f"Calibrated open arc: {span:.2f} degrees (150 maximum)", flush=True)
    else:
        slerp = Slerp(np.arange(count), Rotation.from_matrix(c2w[:, :3, :3]))
    total = (count - 1) * stride + 1
    cameras = []
    for idx in range(total):
        left, remainder = divmod(idx, stride)
        pose, matrix = c2w[left], k[left]
        if subject_arc:
            pose, matrix = poses[idx], matrices[idx]
        elif remainder:
            alpha = remainder / stride
            pose = np.eye(4)
            pose[:3, :3] = slerp(left + alpha).as_matrix()
            pose[:3, 3] = (1 - alpha) * centers[left] + alpha * centers[left + 1]
            matrix = (1 - alpha) * k[left] + alpha * k[left + 1]
        cameras.append({
            "id": idx, "file_path": f"diffusion/frame_{idx:05d}.png",
            "width": width, "height": height,
            "transform_matrix": pose.tolist(), "position": pose[:3, 3].tolist(),
            "rotation": pose[:3, :3].tolist(),
            "fx": matrix[0, 0], "fy": matrix[1, 1], "cx": matrix[0, 2], "cy": matrix[1, 2],
            "time": 0.0, "time_pseudo": idx / total if remainder else 0.0,
            "is_true_image": int(not remainder),
        })
    return cameras


def load_vggt(device="cuda"):
    from accelerate import init_empty_weights
    from vggt.models.vggt import VGGT

    # Keep generated normalization buffers real; bind parameters to the mapped checkpoint.
    with init_empty_weights(include_buffers=False):
        model = VGGT()
    model.load_state_dict(torch.load(VGGT_DIR / "model.pt", map_location="cpu", weights_only=True, mmap=True),
                          assign=True)
    model.point_head = model.track_head = None
    if gpu_profile() == "dual-t4":
        return model.to(device=device, dtype=torch.float32).eval()
    return model.to(device).eval()


def predict_geometry(model, rgb):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    dual = gpu_profile() == "dual-t4"
    images = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(next(model.parameters()).device, torch.float32) / 255
    with torch.no_grad():
        # Turing cannot run BF16, and FP16 can overflow on VGGT activations.
        with nullcontext() if dual else torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(images)
        extrinsics, intrinsics = pose_encoding_to_extri_intri(prediction["pose_enc"].float(), images.shape[-2:])
    extrinsics = extrinsics[0].cpu().numpy()
    intrinsics = intrinsics[0].cpu().numpy()
    depth = prediction["depth"][0, ..., 0].float().cpu().numpy()
    confidence = prediction["depth_conf"][0].float().cpu().numpy()
    if depth.shape != rgb.shape[:3] or confidence.shape != depth.shape:
        raise RuntimeError("VGGT depth/confidence does not match the synchronized input")
    if dual and not (np.isfinite(depth).all() and np.isfinite(confidence).all()):
        raise ValueError(f"Non-finite FP32 VGGT depth or confidence on {images.device}")
    return camera_poses(extrinsics, intrinsics), intrinsics, depth, confidence


def depth_scale(anchors, poses):
    # VGGT's world gauge can change between independent synchronized batches.
    # Depth is camera-local Z; only its scale needs alignment to the fixed rig.
    fixed = np.array([c["position"] for c in anchors])
    baseline = np.linalg.norm(np.diff(fixed, axis=0), axis=1)
    current = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    ratios = baseline / current
    scale = np.median(ratios)
    if not np.isfinite(scale) or scale <= 0 or not np.allclose(ratios, scale, rtol=0.35, atol=0):
        raise ValueError("VGGT baseline ratios disagree with the fixed rig; check synchronization and overlap")
    return scale


def rotate(points, matrix):
    # Three full-precision columns; do not route calibration through a TF32 GEMM.
    x, y, z = points.split(1, dim=1)
    return torch.addcmul(torch.addcmul(x * matrix[0], y, matrix[1]), z, matrix[2])


def depth_trust(camera, depth, confidence):
    valid = np.isfinite(depth) & (depth > 0)
    reliable = valid & np.isfinite(confidence) & (confidence > 0)
    if not reliable.any():
        raise ValueError(f"No valid VGGT depth for camera {camera['id']}")
    threshold = np.percentile(confidence[reliable], 25)
    return reliable & (confidence >= threshold)


@dataclass
class RigFrame:
    paths: tuple
    images: list
    inputs: np.ndarray
    depth: np.ndarray
    trusted: np.ndarray


def temporal_trust(previous, current, following, index):
    """Veto isolated spikes; certify stationary support more strictly than the veto."""
    trusted = current.trusted[index]
    if previous is None or following is None:
        return trusted, np.zeros_like(trusted)
    before, z, after = (frame.depth[index] for frame in (previous, current, following))
    low, high = np.minimum(before, after), np.maximum(before, after)
    stable = previous.trusted[index] & following.trusted[index] & (high <= low * (1 + DEPTH_TOLERANCE))
    # Protect motion and disocclusion boundaries, including a one-grid-cell halo.
    a, b, c = (frame.inputs[index] for frame in (previous, current, following))
    spread = np.maximum(np.maximum(a, b), c) - np.minimum(np.minimum(a, b), c)
    stable &= (spread <= STATIC_COLOR_TOLERANCE).all(axis=-1)
    stable = minimum_filter(stable, size=3)
    stable &= maximum_filter(high, size=3) <= minimum_filter(low, size=3) * (1 + DEPTH_TOLERANCE)
    jump = (z > high * (1 + TEMPORAL_JUMP)) | (z < low * (1 - TEMPORAL_JUMP))
    stationary = trusted & stable & (np.maximum(high, z) <= np.minimum(low, z) * (1 + DEPTH_TOLERANCE))
    return trusted & ~(stable & jump), minimum_filter(stationary, size=3)


def unproject(camera, rgb, depth, confidence, device=None):
    """Back-project RGB pixels using the fixed source K and pose, preserving depth edges."""
    return _unproject(camera, rgb, depth, depth_trust(camera, depth, confidence), device)


def _unproject(camera, rgb, depth, trusted, device, *, smooth=False):
    size = (camera["width"], camera["height"])
    image = Image.fromarray(depth.astype(np.float32))
    z = np.asarray(image.resize(size, Image.Resampling.NEAREST))
    mask = np.asarray(Image.fromarray(trusted).resize(size, Image.Resampling.NEAREST))
    if smooth and image.size != size and image.width <= size[0] and image.height <= size[1]:
        # A bilinear footprint must lie entirely on one reliable surface.
        interior = minimum_filter(trusted, size=3)
        interior &= maximum_filter(depth, size=3) <= minimum_filter(depth, size=3) * (1 + DEPTH_TOLERANCE)
        interior = np.asarray(Image.fromarray(interior).resize(size, Image.Resampling.NEAREST))
        z = np.where(interior, np.asarray(image.resize(size, Image.Resampling.BILINEAR)), z)
    if device is not None:
        # Keep the same percentile and Pillow nearest-neighbor grid as the CPU reference.
        z = torch.tensor(z, device=device)
        valid = torch.isfinite(z) & (z > 0)
        z.masked_fill_(~valid, float("nan"))
        x = torch.arange(size[0], dtype=torch.float64, device=device) - camera["cx"]
        y = torch.arange(size[1], dtype=torch.float64, device=device) - camera["cy"]
        xyz = torch.stack(((x * z / camera["fx"]).float(), (y[:, None] * z / camera["fy"]).float(),
                           z), dim=-1).view(-1, 3)
        pose = torch.tensor(camera["transform_matrix"], dtype=torch.float32, device=device)
        points = rotate(xyz, pose[:3, :3].T) + pose[:3, 3]
        trusted = torch.tensor(mask, device=device) & valid
        return points, torch.tensor(rgb, device=device).view(-1, 3), trusted.flatten()
    y, x = np.nonzero(np.isfinite(z) & (z > 0))
    z = z[y, x]
    xyz = np.column_stack(((x - camera["cx"]) * z / camera["fx"],
                           (y - camera["cy"]) * z / camera["fy"], z)).astype(np.float32)
    pose = np.asarray(camera["transform_matrix"], dtype=np.float32)
    return xyz @ pose[:3, :3].T + pose[:3, 3], rgb[y, x], mask[y, x]


def project(camera, points, colors, trusted):
    """Rasterize the nearest surface across all sources, including uncertain occluders."""
    width, height = camera["width"], camera["height"]
    pose = np.asarray(camera["transform_matrix"], dtype=np.float32)
    xyz = (points - pose[:3, 3]) @ pose[:3, :3]
    visible = np.flatnonzero(np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 1e-6))
    x, y, z = xyz[visible].T
    u = np.rint(camera["fx"] * x / z + camera["cx"])
    v = np.rint(camera["fy"] * y / z + camera["cy"])
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    pixel = v[inside].astype(np.intp) * width + u[inside].astype(np.intp)
    z = z[inside]
    nearest = np.full(width * height, np.inf, dtype=z.dtype)
    np.minimum.at(nearest, pixel, z)
    indices = visible[inside]
    keep = (z == nearest[pixel]) & trusted[indices]
    winner = np.full(width * height, -1, dtype=np.intp)
    np.maximum.at(winner, pixel[keep], indices[keep])
    rgba = np.zeros((height * width, 4), dtype=np.uint8)
    observed = winner >= 0
    rgba[observed, :3] = colors[winner[observed]]
    rgba[observed, 3] = 255
    return rgba.reshape(height, width, 4)


def _front(camera, points, trusted, chunk):
    """One target at a time, with fixed-size scratch and no per-chunk host sync."""
    width, height = camera["width"], camera["height"]
    pose = points.new_tensor(camera["transform_matrix"])
    count = len(points)
    empty = torch.iinfo(torch.int64).max
    nearest = torch.full((width * height,), empty, dtype=torch.int64, device=points.device)
    for start in range(0, count, chunk):
        xyz = rotate(points[start:start + chunk] - pose[:3, 3], pose[:3, :3])
        x, y, z = xyz.unbind(1)
        u = (camera["fx"] * x / z + camera["cx"]).round()
        v = (camera["fy"] * y / z + camera["cy"]).round()
        valid = torch.isfinite(z) & (z > 1e-6) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        pixel = v.long() * width + u.long()
        # Positive float32 depth bits sort as integers. At identical Z select the last
        # trusted source, or a transparent occluder if no nearest source was trusted.
        index = torch.arange(start, start + len(z), device=points.device)
        tie = torch.where(trusted[start:start + chunk], EMPTY - 1 - index, EMPTY)
        packed = (z.contiguous().view(torch.int32).long() << 32) | tie
        # Spread ignored writes instead of contending on pixel zero for all offscreen points.
        pixel = torch.where(valid, pixel, index % nearest.numel())
        nearest.scatter_reduce_(0, pixel, packed.masked_fill(~valid, empty), "amin")
    return nearest


def project_tensor(camera, points, colors, trusted, chunk=262144):
    width, height = camera["width"], camera["height"]
    winner = EMPTY - 1 - (_front(camera, points, trusted, chunk) & EMPTY)
    observed = winner >= 0
    rgba = colors.new_zeros((width * height, 4))
    if len(points):
        rgba[:, :3] = torch.where(observed[:, None], colors[winner.clamp_min(0)], 0)
        rgba[:, 3] = observed.byte() * 255
    return rgba.view(height, width, 4).cpu().numpy()


def _surface_color(source, pose, cloud, origin, rays, depth, *, recover):
    """Back-warp a target pixel center onto its source's visible surface."""
    points, colors, trusted = cloud
    width, height = source["width"], source["height"]
    xyz = rotate(origin + rays * depth[:, None] - pose[:3, 3], pose[:3, :3])
    x, y, z = xyz.unbind(1)
    u = source["fx"] * x / z + source["cx"]
    v = source["fy"] * y / z + source["cy"]
    valid = (z > 1e-6) & (u >= -1e-4) & (u <= width - 1 + 1e-4) & (v >= -1e-4) & (v <= height - 1 + 1e-4)
    u = u.nan_to_num().clamp_(0, width - 1)
    v = v.nan_to_num().clamp_(0, height - 1)
    u = torch.where((u - u.round()).abs() < 1e-4, u.round(), u)
    v = torch.where((v - v.round()).abs() < 1e-4, v.round(), v)
    left, top = u.long(), v.long()
    dx, dy = u - left, v - top
    rgb = torch.zeros_like(xyz)
    if recover:
        inside = valid.clone()
        inverse = torch.zeros_like(z)
        near = torch.full_like(z, torch.inf)
        far = torch.zeros_like(z)
    for row, wy in ((top, 1 - dy), ((top + 1).clamp_max_(height - 1), dy)):
        for col, wx in ((left, 1 - dx), ((left + 1).clamp_max_(width - 1), dx)):
            tap = row * width + col
            weight = wx * wy
            sample_z = ((points[tap] - pose[:3, 3]) * pose[:3, 2]).sum(1)
            same_surface = (sample_z - z).abs() <= DEPTH_TOLERANCE * z
            valid &= (weight == 0) | (trusted[tap] & same_surface)
            rgb.addcmul_(colors[tap].float(), weight[:, None])
            if recover:
                # Inverse Z interpolates exactly on a plane. A zero-weight
                # neighbor (possibly NaN) is not part of this footprint.
                active = weight > 0
                inverse += torch.where(active, weight / sample_z, 0)
                near = torch.where(active, torch.minimum(near, sample_z), near)
                far = torch.where(active, torch.maximum(far, sample_z), far)
    scale = None
    if recover:
        continuous = inside & (near > 0) & (far <= near * (1 + DEPTH_TOLERANCE))
        scale = (inverse * z).reciprocal().masked_fill_(~continuous, torch.nan)
    return rgb, valid, scale


def _roundtrip(camera, pose, source_pose, u, v, z, scale):
    """Check the independently sampled source surface in target pixel and depth coordinates."""
    # In target coordinates the measured point is B + scale * (z * ray - B),
    # where B is the source center. At wide baselines its Z alone can agree
    # while its image moves many pixels, so also require the same pixel cell.
    baseline = source_pose[:3, 3] - pose[:3, 3]
    bx, by, bz = (baseline[:, None] * pose[:3, :3]).sum(0)
    delta = scale - 1
    dz = delta * (z - bz)
    depth = z + dz
    same_pixel = torch.isfinite(depth) & (depth > 1e-6)
    same_pixel &= (delta * (u * bz - bx) * camera["fx"]).abs() <= .5 * depth
    same_pixel &= (delta * (v * bz - by) * camera["fy"]).abs() <= .5 * depth
    return same_pixel, dz


@torch.no_grad()
def project_consensus(camera, clouds, chunk=262144, *, sources=None, return_hints=False, recover_missing=True):
    """Give each source camera at most one vote at the visible surface."""
    width, height = camera["width"], camera["height"]
    fronts = [_front(camera, points, trusted, chunk) for points, _, trusted in clouds]
    rgba = clouds[0][1].new_zeros((height * width, 4))
    if sources is not None:
        pose = clouds[0][0].new_tensor(camera["transform_matrix"])
        source_poses = [pose.new_tensor(source["transform_matrix"]) for source in sources]
    if return_hints:
        hints = torch.zeros_like(rgba)
        support = torch.full((len(rgba),), -1, dtype=torch.int32, device=rgba.device)
        offsets = torch.arange(len(clouds), device=rgba.device)[:, None] * (width * height)

    # Keep one packed z-buffer per camera, but gather and blend only a tile at a time.
    for start in range(0, len(rgba), chunk):
        tile = rgba[start:start + chunk]
        keys = torch.stack([front[start:start + chunk] for front in fronts])
        nearest = keys.amin(0)
        depth = (keys >> 32).int().view(torch.float32)
        z = (nearest >> 32).int().view(torch.float32)
        index = EMPTY - 1 - (keys & EMPTY)
        votes = (index >= 0) & (depth <= z * (1 + DEPTH_TOLERANCE))
        if sources is None:
            rgb = torch.stack([colors[idx.clamp_min(0)] if len(colors) else colors.new_zeros((len(tile), 3))
                               for idx, (_, colors, _) in zip(index, clouds, strict=True)])
        else:
            pixels = torch.arange(start, start + len(tile), device=keys.device)
            u = (pixels % width - camera["cx"]) / camera["fx"]
            v = (pixels // width - camera["cy"]) / camera["fy"]
            rays = rotate(torch.stack((u, v, torch.ones_like(u)), 1), pose[:3, :3].T)
            samples = []
            if recover_missing:
                missing = keys == torch.iinfo(torch.int64).max
                # Never replace a rejected hit or rescue competing surfaces.
                lone = ((~missing).sum(0) == 1) & votes.any(0)
                recovered = torch.zeros_like(votes)
                blocked = torch.zeros_like(lone)
                closest = furthest = z
            for i, (src, src_pose, cloud) in enumerate(zip(sources, source_poses, clouds, strict=True)):
                query = torch.where(missing[i], z, depth[i]) if recover_missing else depth[i]
                color, valid, scale = _surface_color(src, src_pose, cloud, pose[:3, 3], rays, query,
                                                     recover=recover_missing)
                votes[i] &= valid
                samples.append(color)
                if recover_missing:
                    same_pixel, dz = _roundtrip(camera, pose, src_pose, u, v, z, scale)
                    verified = same_pixel & valid & (dz.abs() <= DEPTH_TOLERANCE * z)
                    recovered[i] = missing[i] & verified
                    blocked |= missing[i] & same_pixel & ~verified & (dz < 0)
                    lone &= missing[i] | verified
                    measured_z = torch.where(verified, z + dz, z)
                    closest = torch.minimum(closest, measured_z)
                    furthest = torch.maximum(furthest, measured_z)
            if recover_missing:
                # A real, trusted forward hit must survive its own footprint
                # check. Reverse samples can corroborate it, never seed a hint.
                blocked |= furthest > closest * (1 + DEPTH_TOLERANCE)
                votes &= ~(lone & blocked)
                votes |= recovered & lone & ~blocked
            rgb = torch.stack(samples)
        count = votes.sum(0)
        low = rgb.masked_fill(~votes[..., None], 255).amin(0)
        rgb.masked_fill_(~votes[..., None], 0)
        consistent = (rgb.amax(0) - low <= COLOR_TOLERANCE).all(1)
        # Even inside the tolerance band, never see through an uncertain foreground.
        keep = ((nearest & EMPTY) != EMPTY) & (count >= 2) & consistent
        mean = (rgb.sum(0, dtype=torch.float32) / count.clamp_min(1)[:, None]).round()
        tile[:, :3] = mean.masked_fill(~keep[:, None], 0)
        tile[:, 3] = keep.byte() * 255
        if return_hints:
            # A lone clean footprint may condition Wan, never override a competing
            # depth, rejected footprint, color conflict or uncertain foreground.
            visible = keys != torch.iinfo(torch.int64).max
            single = ((nearest & EMPTY) != EMPTY) & (count == 1) & ((index >= 0).sum(0) == 1)
            single &= (~visible | (depth <= z * (1 + DEPTH_TOLERANCE))).all(0)
            hint = hints[start:start + chunk]
            hint[:, :3] = mean.masked_fill(~single[:, None], 0)
            hint[:, 3] = single.byte() * 255
            # Same source camera and RGB pixel = same measured 3D point. A
            # z-buffer winner can occur only once in this target image.
            source_pixel = ((index + offsets) * votes).sum(0)
            support[start:start + chunk] = torch.where(single, source_pixel, -1)
    rgba = rgba.view(height, width, 4).cpu().numpy()
    if return_hints:
        return rgba, hints.view(height, width, 4).cpu().numpy(), support.cpu().numpy()
    return rgba


def projection_device(mode):
    if mode == "cpu":
        return None
    if not torch.cuda.is_available():
        if mode == "cuda":
            raise RuntimeError("SPARSECAM4D_PROJECTION=cuda requires CUDA")
        return None
    # Even six 720p sources occupy <90 MiB; allow for concatenation, workspaces and VGGT.
    if mode == "auto" and torch.cuda.mem_get_info()[0] < 1024**3:
        print("Less than 1 GiB free after VGGT; projecting this scene on CPU.", flush=True)
        return None
    return "cuda"


def save_calibration(scene, cameras, points, colors):
    if len(points) < 100 or np.any(np.ptp(points, axis=0) < 1e-6):
        raise ValueError("Degenerate VGGT point cloud; check the first synchronized views")
    sample = np.random.default_rng(42).choice(len(points), min(MAX_POINTS, len(points)), replace=False)
    store_ply_with_time(str(scene / CLOUD_FILE), points[sample], colors[sample])
    anchor = scene / ANCHOR_FILE
    anchor.parent.mkdir(parents=True, exist_ok=True)
    anchor.write_text(json.dumps(cameras, indent=2, allow_nan=False))


def projection_path(scene, t, camera):
    return scene / "preprocess" / f"time_{t:04d}" / "projected" / Path(camera["file_path"]).name


def _rig_frame(model, paths, size, prediction_size, reference=None):
    images, inputs = [], []
    for path in paths:
        with Image.open(path) as image:
            if image.size != size or image.mode != "RGB":
                raise ValueError(f"Inconsistent capture size: {path}")
            images.append(np.asarray(image))
            inputs.append(np.asarray(image.resize(prediction_size, Image.Resampling.BICUBIC)))
    inputs = np.stack(inputs)
    poses, intrinsics, depth, confidence = predict_geometry(model, inputs)
    if reference is not None:
        depth = depth * depth_scale(reference, poses)
    trusted = np.stack([depth_trust({"id": i}, z, conf)
                        for i, (z, conf) in enumerate(zip(depth, confidence, strict=True))])
    return poses, intrinsics, RigFrame(paths, images, inputs, depth, trusted)


def project_scene(scene, files, views_per_gap, *, vggt_edge=518, projection="auto", virtual_supervision="consensus",
                  matched_video=True, trajectory="linear", calibrate=False):
    wan = virtual_supervision in WAN_REFINEMENTS
    real_only = virtual_supervision == "real"
    dual = gpu_profile() == "dual-t4"
    model = load_vggt(device="cuda:0") if dual else load_vggt()
    with Image.open(next(iter(files.values()))[0]) as first:
        size = first.size
    prediction_size = tuple(max(1, round((vggt_edge // 14) * dim / max(size))) * 14 for dim in size)
    groups = list(zip(*files.values(), strict=True))
    poses, intrinsics, initial = _rig_frame(model, groups[0], size, prediction_size)
    # Both shards align depth to the unadjusted time-zero VGGT gauge.
    reference = [{"position": pose[:3, 3].copy()} for pose in poses]
    color_model = None
    if calibrate:
        from .calibration import refine_rig

        scaled = np.diag([size[0] / prediction_size[0], size[1] / prediction_size[1], 1]) @ intrinsics
        poses, intrinsics, color_model, report = refine_rig(files, poses, scaled, size, subject_arc=trajectory == "arc150")
        (scene / CALIBRATION).write_text(json.dumps(report, indent=2, allow_nan=False))
        print(f"Fixed rig: {'refined' if report['accepted'] else 'kept VGGT'}: {report['reason']}; "
              f"fit/held-out tracks: {report.get('pair_counts', {})}", flush=True)
        if "candidate_px" in report:
            print(f"Held-out median/p90 px, VGGT {report['before_px']['overall']} vs "
                  f"candidate {report['candidate_px']['overall']}", flush=True)
        color = report["photometric"]
        if not real_only:
            print(f"Virtual color: {color['reason']}; see {scene / CALIBRATION}", flush=True)
        if not color["accepted"]:
            color_model = None
    cameras = camera_path(poses, intrinsics, size if calibrate else prediction_size, size,
                          0 if real_only else views_per_gap, subject_arc=trajectory == "arc150" and not real_only)
    anchors = [c for c in cameras if c["is_true_image"]]
    targets = [c for c in cameras if not c["is_true_image"]]
    if real_only:
        for cam, path in zip(anchors, initial.paths, strict=True):
            cam["file_path"] = f"images/{path.name}"
    elif not wan:
        for target in targets:
            target["file_path"] = f"projected/frame_{target['id']:05d}.png"

    count = 1 if real_only else len(groups)
    print(f"{len(anchors)} real + {len(targets)} virtual cameras, {len(targets) * count} virtual images", flush=True)
    models = [model]
    if dual and not real_only:
        # Accelerate patches module registration while constructing the model.
        # Finish both loads before either thread starts its projection loop.
        models.append(load_vggt(device="cuda:1"))
    stop = Event()

    def project_range(rank, owned):
        def read(t):
            if stop.is_set():
                raise RuntimeError("Projection cancelled after the other shard failed")
            if t == 0:
                return initial
            return _rig_frame(models[rank], groups[t], size, prediction_size, reference)[2]

        with torch.cuda.device(rank) if dual else nullcontext():
            device = projection_device(projection) or "cpu"
            label = f"VGGT FP32 cuda:{rank}" if dual else "VGGT"
            print(f"{label} grid {prediction_size}, "
                  f"frames {owned.start}-{owned.stop - 1}, projection: {device} ({projection})", flush=True)
            coverage = _project_frames(scene, cameras, read, owned, count, size, device, color_model,
                                       wan=wan, matched_video=matched_video, recover_missing=calibrate)
            if dual:
                torch.cuda.synchronize(rank)
                peak = torch.cuda.max_memory_allocated(rank)
                if not peak:
                    raise RuntimeError(f"No VGGT activity recorded for cuda:{rank}")
                print(f"VGGT cuda:{rank}: wrote {len(owned)} timestamps, peak {peak // 2**20} MiB", flush=True)
            return coverage

    if len(models) == 1:
        coverage_sum = project_range(0, range(count))
    else:
        split = (count + 1) // 2
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(project_range, 0, range(split)), pool.submit(project_range, 1, range(split, count))]
            try:
                coverage_sum = sum(job.result() for job in as_completed(jobs))
            finally:
                stop.set()
    if targets:
        print(f"Mean corroborated area by virtual camera (%): {(100 * coverage_sum / count).round(2)}", flush=True)


def _project_frames(scene, cameras, read, owned, count, size, device, color_model, *, wan, matched_video,
                    recover_missing=True):
    anchors = [c for c in cameras if c["is_true_image"]]
    targets = [c for c in cameras if not c["is_true_image"]]
    # Only the core is written. The two boundary reads are neighboring shards'
    # original synchronized frames, never interpolated depths or generated RGB.
    previous = read(owned.start - 1) if owned.start else None
    current = read(owned.start)
    guidance = wan and matched_video
    coverage_sum = np.zeros(len(targets))
    for t in tqdm(owned, desc="VGGT projections" if targets else "VGGT calibration"):
        following = read(t + 1) if t + 1 < count else None
        clouds, stationary = [], []
        for i, cam in enumerate(anchors):
            trusted = current.trusted[i]
            if matched_video:
                trusted, stable = temporal_trust(previous, current, following, i)
                if guidance:
                    stationary.append(np.asarray(Image.fromarray(stable).resize(size, Image.Resampling.NEAREST)))
            clouds.append(_unproject(cam, current.images[i], current.depth[i], trusted, device, smooth=matched_video))
        if t == 0:
            cloud, rgb = (torch.cat([source[i][source[2]] for source in clouds]) for i in (0, 1))
            save_calibration(scene, cameras, cloud.cpu().numpy(), rgb.cpu().numpy())
            del cloud, rgb
            if not targets:
                return coverage_sum
        if color_model is not None:
            from .photometric import apply_photometric

            # Initialization and real training use the original sensor RGB.
            for i, (points, _, trusted) in enumerate(clouds):
                corrected = apply_photometric(current.images[i], color_model[i])
                clouds[i] = points, torch.tensor(corrected, device=device).view(-1, 3), trusted
        workspace = scene / "preprocess" / f"time_{t:04d}"
        (workspace / "projected").mkdir(parents=True, exist_ok=True)
        if guidance:
            stationary = np.stack(stationary).ravel()
            (workspace / "guidance").mkdir(exist_ok=True)
        if t == 0 or wan:
            (workspace / "diffusion").mkdir(exist_ok=True)
            for path, cam in zip(current.paths, anchors, strict=True):
                shutil.copyfile(path, workspace / cam["file_path"])
        for j, target in enumerate(targets):
            result = project_consensus(target, clouds, sources=anchors if matched_video else None,
                                       return_hints=guidance, recover_missing=recover_missing)
            if guidance:
                rgba, hints, support = result
                path = workspace / "guidance" / Path(target["file_path"]).name
                Image.fromarray(hints).save(path)
                pixels = np.flatnonzero(support >= 0).astype(np.int32)
                keys = support[pixels]
                # Keep endpoint correspondences for their neighbors, not as candidates.
                np.save(path.with_suffix(".npy"), np.stack((pixels, keys, stationary[keys])))
            else:
                rgba = result
            coverage = (rgba[..., 3] > 0).mean()
            coverage_sum[j] += coverage
            if t == 0:
                print(f"Virtual camera {target['id']}: {coverage:.1%} corroborated at time 0", flush=True)
            if wan and coverage < MIN_COVERAGE:
                raise ValueError(f"Insufficient corroborated coverage ({coverage:.1%}) at time {t}, "
                                 f"camera {target['id']}; check calibration and overlap")
            Image.fromarray(rgba).save(projection_path(scene, t, target))
        del clouds
        previous, current = current, following
    return coverage_sum


def _read_rgba(path, camera):
    with Image.open(path) as image:
        if image.mode != "RGBA" or image.size != (camera["width"], camera["height"]):
            raise ValueError(f"Invalid projected image or mask: {path}")
        rgba = np.asarray(image)
    observed = rgba[..., 3] == 255
    if np.any((rgba[..., 3] != 0) & ~observed):
        raise ValueError(f"Expected a binary projection mask: {path}")
    return rgba[..., :3], observed


def read_projection(scene, t, camera, *, guidance=False):
    path = projection_path(scene, t, camera)
    rgb, observed = _read_rgba(path, camera)
    if observed.mean() < MIN_COVERAGE:
        raise ValueError(f"Insufficient observed pixels: {path}")
    if guidance:
        colors, hints = _read_rgba(path.parent.parent / "guidance" / path.name, camera)
        if (observed & hints).any():
            raise ValueError(f"Guidance overlaps real observations: {path}")
        # Neutral VAE input elsewhere: don't spread texture across a depth edge.
        seed = np.where(observed[..., None], rgb, np.where(hints[..., None], colors, 127))
        return seed, observed, hints
    # Seed disocclusions from the same timestamp, not from a different time or view.
    nearest = distance_transform_edt(~observed, return_distances=False, return_indices=True)
    return rgb[nearest[0], nearest[1]], observed


def refine_views(refine, scene, cameras, frames, *, guidance=False, enhanced=False):
    from .wan_progress import generation_progress

    if frames < 2:
        raise ValueError("Wan refinement requires at least two synchronized frames")
    targets = [cam for cam in cameras if not cam["is_true_image"]]
    progress = generation_progress(scene, PROJECTED, cameras, frames, refine) if enhanced and guidance else None
    start = write_from = 0
    while True:
        stop = min(start + CLIP_FRAMES, frames)
        # Select each timestamp from the window with more context at the seam.
        write_until = stop if stop == frames else stop - CLIP_OVERLAP // 2
        for cam in tqdm(targets, desc=f"Wan2.2 frames {start}-{stop - 1}"):
            if progress and progress.temporal(cam, start, stop, write_from, write_until):
                continue
            # Re-read real projections in the overlap. Never feed completions back.
            clip = [read_projection(scene, t, cam, guidance=guidance) for t in range(start, stop)]
            rgb, observed, *hints = (np.stack(parts) for parts in zip(*clip))
            del clip
            length, height, width = observed.shape
            pad = ((0, (1 - length) % 4), (0, -height % 32), (0, -width % 32))
            video = np.pad(rgb, (*pad, (0, 0)), mode="edge")
            mask = np.pad(observed, pad, mode="constant", constant_values=False)
            result = refine(video, mask, hints=np.pad(hints[0], pad)) if guidance else refine(video, mask)
            if not isinstance(result, np.ndarray) or result.shape != video.shape or result.dtype != np.uint8:
                raise RuntimeError(f"Invalid Wan2.2 output at time {start}, camera {cam['id']}")
            for t in range(write_from, write_until):
                i = t - start
                completed = np.where(observed[i, ..., None], rgb[i], result[i, :height, :width])
                rgba = np.dstack((completed, observed[i].astype(np.uint8) * 255))
                workspace = scene / "preprocess" / f"time_{t:04d}"
                path = workspace / cam["file_path"]
                if enhanced:
                    path = workspace / "temporal" / path.name
                    path.parent.mkdir(exist_ok=True)
                Image.fromarray(rgba).save(path)
            if progress:
                progress.save()
        if stop == frames:
            break
        start, write_from = stop - CLIP_OVERLAP, write_until
    if guidance and not enhanced:
        verify_appearance(scene, targets, frames)


def _check_score(score, shape, source):
    if (not isinstance(score, np.ndarray) or score.shape != shape or score.dtype != np.float32
            or not np.all((score >= 0) & (score <= 1))):
        raise ValueError(f"Expected aligned {source} confidence in [0, 1]")


def spatial_views(refine, scene, cameras, files, frames, *, color_model=None):
    from .spatial import select_candidate, spatial_candidates
    from .wan_progress import generation_progress

    anchors = [cam for cam in cameras if cam["is_true_image"]]
    inputs = {cam["id"]: (i, paths) for i, (cam, paths) in enumerate(zip(anchors, files.values(), strict=True))}
    targets = [cam for cam in cameras if not cam["is_true_image"]]

    def load(t, cam):
        if not cam["is_true_image"]:
            return read_projection(scene, t, cam, guidance=True)
        i, paths = inputs[cam["id"]]
        path = paths[t]
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (cam["width"], cam["height"]):
                raise ValueError(f"Invalid spatial anchor: {path}")
            rgb = np.asarray(image)
        if color_model is not None:
            from .photometric import apply_photometric

            rgb = apply_photometric(rgb, color_model[i])
        observed = np.ones(rgb.shape[:2], dtype=bool)
        return rgb, observed, ~observed

    # The spatial pass must start identically after a temporal-stage restart.
    refine.generator.manual_seed(43)
    progress = generation_progress(scene, TEMPORAL, cameras, frames, refine)
    proposals = supported = 0
    for t in tqdm(range(frames), desc="Wan spatial views"):
        if progress:
            saved = progress.spatial(t, targets)
            if saved is not None:
                proposals += saved[0]
                supported += saved[1]
                continue
            before = proposals, supported
        folder = scene / "preprocess" / f"time_{t:04d}"
        (folder / "spatial").mkdir(exist_ok=True)
        sweep = spatial_candidates(refine, cameras, t, load)
        for expected, (cam, candidates) in zip(targets, sweep, strict=True):
            if cam["id"] != expected["id"]:
                raise ValueError(f"Out-of-order spatial candidate at time {t}, expected camera {expected['id']}")
            rgb, observed, hints = load(t, expected)
            path = folder / expected["file_path"]
            temporal, mask = _read_rgba(folder / "temporal" / path.name, expected)
            if not np.array_equal(mask, observed) or not np.array_equal(temporal[mask], rgb[mask]):
                raise ValueError(f"Temporal observations differ from projection: {path}")
            chosen, score = select_candidate(temporal, rgb, observed, hints, candidates)
            _check_score(score, observed.shape, "spatial")
            if chosen.shape != rgb.shape or chosen.dtype != np.uint8 or np.any(score[~hints]):
                raise ValueError(f"Invalid spatial result or unsupported confidence: {path}")
            selected = np.where(observed[..., None], rgb, chosen)
            Image.fromarray(np.dstack((selected, observed.astype(np.uint8) * 255))).save(path)
            confidence = np.rint(score * 255).astype(np.uint8)
            Image.fromarray(confidence).save(folder / "spatial" / path.name)
            proposals += len(candidates)
            supported += np.count_nonzero(confidence)
        if progress:
            progress.save(proposals - before[0], supported - before[1])
    print(f"Wan spatial: {proposals:,} proposals, {supported:,} supported pixels before motion and pose checks",
          flush=True)


@dataclass
class TextureCandidates:
    pixels: np.ndarray
    keys: np.ndarray
    colors: np.ndarray
    anchors: np.ndarray
    valid: np.ndarray
    matched: np.ndarray
    conflict: np.ndarray
    confidence: np.ndarray
    moving: np.ndarray


def _texture_candidates(scene, t, cam, frames, enhanced):
    """Check final (post-seam) RGB against the real trajectory at this pose."""
    folder = scene / "preprocess" / f"time_{t:04d}"
    name = Path(cam["file_path"]).name
    matches = Path("guidance", name).with_suffix(".npy")
    pixels, keys, stationary = np.load(folder / matches, allow_pickle=False)
    stationary = stationary == 1
    if t == 0 or t == frames - 1:
        pixels, keys, stationary = pixels[:0], keys[:0], stationary[:0]
    elif not enhanced:
        pixels, keys = pixels[stationary], keys[stationary]
        stationary = np.ones(len(keys), dtype=bool)
    if len(np.unique(keys)) != len(keys):
        raise ValueError(f"Ambiguous source correspondences: {folder / matches}")
    valid = np.ones(len(keys), dtype=bool)
    confidence = np.ones(len(keys), dtype=np.float32)
    moving = np.zeros_like(valid)
    colors = np.empty((len(keys), 3), dtype=np.int16)
    reference = np.empty_like(colors)
    if len(keys):
        shape = (cam["height"], cam["width"])
        nearby = np.empty(cam["width"] * cam["height"], dtype=np.int32)
        track = False
        if enhanced:
            with Image.open(folder / "spatial" / name) as image:
                if image.mode != "L" or image.size != shape[::-1]:
                    raise ValueError(f"Invalid spatial confidence for {folder / name}")
                confidence = np.asarray(image).ravel()[pixels].astype(np.float32) / 255
            track = np.any(~stationary & (confidence > 0))
            if track:
                refs = np.empty((3, *shape, 3), dtype=np.uint8)
                outputs = np.empty_like(refs)
                supported_frames = np.empty((3, *shape), dtype=bool)
                source_ids = np.full((3, *shape), -1, dtype=np.int32)
        for dt in (0, -1, 1):
            workspace = folder.parent / f"time_{t + dt:04d}"
            generated, observed = _read_rgba(workspace / cam["file_path"], cam)
            hint, supported = _read_rgba(workspace / "guidance" / name, cam)
            valid &= minimum_filter(supported & ~observed, size=3, mode="constant").ravel()[pixels]
            rgb = generated.reshape(-1, 3)[pixels].astype(np.int16)
            anchor = hint.reshape(-1, 3)[pixels].astype(np.int16)
            valid &= (np.abs(rgb - anchor) <= COLOR_TOLERANCE).all(1)
            if dt == 0:
                colors = rgb
                reference = anchor
                if enhanced:
                    locations, sources = pixels, keys
                    difference = np.abs(rgb - anchor).max(axis=1)
                    confidence *= np.maximum(0, 1 - difference / (COLOR_TOLERANCE + 1))
                    confidence *= supported.ravel()[pixels] & ~observed.ravel()[pixels]
            else:
                # Similar RGB is not enough when an occlusion changes the source.
                locations, sources, _ = np.load(workspace / matches, allow_pickle=False)
                nearby.fill(-1)
                nearby[locations] = sources
                valid &= nearby[pixels] == keys
                valid &= (np.abs(rgb - colors) <= STATIC_COLOR_TOLERANCE).all(1)
                valid &= (np.abs(anchor - reference) <= STATIC_COLOR_TOLERANCE).all(1)
            if track:
                # Measured pixels have already been restored exactly; no generated
                # hole may supply the reference flow or a source camera identity.
                refs[dt + 1] = np.where(observed[..., None], generated, hint)
                supported_frames[dt + 1] = observed | supported
                outputs[dt + 1] = generated
                source_ids[dt + 1].ravel()[locations] = sources // observed.size
        valid &= stationary
        if track:
            from .motion import motion_confidence

            score = motion_confidence(refs, supported_frames, outputs, source_ids)
            _check_score(score, shape, "motion")
            motion = score.ravel()[pixels]
            moving = ~stationary & (motion > 0)
            confidence[moving] *= motion[moving]
            valid |= moving
        valid &= confidence > 0
    return TextureCandidates(pixels, keys, colors, reference, valid, np.zeros_like(valid), np.zeros_like(valid),
                             confidence, moving)


def verify_appearance(scene, targets, frames, *, enhanced=False):
    """Stream neighboring poses; compare only z-tested matches of the same real point."""
    candidates = accepted = moving = 0
    for t in tqdm(range(frames), desc="Checking Wan texture"):
        folder = scene / "preprocess" / f"time_{t:04d}"
        previous = None
        for i, cam in enumerate(targets):
            current = _texture_candidates(scene, t, cam, frames, enhanced)
            candidates += len(current.pixels)
            if previous is not None:
                _, left, right = np.intersect1d(previous.keys, current.keys, assume_unique=True, return_indices=True)
                agree = (np.abs(previous.colors[left] - current.colors[right]) <= STATIC_COLOR_TOLERANCE).all(1)
                agree &= (np.abs(previous.anchors[left] - current.anchors[right]) <= COLOR_TOLERANCE).all(1)
                agree &= previous.moving[left] == current.moving[right]
                agree &= previous.valid[left] & current.valid[right]
                previous.matched[left] |= agree
                current.matched[right] |= agree
                previous.conflict[left] |= ~agree
                current.conflict[right] |= ~agree
                count, dynamic = _save_appearance(previous, folder, targets[i - 1], enhanced)
                accepted += count
                moving += dynamic
            previous = current
        count, dynamic = _save_appearance(previous, folder, targets[-1], enhanced)
        accepted += count
        moving += dynamic
    total = sum(cam["height"] * cam["width"] for cam in targets) * frames
    print(f"Wan appearance: {accepted - moving:,} static + {moving:,} moving admitted "
          f"({accepted / total:.4%} of virtual pixels), {candidates - accepted:,} candidates rejected; "
          "remainder has no generated loss", flush=True)
    if not accepted:
        print("No Wan texture passed verification. Training will use only real and corroborated pixels.", flush=True)


def _save_appearance(candidates, folder, cam, enhanced):
    path = appearance_path(folder / cam["file_path"])
    keep = candidates.valid & candidates.matched & ~candidates.conflict
    mask = np.zeros((cam["height"], cam["width"]), dtype=np.uint8)
    if enhanced:
        # Two lossless channels: stationary and moving confidence, never image opacity.
        mask = np.stack((mask, mask), axis=-1)
        score = np.rint(candidates.confidence * 255).astype(np.uint8)
        keep &= score > 0
        mask.reshape(-1, 2)[candidates.pixels[keep], candidates.moving[keep].astype(int)] = score[keep]
    else:
        mask.ravel()[candidates.pixels[keep]] = 255
    path.parent.mkdir(exist_ok=True)
    Image.fromarray(mask).save(path)
    return np.count_nonzero(keep), np.count_nonzero(keep & candidates.moving)


def finish_scene(scene, files, frames, num_views, *, wan=False, real_only=False, matched_video=True, enhanced=False,
                 smoke=False):
    warmup = 1 if smoke else 3000 if matched_video else 1000
    extend_anchor_to_all_timestamps(
        scene / ANCHOR_FILE, scene / TRANSFORMS_FILE, files, depth_folder=None,
        diffusion_dir="diffusion" if wan else "projected",
    )
    config = OmegaConf.create({
        "gaussian_dim": 4, "rot_4d": True, "time_duration": [0.0, 1.0],
        "target_ts_train": [0, frames - 1], "target_ts_test": [0], "test_iterations": [],
        "batch_size": 2, "num_pts": MAX_POINTS,
        "ModelParams": {
            "source_path": str(scene), "model_path": str(scene / "model"),
            "transforms_file": TRANSFORMS_FILE, "ply_file": CLOUD_FILE,
            "experiment_name": ENHANCED if enhanced else "real" if real_only else "wan22_5b" if wan else "consensus",
            "Ntime": frames, "frame_ratio": 0.1,
            "resolution": 1, "camera_downsample": 1, "eval": True, "dataloader": True,
            "loader_workers": 0, "rgb_cache_mib": 2304, "video_recovery": True,
            "consensus_views": True,
            "matched_video": matched_video,
            "wan_appearance": wan and matched_video,
            "wan_enhanced": enhanced,
        },
        "PipelineParams": {"eval_shfs_4d": True},
        "OptimizationParams": {
            "iterations": SMOKE_STEPS if smoke else TRAIN_ITERATIONS, "densify_until_num_points": 600_000,
            "lambda_lpips": 0.02 if enhanced else 0.002 if wan and matched_video else 0.0, "lambda_depth": 0.0,
            "lambda_pose": 1.0, "cam_optim_from_iter": warmup,
        },
        "ModelHiddenParams": {
            "train_distortion": not real_only, "distortion_optim_from_iter": warmup,
            "kplanes_config": {
                "grid_dimensions": 2, "input_coordinate_dim": 5, "output_coordinate_dim": 16,
                "resolution": [128, 128, 128, frames + 1, num_views],
            },
            "net_width": 128, "time_smoothness_weight": 0.0001, "plane_tv_weight": 0.0002,
            "multires": [1, 2], "defor_depth": 0, "apply_film_modulate": True,
        },
    })
    OmegaConf.save(config, scene / "train.yaml")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("project", "refine"))
    parser.add_argument("scene", type=Path)
    args = parser.parse_args()
    scene = args.scene.resolve()
    capture = json.loads((scene / "capture.json").read_text())
    check_capture_size(capture, scene)
    geometry = geometry_options(capture, preparing=True)
    wan = geometry["virtual_supervision"] in WAN_REFINEMENTS
    enhanced = geometry["virtual_supervision"] == ENHANCED
    real_only = geometry["virtual_supervision"] == "real"
    matched_video = "video_policy" in capture
    calibrate = capture.get("video_policy") == VIDEO_POLICY
    views_per_gap = 0 if real_only else capture["views_per_gap"]
    if (capture.get("model") != WAN_REPO or capture.get("revision") != WAN_REVISION
            or capture.get("lora") != LORA_REPO or capture.get("lora_revision") != LORA_REVISION):
        raise ValueError(f"Expected a fresh Wan2.2 TI2V-5B + NonAR DMD LoRA capture: {scene / 'capture.json'}")
    frames = capture["frames"]
    smoke = capture.get("smoke", False)
    if smoke and (gpu_profile() != "dual-t4" or not enhanced or frames != CLIP_FRAMES):
        raise ValueError("Smoke requires a 17-frame dual-T4 Wan Enhanced scene")
    files = {f"cam{i:02d}": [scene / f"images/cam{i:02d}_{t:04d}.png" for t in range(frames)]
             for i in range(len(capture["videos"]))}
    if args.stage == "project":
        project_scene(scene, files, views_per_gap, matched_video=matched_video, calibrate=calibrate, **geometry)
        finish_stage(scene, PROJECTED)
    else:
        cameras = json.loads((scene / ANCHOR_FILE).read_text())
        if (sum(c["is_true_image"] for c in cameras) != len(files)
                or len(cameras) != (len(files) - 1) * (views_per_gap + 1) + 1):
            raise ValueError("Camera path does not match the input views")
        if enhanced:
            if not (scene / SPATIAL).is_file():
                from .wan import WanRefiner

                refine = WanRefiner(enhanced=True)
                if not (scene / TEMPORAL).is_file():
                    refine_views(refine, scene, cameras, frames, guidance=True, enhanced=True)
                    finish_stage(scene, TEMPORAL)
                colors = None
                if calibrate:
                    report = json.loads((scene / CALIBRATION).read_text())
                    if report["photometric"]["accepted"]:
                        colors = np.asarray(report["color_model"])
                spatial_views(refine, scene, cameras, files, frames, color_model=colors)
                finish_stage(scene, SPATIAL)
                del refine
            verify_appearance(scene, [c for c in cameras if not c["is_true_image"]], frames, enhanced=True)
        elif wan:
            from .wan import WanRefiner

            refine_views(WanRefiner(), scene, cameras, frames, guidance=matched_video)
        finish_scene(scene, files, frames, len(cameras), wan=wan, real_only=real_only, matched_video=matched_video,
                     enhanced=enhanced, smoke=smoke)
        finish_stage(scene, PREPARED)


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError as error:
        if gpu_profile() == "dual-t4":
            raise SystemExit(f"GPU memory exhausted during dual-T4 preprocessing. Free both GPUs; "
                             f"use a fresh output for smoke, or --resume for production.\n{error}") from error
        raise SystemExit(f"GPU memory exhausted during preprocessing. Free other GPU workloads and retry "
                         f"on a dedicated 24 GB or larger GPU with --resume.\n{error}") from error
