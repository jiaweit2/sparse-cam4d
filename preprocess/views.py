"""Fixed-rig projection and temporal completion for native SparseCam4D."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm

from download_models import LORA_REPO, LORA_REVISION, VGGT_DIR, WAN_REPO, WAN_REVISION
from utils.checkpoints import PROJECTED, PREPARED, finish_stage
from utils.video_options import geometry_options
from .runtime import CLIP_FRAMES, TRAIN_ITERATIONS, check_capture_size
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


def camera_path(c2w, intrinsics, prediction_size, size, views_per_gap):
    """Interleave fixed OpenCV camera-to-world poses, interpolating centers and rotations."""
    count = len(c2w)
    stride = views_per_gap + 1
    centers = c2w[:, :3, 3]
    width, height = size
    k = np.diag([width / prediction_size[0], height / prediction_size[1], 1]) @ intrinsics
    slerp = Slerp(np.arange(count), Rotation.from_matrix(c2w[:, :3, :3]))
    total = (count - 1) * stride + 1
    cameras = []
    for idx in range(total):
        left, remainder = divmod(idx, stride)
        pose, matrix = c2w[left], k[left]
        if remainder:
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
    return model.to(device).eval()


def predict_geometry(model, rgb):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    images = torch.from_numpy(rgb).permute(0, 3, 1, 2).cuda().float() / 255
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(images)
        extrinsics, intrinsics = pose_encoding_to_extri_intri(prediction["pose_enc"].float(), images.shape[-2:])
    extrinsics = extrinsics[0].cpu().numpy()
    intrinsics = intrinsics[0].cpu().numpy()
    depth = prediction["depth"][0, ..., 0].float().cpu().numpy()
    confidence = prediction["depth_conf"][0].float().cpu().numpy()
    if depth.shape != rgb.shape[:3] or confidence.shape != depth.shape:
        raise RuntimeError("VGGT depth/confidence does not match the synchronized input")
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


def unproject(camera, rgb, depth, confidence, device=None):
    """Back-project RGB pixels using the fixed source K and pose, preserving depth edges."""
    size = (camera["width"], camera["height"])
    valid = np.isfinite(depth) & (depth > 0)
    reliable = valid & np.isfinite(confidence) & (confidence > 0)
    if not reliable.any():
        raise ValueError(f"No valid VGGT depth for camera {camera['id']}")
    threshold = np.percentile(confidence[reliable], 25)
    trusted = reliable & (confidence >= threshold)
    z = np.asarray(Image.fromarray(depth.astype(np.float32)).resize(size, Image.Resampling.NEAREST))
    mask = np.asarray(Image.fromarray(trusted).resize(size, Image.Resampling.NEAREST))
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


@torch.no_grad()
def project_consensus(camera, clouds, chunk=262144):
    """Give each source camera at most one vote at the visible surface."""
    width, height = camera["width"], camera["height"]
    fronts = [(_front(camera, points, trusted, chunk), colors)
              for points, colors, trusted in clouds if len(points)]
    rgba = clouds[0][1].new_zeros((height * width, 4))
    if len(fronts) < 2:
        return rgba.view(height, width, 4).cpu().numpy()

    # Keep one packed z-buffer per camera, but gather and blend only a tile at a time.
    for start in range(0, len(rgba), chunk):
        tile = rgba[start:start + chunk]
        keys = torch.stack([front[start:start + chunk] for front, _ in fronts])
        nearest = keys.amin(0)
        depth = (keys >> 32).int().view(torch.float32)
        z = (nearest >> 32).int().view(torch.float32)
        index = EMPTY - 1 - (keys & EMPTY)
        votes = (index >= 0) & (depth <= z * (1 + DEPTH_TOLERANCE))
        count = votes.sum(0)
        rgb = torch.stack([colors[idx.clamp_min_(0)] for idx, (_, colors) in zip(index, fronts, strict=True)])
        low = rgb.masked_fill(~votes[..., None], 255).amin(0)
        rgb.masked_fill_(~votes[..., None], 0)
        consistent = (rgb.amax(0) - low <= COLOR_TOLERANCE).all(1)
        # Even inside the tolerance band, never see through an uncertain foreground.
        keep = ((nearest & EMPTY) != EMPTY) & (count >= 2) & consistent
        mean = rgb.sum(0, dtype=torch.float32) / count.clamp_min_(1)[:, None]
        tile[:, :3] = mean.round().masked_fill_(~keep[:, None], 0)
        tile[:, 3] = keep.byte() * 255
    return rgba.view(height, width, 4).cpu().numpy()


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


def project_scene(scene, files, views_per_gap, *, vggt_edge=518, projection="auto", virtual_supervision="consensus"):
    wan = virtual_supervision == "wan"
    model = load_vggt()
    with Image.open(next(iter(files.values()))[0]) as first:
        size = first.size
    prediction_size = tuple(max(1, round((vggt_edge // 14) * dim / max(size))) * 14 for dim in size)
    frames = zip(*files.values(), strict=True)
    count = len(next(iter(files.values())))
    for t, paths in enumerate(tqdm(frames, total=count, desc="VGGT projections")):
        images, inputs = [], []
        for path in paths:
            with Image.open(path) as image:
                if image.size != size or image.mode != "RGB":
                    raise ValueError(f"Inconsistent capture size: {path}")
                images.append(np.asarray(image))
                inputs.append(np.asarray(image.resize(prediction_size, Image.Resampling.BICUBIC)))
        poses, intrinsics, depth, confidence = predict_geometry(model, np.stack(inputs))
        if t == 0:
            device = projection_device(projection) or "cpu"
            print(f"VGGT grid {prediction_size}, projection: {device} ({projection})", flush=True)
            cameras = camera_path(poses, intrinsics, prediction_size, size, views_per_gap)
            anchors = [c for c in cameras if c["is_true_image"]]
            targets = [c for c in cameras if not c["is_true_image"]]
            if not wan:
                for target in targets:
                    target["file_path"] = f"projected/frame_{target['id']:05d}.png"
        scale = depth_scale(anchors, poses)
        clouds = [unproject(cam, rgb, z * scale, conf, device)
                  for cam, rgb, z, conf in zip(anchors, images, depth, confidence, strict=True)]
        if t == 0:
            cloud, rgb = (torch.cat([source[i][source[2]] for source in clouds]) for i in (0, 1))
            save_calibration(scene, cameras, cloud.cpu().numpy(), rgb.cpu().numpy())
            del cloud, rgb
        workspace = scene / "preprocess" / f"time_{t:04d}"
        (workspace / "projected").mkdir(parents=True, exist_ok=True)
        if t == 0 or wan:
            (workspace / "diffusion").mkdir(exist_ok=True)
            for path, cam in zip(paths, anchors, strict=True):
                shutil.copyfile(path, workspace / cam["file_path"])
        for target in targets:
            rgba = project_consensus(target, clouds)
            coverage = (rgba[..., 3] > 0).mean()
            if t == 0:
                print(f"Virtual camera {target['id']}: {coverage:.1%} corroborated at time 0", flush=True)
            if wan and coverage < MIN_COVERAGE:
                raise ValueError(f"Insufficient corroborated coverage ({coverage:.1%}) at time {t}, "
                                 f"camera {target['id']}; check calibration and overlap")
            Image.fromarray(rgba).save(projection_path(scene, t, target))
        del clouds


def read_projection(scene, t, camera):
    path = projection_path(scene, t, camera)
    with Image.open(path) as image:
        if image.mode != "RGBA" or image.size != (camera["width"], camera["height"]):
            raise ValueError(f"Invalid projected image or mask: {path}")
        rgba = np.asarray(image)
    observed = rgba[..., 3] == 255
    if np.any((rgba[..., 3] != 0) & ~observed):
        raise ValueError(f"Expected a binary projection mask: {path}")
    if observed.mean() < MIN_COVERAGE:
        raise ValueError(f"Insufficient observed pixels: {path}")
    # Seed disocclusions from the same timestamp, not from a different time or view.
    nearest = distance_transform_edt(~observed, return_distances=False, return_indices=True)
    return rgba[nearest[0], nearest[1], :3], observed


def refine_views(refine, scene, cameras, frames):
    if frames < 2:
        raise ValueError("Wan refinement requires at least two synchronized frames")
    targets = [cam for cam in cameras if not cam["is_true_image"]]
    start = write_from = 0
    while True:
        stop = min(start + CLIP_FRAMES, frames)
        # Select each timestamp from the window with more context at the seam.
        write_until = stop if stop == frames else stop - CLIP_OVERLAP // 2
        for cam in tqdm(targets, desc=f"Wan2.2 frames {start}-{stop - 1}"):
            # Re-read real projections in the overlap. Never feed completions back.
            clip = [read_projection(scene, t, cam) for t in range(start, stop)]
            rgb, observed = (np.stack(parts) for parts in zip(*clip))
            del clip
            length, height, width = observed.shape
            pad = ((0, (1 - length) % 4), (0, -height % 32), (0, -width % 32))
            video = np.pad(rgb, (*pad, (0, 0)), mode="edge")
            mask = np.pad(observed, pad, mode="constant", constant_values=False)
            result = refine(video, mask)
            if not isinstance(result, np.ndarray) or result.shape != video.shape or result.dtype != np.uint8:
                raise RuntimeError(f"Invalid Wan2.2 output at time {start}, camera {cam['id']}")
            for t in range(write_from, write_until):
                i = t - start
                completed = np.where(observed[i, ..., None], rgb[i], result[i, :height, :width])
                rgba = np.dstack((completed, observed[i].astype(np.uint8) * 255))
                workspace = scene / "preprocess" / f"time_{t:04d}"
                Image.fromarray(rgba).save(workspace / cam["file_path"])
        if stop == frames:
            break
        start, write_from = stop - CLIP_OVERLAP, write_until


def finish_scene(scene, files, frames, num_views, *, wan=False):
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
            "experiment_name": "wan22_5b" if wan else "consensus", "Ntime": frames, "frame_ratio": 0.1,
            "resolution": 1, "camera_downsample": 1, "eval": True, "dataloader": True,
            "loader_workers": 0, "rgb_cache_mib": 2304, "video_recovery": True,
            "consensus_views": True,
        },
        "PipelineParams": {"eval_shfs_4d": True},
        "OptimizationParams": {
            "iterations": TRAIN_ITERATIONS, "densify_until_num_points": 600_000,
            "lambda_lpips": 0.0, "lambda_depth": 0.0,
            "lambda_pose": 1.0, "cam_optim_from_iter": 1000,
        },
        "ModelHiddenParams": {
            "train_distortion": True, "distortion_optim_from_iter": 1000,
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
    wan = geometry["virtual_supervision"] == "wan"
    if (capture.get("model") != WAN_REPO or capture.get("revision") != WAN_REVISION
            or capture.get("lora") != LORA_REPO or capture.get("lora_revision") != LORA_REVISION):
        raise ValueError(f"Expected a fresh Wan2.2 TI2V-5B + NonAR DMD LoRA capture: {scene / 'capture.json'}")
    frames = capture["frames"]
    files = {f"cam{i:02d}": [scene / f"images/cam{i:02d}_{t:04d}.png" for t in range(frames)]
             for i in range(len(capture["videos"]))}
    if args.stage == "project":
        project_scene(scene, files, capture["views_per_gap"], **geometry)
        finish_stage(scene, PROJECTED)
    else:
        cameras = json.loads((scene / ANCHOR_FILE).read_text())
        if (sum(c["is_true_image"] for c in cameras) != len(files)
                or len(cameras) != (len(files) - 1) * (capture["views_per_gap"] + 1) + 1):
            raise ValueError("Camera path does not match the input views")
        if wan:
            from .wan import WanRefiner

            refine_views(WanRefiner(), scene, cameras, frames)
        finish_scene(scene, files, frames, len(cameras), wan=wan)
        finish_stage(scene, PREPARED)


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError as error:
        raise SystemExit(f"GPU memory exhausted during preprocessing. Free other GPU workloads and retry "
                         f"on a dedicated 24 GB or larger GPU with --resume.\n{error}") from error
