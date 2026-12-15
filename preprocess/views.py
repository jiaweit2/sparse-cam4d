"""Fixed-rig projection and temporal completion for native SparseCam4D."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import shutil

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm

from download_models import LORA_REPO, LORA_REVISION, VGGT_DIR, WAN_REPO, WAN_REVISION
from utils.checkpoints import PROJECTED, PREPARED, finish_stage
from .runtime import (CLIP_FRAMES, TRAIN_ITERATIONS, capture_settings, check_cuda, refinement_workers,
                      require_capture_size, turing_attention)
from .utils.sfm_utils import store_ply_with_time
from .utils.transforms_utils import extend_anchor_to_all_timestamps


ANCHOR_FILE = "preprocess/time_0000/sfm_transforms.json"
TRANSFORMS_FILE = "sfm_transforms_extend.json"
CLOUD_FILE = "vggt.ply"
MAX_POINTS = 120_000
MIN_COVERAGE = 0.2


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
    import torch
    from accelerate import init_empty_weights
    from vggt.models.vggt import VGGT

    # Keep generated normalization buffers real; bind parameters to the mapped checkpoint.
    with init_empty_weights(include_buffers=False):
        model = VGGT()
    model.load_state_dict(torch.load(VGGT_DIR / "model.pt", map_location="cpu", weights_only=True, mmap=True),
                          assign=True)
    model.point_head = model.track_head = None
    return model.to(device=device, dtype=torch.float32).eval()


def predict_geometry(model, rgb):
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    images = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(next(model.parameters()).device, torch.float32) / 255
    with torch.inference_mode(), turing_attention():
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
        from .projection import unproject_tensor
        return unproject_tensor(camera, rgb, z, mask, device)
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
    rgba = np.zeros((height * width, 4), dtype=np.uint8)
    rgba[pixel[keep], :3] = colors[indices[keep]]
    rgba[pixel[keep], 3] = 255
    return rgba.reshape(height, width, 4)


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


def project_group(anchors, images, depth, confidence, targets, calibrate, device=None):
    combine, rasterize = np.concatenate, project
    if device is not None:
        import torch
        from .projection import project_tensor
        combine, rasterize = torch.cat, project_tensor
    clouds = [unproject(cam, rgb, z, conf, device)
              for cam, rgb, z, conf in zip(anchors, images, depth, confidence, strict=True)]
    points, colors, trusted = (combine(parts) for parts in zip(*clouds))
    del clouds
    calibration = None
    if calibrate:
        calibration = points[trusted], colors[trusted]
        if device is not None:
            calibration = tuple(part.cpu().numpy() for part in calibration)
    return calibration, [rasterize(cam, points, colors, trusted) for cam in targets]


def project_with_fallback(group, projection, device, t):
    import torch

    try:
        return project_group(*group, device=device)
    except torch.cuda.OutOfMemoryError:
        if projection != "auto" or device is None:
            raise
        print(f"Projection {device} out of memory at time {t}; retrying entire group on CPU", flush=True)
    torch.cuda.empty_cache()
    return project_group(*group)


def project_timestamp(model, scene, t, paths, size, prediction_size, views_per_gap, cameras,
                      projection="cpu", device=None):
    images, inputs = [], []
    for path in paths:
        with Image.open(path) as image:
            if image.size != size or image.mode != "RGB":
                raise ValueError(f"Inconsistent capture size: {path}")
            images.append(np.asarray(image))
            inputs.append(np.asarray(image.resize(prediction_size, Image.Resampling.BICUBIC)))
    poses, intrinsics, depth, confidence = predict_geometry(model, np.stack(inputs))
    if t == 0:
        cameras = camera_path(poses, intrinsics, prediction_size, size, views_per_gap)
    anchors = [c for c in cameras if c["is_true_image"]]
    targets = [c for c in cameras if not c["is_true_image"]]
    depth = depth * depth_scale(anchors, poses)
    group = (anchors, images, depth, confidence, targets, t == 0)
    calibration, projections = project_with_fallback(group, projection, device, t)
    if t == 0:
        save_calibration(scene, cameras, *calibration)
    workspace = scene / "preprocess" / f"time_{t:04d}"
    (workspace / "diffusion").mkdir(parents=True, exist_ok=True)
    (workspace / "projected").mkdir(exist_ok=True)
    # Keep the time-zero calibration paths valid. Training reads real views
    # from images/, so no other timestamp needs a second set of anchor PNGs.
    if t == 0:
        for path, cam in zip(paths, anchors, strict=True):
            shutil.copyfile(path, workspace / cam["file_path"])
    for target, rgba in zip(targets, projections, strict=True):
        coverage = (rgba[..., 3] > 0).mean()
        if coverage < MIN_COVERAGE:
            raise ValueError(f"Insufficient projection coverage ({coverage:.1%}) at time {t}, "
                             f"camera {target['id']}; check calibration and overlap")
        Image.fromarray(rgba).save(projection_path(scene, t, target))
    return cameras


def project_worker(rank, scene, frames, views_per_gap, size, groups, rig_ready, settings):
    import torch

    try:
        timestamps = groups[rank]
        print(f"VGGT cuda:{rank}: timestamps {timestamps[0]}..{timestamps[-1]} stride {timestamps.step} "
              f"({len(timestamps)} groups, {len(frames[0])} cameras each)", flush=True)
        if len(groups) > 1:
            torch.set_num_threads(1)
        cameras = None
        if rank:
            # Never trust a calibration left over from an interrupted attempt.
            # This also serializes the two memory-mapped model loads.
            rig_ready.wait()
            cameras = json.loads((scene / ANCHOR_FILE).read_text())
        torch.cuda.set_device(rank)
        check_cuda(rank)
        model = load_vggt(device=f"cuda:{rank}")
        patches = settings["vggt_edge"] // 14
        prediction_size = tuple(max(1, round(patches * dim / max(size))) * 14 for dim in size)
        mode = settings["projection"]
        device = f"cuda:{rank}" if mode == "cuda" or (mode == "auto" and torch.cuda.is_available()) else None
        print(f"VGGT cuda:{rank}: geometry {prediction_size}, projection {device or 'cpu'} ({mode})", flush=True)
        for t in tqdm(timestamps, desc=f"VGGT cuda:{rank} projections", position=rank):
            cameras = project_timestamp(model, scene, t, frames[t], size, prediction_size, views_per_gap, cameras,
                                        mode, device)
            if t == 0:
                print("VGGT cuda:0: fixed rig and vggt.ply ready from timestamp 0", flush=True)
                if rig_ready is not None:
                    rig_ready.set()
    except KeyboardInterrupt as error:
        raise RuntimeError(f"Interrupted VGGT worker on cuda:{rank}") from error


def project_scene(scene, files, views_per_gap, settings=None):
    import torch.multiprocessing as mp

    # Only paths cross process boundaries. Each worker decodes one synchronized group at a time.
    frames = list(zip(*files.values(), strict=True))
    if not frames:
        raise ValueError("VGGT needs a synchronized group at timestamp 0")
    with Image.open(frames[0][0]) as first:
        size = first.size
    # Timestamp 0 must run first; a two-frame capture has no parallel work.
    workers = min(refinement_workers(), max(1, len(frames) - 1))
    groups = [range(rank, len(frames), workers) for rank in range(workers)]
    args = (scene, frames, views_per_gap, size, groups)
    settings = settings or capture_settings()
    if workers == 1:
        project_worker(0, *args, None, settings)
    else:
        ready = mp.get_context("spawn").Event()
        mp.spawn(project_worker, args=(*args, ready, settings), nprocs=workers)


def read_projection(scene, t, camera):
    path = projection_path(scene, t, camera)
    with Image.open(path) as image:
        if image.mode != "RGBA" or image.size != (camera["width"], camera["height"]):
            raise ValueError(f"Invalid projected image or mask: {path}")
        rgba = np.asarray(image)
    observed = rgba[..., 3] == 255
    if observed.mean() < MIN_COVERAGE:
        raise ValueError(f"Insufficient observed pixels: {path}")
    # Seed disocclusions from the same timestamp, not from a different time or view.
    nearest = distance_transform_edt(~observed, return_distances=False, return_indices=True)
    return rgba[nearest[0], nearest[1], :3], observed


def refine_views(refine, scene, targets, frames):
    for cam in tqdm(targets, desc="Wan2.2 virtual cameras"):
        # A camera owns its noise stream and all its overlapping windows, regardless of worker count.
        refine.generator.manual_seed(42 + cam["id"])
        previous = None
        for start in range(0, frames - 1, CLIP_FRAMES - 1):
            stop = min(start + CLIP_FRAMES, frames)
            length, height, width = stop - start, cam["height"], cam["width"]
            rgb = np.empty((length, height, width, 3), dtype=np.uint8)
            observed = np.empty((length, height, width), dtype=bool)
            if previous is not None:
                rgb[0], observed[0] = previous, True
            for offset in range(int(previous is not None), length):
                rgb[offset], observed[offset] = read_projection(scene, start + offset, cam)
            pad = ((0, (1 - length) % 4), (0, -height % 32), (0, -width % 32))
            video = np.pad(rgb, (*pad, (0, 0)), mode="edge")
            mask = np.pad(observed, pad, mode="edge")
            result = refine(video, mask)
            if not isinstance(result, np.ndarray) or result.shape != video.shape or result.dtype != np.uint8:
                raise RuntimeError(f"Invalid Wan2.2 output at time {start}, camera {cam['id']}")
            np.copyto(rgb, result[:length, :height, :width], where=~observed[..., None])
            for offset in range(int(previous is not None), length):
                workspace = scene / "preprocess" / f"time_{start + offset:04d}"
                Image.fromarray(rgb[offset]).save(workspace / cam["file_path"])
            previous = rgb[-1].copy()
            del video, mask, result


def refine_worker(rank, scene, groups, frames, load_lock, settings):
    import torch

    try:
        # Ranks are logical CUDA ordinals. Do not reinterpret the provider's visibility mask.
        torch.cuda.set_device(rank)
        # Serialize UMT5 and checkpoint conversion on low-RAM hosts, not inference.
        with load_lock:
            check_cuda(rank)
            from .wan import WanRefiner

            print(f"Wan cuda:{rank}: virtual cameras {[cam['id'] for cam in groups[rank]]}", flush=True)
            refine = WanRefiner(device=f"cuda:{rank}", precision=settings["wan_precision"], tile=settings["wan_tile"])
        refine_views(refine, scene, groups[rank], frames)
    except KeyboardInterrupt as error:
        # torch.multiprocessing.spawn otherwise treats an interrupted child as successful.
        raise RuntimeError(f"Interrupted Wan worker on cuda:{rank}") from error


def refine_scene(scene, cameras, frames, settings=None):
    import torch.multiprocessing as mp

    targets = [cam for cam in cameras if not cam["is_true_image"]]
    if (not targets or len({cam["id"] for cam in cameras}) != len(cameras)
            or any(cam["file_path"] != f"diffusion/frame_{cam['id']:05d}.png" for cam in cameras)):
        raise ValueError("Expected distinct virtual camera IDs and output paths")
    workers = min(len(targets), refinement_workers())
    groups = [targets[rank::workers] for rank in range(workers)]
    settings = settings or capture_settings()
    if workers == 1:
        refine_worker(0, scene, groups, frames, nullcontext(), settings)
    else:
        lock = mp.get_context("spawn").Lock()
        # spawn joins both workers and terminates the sibling on failure.
        mp.spawn(refine_worker, args=(scene, groups, frames, lock, settings), nprocs=workers)


def finish_scene(scene, files, frames, num_views):
    extend_anchor_to_all_timestamps(
        scene / ANCHOR_FILE, scene / TRANSFORMS_FILE, files, depth_folder=None,
    )
    config = OmegaConf.create({
        "gaussian_dim": 4, "rot_4d": True, "time_duration": [0.0, 1.0],
        "target_ts_train": [0, frames - 1], "target_ts_test": [0], "test_iterations": [],
        "batch_size": 2, "num_pts": MAX_POINTS,
        "ModelParams": {
            "source_path": str(scene), "model_path": str(scene / "model"),
            "transforms_file": TRANSFORMS_FILE, "ply_file": CLOUD_FILE,
            "experiment_name": "wan22_5b", "Ntime": frames, "frame_ratio": 0.1,
            "resolution": 1, "camera_downsample": 1, "eval": True, "dataloader": True,
            "loader_workers": 0, "rgb_cache_mib": 2304, "video_recovery": True,
        },
        "PipelineParams": {"eval_shfs_4d": True},
        "OptimizationParams": {
            "iterations": TRAIN_ITERATIONS, "densify_until_num_points": 600_000,
            "lambda_lpips": 0.2, "lambda_depth": 0.0, "lambda_pose": 1.0, "cam_optim_from_iter": 1000,
        },
        "ModelHiddenParams": {
            "train_distortion": True, "distortion_optim_from_iter": 1000, "distortion_chunk_size": 131072,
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
    settings = require_capture_size(capture, scene)
    if (capture.get("model") != WAN_REPO or capture.get("revision") != WAN_REVISION
            or capture.get("lora") != LORA_REPO or capture.get("lora_revision") != LORA_REVISION):
        raise ValueError(f"Expected a fresh Wan2.2 TI2V-5B + NonAR DMD LoRA capture: {scene / 'capture.json'}")
    frames = capture["frames"]
    files = {f"cam{i:02d}": [scene / f"images/cam{i:02d}_{t:04d}.png" for t in range(frames)]
             for i in range(len(capture["videos"]))}
    if args.stage == "project":
        project_scene(scene, files, capture["views_per_gap"], settings)
        finish_stage(scene, PROJECTED)
    else:
        cameras = json.loads((scene / ANCHOR_FILE).read_text())
        if (sum(c["is_true_image"] for c in cameras) != len(files)
                or len(cameras) != (len(files) - 1) * (capture["views_per_gap"] + 1) + 1):
            raise ValueError("Camera path does not match the input views")
        refine_scene(scene, cameras, frames, settings)
        finish_scene(scene, files, frames, len(cameras))
        finish_stage(scene, PREPARED)


if __name__ == "__main__":
    import torch

    try:
        main()
    except torch.cuda.OutOfMemoryError as error:
        raise SystemExit(f"GPU memory exhausted during T4 preprocessing. Free other GPU workloads "
                         f"and retry the same command with --resume.\n{error}") from error
