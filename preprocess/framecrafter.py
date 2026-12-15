"""Fixed-rig VGGT calibration and FrameCrafter pseudo views for native 4DGS."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm

from .runtime import LIGHTX2V_FILE, LIGHTX2V_REPO, MODEL_SIZE, PRESETS, TRAIN_ITERATIONS, WEIGHTS
from .utils.sfm_utils import store_ply_with_time
from .utils.transforms_utils import extend_anchor_to_all_timestamps


ANCHOR_FILE = "preprocess/time_0000/sfm_transforms.json"
TRANSFORMS_FILE = "sfm_transforms_extend.json"
CLOUD_FILE = "vggt.ply"
MAX_POINTS = 120_000


def camera_path(extrinsics, intrinsics, prediction_size, size, views_per_gap):
    """Convert VGGT's OpenCV [R|t] into ordered, interleaved camera-to-world records."""
    count = len(extrinsics)
    stride = views_per_gap + 1
    w2c = np.tile(np.eye(4), (count, 1, 1))
    w2c[:, :3] = extrinsics
    rotations = w2c[:, :3, :3]
    if (not np.isfinite(w2c).all() or not np.isfinite(intrinsics).all()
            or not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4)
            or (intrinsics[:, (0, 1), (0, 1)] <= 0).any()):
        raise ValueError("Invalid VGGT calibration; check overlap and sharpness of the first frames")
    c2w = np.linalg.inv(w2c)
    centers = c2w[:, :3, 3]
    if np.any(np.linalg.norm(np.diff(centers, axis=0), axis=1) < 1e-6):
        raise ValueError("Degenerate VGGT baseline between adjacent cameras")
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


def predict_geometry(rgb):
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    model = VGGT()
    model.load_state_dict(torch.load(WEIGHTS / "facebook/VGGT-1B/model.pt", map_location="cpu", weights_only=True))
    model.cuda().eval()
    images = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().cuda() / 255
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(images)
        extrinsics, intrinsics = pose_encoding_to_extri_intri(prediction["pose_enc"].float(), images.shape[-2:])
    extrinsics = extrinsics[0].cpu().numpy()
    intrinsics = intrinsics[0].cpu().numpy()
    # Unproject in the original VGGT pixel grid, before scaling K for training.
    depth = prediction["depth"][0].float().cpu().numpy()
    confidence = prediction["depth_conf"][0].float().cpu().numpy()
    points = unproject_depth_map_to_point_map(depth, extrinsics, intrinsics)
    return extrinsics, intrinsics, points, depth[..., 0], confidence


def calibrate(scene, first_frames, views_per_gap):
    with Image.open(first_frames[0]) as first:
        size = first.size
    # VGGT uses 14-pixel patches; fit the long edge to 518 without cropping.
    prediction_size = tuple(max(1, round(37 * dim / max(size))) * 14 for dim in size)
    rgb = []
    for path in first_frames:
        with Image.open(path) as image:
            rgb.append(np.asarray(image.resize(prediction_size, Image.Resampling.BICUBIC)))
    rgb = np.stack(rgb)
    extrinsics, intrinsics, points, depth, confidence = predict_geometry(rgb)
    cameras = camera_path(extrinsics, intrinsics, prediction_size, size, views_per_gap)
    valid = np.isfinite(points).all(-1) & np.isfinite(confidence) & (depth > 0)
    if not valid.any():
        raise ValueError("VGGT returned no finite, positive-depth points")
    valid &= confidence >= np.median(confidence[valid])
    points, colors = points[valid], rgb[valid]
    if len(points) < 100 or np.any(np.ptp(points, axis=0) < 1e-6):
        raise ValueError("Degenerate VGGT point cloud; check the first synchronized views")
    sample = np.random.default_rng(42).choice(len(points), min(MAX_POINTS, len(points)), replace=False)
    store_ply_with_time(str(scene / CLOUD_FILE), points[sample], colors[sample])
    anchor = scene / ANCHOR_FILE
    anchor.parent.mkdir(parents=True)
    anchor.write_text(json.dumps(cameras, indent=2, allow_nan=False))


def generate_views(model, scene, cameras, files, steps):
    real = [cam for cam in cameras if cam["is_true_image"]]
    targets = [cam for cam in cameras if not cam["is_true_image"]]
    if len(real) != len(files) or not targets:
        raise ValueError("Camera path does not match the input views")
    width, height = real[0]["width"], real[0]["height"]
    x, y = (MODEL_SIZE[0] - width) // 2, (MODEL_SIZE[1] - height) // 2
    ordered = real + targets
    w2c = np.linalg.inv(np.array([c["transform_matrix"] for c in ordered])).astype(np.float32)
    intrinsics = np.array([
        [[c["fx"], 0, c["cx"] + x], [0, c["fy"], c["cy"] + y], [0, 0, 1]]
        for c in ordered
    ], dtype=np.float32)
    frames = zip(*files.values(), strict=True)
    count = len(next(iter(files.values())))
    for t, paths in enumerate(tqdm(frames, total=count, desc="FrameCrafter timestamps")):
        workspace = scene / "preprocess" / f"time_{t:04d}"
        (workspace / "diffusion").mkdir(parents=True)
        images = []
        for path, cam in zip(paths, real, strict=True):
            # Model reconstructions of context images must never replace real anchors.
            shutil.copyfile(path, workspace / cam["file_path"])
            with Image.open(path) as image:
                if image.size != (width, height):
                    raise ValueError(f"Inconsistent capture size: {path}")
                padded = Image.new("RGB", MODEL_SIZE)
                padded.paste(image, (x, y))
                images.append(padded)

        for i, cam in enumerate(targets, start=len(real)):
            # One target per call, with ALL simultaneous contexts first, not a video clip.
            indices = [*range(len(real)), i]
            video = model.generate(
                images=images, w2c_poses=w2c[indices], intrinsics=intrinsics[indices],
                width=MODEL_SIZE[0], height=MODEL_SIZE[1], resize_mode=None,
                num_inference_steps=steps, seed=42, cfg_scale=1.0,
            )
            if len(video) != len(indices) or video[-1].size != MODEL_SIZE:
                raise RuntimeError(f"Invalid FrameCrafter output for time {t}, target {cam['id']}")
            video[-1].crop((x, y, x + width, y + height)).convert("RGB").save(workspace / cam["file_path"])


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
            "experiment_name": "framecrafter", "Ntime": frames, "frame_ratio": 0.1,
            "resolution": 1, "camera_downsample": 1, "eval": True, "dataloader": True,
            "loader_workers": 2,
        },
        "PipelineParams": {"eval_shfs_4d": True},
        "OptimizationParams": {
            "iterations": TRAIN_ITERATIONS, "densify_until_num_points": 600_000,
            "lambda_lpips": 0.2, "lambda_depth": 0.0, "lambda_pose": 1.0, "cam_optim_from_iter": 1000,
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
    parser.add_argument("stage", choices=("calibrate", "generate"))
    parser.add_argument("scene", type=Path)
    args = parser.parse_args()
    scene = args.scene.resolve()
    capture = json.loads((scene / "capture.json").read_text())
    frames = capture["frames"]
    files = {f"cam{i:02d}": [scene / f"images/cam{i:02d}_{t:04d}.png" for t in range(frames)]
             for i in range(len(capture["videos"]))}
    if args.stage == "calibrate":
        calibrate(scene, [paths[0] for paths in files.values()], capture["views_per_gap"])
    else:
        from model import FrameCrafter

        # Older captures recorded only a custom step count, never a speed adapter.
        preset = capture.get("preset", "custom")
        if preset != "custom" and (preset not in PRESETS or capture["steps"] != PRESETS[preset]):
            raise ValueError(f"Invalid sampling preset or step count in {scene / 'capture.json'}")
        cameras = json.loads((scene / ANCHOR_FILE).read_text())
        model = FrameCrafter(str(WEIGHTS / "szqwu/FrameCrafter/framecrafter.safetensors"),
                             base_model_dir=str(WEIGHTS), device="cuda", vram_limit=22)
        if preset == "turbo":
            from .lightx2v import enable_lightx2v

            enable_lightx2v(model.pipe, WEIGHTS / LIGHTX2V_REPO / LIGHTX2V_FILE)
        generate_views(model, scene, cameras, files, capture["steps"])
        finish_scene(scene, files, frames, len(cameras))


if __name__ == "__main__":
    main()
