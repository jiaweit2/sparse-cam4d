"""Generate synchronized, real-supported ArtiFixer targets before Gaussian training."""
import argparse
import json
from itertools import chain, islice
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from download_models import artifixer_assets, download_assets
from utils.checkpoints import (CALIBRATION, CONTROLS, EXTRACTED, GENERATED, PREPARED, PROJECTED, SUPPORT,
                               atomic_output, finish_stage, rig_depth, sha256, stage_digest)
from utils.video_options import ARTIFIXER, ARTIFIXER_VIEWS as VIEWS, generated_path, production_options
from . import feedback, metric_scale, views
from .parallel import device_map, devices
from .runtime import check_capture_size
from .spatial import agreement_margin


MID = VIEWS // 2


def _write(path, value):
    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _inputs(scene, stage):
    capture = json.loads((scene / "capture.json").read_text())
    check_capture_size(capture, scene)
    if (production_options(capture)["virtual_supervision"] != ARTIFIXER or capture.get("smoke")
            or "evaluation" in capture or (scene / "model").exists() or (scene / PREPARED).exists()
            or (scene / GENERATED).exists() or (stage == EXTRACTED and (scene / PROJECTED).exists())):
        raise ValueError(f"Expected an unfinished ArtiFixer capture: {scene}")
    if (scene / stage).read_text().strip() != stage_digest(scene, stage):
        raise ValueError(f"Changed ArtiFixer inputs in {scene} ({stage})")
    return capture


def _save_rig(scene, t, size, before, current, after):
    """Resample depth in the original image coordinates, then apply the same crop as RGB."""
    def crop(array):
        image = Image.fromarray(array).resize(size, Image.Resampling.NEAREST)
        return np.asarray(ImageOps.fit(image, feedback.SIZE, method=Image.Resampling.NEAREST))

    trusted = [views.temporal_trust(before, current, after, i)[0] for i in range(len(current.images))]
    rgb = [np.asarray(ImageOps.fit(Image.fromarray(image), feedback.SIZE, method=Image.Resampling.LANCZOS))
           for image in current.images]
    with atomic_output(rig_depth(scene, t)) as tmp, tmp.open("wb") as file:
        np.savez(file, rgb=np.stack(rgb), depth=np.stack([crop(z.astype(np.float32)) for z in current.depth]),
                 trusted=np.stack([crop(mask) for mask in trusted]))


def _project_scene(scene, capture, models):
    files = views.real_files(scene, capture)
    real, first = views.prepare_rig(scene, files, capture, True, model=next(iter(models.values())))
    size = real[0]["width"], real[0]["height"]
    grid = first.inputs.shape[2], first.inputs.shape[1]
    calibration = json.loads((scene / CALIBRATION).read_text())
    path = feedback.sweep_path(np.array(calibration["poses"]), np.array(calibration["intrinsics"]),
                               size, subject_arc=capture["trajectory"] == "arc150")

    def predict(device, t):
        paths = tuple(clip[t] for clip in files.values())
        return views._rig_frame(models[device], paths, size, grid, reference=real)[2]

    before, current = None, first
    following = device_map(models, predict, range(1, capture["frames"]))
    for t, after in enumerate(chain(following, (None,))):
        _save_rig(scene, t, size, before, current, after)
        before, current = current, after
    return path


def project(scenes):
    """Use one VGGT replica per T4, then release them before any metric estimation."""
    captures = {scene: _inputs(scene, EXTRACTED) for scene in scenes}
    workers = devices("cuda:0")
    models = {device: views.load_vggt(device) for device in workers}
    paths = {s: _project_scene(s, capture, models) for s, capture in captures.items()}
    del models
    feedback.release_models()

    automatic = {}
    for scene, capture in captures.items():
        if capture[ARTIFIXER]["baseline_m"] is None:
            with np.load(rig_depth(scene, capture["frames"] // 2), allow_pickle=False) as rig:
                automatic[scene] = rig["rgb"], rig["depth"], rig["trusted"]
    predictions = iter(())
    if automatic:
        cameras = (c for s in automatic for c in paths[s][::VIEWS - 1])
        photos = (image for rgb, _, _ in automatic.values() for image in rgb)
        predictions = iter(metric_scale.predict(cameras, photos, workers))

    for scene, capture in captures.items():
        path = paths[scene]
        real = path[::VIEWS - 1]
        distances = [math.dist(a["position"], b["position"]) for a, b in zip(real, real[1:])]
        baseline = capture[ARTIFIXER]["baseline_m"]
        if baseline is None:
            _, z, trusted = automatic[scene]
            try:
                scale = metric_scale.fit(z, trusted, islice(predictions, len(real)))
            except metric_scale.UnreliableScale as error:
                raise ValueError(f"{scene}: automatic ArtiFixer scale rejected: {error}. "
                                 "Use the measured --baseline-m for cameras 0 and 1 in a fresh output.") from error
            scale.update(frame=capture["frames"] // 2, method=capture[ARTIFIXER]["scale"]["method"])
        else:
            scale = dict(method="measured-0-1", meters_per_unit=baseline / distances[0])
        baselines = [d * scale["meters_per_unit"] for d in distances]
        if any(not math.isfinite(b) or b <= 0 for b in baselines):
            raise ValueError(f"Invalid ArtiFixer camera separations: {baselines}")
        _write(scene / CONTROLS, dict(cameras=path, scale=scale, baselines_m=baselines))
        finish_stage(scene, PROJECTED)
        print(f"{scene}: projected {capture['frames']} instants; adjacent baselines (m): {baselines}", flush=True)


def sweep(scene, cameras, left, frame, device):
    """One instant, two real references, 25 calibrated poses. Only the midpoint is a target."""
    with np.load(rig_depth(scene, frame), allow_pickle=False) as rig:
        photos, depth, trusted = (rig[key][left:left + 2] for key in ("rgb", "depth", "trusted"))
    pixels = [feedback.pixel_camera(c) for c in cameras]
    sources = [pixels[0], pixels[-1]]
    clouds = [views._unproject(c, rgb, z, mask, device)
              for c, rgb, z, mask in zip(sources, photos, depth, trusted, strict=True)]
    # A visible single source can condition diffusion, never supervise training.
    cloud = tuple(torch.cat(pair) for pair in zip(*clouds, strict=True))
    rgba = np.empty((VIEWS, *depth.shape[1:], 4), dtype=np.uint8)
    rgba[[0, -1], ..., :3] = photos
    rgba[[0, -1], ..., 3] = 255
    for i in range(1, VIEWS - 1):
        rgba[i] = views.project_tensor(pixels[i], *cloud)
    measured, _, _, z = views.project_consensus(pixels[MID], clouds, sources=sources,
                                                 return_hints=True, return_depth=True)
    mask = measured[..., 3] > 0
    rgba[MID, mask] = measured[mask]
    return rgba[..., :3].copy(), rgba[..., 3].astype(np.float32) / 255, photos, measured, np.where(mask, z, 0)


def admit(prediction, measured, depth, photos):
    """Require two real footprints agreeing on visibility, camera Z, color and local appearance."""
    if (prediction.shape != measured.shape[:2] + (3,) or prediction.dtype != np.uint8
            or photos.shape != (2, *prediction.shape) or photos.dtype != np.uint8
            or depth.shape != prediction.shape[:2] or not np.isfinite(depth).all()):
        raise ValueError("Invalid ArtiFixer midpoint or projected depth")
    reference = measured[..., :3]
    mask = (measured[..., 3] == 255) & (depth > 0)
    keep = mask & (agreement_margin(prediction, reference, mask) > 0)
    keep &= (np.abs(prediction.astype(np.int16) - reference) <= views.COLOR_TOLERANCE).all(2)
    # A few coincidental matches cannot rescue a globally inconsistent prediction.
    # Use only testable pixels as the denominator, not the whole image.
    if (2 * np.count_nonzero(keep) < np.count_nonzero(mask)
            or any(np.array_equal(prediction, endpoint) for endpoint in photos)):
        keep.fill(False)
    return np.dstack((prediction, keep.astype(np.uint8) * 255)), np.where(keep, depth, 0)


def _receipt(image, digest):
    return f"{digest} {image.name} {sha256(image)} {sha256(image.with_suffix('.npy'))}\n"


def _saved(image, digest):
    receipt = image.with_suffix(".sha256")
    if not receipt.exists():
        return False
    if receipt.read_text() != _receipt(image, digest):
        raise ValueError(f"Changed or mismatched ArtiFixer target: {image}")
    return True


def _save(image, digest, prediction, photos, measured, depth):
    rgba, z = admit(prediction, measured, depth, photos)
    with atomic_output(image) as tmp:
        Image.fromarray(rgba).save(tmp, format="PNG")
    with atomic_output(image.with_suffix(".npy")) as tmp, tmp.open("wb") as file:
        np.save(file, z, allow_pickle=False)
    with atomic_output(image.with_suffix(".sha256")) as tmp:
        tmp.write_text(_receipt(image, digest))


def _generate_gap(repair, scene, cameras, left, pending, request, digest, workers):
    def render(device, t):
        return sweep(scene, cameras, left, t, device)

    todo = iter(pending)
    while times := list(islice(todo, 2)):
        controls = list(device_map(workers, render, times))
        jobs = [(*control[:3], request["seed"] + t) for t, control in zip(times, controls, strict=True)]
        print(f"{scene}: ArtiFixer 14B NF4, gap {left}-{left + 1}, frames {times}", flush=True)
        for t, control, fixed in zip(times, controls, repair.batch(jobs), strict=True):
            if fixed.shape != control[0].shape or fixed.dtype != np.uint8:
                raise ValueError(f"Invalid ArtiFixer prediction for {pending[t]}")
            _save(pending[t], digest, fixed[MID], *control[2:])


def generate(scenes):
    """Resume per midpoint and share one pair of Wan replicas and prepared prompts across all gaps."""
    captures = {scene: _inputs(scene, PROJECTED) for scene in scenes}
    repair = None
    for scene, capture in captures.items():
        request = capture[ARTIFIXER]
        digest = (scene / PROJECTED).read_text().strip()
        controls = json.loads((scene / CONTROLS).read_text())
        (scene / SUPPORT).parent.mkdir(exist_ok=True)
        support = []
        for left, baseline in enumerate(controls["baselines_m"]):
            start = left * (VIEWS - 1)
            cameras = controls["cameras"][start:start + VIEWS]
            cid = len(capture["videos"]) + left
            images = [scene / generated_path(cid, t) for t in range(capture["frames"])]
            pending = {t: image for t, image in enumerate(images) if not _saved(image, digest)}
            if pending:
                if repair is None:
                    from .artifixer import ArtiFixer

                    # The loader verifies local assets, including the selected prompt and NF4 caches.
                    download_assets([a for a in artifixer_assets() if not a.path.exists()])
                    repair = ArtiFixer(cameras, baseline, request["caption"], model=request["model"],
                                       other_captions=[c[ARTIFIXER]["caption"] for c in captures.values()])
                else:
                    repair.set_scene(cameras, baseline, request["caption"])
                workers = devices(views.projection_device(capture["projection"]) or "cpu")
                _generate_gap(repair, scene, cameras, left, pending, request, digest, workers)

            counts = [int(views._read_rgba(image, cameras[MID])[1].sum()) for image in images]
            print(f"{scene}: virtual camera {cid}, {sum(counts)} accepted pixels, "
                  f"{counts.count(0)} empty targets excluded", flush=True)
            support.append(dict(id=cid, left=left, pixels=counts))
        _write(scene / SUPPORT, support)
        _check_support(support, capture)
        finish_stage(scene, GENERATED)


def _check_support(support, capture):
    count = len(capture["videos"])
    if len(support) != count - 1:
        raise ValueError("Missing ArtiFixer camera gap")
    for left, row in enumerate(support):
        if (row["id"] != count + left or row["left"] != left or len(row["pixels"]) != capture["frames"]
                or not any(row["pixels"])):
            raise ValueError(f"No valid ArtiFixer support for gap {left}-{left + 1}; "
                             "check overlap and synchronization. Refusing real-only training.")


def training_views(scene, capture):
    support = json.loads((scene / SUPPORT).read_text())
    _check_support(support, capture)
    path = json.loads((scene / CONTROLS).read_text())["cameras"]
    records = []
    for row in support:
        camera = path[row["left"] * (VIEWS - 1) + MID]
        for t, pixels in enumerate(row["pixels"]):
            name = generated_path(row["id"], t)
            records.append(dict(camera, id=row["id"], file_path=name, source=ARTIFIXER, is_true_image=0,
                                time=t / capture["frames"], time_pseudo=0., depth_path=str(Path(name).with_suffix(".npy")),
                                supported_pixels=pixels))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("project", "generate"))
    parser.add_argument("scenes", type=Path, nargs="+")
    args = parser.parse_args()
    (project if args.stage == "project" else generate)([s.resolve() for s in args.scenes])


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError as error:
        raise SystemExit(f"Not enough GPU memory for ArtiFixer preparation. Free both T4s and retry with --resume.\n"
                         f"{error}") from error
