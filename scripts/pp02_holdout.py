"""Bounded PP02 diagnostic, never training. See `python -m scripts.pp02_holdout --help`.

Use a fresh scratch directory outside the report directory. Default: geometry
only, cached weights. --download fetches VGGT.
Set SPARSECAM4D_VIRTUAL_SUPERVISION=direct to count source-only support even
on a rejected rig. This never trains, runs the color pass or reads scoring RGB.

Run from the native environment with SPARSECAM4D_GPU_PROFILE=dual-t4 and
SPARSECAM4D_CAMERA_PATH=arc150. report.json lists counts in pixels, memory
in bytes per CUDA device and errors in RGB byte units (lower is better).
Geometry sheets: blue = measured, amber = one source, black = unsupported.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter
import torch

from download_models import download_weights
from preprocess import motion, views
from preprocess.arc import arc_path
from preprocess.calibration import refine_rig
from preprocess.photometric import apply_photometric
from preprocess.runtime import CAPTURE_SIZE, ROOT, preflight_cuda
from run import decode
from scripts.pp02_metrics import SUBJECT, enough_support, sheet, support_masks
from utils.video_options import DIRECT, geometry_options, gpu_profile


RIG = (2, 3, 4, 5)
SOURCES = (2, 4, 5)
PREFLIGHT = (0, 21, 42)
CALIBRATION_FRAMES = PREFLIGHT[-1] + 2
TIMES = range(45, 54)
GRID = (518, 294)
DATA = ROOT / "4DGS/pp_02_back_to_mat"


def recordings():
    paths = {}
    for camera in RIG:
        path, = DATA.glob(f"pp_02_back_to_mat_{camera:02d}_*.mp4")
        paths[camera] = path
    if len({(p.stat().st_dev, p.stat().st_ino) for p in paths.values()}) != len(RIG):
        raise ValueError("PP02 cameras must be distinct recordings")
    return paths


def extract(videos, folder, cameras, stop, *, scoring=False):
    if scoring:
        if cameras != (3,) or stop != TIMES.stop:
            raise ValueError("Scoring requires only camera 03 through the last evaluation frame")
    elif not ((cameras == RIG and stop <= TIMES.start) or cameras == SOURCES):
        raise ValueError("Camera 03 evaluation data is reserved for scoring")
    folder.mkdir()
    info = decode([videos[c] for c in cameras], stop, folder)
    if info["fps"] != "24000/1001" or info["size"] != (1920, 1080):
        raise ValueError(f"Unexpected PP02 capture: {info}")
    return {c: [folder / f"cam{i:02d}_{t:04d}.png" for t in range(stop)] for i, c in enumerate(cameras)}


def sweep_path(cameras):
    # The true calibrated 03 C2W and K, not a 02/04 midpoint. Its immediate
    # neighbors on the production arc supply independent pose verification.
    if len(cameras) != 28 or [c["id"] for c in cameras if c["is_true_image"]] != [0, 9, 18, 27]:
        raise ValueError("Expected the PP02 4+24 arc150 path")
    return [cameras[0], cameras[8], dict(cameras[9], is_true_image=0, time_pseudo=9 / 28),
            cameras[10], cameras[18]]


def _clouds(sources, frames, device):
    previous, current, following = frames
    clouds, stationary = [], []
    for i, source in enumerate(sources):
        trusted, stable = views.temporal_trust(previous, current, following, i)
        stationary.append(np.asarray(Image.fromarray(stable).resize(CAPTURE_SIZE, Image.Resampling.NEAREST)))
        clouds.append(views._unproject(source, current.images[i], current.depth[i], trusted, device, smooth=True))
    return clouds, np.stack(stationary).ravel()


def _subject_frame(matches, stationary):
    """Only necessary mask/key checks. Neighbors and patches may extend outside the ROI."""
    (left, _), (keys, observed), (right, _) = matches
    x0, y0, x1, y1 = SUBJECT
    roi = np.s_[y0:y1, x0:x1]
    hints = keys >= 0
    nearby = np.concatenate((left[left >= 0], right[right >= 0]))
    paired = hints[roi] & np.isin(keys[roi], nearby)
    stable = np.zeros_like(paired)
    stable[paired] = stationary[keys[roi][paired]]
    # Static verification requires the same key and a full hint stencil at all three times.
    interior = minimum_filter(hints, size=3, mode="constant")
    fixed = np.where(interior[roi], keys[roi], -1)
    # motion_confidence requires the original pixel and 80% patch support at all three times.
    known = observed | hints
    moving = known[roi] & (motion._mean(known.astype(np.uint8))[roi] >= .8)
    return paired, stable, fixed, moving


def _subject_ceiling(frames):
    paired, stable, fixed, moving = (np.stack(values) for values in zip(*frames, strict=True))
    static = (fixed[1:-1] >= 0) & (fixed[1:-1] == fixed[:-2]) & (fixed[1:-1] == fixed[2:])
    dynamic = moving[:-2] & moving[1:-1] & moving[2:]
    possible = np.zeros_like(paired)
    possible[1:-1] = paired[1:-1] & np.where(stable[1:-1], static, dynamic)
    return support_masks(possible)[0]


def project(scene, output, diagnostics, times, read, sources, targets, colors, *, holdout, direct=False):
    """Record even rejected views without creating virtual training data."""
    scene.mkdir()
    diagnostics.update(min_coverage=views.MIN_COVERAGE, views=[], rejected=[])
    cache = {}
    subject = []
    for t in times:
        for u in range(max(0, t - 1), t + 2):
            if u not in cache:
                cache[u] = read(u)
        frames = cache.get(t - 1), cache[t], cache[t + 1]
        with torch.cuda.device(t % 2):
            device = f"cuda:{t % 2}" if views.projection_device("auto") else "cpu"
        clouds, stationary = _clouds(sources, frames, device)
        if t == 0:
            points, rgb = (torch.cat([c[j][c[2]] for c in clouds]).cpu().numpy() for j in (0, 1))
            views.save_calibration(scene, sorted(sources + targets, key=lambda c: c["id"]), points, rgb)
            del points, rgb
        if colors is not None:
            for j, (points, _, trusted) in enumerate(clouds):
                rgb = apply_photometric(cache[t].images[j], colors[j])
                clouds[j] = points, torch.tensor(rgb, device=device).view(-1, 3), trusted
        samples, matches = [], []
        worst = None
        for target in targets:
            projected = views.project_consensus(target, clouds, sources=sources, return_hints=True, return_depth=direct)
            rgba, guidance, support = projected[:3]
            observed, hints = rgba[..., 3] == 255, guidance[..., 3] == 255
            if (observed & hints).any() or not np.array_equal(support >= 0, hints.ravel()):
                raise ValueError("Inconsistent native projection support")
            if direct and not np.array_equal(projected[3] > 0, observed | hints):
                raise ValueError("Inconsistent direct texture surface")
            coverage = float(observed.mean())
            row = dict(t=t, pose=target["id"], measured=int(observed.sum()), hints=int(hints.sum()),
                       unsupported=int((~(observed | hints)).sum()), coverage=round(coverage, 7))
            diagnostics["views"].append(row)
            if coverage < views.MIN_COVERAGE:
                diagnostics["rejected"].append([t, target["id"]])
            if holdout:
                matches.append((support.reshape(observed.shape), observed))
            representative = holdout or target["id"] in (4, 13, 22)
            if representative or worst is None or coverage < worst[0]:
                seed = np.where(observed[..., None], rgba[..., :3], np.where(hints[..., None], guidance[..., :3], 127))
                visibility = np.zeros_like(seed)
                visibility[observed] = (60, 110, 255)
                visibility[hints] = (255, 175, 30)
                h, w = observed.shape
                crop = np.s_[3*h//16:13*h//16, 3*w//16:13*w//16]
                sample = (f"p{target['id']}", seed, visibility, seed[crop], visibility[crop])
                if representative:
                    samples.append(sample)
                if worst is None or coverage < worst[0]:
                    worst = coverage, sample
        if not any(row[0] == worst[1][0] for row in samples):
            samples.append(worst[1])
        tag = "holdout" if holdout else "rig"
        sheet(output / f"{tag}-{t}.png", ("evidence", "measured / hint", "crop", "crop support"), samples, 256)
        if holdout and len(times) >= 3:
            subject.append(_subject_frame(matches, stationary))
        del clouds
        cache = {u: cache[u] for u in (t, t + 1)}
    if subject:
        diagnostics["subject_pose_match_upper_bound"] = [int(frame[0].sum()) for frame in subject[1:-1]]
        diagnostics["subject_support_upper_bound"] = _subject_ceiling(subject)
    diagnostics["passed"] = not diagnostics["rejected"]
    return diagnostics["passed"]


def calibrate(work, videos, model, *, photometric=False):
    """Fit the early four-camera rig; keep the unrefined gauge for subsequent source-only depth."""
    files = extract(videos, work / "calibration", RIG, CALIBRATION_FRAMES)
    poses, k, first = views._rig_frame(model, tuple(files[c][0] for c in RIG), CAPTURE_SIZE, GRID)
    # VGGT depth uses the original t=0 scale, even if the fixed rig is refined.
    prior = {c: {"position": pose[:3, 3].copy()} for c, pose in zip(RIG, poses, strict=True)}
    k = np.diag([CAPTURE_SIZE[0] / GRID[0], CAPTURE_SIZE[1] / GRID[1], 1]) @ k
    poses, k, colors, calibration = refine_rig(files, poses, k, CAPTURE_SIZE, subject_arc=True, photometric=photometric)
    return files, first, prior, poses, k, colors, calibration


def geometry(work, output, videos, report, *, direct=False):
    report["stage"] = "four_camera"
    models = [views.load_vggt(device=f"cuda:{i}") for i in range(2)]
    files, first, prior, poses, k, colors, calibration = calibrate(work, videos, models[0], photometric=True)
    report["calibration"] = calibration
    if not calibration["photometric"]["accepted"]:
        colors = None
    cameras = views.camera_path(poses, k, CAPTURE_SIZE, CAPTURE_SIZE, 8, subject_arc=True)
    sweep = sweep_path(cameras)
    anchors = dict(zip(RIG, cameras[::9], strict=True))

    def read(paths, t):
        if t == 0 and tuple(paths) == RIG:
            return first
        with torch.cuda.device(t % 2):
            return views._rig_frame(models[t % 2], tuple(p[t] for p in paths.values()), CAPTURE_SIZE, GRID,
                                    [prior[c] for c in paths])[2]

    rig = report["four_camera"]
    rig.update(span_degrees=arc_path(poses, k, 8)[2], cameras=RIG)
    rig_ok = project(work / "rig", output, rig, PREFLIGHT, lambda t: read(files, t), list(anchors.values()),
                     [c for c in cameras if not c["is_true_image"]], colors, holdout=False)
    if not rig_ok:
        report["reason"] = "Four-camera diagnostic arc below native corroborated coverage"
        if not direct:
            return None

    write_report(output, report)
    report["stage"] = "three_source"
    sources = extract(videos, work / "sources", SOURCES, TIMES.stop + 1)
    diagnostic = report["three_source"] = dict(cameras=SOURCES, sweep=sweep)
    source_ok = project(work / "holdout", output, diagnostic, TIMES, lambda t: read(sources, t),
                        [anchors[c] for c in SOURCES], sweep[1:-1], None if colors is None else colors[[0, 2, 3]],
                        holdout=True, direct=direct)
    if direct:
        # Neither a projected hint nor a neighboring reprojection of that same
        # point is an independent prediction. Do not simulate a frozen render.
        center = [row for row in diagnostic["views"] if row["pose"] == sweep[2]["id"]]
        counts = {key: sum(row[key] for row in center) for key in ("measured", "hints", "unsupported")}
        possible = diagnostic["subject_support_upper_bound"]
        report["direct_support"] = dict(
            pose=sweep[2]["id"], **counts, hints_rejected_by_coverage=0 if rig_ok and source_ok else counts["hints"],
            subject_floors_possible=enough_support(possible, possible["by_frame"]))
        if rig_ok:
            report["reason"] = ("Three-source holdout below native coverage" if not source_ok else
                                "Direct support only; no frozen reconstruction or held-out renders")
        return None
    if not source_ok:
        report["reason"] = "Three-source holdout below native coverage; four-camera preflight passed"
        return None
    possible = diagnostic["subject_support_upper_bound"]
    if not enough_support(possible, possible["by_frame"]):
        diagnostic["passed"] = False
        report["reason"] = "Subject support cannot meet the per-frame, edge or temporal floors"
        return None
    report["reason"] = "Geometry only; no frozen reconstruction or held-out renders"


def _image(path, mode):
    with Image.open(path) as image:
        if image.mode != mode or image.size != CAPTURE_SIZE:
            raise ValueError(f"Invalid {mode} image: {path}")
        return np.asarray(image)


def evaluate(work, output, report, *, download):
    options = geometry_options()
    if (gpu_profile() != "dual-t4" or options["trajectory"] != "arc150"
            or options["vggt_edge"] != 518 or options["projection"] != "auto"):
        raise ValueError("Use dual-t4, arc150 and default geometry settings")
    if options["virtual_supervision"] not in ("real", DIRECT):
        raise ValueError("Use default geometry or direct support diagnostics")
    preflight_cuda()
    report.update(torch=torch.__version__, cuda=torch.version.cuda, gpu=[torch.cuda.get_device_name(i) for i in range(2)])
    if torch.__version__.split("+")[0] != "2.6.0" or torch.version.cuda != "12.4":
        raise RuntimeError("Expected native torch 2.6.0 / CUDA 12.4")
    videos = recordings()

    @contextmanager
    def stage(name):
        report["stage"] = name
        start = monotonic()
        for rank in range(2):
            torch.cuda.reset_peak_memory_stats(rank)
        try:
            yield
        finally:
            report["timings"][name] = dict(seconds=round(monotonic() - start, 3),
                                           peak_allocated=[torch.cuda.max_memory_allocated(i) for i in range(2)],
                                           peak_reserved=[torch.cuda.max_memory_reserved(i) for i in range(2)])
            write_report(output, report)

    if download:
        with stage("download_vggt"):
            download_weights()
    with stage("geometry"):
        geometry(work, output, videos, report, direct=options["virtual_supervision"] == DIRECT)


def write_report(output, report):
    path = output / "report.json"
    path.with_suffix(".tmp").write_text(json.dumps(report, allow_nan=False, separators=(",", ":")))
    path.with_suffix(".tmp").replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--download", action="store_true", help="Fetch missing verified weights per stage")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    report = dict(verdict="NO-GO", stage="setup", four_camera={}, timings={}, times=list(TIMES),
                  subject_xyxy=SUBJECT, size=CAPTURE_SIZE, vggt_grid=GRID)
    start = monotonic()
    try:
        args.work.mkdir(parents=True)
        evaluate(args.work, args.output, report, download=args.download)
    finally:
        error = sys.exc_info()[1]
        if error is not None:
            report.update(verdict="NO-GO", reason=f"{type(error).__name__}: {error}")
        report.update(seconds=round(monotonic() - start, 3))
        write_report(args.output, report)
        print(report["verdict"], report.get("reason"), flush=True)


if __name__ == "__main__":
    main()
