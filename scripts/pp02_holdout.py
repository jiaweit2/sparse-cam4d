"""Bounded PP02 diagnostic, never training. See `python -m scripts.pp02_holdout --help`.

Use a fresh scratch directory outside the report directory. Default: geometry
only, cached weights. --download fetches VGGT first; even with --wan it won't
request Wan until both geometry gates and the pre-generation support check pass.
Set SPARSECAM4D_VIRTUAL_SUPERVISION=direct to count source-only support even
on a rejected rig. This never trains, runs the color pass or reads scoring RGB.

Run from the native environment with SPARSECAM4D_GPU_PROFILE=dual-t4 and
SPARSECAM4D_CAMERA_PATH=arc150. report.json lists counts in pixels, memory
in bytes per CUDA device and errors in RGB byte units (lower is better).
Geometry sheets: blue = measured, amber = one source, black = unsupported.
Subject sheet: gray = hint, green/orange = static/moving admission.
"""
import argparse
from contextlib import contextmanager
import gc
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
from scripts.pp02_metrics import MIN_CHANGED, SUBJECT, enough_support, review_blockers, score, sheet, support_masks
from utils.video_options import DIRECT, ENHANCED, appearance_path, geometry_options, gpu_profile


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


def _save_projection(scene, i, target, rgba, hints, support, stationary):
    path = views.projection_path(scene, i, target)
    guidance = path.parent.parent / "guidance" / path.name
    for image, dest in ((rgba, path), (hints, guidance)):
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(dest)
    (path.parent.parent / "diffusion").mkdir(exist_ok=True)
    pixels = np.flatnonzero(support >= 0).astype(np.int32)
    keys = support[pixels]
    np.save(guidance.with_suffix(".npy"), np.stack((pixels, keys, stationary[keys])))
    return pixels, keys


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
    """Record even rejected views. Native _project_frames stops before writing a failing mask."""
    scene.mkdir()
    diagnostics.update(min_coverage=views.MIN_COVERAGE, views=[], rejected=[])
    cache = {}
    subject = []
    for i, t in enumerate(times):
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
                if not direct:
                    _save_projection(scene, i, target, rgba, guidance, support, stationary)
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


def calibrate(work, videos, model):
    """Fit the early four-camera rig; keep the unrefined gauge for subsequent source-only depth."""
    files = extract(videos, work / "calibration", RIG, CALIBRATION_FRAMES)
    poses, k, first = views._rig_frame(model, tuple(files[c][0] for c in RIG), CAPTURE_SIZE, GRID)
    # VGGT depth uses the original t=0 scale, even if the fixed rig is refined.
    prior = {c: {"position": pose[:3, 3].copy()} for c, pose in zip(RIG, poses, strict=True)}
    k = np.diag([CAPTURE_SIZE[0] / GRID[0], CAPTURE_SIZE[1] / GRID[1], 1]) @ k
    poses, k, colors, calibration = refine_rig(files, poses, k, CAPTURE_SIZE, subject_arc=True)
    return files, first, prior, poses, k, colors, calibration


def geometry(work, output, videos, report, *, direct=False):
    report["stage"] = "four_camera"
    models = [views.load_vggt(device=f"cuda:{i}") for i in range(2)]
    files, first, prior, poses, k, colors, calibration = calibrate(work, videos, models[0])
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
        report["reason"] = "Four-camera production arc below native corroborated coverage"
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
        report["reason"] = "Subject support cannot meet the per-frame, edge or temporal floors before Wan"
        return None
    endpoints = {c: sources[c][TIMES.start:TIMES.stop] for c in (2, 4)}
    return sweep, endpoints, None if colors is None else colors[[0, 2]]


def _image(path, mode):
    with Image.open(path) as image:
        if image.mode != mode or image.size != CAPTURE_SIZE:
            raise ValueError(f"Invalid {mode} image: {path}")
        return np.asarray(image)


class BoundedWan:
    """Observe raw center proposals without changing native sweep/retry/selection rules."""

    def __init__(self, refine, endpoints, colors, calls):
        self.refine, self.generator, self.calls = refine, refine.generator, calls
        self.anchors = []
        for i, paths in enumerate(endpoints.values()):
            images = [_image(path, "RGB") for path in paths]
            self.anchors.append([apply_photometric(x, colors[i]) if colors is not None else x for x in images])
        self.forward, self.reverse = {}, {}

    def __call__(self, video, observed, *, hints, spatial=False):
        if len(self.calls) >= 21 or len(video) != (5 if spatial else 9):
            raise ValueError("Unexpected Wan call count or clip length")
        entry = dict(kind="temporal", frames=len(video))
        if spatial:
            left, right = self.anchors
            height = CAPTURE_SIZE[1]
            i = len(self.forward)
            if (i < len(TIMES) and np.array_equal(video[0, :height], left[i])
                    and np.array_equal(video[-1, :height], right[i])):
                store = self.forward
                entry.update(kind="spatial_forward", t=TIMES[i])
            elif (i and i - 1 not in self.reverse and np.array_equal(video[0, :height], right[i - 1])
                  and np.array_equal(video[-1, :height], left[i - 1])):
                i -= 1
                store = self.reverse
                entry.update(kind="spatial_reverse", t=TIMES[i])
            else:
                raise ValueError("Unexpected spatial endpoint, order or timestamp")
        elif len(self.calls) >= 3:
            raise ValueError("Unexpected extra temporal call")
        self.calls.append(entry)
        start = monotonic()
        result = self.refine(video, observed, hints=hints, spatial=spatial)
        entry["seconds"] = round(monotonic() - start, 3)
        if spatial:
            store[i] = result[2, :height].copy()
        return result

    def proposals(self):
        if len(self.forward) != len(TIMES) or sum(c["kind"] == "temporal" for c in self.calls) != 3:
            raise ValueError("Incomplete native Wan evaluation")
        result = {}
        for label, store in (("raw_forward", self.forward), ("raw_reverse", self.reverse)):
            if store:
                available = np.array([i in store for i in range(len(TIMES))])
                result[label] = np.stack([store.get(i, self.forward[i]) for i in range(len(TIMES))]), available
        return result


def results(scene, targets, report):
    clips = []
    report["verification"] = []
    for target in targets:
        counts = dict(pose=target["id"], measured=0, changed_measured=0, endpoints=0, spatial_rejected=0,
                      verification_rejected=0, static=0, moving=0)
        report["verification"].append(counts)
        for i in range(len(TIMES)):
            folder = scene / "preprocess" / f"time_{i:04d}"
            path = folder / target["file_path"]
            seed, observed, hints = views.read_projection(scene, i, target, guidance=True)
            temporal, tm = views._read_rgba(folder / "temporal" / path.name, target)
            selected, sm = views._read_rgba(path, target)
            confidence = _image(folder / "spatial" / path.name, "L") > 0
            appearance = _image(appearance_path(path), "LA")
            keep = (appearance > 0).any(axis=-1)
            counts["measured"] += int(observed.sum())
            counts["changed_measured"] += int((((selected != seed) | (temporal != seed)).any(axis=2) & observed).sum())
            if counts["changed_measured"] or not (np.array_equal(tm, observed) and np.array_equal(sm, observed)):
                raise ValueError(f"Changed measured RGB or mask: {path}")
            if (confidence & ~hints).any() or (keep & ~confidence).any() or (appearance > 0).all(axis=-1).any():
                raise ValueError(f"Unsupported spatial or appearance confidence: {path}")
            if i in (0, len(TIMES) - 1):
                counts["endpoints"] += int(hints.sum())
                if keep.any():
                    raise ValueError(f"Admission without both temporal neighbors: {path}")
            else:
                counts["spatial_rejected"] += int((hints & ~confidence).sum())
                counts["verification_rejected"] += int((confidence & ~keep).sum())
                counts["static"] += int(np.count_nonzero(appearance[..., 0]))
                counts["moving"] += int(np.count_nonzero(appearance[..., 1]))
            if target == targets[1]:
                clips.append((seed, observed, hints, temporal, selected, confidence, appearance))
    return [np.stack(parts) for parts in zip(*clips, strict=True)]


def evaluate(work, output, report, *, wan, download):
    options = geometry_options()
    if (gpu_profile() != "dual-t4" or options["trajectory"] != "arc150"
            or options["vggt_edge"] != 518 or options["projection"] != "auto"):
        raise ValueError("Use dual-t4, arc150 and default geometry settings")
    if wan and options["virtual_supervision"] != ENHANCED:
        raise ValueError("--wan requires SPARSECAM4D_VIRTUAL_SUPERVISION=wan-enhanced")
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
            download_weights(wan=False, lpips=False)
    with stage("geometry"):
        setup = geometry(work, output, videos, report, direct=options["virtual_supervision"] == DIRECT)
    if setup is None or not wan:
        if setup is not None:
            report["reason"] = "Geometry only; Wan and scoring not requested"
        return
    gc.collect()
    torch.cuda.empty_cache()
    if download:
        with stage("download_wan"):
            download_weights(wan=True, lpips=False)
    sweep, endpoints, colors = setup
    scene = work / "holdout"
    with stage("load_wan"):
        from preprocess.wan import WanRefiner

        refine = BoundedWan(WanRefiner(enhanced=True), endpoints, colors, report["calls"])
    with stage("temporal"):
        views.refine_views(refine, scene, sweep, len(TIMES), guidance=True, enhanced=True)
    with stage("spatial"):
        views.spatial_views(refine, scene, sweep, endpoints, len(TIMES), color_model=colors)
        proposals = refine.proposals()
        del refine
    with stage("verify"):
        views.verify_appearance(scene, sweep[1:-1], len(TIMES), enhanced=True)
        seed, observed, hints, temporal, selected, confidence, appearance = results(scene, sweep[1:-1], report)
    with stage("score"):
        paths = extract(videos, work / "truth", (3,), TIMES.stop, scoring=True)[3]
        truth = np.stack([_image(paths[t], "RGB") for t in TIMES])
        if report["calibration"]["photometric"]["accepted"]:
            truth = apply_photometric(truth, report["calibration"]["color_model"][1])
        scores = score(output, TIMES, truth, seed, observed, hints, temporal, proposals, selected, confidence, appearance)
        report["scores"] = scores
        blockers = review_blockers(scores)
        for name in ("subject_motion", "quiet_background"):
            measured = scores[name]["observed"]
            if measured["pixels"] < MIN_CHANGED or measured["proposal"]["rgb"] > views.COLOR_TOLERANCE:
                blockers.append(f"{name}: insufficient or poorly aligned measured evidence")
        if blockers:
            report["reason"] = "; ".join(blockers)
        else:
            report.update(verdict="REVIEW ONLY", reason="Bounded holdout passed screening; not training approval")


def write_report(output, report):
    path = output / "report.json"
    path.with_suffix(".tmp").write_text(json.dumps(report, allow_nan=False, separators=(",", ":")))
    path.with_suffix(".tmp").replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--download", action="store_true", help="Fetch missing verified weights per stage")
    parser.add_argument("--wan", action="store_true", help="Allow up to 21 calls after geometry passes; "
                        "requires SPARSECAM4D_VIRTUAL_SUPERVISION=wan-enhanced")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    report = dict(verdict="NO-GO", stage="setup", four_camera={}, timings={}, calls=[], times=list(TIMES),
                  subject_xyxy=SUBJECT, size=CAPTURE_SIZE, vggt_grid=GRID)
    start = monotonic()
    try:
        args.work.mkdir(parents=True)
        evaluate(args.work, args.output, report, wan=args.wan, download=args.download)
    finally:
        error = sys.exc_info()[1]
        if error is not None:
            report.update(verdict="NO-GO", reason=f"{type(error).__name__}: {error}")
        report.update(seconds=round(monotonic() - start, 3), wan_calls=len(report["calls"]))
        write_report(args.output, report)
        print(report["verdict"], report.get("reason"), flush=True)


if __name__ == "__main__":
    main()
