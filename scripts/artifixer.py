"""Opt-in ArtiFixer color or surface feedback on a completed real-only video scene."""
import argparse
from collections import deque
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from download_models import (
    ARTIFIXER_CODE, ARTIFIXER_REVISION, WAN21_REVISION, ARTIFIXER_14B_CHECKPOINT, WAN21_14B_REPO, WAN21_14B_REVISION,
)
from preprocess import runtime
from run import lock_scene, resume_scene
from utils.checkpoints import PREPARED, atomic_output, save_checkpoint, sha256
from utils.video_options import VIDEO_POLICY, gpu_profile


FORMAT = "artifixer-v1"
BNB_VERSION = "0.47.0"


def _json(data):
    return json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _digest(data):
    return hashlib.sha256(_json(data).encode()).hexdigest()


def _write(path, text):
    with atomic_output(path) as tmp:
        tmp.write_text(text)


def _archive(path, **arrays):
    import numpy as np

    with atomic_output(path) as tmp, tmp.open("wb") as stream:
        np.savez(stream, **arrays)


def _load(path):
    import torch

    params, step = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    if step != runtime.TRAIN_ITERATIONS or len(params) != 21:
        raise ValueError(f"Expected a final native 4DGS checkpoint: {path}")
    return params


def load_round(path):
    receipt = path.with_name("result.json")
    if path.parent.is_symlink() or any(
            p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1 for p in (path, receipt)):
        raise ValueError(f"Missing or unsafe ArtiFixer result: {path}")
    result = json.loads(receipt.read_text())
    if result["checkpoint_sha256"] != sha256(path):
        raise ValueError(f"Changed ArtiFixer checkpoint: {path}")
    params = _load(path)
    request = params[11]["artifixer"]
    if request.get("repair_surfaces"):
        improved = (0 < result["added_gaussians"] == sum(row["seeds"] for row in result["support"])
                    and result["mean_alpha_after"] > result["mean_alpha_before"])
    else:
        improved = result["generated_dc_entries"] > 0
    if request["format"] != FORMAT or result["request_sha256"] != _digest(request) or not improved:
        raise ValueError(f"Mismatched ArtiFixer receipt: {path}")
    return params, result


def _read_sweep(folder, digest, frame):
    import numpy as np
    from preprocess import feedback

    file = folder / f"sweep-{frame:04d}.npz"
    marker = file.with_suffix(".sha256")
    if not file.is_file() or not marker.is_file() or marker.read_text() != f"{digest} {frame} {sha256(file)}\n":
        raise ValueError(f"Changed ArtiFixer sweep: {file}")
    with np.load(file, allow_pickle=False) as data:
        sweep = feedback.Sweep(**data)
    if sweep.repaired is None or sweep.alpha.shape[1:] != feedback.SIZE[::-1]:
        raise ValueError(f"Incomplete ArtiFixer sweep: {file}")
    return sweep


def _base_endpoints(sweep, original, path, frame):
    # Later surface rounds can repair a prior addition, never cite it as real geometry.
    from preprocess import feedback

    endpoints = feedback.render_sweep(original, [path[0], path[-1]], frame)
    sweep.rgb[[0, -1]], sweep.alpha[[0, -1]], sweep.depth[[0, -1]] = endpoints


def _automatic_scale(scene, original, real, request, device, resume):
    from preprocess import metric_scale

    source = metric_scale.source(request["scene"], request["base_sha256"], request["frames"], real)
    cache = scene / "artifixer/camera-scale.json"
    cached = cache.is_file()
    if cached:
        report = json.loads(cache.read_text())
        if not isinstance(report, dict) or report.get("source") != source:
            raise ValueError(f"Different scene, checkpoint or metric model in {cache}")
        checksum = report.pop("sha256", None)
        if checksum != _digest(report):
            raise ValueError(f"Changed camera scale receipt: {cache}")
    else:
        if resume or cache.exists():
            raise ValueError(f"Missing or invalid camera scale receipt: {cache}")
        print(f"Estimating camera scale from original real views at frame {source['frame']}", flush=True)
        report = metric_scale.estimate(scene, original, request["frames"], real, source["frame"], device)
        report["source"] = source

    scale = report.get("meters_per_unit")
    if type(scale) is not float or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid meters per scene unit")
    left = request["left"]
    distance = math.dist(real[left]["position"], real[left + 1]["position"])
    baseline = distance * scale
    if distance < 1e-6 or not math.isfinite(baseline) or baseline <= 0:
        raise ValueError("Invalid fitted camera separation")
    if not cached:
        cache.parent.mkdir(exist_ok=True)
        _write(cache, _json(dict(report, sha256=_digest(report))))
    print(f"Estimated {scale:.6g} m/unit; cameras {left} and {left + 1}: {baseline:.6g} m", flush=True)
    return baseline, report


def _stage(scene, folder, scratch, params, original, real, path, request, digest, device):
    """Slide one triplet at a time. Spool only necessary 25-pose inputs, never a GPU scene."""
    import numpy as np
    from preprocess import feedback

    times, left = request["times"], request["left"]
    missing = {t for t in times if not (folder / f"sweep-{t:04d}.sha256").is_file()}
    if not missing:
        return set(times[1:-1]), {}
    renders = feedback.native_scenes(params, request["frames"], path, device)
    base = None if original is params else feedback.native_scenes(original, request["frames"], path, device)
    eligible, pending, staged = set(), {}, {}
    window = deque(maxlen=3)
    for t in times:
        if t in missing:
            rgb, alpha, depth = feedback.render_sweep(renders, path, t)
            photos = np.stack([feedback.photograph(scene, c, t, crop=True) for c in real[left:left + 2]])
            pending[t] = dict(rgb=rgb, alpha=alpha, depth=depth[feedback.KEPT], photos=photos)
            sweep = feedback.Sweep(rgb, alpha, depth, photos)
        else:
            sweep = _read_sweep(folder, digest, t)
        if base is not None:
            _base_endpoints(sweep, base, path, t)
        window.append(sweep)
        if len(window) < 3:
            continue
        if feedback.has_support(window, path, device, surfaces=request.get("repair_surfaces", False)):
            eligible.add(t - 1)
            for frame in range(t - 2, t + 1):
                if frame in pending:
                    file = scratch / f"native-{frame:04d}.npz"
                    _archive(file, **pending.pop(frame))
                    staged[frame] = file, sha256(file)
        pending.pop(t - 2, None)
    return eligible, staged


def _generate(staged, folder, path, request, digest):
    """One load across all windows. The only dense inputs in memory are the current pair."""
    import numpy as np
    from preprocess import feedback
    from preprocess.artifixer import ArtiFixer

    model = request.get("model", "1.3b")
    repair = ArtiFixer(path, request["baseline_m"], request["caption"], model=model)
    width = 2 if model == "14b" else 1
    todo = sorted(staged)
    for start in range(0, len(todo), width):
        chunk = todo[start:start + width]
        jobs, depths = [], []
        for t in chunk:
            file, checksum = staged[t]
            if sha256(file) != checksum:
                raise ValueError(f"Changed staged native render: {file}")
            with np.load(file, allow_pickle=False) as native:
                jobs.append((native["rgb"], native["alpha"], native["photos"], request["seed"] + t))
                depths.append(native["depth"])
        print(f"Repairing instants {chunk} with ArtiFixer {model}", flush=True)
        outputs = repair.batch(jobs)
        for t, (rgb, alpha, photos, _), depth, fixed in zip(chunk, jobs, depths, outputs, strict=True):
            if fixed.shape != rgb.shape or fixed.dtype != np.uint8:
                raise ValueError(f"Invalid ArtiFixer prediction for frame {t}")
            sweep = feedback.Sweep(rgb[feedback.KEPT], alpha[feedback.KEPT], depth, photos, fixed[feedback.PROBES])
            file = folder / f"sweep-{t:04d}.npz"
            _archive(file, **vars(sweep))
            _write(file.with_suffix(".sha256"), f"{digest} {t} {sha256(file)}\n")
            staged[t][0].unlink()


def _anchors(scene, real, t):
    import numpy as np
    from preprocess import feedback

    for c in real:
        yield feedback.Target(t, c, feedback.photograph(scene, c, t).astype(np.float32) / 255)


def _screen(scene, folder, original, real, path, request, digest, device, eligible, weights):
    from preprocess import feedback

    surfaces = request.get("repair_surfaces", False)
    if surfaces and eligible:
        render = feedback.native_scenes(original, request["frames"], real + path, device)

    @lru_cache(maxsize=3)
    def read(frame):
        sweep = _read_sweep(folder, digest, frame)
        if surfaces and request["round"] > 1:
            _base_endpoints(sweep, render, path, frame)
        return sweep

    support, seeds = [], []
    for j, t in enumerate(request["times"][1:-1]):
        if t not in eligible:
            total = weights[j].size
            stats = dict(frame=t, total=total, accepted=0, rejected=total, seeds=0,
                         skipped="no repairable geometry across neighboring poses and times")
            weights[j] = 0
        else:
            window = [read(i) for i in range(t - 1, t + 2)]
            if surfaces:
                masks, stats, additions = feedback.screen_surfaces(
                    window, path, t, device, _anchors(scene, real, t), render)
                seeds.extend(additions)
            else:
                masks, stats = feedback.screen(window, path, t, device)
            weights[j] = masks
        support.append(stats)
        print(f"ArtiFixer support: {stats}", flush=True)
    _archive(folder / "confidence.npz", weights=weights)
    _write(folder / "support.json", _json(support))
    if not any(row["accepted"] for row in support):
        raise RuntimeError(f"No verified ArtiFixer improvements; no checkpoint saved. See {folder / 'support.json'}")
    return support, seeds


def refine(args, device):
    import numpy as np
    import torch
    from preprocess import feedback

    if args.model == "1.3b" and not args.resume:
        raise ValueError("New rounds use 14b. Use --model 1.3b only to resume an existing 1.3B round.")
    if args.baseline_m is not None and (not math.isfinite(args.baseline_m) or args.baseline_m <= 0):
        raise ValueError("--baseline-m must be finite and positive")
    scene = args.source.resolve()
    expected = dict(video_format=1, video_policy=VIDEO_POLICY, virtual_supervision="real", views_per_gap=0,
                    output=str(scene))
    stage, base = resume_scene(scene, expected)
    if stage != "done":
        raise ValueError("Finish real-camera training before starting ArtiFixer")
    capture = json.loads((scene / "capture.json").read_text())
    frames = capture["frames"]
    if args.frame < 1 or args.frame + args.count >= frames:
        raise ValueError("Each repaired time needs a preceding and following real frame")
    scene_id = (scene / PREPARED).read_text().strip()
    base_sha = base.with_suffix(".sha256").read_text().split()[2]
    root = scene / "artifixer"
    folder = root / f"round-{args.round:04d}"
    manifest = folder / "request.json"
    if args.resume:
        if not manifest.is_file():
            raise ValueError(f"Missing ArtiFixer request: {manifest}")
        if args.baseline_m is None and (args.model == "1.3b" or "metric_scale" not in json.loads(manifest.read_text())):
            raise ValueError("Resume this measured round with the original --baseline-m")
    elif folder.exists():
        raise ValueError(f"{folder} exists; use --resume for the identical request or select the next --round")

    # The fitted rig and metric evidence always come from training, even after a surface round.
    trained = _load(base)
    state = trained[11]["sparsecam4d"]
    if state["scene"] != scene_id:
        raise ValueError("Wrong real-only checkpoint for this prepared scene")
    if args.round == 1:
        params = trained
        parent_sha = base_sha
    else:
        params, prior = load_round(root / f"round-{args.round - 1:04d}" / "scene.pth")
        previous = params[11]["artifixer"]
        if (previous["scene"] != scene_id or previous["base_sha256"] != base_sha
                or previous["round"] != args.round - 1):
            raise ValueError("ArtiFixer predecessor does not belong to this scene and base checkpoint")
        parent_sha = prior["checkpoint_sha256"]
    real, path = feedback.camera_rig(scene, capture, state["poses"], args.left)
    times = list(range(args.frame - 1, args.frame + args.count + 1))
    request = dict(format=FORMAT, scene=scene_id, base_sha256=base_sha, parent_sha256=parent_sha, round=args.round,
                   frames=frames, times=times, left=args.left, cameras=path, probes=list(feedback.PROBES),
                   baseline_m=args.baseline_m, caption=args.caption, seed=42 + (args.round - 1) * frames,
                   source=ARTIFIXER_CODE, checkpoint=ARTIFIXER_REVISION, wan21=WAN21_REVISION)
    # The original 1.3B request must remain byte-identical for existing receipts.
    if args.model in (None, "14b"):
        request.update(model="14b", wan21=WAN21_14B_REVISION, wan21_repo=WAN21_14B_REPO,
                       weights=ARTIFIXER_14B_CHECKPOINT.path.name, weights_sha256=ARTIFIXER_14B_CHECKPOINT.sha256,
                       quantization=dict(type="nf4", blocksize=64, double_quant=False, bitsandbytes=BNB_VERSION))
    if args.repair_surfaces:
        request["repair_surfaces"] = True
    if args.baseline_m is None:
        try:
            request["baseline_m"], request["metric_scale"] = _automatic_scale(
                scene, trained, real, request, device, args.resume)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise ValueError(f"Automatic ArtiFixer scale failed: {error}. Restore the matching calibration for "
                             "resume, or supply the measured --baseline-m for a new round.") from error
    output = folder / "scene.pth"
    receipt = folder / "result.json"
    text = _json(request)
    digest = hashlib.sha256(text.encode()).hexdigest()
    if args.resume:
        if manifest.read_text() != text:
            raise ValueError("Missing or different ArtiFixer request; resume with the same scene and options")
        if receipt.exists():
            _, result = load_round(output)
            if result["request_sha256"] != digest:
                raise ValueError("ArtiFixer result belongs to another request")
            print(f"Already refined: {output}")
            return
    else:
        folder.mkdir(parents=True)
        _write(manifest, text)

    original = trained if args.repair_surfaces else params
    with TemporaryDirectory(dir=folder, prefix=".native-") as tmp:
        scratch = Path(tmp)
        eligible, staged = _stage(scene, folder, scratch, params, original, real, path, request, digest, device)
        if staged:
            # No resident native replicas during 14B, or diffusion replicas during fitting.
            feedback.release_models()
            _generate(staged, folder, path, request, digest)
            feedback.release_models()

        weights = np.memmap(scratch / "confidence", mode="w+", dtype=np.float32,
                            shape=(args.count, len(feedback.PROBES), *feedback.SIZE[::-1]))
        support, seeds = _screen(scene, folder, original, real, path, request, digest, device, eligible, weights)

        def targets():
            for t, mask in zip(times[1:-1], weights, strict=True):
                if mask.any():
                    sweep = _read_sweep(folder, digest, t)
                    yield from sweep.targets(t, path, mask, surfaces=args.repair_surfaces)

        anchors = feedback.TargetBatch(len(times) * len(real), lambda: (s for t in times for s in _anchors(scene, real, t)))
        repairs = feedback.TargetBatch(args.count * len(feedback.PROBES), targets)
        workers = feedback.devices(device)
        render = feedback.NativeScene(params, frames, real + path, workers[0])
        if args.repair_surfaces:
            saved = feedback.append_surfaces(params, render.model, seeds)
        else:
            peer = feedback.NativeScene(params, frames, real + path, workers[1]) if len(workers) == 2 else None
            dc = render.model._features_dc
            result = feedback.fit(render, dc, anchors, repairs, peer=peer)
            saved = list(params)
            saved[2] = dc.detach().to("cpu", copy=True)
            detail = f"{result['generated_dc_entries']} DC entries"

        # Keep the native tuple but never pass stale Adam/sampler state off as recovery data.
        saved[11] = dict(artifixer=json.loads(text), poses=state["poses"])
        with atomic_output(output) as candidate:
            save_checkpoint(candidate, tuple(saved), runtime.TRAIN_ITERATIONS)
            loaded = _load(candidate)
            if loaded[11]["artifixer"] != saved[11]["artifixer"] or not torch.equal(loaded[2], saved[2]):
                raise RuntimeError(f"Could not verify the refined scene: {output}")
            if args.repair_surfaces:
                restored = feedback.NativeScene(loaded, frames, real + path, workers[-1])
                result = feedback.verify_surfaces(render, restored, anchors, repairs)
                result["added_gaussians"] = len(seeds)
                detail = (f"{len(seeds)} new Gaussians, mean verified opacity "
                          f"{result['mean_alpha_before']:.3f} -> {result['mean_alpha_after']:.3f}")
    result.update(checkpoint_sha256=sha256(output), request_sha256=digest, support=support)
    _write(receipt, _json(result))
    print(f"Refined scene: {output} ({detail})")


def render_only(args, device):
    from PIL import Image
    from preprocess import feedback

    params, _ = load_round(args.source)
    request = params[11]["artifixer"]
    path = request["cameras"]
    render = feedback.native_scenes(params, request["frames"], path, device)
    images = feedback.render_sweep(render, path, args.frame, rgb_only=True)
    args.render_to.mkdir(parents=True)
    for i, rgb in enumerate(images):
        Image.fromarray(rgb).save(args.render_to / f"{i:02d}.png")
    print(f"Native frame {args.frame} sweep: {args.render_to}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Completed real scene directory; for --render-to, a round's scene.pth")
    parser.add_argument("--frame", type=int, required=True, help="Zero-based starting frame in the recording")
    parser.add_argument("--count", type=int, default=1, help="Consecutive interior instants to stream (default: 1)")
    parser.add_argument("--left", type=int, help="Zero-based left camera index in the sorted recording list")
    parser.add_argument("--baseline-m", type=float,
                        help="Measured optical-center separation in meters; omit for automatic MoGe-2 scale on 14b")
    parser.add_argument("--caption", help="Short factual description of the scene")
    parser.add_argument("--model", choices=("14b", "1.3b"),
                        help="ArtiFixer Wan2.1: parallel four-bit 14b (default); 1.3b for legacy --resume only")
    parser.add_argument("--repair-surfaces", action="store_true",
                        help="Add time-local Gaussians for verified gaps instead of changing existing colors")
    parser.add_argument("--round", type=int, default=1, help="1 starts from the real model; N uses round N-1")
    parser.add_argument("--resume", action="store_true", help="Reuse verified sweeps of this exact request")
    parser.add_argument("--render-to", type=Path, help="Only render the refined scene to a fresh PNG directory")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.source.is_symlink() or args.frame < 0:
        parser.error("Use an unlinked source and a nonnegative frame index")
    if args.render_to is not None:
        if (not args.source.is_file() or args.render_to.exists() or args.render_to.is_symlink()
                or args.resume or args.repair_surfaces or args.count != 1 or args.round != 1
                or any(x is not None for x in (args.left, args.baseline_m, args.caption, args.model))):
            parser.error("Use scene.pth --frame N --render-to NEW_DIRECTORY without feedback options")
    elif (gpu_profile() != "dual-t4" or not (args.source / "capture.json").is_file()
          or args.left is None or args.left < 0 or args.round < 1 or args.count < 1
          or not args.caption or not args.caption.strip()):
        parser.error("Use SPARSECAM4D_GPU_PROFILE=dual-t4, a real scene, --left, --caption, --count >=1 and --round >=1")
    if args.render_to is None:
        if args.model == "1.3b" and not args.resume:
            parser.error("New rounds use 14b. Use --model 1.3b only to resume an existing 1.3B round.")
        if args.model == "1.3b" and args.baseline_m is None:
            parser.error("Resume a 1.3B round with the original --baseline-m")
        if args.baseline_m is not None and (not math.isfinite(args.baseline_m) or args.baseline_m <= 0):
            parser.error("--baseline-m must be finite and positive")
        args.model = args.model or "14b"
    if not args.worker:
        runtime.ensure_python(False, module="scripts.artifixer")
        runtime.prepare_runtime(training_only=True, artifixer=args.render_to is None)
        if args.model == "14b":
            runtime.command(runtime.UV, "pip", "install", "--python", sys.executable,
                            "--no-deps", f"bitsandbytes=={BNB_VERSION}")
        runtime.command(sys.executable, "-m", "scripts.artifixer", *sys.argv[1:], "--worker")
        return

    runtime.preflight_cuda()
    if args.render_to is not None:
        render_only(args, "cuda:0")
    else:
        with ExitStack() as stack:
            lock_scene(stack, args.source)
            refine(args, "cuda:0")


if __name__ == "__main__":
    main()
