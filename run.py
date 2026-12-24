"""Train one 4DGS scene from synchronized fixed cameras.

New dual-t4 scenes generate views with ArtiFixer 14B NF4 before training
(noncommercial R&D only). Set SPARSECAM4D_VIRTUAL_SUPERVISION=real for
real-only training, the default on a single GPU.
"""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
from itertools import islice, zip_longest
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from download_models import VGGT_REVISION, WEIGHTS, artifixer_assets
from preprocess.runtime import (CAPTURE_SIZE, ROOT, RUNTIME, TRAIN_ITERATIONS, check_capture_size,
                                ensure_python, prepare_runtime)
from utils.checkpoints import (EXTRACTED, GENERATED, PREPARED, PROJECTED, checkpoint_path,
                               finish_stage, latest_checkpoint, sha256, stage_digest)
from utils.video_options import ARTIFIXER, VIDEO_POLICY, gpu_profile, production_options, training_options


VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}


def video_files(directory):
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_TYPES)


def scene_directories(directory):
    children = sorted(p for p in directory.iterdir() if p.is_dir() and not p.name.startswith("."))
    if video_files(directory):
        if any(video_files(child) for child in children):
            raise ValueError(f"Mixed videos and scene folders in {directory}; use one layout at a time")
        return [directory]
    if not children:
        raise ValueError(f"No videos or scene folders in {directory}")
    for child in children:
        if child.is_symlink():
            raise ValueError(f"Use a real scene directory, not a symlink: {child}")
    return children


def discover(directory):
    if not directory.is_dir():
        raise ValueError(f"Not a video directory: {directory}")
    videos = video_files(directory)
    if not 3 <= len(videos) <= 6:
        raise ValueError(f"Expected 3-6 overlapping camera videos in {directory}, found {len(videos)}")
    if len({(p.stat().st_dev, p.stat().st_ino) for p in videos}) != len(videos):
        raise ValueError("Each camera must be a different recording, not a link to the same file")
    return videos


def decode(videos, limit, destination=None):
    """Decode in lockstep; never duplicate, drop or silently truncate frames."""
    import av
    from PIL import Image, ImageOps

    print(f"Checking {videos[0].parent}", flush=True)
    for i, video in enumerate(videos):
        print(f"cam{i:02d}: {video.name}")
    with ExitStack() as stack:
        files = [stack.enter_context(av.open(str(p), mode="r")) for p in videos]
        streams = []
        for video, container in zip(videos, files):
            if len(container.streams.video) != 1:
                raise ValueError(f"{video}: expected one video stream")
            stream = container.streams.video[0]
            if stream.sample_aspect_ratio not in (None, 1):
                raise ValueError(f"{video}: convert to square pixels before training")
            if not stream.average_rate or stream.average_rate <= 0:
                raise ValueError(f"{video}: no valid frame rate")
            streams.append(stream)
        rate = streams[0].average_rate
        if any(s.average_rate != rate for s in streams):
            raise ValueError(f"Frame rates differ: {[str(s.average_rate) for s in streams]}")

        count = 0
        size = None
        start = None
        frames = zip_longest(*(f.decode(video=0) for f in files))
        for t, group in enumerate(islice(frames, limit)):
            for i, frame in enumerate(group):
                if frame is None:
                    raise ValueError(f"{videos[i]} ended early at frame {t}; recording lengths differ")
                if frame.is_corrupt or frame.pts is None or frame.rotation % 90:
                    raise ValueError(f"{videos[i]}: corrupt, untimed or unsupported rotation at frame {t}")
                pts = frame.pts * frame.time_base
                if start is None:
                    start = pts
                # Allow container timestamp quantization, never a missing frame.
                tolerance = min(0.1 / rate, max(0.0001, float(frame.time_base)))
                if abs(pts - start - t / rate) > tolerance:
                    raise ValueError(f"{videos[i]}: timestamp mismatch at frame {t}; "
                                     "use synchronized constant-frame-rate recordings")
                image = frame.to_image()
                if frame.rotation:
                    image = image.rotate(frame.rotation, expand=True)
                if size is None:
                    size = image.size
                if image.size != size:
                    raise ValueError(f"{videos[i]}: expected {size}, got {image.size} at frame {t}")
                if destination is not None:
                    fitted = ImageOps.contain(image, CAPTURE_SIZE, Image.Resampling.LANCZOS)
                    fitted.save(destination / f"cam{i:02d}_{t:04d}.png")
            count += 1

        if count < 2 or (limit is not None and count != limit):
            raise ValueError(f"Need {limit or 'at least 2'} frames per camera, decoded {count}")
        for video, stream in zip(videos, streams):
            if limit is None and stream.frames and stream.frames != count:
                raise ValueError(f"{video}: expected {stream.frames} frames, decoded {count}")
    print(f"{len(videos)} cameras, {count} frames each, {float(rate):g} fps, {size[0]}x{size[1]}", flush=True)
    return {"videos": [str(p) for p in videos], "frames": count, "fps": str(rate), "size": size}


def lock_scene(stack, scene):
    if (scene / "capture.json").is_symlink():
        raise ValueError(f"Refusing linked capture manifest: {scene}")
    handle = stack.enter_context((scene / "capture.json").open("rb"))
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise ValueError(f"Another launcher is using {scene}") from error


def resume_scene(output, expected, *, caption=None, baseline_m=None):
    """Validate before running any subprocess or changing an existing scene."""
    for path in output.rglob("*"):
        if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
            raise ValueError(f"Refusing linked files in a resumed scene: {path}")
    capture = json.loads((output / "capture.json").read_text())
    check_capture_size(capture, output)
    if capture.get("smoke"):
        raise ValueError("Smoke outputs cannot be resumed or converted into training; choose a fresh --output")
    if "evaluation" in capture:
        raise ValueError("Evaluation outputs cannot be resumed or converted into training; choose a fresh --output")
    production_options(capture, caption=caption, baseline_m=baseline_m)
    if any(capture.get(k) != value for k, value in expected.items()):
        raise ValueError(f"Recordings, paths or settings changed for {output}; use a fresh --output path")
    model = output / "model"
    stages = [(PREPARED, "train")]
    if capture["virtual_supervision"] == ARTIFIXER:
        stages.extend([(GENERATED, "finish"), (PROJECTED, "generate")])
    else:
        stages.append((PROJECTED, "finish"))
    stages.append((EXTRACTED, "project"))
    for marker, next_stage in stages:
        if not (output / marker).is_file():
            continue
        if marker != PREPARED and model.exists():
            raise ValueError(f"Missing prepared scene record in {output}; will not overwrite training data")
        digest = stage_digest(output, marker)
        if (output / marker).read_text().strip() != digest:
            raise ValueError(f"Changed or corrupt scene files in {output} ({marker}); use a fresh --output path")
        if marker != PREPARED:
            return next_stage, None
        checkpoint = latest_checkpoint(model, digest)
        if checkpoint == checkpoint_path(model, TRAIN_ITERATIONS):
            print(f"Already trained: {checkpoint}", flush=True)
            return "done", checkpoint
        return next_stage, checkpoint
    raise ValueError(f"Not a resumable SparseCam4D video scene: {output}")


@contextmanager
def _prefetch_artifixer():
    # The standalone downloader needs neither site packages nor a CUDA context.
    command = [sys.executable, "-S", "download_models.py", "--artifixer", "14b"]
    with subprocess.Popen(command, cwd=ROOT) as download:
        try:
            yield
            if download.wait():
                raise RuntimeError("ArtiFixer prefetch failed; real checkpoints are intact. "
                                   "Retry python3 download_models.py --artifixer 14b")
        finally:
            if download.poll() is None:
                download.terminate()


def run(args):
    directory = args.videos.resolve()
    for cache in (RUNTIME, WEIGHTS):
        if cache == directory or directory in cache.parents or cache in directory.parents:
            raise ValueError(f"Keep recordings separate from the runtime and models at {cache}")
    if args.batch:
        parent = (args.output or ROOT / "output").resolve()
        targets = [(folder, parent / folder.name) for folder in scene_directories(directory)]
    else:
        output = args.output or ROOT / "output" / directory.name
        if output.is_symlink() and not args.check_input:
            raise ValueError(f"Refusing linked output: {output}")
        output = output.resolve()
        parent = output.parent
        targets = [(directory, output)]

    scenes = []
    for folder, output in targets:
        if not args.check_input:
            if directory == output or directory in output.parents or output in directory.parents:
                raise ValueError("Use a separate output directory outside the recordings")
            if output.is_symlink() or (output.exists() and not args.resume):
                raise ValueError(f"{output} already exists; choose a fresh --output path")
            if output.exists() and not (output / "capture.json").is_file():
                raise ValueError(f"Not a resumable SparseCam4D video scene: {output}")
            for cache in (RUNTIME, WEIGHTS):
                if output == cache or cache in output.parents or output in cache.parents:
                    raise ValueError(f"Keep outputs separate from the runtime and models at {cache}")
            if "${" in str(output):
                raise ValueError("Choose an output path without OmegaConf interpolation syntax (${)")
        scenes.append((output, discover(folder)))

    if args.resume and not any(output.exists() for output, _ in scenes):
        raise ValueError("No scene to resume at this output path; omit --resume to start a fresh run")
    if not args.check_input:
        profile = gpu_profile()
        overrides = dict(caption=args.caption, baseline_m=args.baseline_m)
        geometry = production_options(**overrides)
        training_options()
        if args.prefetch_artifixer and profile != "dual-t4":
            raise ValueError("--prefetch-artifixer requires SPARSECAM4D_GPU_PROFILE=dual-t4")
    ensure_python(args.check_input)
    if args.check_input:
        for _, videos in scenes:
            decode(videos, args.frames)
        print("Timing checks passed. Confirm physical camera order and content sync yourself.")
        return

    # Validate all cameras before model downloads or GPU work, decoding each video only once.
    parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, TemporaryDirectory(dir=parent, prefix=".extract-") as tmp:
        staged = []
        mixed = set()
        for i, (output, videos) in enumerate(scenes):
            expected = dict(video_format=1, output=str(output), videos=[str(p) for p in videos],
                            sha256=[sha256(p) for p in videos], frame_limit=args.frames,
                            capture_size=list(CAPTURE_SIZE), vggt_revision=VGGT_REVISION)
            if args.resume and output.exists():
                lock_scene(stack, output)
                stage, checkpoint = resume_scene(output, expected, **overrides)
                if stage != "done":
                    if json.loads((output / "capture.json").read_text())["virtual_supervision"] == ARTIFIXER:
                        mixed.add(output)
                    staged.append((output, None, stage, checkpoint))
                continue
            if geometry["trajectory"] == "arc150" and len(videos) != 4:
                raise ValueError("arc150 requires exactly four ordered input videos; select the four explicitly")
            scene = Path(tmp) / str(i)
            (scene / "images").mkdir(parents=True)
            manifest = decode(videos, args.frames, scene / "images")
            manifest.update(expected)
            manifest.update(geometry)
            manifest["video_policy"] = VIDEO_POLICY
            manifest["gpu_profile"] = profile
            if manifest["virtual_supervision"] == ARTIFIXER:
                mixed.add(output)
            (scene / "capture.json").write_text(json.dumps(manifest, indent=2))
            finish_stage(scene, EXTRACTED)
            lock_scene(stack, scene)
            staged.append((output, scene, "project", None))

        if not staged:
            return
        project = [out for out, _, stage, _ in staged if out in mixed and stage == "project"]
        generate = [out for out, _, stage, _ in staged if out in mixed and stage in ("project", "generate")]
        prefetch = args.prefetch_artifixer and not mixed
        if project or prefetch:
            artifixer_assets()  # Reject incompatible private caches before GPU work.
        training_only = all(stage != "project" for _, _, stage, _ in staged)
        if generate:
            prepare_runtime(training_only=training_only, artifixer=True)
        else:
            prepare_runtime(training_only=training_only)
        # Publish all validated extractions before the first long-running scene.
        for output, scene, _, _ in staged:
            if scene is not None:
                scene.rename(output)
        # Share one set of replicas across all pending scenes, never with the optimizer.
        for phase, pending in (("project", project), ("generate", generate)):
            if pending:
                subprocess.run([sys.executable, "-m", "preprocess.novel_views", phase, *pending],
                               cwd=ROOT, check=True)
        for i, (output, _, stage, checkpoint) in enumerate(staged, 1):
            if output in mixed and stage != "train":
                stage = "finish"
            print(f"[{i}/{len(staged)}] {output}: starting {stage}", flush=True)
            if i == 1 and prefetch:
                train_scene(output, stage, checkpoint, prefetch_stack=stack)
            else:
                train_scene(output, stage, checkpoint)


def train_scene(output, start="project", checkpoint=None, *, prefetch_stack=None):
    # Finish transforms in a separate process before starting the optimizer.
    if start != "train":
        subprocess.run([sys.executable, "-m", "preprocess.views", start, output], cwd=ROOT, check=True)
    command = [sys.executable, "train.py", "--config", output / "train.yaml"]
    if checkpoint is not None:
        print(f"Resuming from {checkpoint}", flush=True)
        command.extend(["--start_checkpoint", checkpoint])
    if prefetch_stack is not None:
        prefetch_stack.enter_context(_prefetch_artifixer())
    subprocess.run(command, cwd=ROOT, check=True)
    model = output / "model"
    final = checkpoint_path(model, TRAIN_ITERATIONS)
    if not final.is_file() or latest_checkpoint(model, (output / PREPARED).read_text().strip()) != final:
        raise RuntimeError(f"Training exited without the final checkpoint: {final}")
    print(f"Trained 4DGS: {final}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, help="Directory of 3-6 synchronized videos in filename order")
    parser.add_argument("--batch", action="store_true", help="Accept one scene or a parent of scene folders")
    parser.add_argument("--output", type=Path, help="New scene directory, or results parent with --batch "
                        "(default: output/<video directory> per scene)")
    parser.add_argument("--check-input", action="store_true", help="CPU-only decode and timing check; no scene or models")
    parser.add_argument("--caption", help="Factual ArtiFixer caption for the scene or batch (dual-T4 default: neutral)")
    parser.add_argument("--baseline-m", type=float,
                        help="Measured distance in meters between cameras 0 and 1; omit for automatic scale")
    parser.add_argument("--prefetch-artifixer", action="store_true",
                        help="Prefetch 14B repair assets during real-only dual-T4 training; unnecessary for mixed runs")
    parser.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed stages and resume the latest valid checkpoint")
    parser.add_argument("--frames", type=int, help="Use this many frames from the start (default: all)")
    parser.add_argument("--views-per-gap", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_input and args.resume:
        parser.error("--check-input and --resume are mutually exclusive")
    if args.check_input and args.prefetch_artifixer:
        parser.error("--check-input cannot download ArtiFixer assets")
    if args.smoke or args.views_per_gap is not None:
        parser.error("--smoke and --views-per-gap belonged to retired virtual preprocessing. "
                     "Use python3 -m scripts.pp02_real for a bounded real-camera check.")
    if args.frames is not None and args.frames < 2:
        parser.error("--frames must be at least 2")
    try:
        run(args)
    except subprocess.CalledProcessError as error:
        if error.returncode == -9:
            sys.exit(f"SparseCam4D process killed: {error}. Check host/container memory limits and OOM logs; "
                     "free host RAM before retrying with --resume.")
        sys.exit(f"SparseCam4D stopped: {error}")
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"SparseCam4D stopped: {error}")


if __name__ == "__main__":
    main()
