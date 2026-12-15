"""One-command fixed-rig video input for SparseCam4D."""
import argparse
from contextlib import ExitStack
from itertools import islice, zip_longest
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from preprocess.runtime import MODEL_SIZE, PRESETS, ROOT, RUNTIME, TRAIN_ITERATIONS, ensure_python, prepare_runtime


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
                    fitted = ImageOps.contain(image, MODEL_SIZE, Image.Resampling.LANCZOS)
                    fitted.save(destination / f"cam{i:02d}_{t:04d}.png")
            count += 1

        if count < 2 or (limit is not None and count != limit):
            raise ValueError(f"Need {limit or 'at least 2'} frames per camera, decoded {count}")
        for video, stream in zip(videos, streams):
            if limit is None and stream.frames and stream.frames != count:
                raise ValueError(f"{video}: expected {stream.frames} frames, decoded {count}")
    print(f"{len(videos)} cameras, {count} frames each, {float(rate):g} fps, {size[0]}x{size[1]}", flush=True)
    return {"videos": [str(p) for p in videos], "frames": count, "fps": str(rate), "size": size}


def run(args):
    directory = args.videos.resolve()
    if RUNTIME == directory or directory in RUNTIME.parents or RUNTIME in directory.parents:
        raise ValueError(f"Keep recordings separate from the runtime at {RUNTIME}")
    if args.batch:
        parent = (args.output or ROOT / "output").resolve()
        targets = [(folder, parent / folder.name) for folder in scene_directories(directory)]
    else:
        output = (args.output or ROOT / "output" / directory.name).resolve()
        parent = output.parent
        targets = [(directory, output)]

    scenes = []
    for folder, output in targets:
        if not args.check_input:
            if directory == output or directory in output.parents or output in directory.parents:
                raise ValueError("Use a separate output directory outside the recordings")
            if output.exists() or output.is_symlink():
                raise ValueError(f"{output} already exists; choose a fresh --output path")
            if output == RUNTIME or RUNTIME in output.parents:
                raise ValueError(f"Keep outputs separate from the runtime at {RUNTIME}")
            if "${" in str(output):
                raise ValueError("Choose an output path without OmegaConf interpolation syntax (${)")
        scenes.append((output, discover(folder)))

    ensure_python(args.check_input)
    if args.check_input:
        for _, videos in scenes:
            decode(videos, args.frames)
        print("Timing checks passed. Confirm physical camera order and content sync yourself.")
        return

    # Validate all cameras before model downloads or GPU work, decoding each video only once.
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix=".extract-") as tmp:
        staged = []
        for i, (output, videos) in enumerate(scenes):
            images = Path(tmp) / str(i)
            images.mkdir()
            manifest = decode(videos, args.frames, images)
            manifest.update(views_per_gap=args.views_per_gap, preset=args.preset, steps=args.steps)
            staged.append((output, images, manifest))

        if args.preset == "turbo":
            print("Experimental: FrameCrafter + LightX2V. Check generated views for geometry changes.", flush=True)
        else:
            print(f"FrameCrafter only ({args.preset}, {args.steps} steps); LightX2V disabled.", flush=True)
        prepare_runtime(lightx2v=args.preset == "turbo")
        for i, (output, images, manifest) in enumerate(staged, 1):
            calls = (len(manifest["videos"]) - 1) * args.views_per_gap * manifest["frames"]
            print(f"[{i}/{len(staged)}] {output}: generating {calls} novel images "
                  f"({args.steps} denoising steps each).", flush=True)
            output.mkdir()
            images.rename(output / "images")
            (output / "capture.json").write_text(json.dumps(manifest, indent=2))
            train_scene(output)


def train_scene(output):
    # Independent CUDA processes release all model allocations between stages.
    for stage in ("calibrate", "generate"):
        subprocess.run([sys.executable, "-m", "preprocess.framecrafter", stage, output],
                       cwd=ROOT, check=True)
    subprocess.run([sys.executable, "train.py", "--config", output / "train.yaml"],
                   cwd=ROOT, check=True)
    checkpoint = output / "model" / f"chkpnt{TRAIN_ITERATIONS}.pth"
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise RuntimeError(f"Training exited without the final checkpoint: {checkpoint}")
    print(f"Trained 4DGS: {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, help="Directory of 3-6 synchronized videos in filename order")
    parser.add_argument("--batch", action="store_true", help="Accept one scene or a parent of scene folders")
    parser.add_argument("--output", type=Path, help="New scene directory, or results parent with --batch "
                        "(default: output/<video directory> per scene)")
    parser.add_argument("--check-input", action="store_true", help="CPU-only decode and timing check; no scene or models")
    parser.add_argument("--frames", type=int, help="Use this many frames from the start (default: all)")
    parser.add_argument("--views-per-gap", type=int, default=1, help="Virtual cameras between adjacent cameras")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--preset", choices=PRESETS,
                          help="Experimental FrameCrafter + LightX2V (turbo, default, 4 steps), "
                               "or FrameCrafter alone (balanced: 10, quality: 50)")
    sampling.add_argument("--steps", type=int, help="Custom FrameCrafter steps per target, without LightX2V")
    args = parser.parse_args()
    if args.steps is None:
        args.preset = args.preset or "turbo"
        args.steps = PRESETS[args.preset]
    else:
        args.preset = "custom"
    if args.frames is not None and args.frames < 2:
        parser.error("--frames must be at least 2")
    if args.views_per_gap < 1 or args.steps < 1:
        parser.error("--views-per-gap and --steps must be positive")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"SparseCam4D stopped: {error}")


if __name__ == "__main__":
    main()
