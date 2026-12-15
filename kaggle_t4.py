"""Kaggle Cookie Toy entry point, invoked under the managed checkout lock by launch.sh --kaggle."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from download_models import ASSETS, TORCH_HOME
from preprocess.runtime import CAPTURE_SIZE, ENV, ROOT, UV, command, require_capture_size
from utils.checkpoints import EXTRACTED, MILESTONES, PREPARED


KAGGLE = Path("/kaggle")
SCENE = "cookie_03_toy"
GB = 10**9


def check_memory():
    available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    # /proc can report the host's memory rather than the notebook's cgroup limit.
    for limit in (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        if limit.is_file():
            value = limit.read_text().strip()
            if value != "max":
                available = min(available, int(value))
            break
    print(f"Kaggle host memory: {available / 2**30:.1f} GiB available (capped at container limit)", flush=True)
    if available < 12 * 2**30:
        raise RuntimeError("Need at least 12 GiB host memory for this notebook. Free RAM or restart the session.")


def tree_size(directory, pattern="*"):
    return sum(p.stat().st_size for p in directory.rglob(pattern) if p.is_file() and not p.is_symlink())


def check_space(scratch, working, scene, restore):
    # Count existing outputs toward the saved version limit even if df reports a larger volume.
    source = restore or scene
    existing = tree_size(source)
    # Cookie Toy: 204 timestamps, 5 real RGBs, 4 RGBA projections, 4 refined RGBs.
    # An in-flight save occupies its milestone slot. Old rolling saves stay
    # on disk and cannot be credited toward any of the new milestones.
    pixels = 204 * CAPTURE_SIZE[0] * CAPTURE_SIZE[1]
    legacy = tree_size(source / "model", "*recovery-*")
    output_budget = pixels * (5 * 3 + 4 * 4 + 4 * 3) + len(MILESTONES) * 2 * GB + GB + legacy
    output_need = max(2 * GB, output_budget - existing) + (existing if restore else 0)
    output_free = min(shutil.disk_usage(working).free, 20 * GB - tree_size(working))
    if output_free < output_need:
        raise RuntimeError(f"Need about {output_need / GB:.1f} GB more at {working}, "
                           f"{output_free / GB:.1f} GB available within the 20 GB output budget.")

    training_only = (source / PREPARED).is_file()
    scratch_need = (2 if (ENV / ".native-build").is_file() else 16) * GB
    for asset in ASSETS:
        if training_only and TORCH_HOME not in asset.path.parents:
            continue
        path = asset.path if asset.path.exists() else asset.path.with_name(asset.path.name + ".part")
        scratch_need += max(0, asset.size - (path.stat().st_size if path.is_file() else 0))
    if scratch.stat().st_dev == working.stat().st_dev:
        scratch_need += output_need
    free = shutil.disk_usage(scratch).free
    if free < scratch_need:
        raise RuntimeError(f"Need about {scratch_need / GB:.1f} GB free on {scratch}'s volume, "
                           f"found {free / GB:.1f} GB. Models and builds must fit outside saved outputs.")
    print(f"Kaggle disk preflight: {free / GB:.1f} GB free on scratch volume, "
          f"{output_free / GB:.1f} GB available for saved outputs.", flush=True)


def prepare_scene(scratch, working, restore):
    scene = working / SCENE
    if scene.is_symlink():
        raise ValueError(f"Refusing linked output: {scene}")
    if restore:
        if scene.exists():
            raise ValueError(f"Refusing to replace {scene}. Omit --restore to resume in place.")
        if (not (restore / "capture.json").is_file() or not (restore / EXTRACTED).is_file()
                or restore.is_symlink() or any(p.is_symlink() for p in restore.rglob("*"))):
            raise ValueError("Point --restore at the complete, unlinked cookie_03_toy output directory.")
    if restore or scene.exists():
        source = restore or scene
        manifest = source / "capture.json"
        if manifest.is_symlink() or not manifest.is_file():
            raise ValueError(f"Missing or unsafe {manifest}. Save the old output and start a fresh Kaggle session.")
        capture = json.loads(manifest.read_text())
        require_capture_size(capture, source)
        if capture.get("output") != str(scene):
            raise ValueError(f"Expected a capture created at {scene}.")
    check_space(scratch, working, scene, restore)
    if restore:
        # Attached notebook outputs are read-only. Publish only a complete writable copy.
        with TemporaryDirectory(dir=working, prefix=".restore-") as tmp:
            staged = Path(tmp) / SCENE
            shutil.copytree(restore, staged, copy_function=shutil.copyfile)
            staged.chmod(0o755)
            for path in staged.rglob("*"):
                if path.is_dir():
                    path.chmod(0o755)
            staged.rename(scene)
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", type=Path, help="Complete scene directory from an attached notebook output")
    args = parser.parse_args()
    if ROOT != KAGGLE / "temp/sparsecam4d-t4":
        parser.error("Use bash launch.sh --kaggle from a Kaggle Notebook.")
    if args.restore and not args.restore.resolve().is_relative_to(KAGGLE / "input"):
        parser.error("--restore requires an attached scene under /kaggle/input.")
    check_memory()
    scene = prepare_scene(ROOT.parent, KAGGLE / "working", args.restore)
    # Use the notebook's pip only to bootstrap private uv; no apt or global environment changes.
    if not UV.is_file():
        command(sys.executable, "-m", "pip", "install", "--no-deps", "--no-cache-dir",
                "--target", UV.parents[1], "uv==0.8.22")
    resume = ["--resume"] if scene.exists() else []
    # Set this in the updated checkout, even when reusing an older standalone launcher.
    os.environ.setdefault("SPARSECAM4D_TRAIN_GPUS", "auto")
    print(f"{'Resuming' if resume else 'Starting'} {scene}", flush=True)
    os.execv(sys.executable, [sys.executable, "-S", str(ROOT / "run.py"), str(ROOT / "4DGS" / SCENE),
                              "--output", str(scene), *resume])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"SparseCam4D Kaggle stopped: {error}")
