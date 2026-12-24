"""Atomic files and integrity checks shared by the launcher and video trainer."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from utils.video_options import (ARTIFIXER, DIRECT, ENHANCED, VIDEO_POLICY, WAN_REFINEMENTS,
                                 appearance_path, direct_path, generated_path)


MILESTONES = (7_000, 15_000, 30_000)
EXTRACTED = "extracted.sha256"
PROJECTED = "projected.sha256"
GENERATED = "generated.sha256"
PREPARED = "prepared.sha256"
CALIBRATION = "calibration.json"
CONTROLS = "preprocess/controls.json"
SUPPORT = "generated/support.json"


@contextmanager
def atomic_output(path):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as file:
        tmp = Path(file.name)
    try:
        yield tmp
        with tmp.open("rb") as file:
            if not os.fstat(file.fileno()).st_size:
                raise ValueError(f"Refusing to publish empty file: {path}")
            os.fsync(file.fileno())
        tmp.replace(path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        tmp.unlink(missing_ok=True)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def rig_depth(scene, frame):
    return scene / f"preprocess/depth-{frame:04d}.npz"


def stage_digest(scene, stage):
    """Bind every mixed target to its real inputs without changing older real-scene digests."""
    if stage not in (EXTRACTED, PROJECTED, GENERATED, PREPARED):
        raise ValueError(f"Unknown video stage: {stage}")
    capture = scene / "capture.json"
    manifest = json.loads(capture.read_text())
    mixed = manifest.get("virtual_supervision") == ARTIFIXER
    if stage == GENERATED and not mixed:
        raise ValueError("Only ArtiFixer captures have a generated stage")
    appearance = manifest.get("wan_refinement") in WAN_REFINEMENTS.values()
    direct = manifest.get("virtual_supervision") == DIRECT
    paths = [capture]
    if stage != EXTRACTED and manifest.get("video_policy") == VIDEO_POLICY:
        paths.append(scene / CALIBRATION)
    if mixed and stage != EXTRACTED:
        count, frames = len(manifest["videos"]), range(manifest["frames"])
        paths.extend([scene / "vggt.ply", scene / "preprocess/time_0000/sfm_transforms.json", scene / CONTROLS])
        paths.extend(rig_depth(scene, t) for t in frames)
        paths.extend(scene / f"images/cam{i:02d}_{t:04d}.png" for i in range(count) for t in frames)
        if stage in (GENERATED, PREPARED):
            paths.append(scene / SUPPORT)
            for i in range(count, 2 * count - 1):
                for t in frames:
                    image = scene / generated_path(i, t)
                    paths.extend([image, image.with_suffix(".npy"), image.with_suffix(".sha256")])
        if stage == PREPARED:
            paths.extend([scene / "train.yaml", scene / "sfm_transforms_extend.json"])
    elif stage == PREPARED:
        transforms = scene / "sfm_transforms_extend.json"
        paths.extend([scene / "train.yaml", scene / "vggt.ply", transforms])
        records = json.loads(transforms.read_text())
        if not isinstance(records, list) or not records:
            raise ValueError(f"No prepared views in {transforms}")
        for record in records:
            if (not isinstance(record, dict) or not isinstance(record.get("file_path"), str)
                    or ((appearance or direct) and record.get("is_true_image") not in (0, 1))):
                raise ValueError(f"Invalid prepared view in {transforms}")
            paths.append(scene / record["file_path"])
            if appearance and not record["is_true_image"]:
                paths.append(appearance_path(scene / record["file_path"]))
            if direct and not record["is_true_image"]:
                paths.append(direct_path(scene / record["file_path"]))
    else:
        frames = range(manifest["frames"])
        paths.extend(scene / f"images/cam{i:02d}_{t:04d}.png"
                     for i in range(len(manifest["videos"])) for t in frames)
        if stage == PROJECTED:
            anchor = scene / "preprocess/time_0000/sfm_transforms.json"
            paths.extend([scene / "vggt.ply", anchor])
            if manifest.get("virtual_supervision") != "real":
                raise ValueError("Virtual preprocessing stages require the original checkout")
    digest = hashlib.sha256()
    for path in paths:
        if path.resolve() != path or not path.is_relative_to(scene) or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or unsafe prepared scene file: {path}")
        digest.update(bytes.fromhex(sha256(path)))
    if stage == PREPARED and manifest.get("virtual_supervision") == ENHANCED:
        digest.update(b"wan-enhanced:masked-motion-v1")
        digest.update(b":temporal-hint-agreement-v1")
    return digest.hexdigest()


def finish_stage(scene, stage):
    with atomic_output(scene / stage) as tmp:
        tmp.write_text(stage_digest(scene, stage) + "\n")


def checkpoint_path(model, step):
    prefix = "chkpnt" if step in MILESTONES else "recovery-"
    return model / f"{prefix}{step}.pth"


def save_checkpoint(path, parameters, step, scene_id=None):
    import torch

    if scene_id is not None and step not in MILESTONES:
        raise ValueError(f"Video checkpoints can only be saved at {MILESTONES}, got step {step}")
    with atomic_output(path) as tmp:
        torch.save((parameters, step), tmp)
        if scene_id is not None:
            # Check the serialized layout without materializing a second copy of the model.
            saved, iteration = torch.load(tmp, map_location="meta", mmap=True, weights_only=True)
            if iteration != step or saved[11]["sparsecam4d"]["scene"] != scene_id:
                raise ValueError(f"Invalid recovery payload for {path}")
            checksum = sha256(tmp)
    if scene_id is not None:
        with atomic_output(path.with_suffix(".sha256")) as tmp:
            tmp.write_text(f"{scene_id} {step} {checksum}\n")


def latest_checkpoint(model, scene_id):
    """Only accept complete files published by the trainer for this exact scene."""
    found = False
    # Earlier video runs also wrote rolling recovery files between milestones.
    legacy_steps = range(1_000, MILESTONES[-1], 1_000)
    for step in sorted(set(MILESTONES).union(legacy_steps), reverse=True):
        path = checkpoint_path(model, step)
        receipt = path.with_suffix(".sha256")
        if path.is_symlink() or receipt.is_symlink():
            raise ValueError(f"Refusing linked checkpoint or checksum: {path}")
        if not path.exists() and not receipt.exists():
            continue
        found = True
        if (path.is_file() and path.stat().st_size and receipt.is_file() and receipt.stat().st_size < 256
                and receipt.read_bytes() == f"{scene_id} {step} {sha256(path)}\n".encode()):
            return path
        print(f"Skipping incomplete, corrupt or mismatched checkpoint: {path}", file=sys.stderr)
    if found:
        raise ValueError(f"No valid recovery checkpoint in {model}; keep the files and use a fresh output path")
    return None
