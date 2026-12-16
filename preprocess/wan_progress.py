"""In-place recovery within the two enhanced Wan stages on dual T4."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

import torch

from utils.checkpoints import PROJECTED, atomic_output, sha256, stage_digest
from utils.video_options import ENHANCED, geometry_options


def generation_progress(scene, stage, cameras, frames, refine):
    if os.getenv("SPARSECAM4D_GPU_PROFILE") != "dual-t4":
        return None
    marker = scene / stage
    if not marker.exists():
        print(f"No {marker}; disabling partial Wan recovery", file=sys.stderr)
        return None
    if not marker.is_file() or marker.is_symlink() or marker.stat().st_size != 65:
        raise ValueError(f"Invalid Wan input stage: {marker}")
    capture = json.loads((scene / "capture.json").read_text())
    if geometry_options(capture, preparing=True)["virtual_supervision"] != ENHANCED or capture["frames"] != frames:
        raise ValueError(f"Expected a matching enhanced capture in {scene}")
    digest = stage_digest(scene, stage)
    if marker.read_bytes() != f"{digest}\n".encode():
        raise ValueError(f"Changed or corrupt Wan input stage: {marker}")
    order = [(c["id"], c["is_true_image"], c["file_path"], c["width"], c["height"]) for c in cameras]
    policy = ["dual-t4-v1", stage, digest, frames, order, str(refine.generator.device)]
    return _Progress(scene, stage, hashlib.sha256(json.dumps(policy).encode()), refine.generator)


class _Progress:
    # Fixed-size binary receipt: SHA-256, two counters, raw generator bytes.
    # Neither paths nor tensor sizes are read from disk.
    COUNTS = struct.Struct("<QQ")

    def __init__(self, scene, stage, base, generator):
        self.scene = scene
        self.folder = scene / "preprocess" / "wan-progress"
        self.folder.mkdir(exist_ok=True)
        self.phase = "temporal" if stage == PROJECTED else "spatial"
        self.base = base
        self.generator = generator
        self.index = 0

    def temporal(self, cam, start, stop, first, end):
        name = Path(cam["file_path"]).name
        paths = (self.scene / f"preprocess/time_{t:04d}/temporal" / name for t in range(first, end))
        return self._reuse((cam["id"], start, stop, first, end), paths) is not None

    def spatial(self, t, targets):
        folder = self.scene / f"preprocess/time_{t:04d}"
        paths = (path for cam in targets for path in
                 (folder / cam["file_path"], folder / "spatial" / Path(cam["file_path"]).name))
        return self._reuse(t, paths)

    def _checksum(self, payload):
        digest = self.job.copy()
        digest.update(payload)
        for path in self.paths:
            digest.update(bytes.fromhex(sha256(path)))
        return digest.digest()

    def _reuse(self, key, paths):
        self.paths = tuple(paths)
        self.receipt = self.folder / f"{self.phase}-{self.index:06d}.bin"
        for path in (*self.paths, self.receipt):
            if (not path.is_relative_to(self.scene) or path.resolve() != path
                    or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1))):
                raise ValueError(f"Unsafe Wan recovery path: {path}")
        state = self.generator.get_state().numpy().tobytes()
        self.job = self.base.copy()
        self.job.update(json.dumps([self.index, key]).encode())
        self.job.update(state)
        self.index += 1
        size = self.job.digest_size + self.COUNTS.size + len(state)
        if self.receipt.exists() and self.receipt.stat().st_size == size and all(p.is_file() for p in self.paths):
            data = self.receipt.read_bytes()
            payload = data[self.job.digest_size:]
            if data[:self.job.digest_size] == self._checksum(payload):
                raw = bytearray(payload[self.COUNTS.size:])
                self.generator.set_state(torch.frombuffer(raw, dtype=torch.uint8))
                return self.COUNTS.unpack_from(payload)
        if self.receipt.exists() or any(p.exists() for p in self.paths):
            print(f"Regenerating incomplete, corrupt or mismatched Wan {self.phase} job {key}", file=sys.stderr)
        return None

    def save(self, proposals=0, supported=0):
        payload = self.COUNTS.pack(proposals, supported) + self.generator.get_state().numpy().tobytes()
        with atomic_output(self.receipt) as tmp:
            tmp.write_bytes(self._checksum(payload) + payload)
