from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

import run
from preprocess import views
from utils.checkpoints import PROJECTED, SPATIAL, TEMPORAL, finish_stage, stage_digest
from utils.video_options import ENHANCED, VIDEO_POLICY, WAN_REFINEMENTS


class Refiner:
    def __init__(self, interrupt=None):
        self.generator = torch.Generator().manual_seed(42)
        self.interrupt = interrupt
        self.calls = 0

    def __call__(self, video, observed, *, hints, spatial=False):
        self.calls += 1
        noise = torch.randint(1, 16, (len(video), 1, 1, 3), generator=self.generator, dtype=torch.uint8)
        if self.calls == self.interrupt:
            raise KeyboardInterrupt
        return video + noise.numpy()


class WanProgressTests(unittest.TestCase):
    def setUp(self):
        self.scene = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.progress = self.scene / "preprocess/wan-progress"
        self.enterContext(patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4"))
        self.enterContext(patch.object(views, "tqdm", lambda items, **kw: items))
        self.log = self.enterContext(redirect_stderr(StringIO()))

    def prepare(self, frames):
        self.frames = frames
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[:, :3, :3] = Rotation.from_euler("y", [0, 25, 100], degrees=True).as_matrix()
        size = (12, 6)
        self.cameras = views.camera_path(poses, np.tile(np.eye(3), (3, 1, 1)), size, size, 1)
        self.files = {i: [self.scene / f"images/cam{i:02d}_{t:04d}.png" for t in range(frames)] for i in range(3)}
        (self.scene / "capture.json").write_text(json.dumps({
            **run.WAN_CAPTURE, "virtual_supervision": ENHANCED, "video_policy": VIDEO_POLICY,
            "wan_refinement": WAN_REFINEMENTS[ENHANCED],
            "frames": frames, "videos": list(self.files), "capture_size": list(run.CAPTURE_SIZE), "gpu_profile": "dual-t4",
        }))
        (self.scene / views.CALIBRATION).write_text('{"accepted": false}')
        (self.scene / "images").mkdir()
        (self.scene / "vggt.ply").write_text("test cloud")
        for t in range(frames):
            for i, files in self.files.items():
                Image.new("RGB", size, (i, t, 60)).save(files[t])
            folder = self.scene / f"preprocess/time_{t:04d}"
            for subdir in ("projected", "guidance", "diffusion"):
                (folder / subdir).mkdir(parents=True)
            for cam in self.cameras[1::2]:
                projected = views.projection_path(self.scene, t, cam)
                guidance = folder / "guidance" / projected.name
                rgba = np.full((6, 12, 4), (cam["id"], t, 60, 255), dtype=np.uint8)
                rgba[:, :6, 3] = 0
                Image.fromarray(rgba).save(projected)
                rgba[..., 3] = 255 - rgba[..., 3]
                Image.fromarray(rgba).save(guidance)
                np.save(guidance.with_suffix(".npy"), np.empty((3, 0), dtype=np.int32))
        (self.scene / views.ANCHOR_FILE).write_text(json.dumps(self.cameras))
        finish_stage(self.scene, PROJECTED)

    def temporal(self, refine):
        views.refine_views(refine, self.scene, self.cameras, self.frames, guidance=True, enhanced=True)
        return stage_digest(self.scene, TEMPORAL)

    def spatial(self, refine):
        with redirect_stdout(StringIO()) as log:
            views.spatial_views(refine, self.scene, self.cameras, self.files, self.frames)
        return stage_digest(self.scene, SPATIAL), log.getvalue()

    def test_temporal_window_camera_replay_preserves_noise_and_seams(self):
        self.prepare(18)
        with self.assertRaises(KeyboardInterrupt):
            self.temporal(Refiner(interrupt=3))
        self.assertEqual(run.resume_scene(self.scene, {}), ("refine", None))
        self.assertEqual(len(list(self.progress.glob("temporal-*"))), 2)
        resumed = Refiner()
        digest = self.temporal(resumed)
        self.assertEqual(resumed.calls, 2)
        with patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="single"):
            full = Refiner()
            self.assertEqual(self.temporal(full), digest)
            self.assertEqual(full.calls, 4)
            self.assertTrue(torch.equal(resumed.generator.get_state(), full.generator.get_state()))

        # One missing PNG and a damaged RNG payload must not invalidate the other jobs.
        (self.scene / "preprocess/time_0007/temporal/frame_00001.png").unlink()
        path = self.progress / "temporal-000003.bin"
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        repair = Refiner()
        self.assertEqual(self.temporal(repair), digest)
        self.assertEqual(repair.calls, 2)
        self.assertEqual(self.log.getvalue().count("Regenerating"), 2)
        self.assertTrue(torch.equal(repair.generator.get_state(), full.generator.get_state()))

    def test_spatial_replay_requires_all_cameras_and_both_output_types(self):
        self.prepare(4)
        self.temporal(Refiner())
        finish_stage(self.scene, TEMPORAL)
        # Three sweeps per timestamp. Fail after writing the first camera at t=1.
        with self.assertRaises(KeyboardInterrupt):
            self.spatial(Refiner(interrupt=5))
        self.assertEqual(run.resume_scene(self.scene, {}), ("refine", None))
        self.assertEqual(len(list(self.progress.glob("spatial-*"))), 1)
        resumed = Refiner()
        expected = self.spatial(resumed)
        self.assertEqual(resumed.calls, 9)
        with patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="single"):
            full = Refiner()
            self.assertEqual(self.spatial(full), expected)
            self.assertEqual(full.calls, 12)
            self.assertTrue(torch.equal(resumed.generator.get_state(), full.generator.get_state()))
        (self.scene / "preprocess/time_0000/spatial/frame_00003.png").write_bytes(b"damaged")
        (self.scene / "preprocess/time_0001/diffusion/frame_00001.png").unlink()
        (self.progress / "spatial-000002.bin").unlink()
        repair = Refiner()
        self.assertEqual(self.spatial(repair), expected)
        self.assertEqual(repair.calls, 9)
        self.assertEqual(self.spatial(Refiner(interrupt=1)), expected)
        self.assertTrue(torch.equal(repair.generator.get_state(), full.generator.get_state()))
        (self.scene / views.CALIBRATION).write_text('{"accepted": true}')
        with self.assertRaisesRegex(ValueError, "corrupt Wan input stage"):
            self.spatial(Refiner(interrupt=1))

    def test_receipt_publication_and_input_identity_fail_closed(self):
        self.prepare(3)
        with patch.object(Path, "replace", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "disk"):
            self.temporal(Refiner())
        self.assertFalse(list(self.progress.iterdir()))
        first = Refiner()
        self.temporal(first)
        self.assertEqual(first.calls, 2)
        (self.scene / "vggt.ply").write_text("new calibration")
        with self.assertRaisesRegex(ValueError, "corrupt Wan input stage"):
            self.temporal(Refiner(interrupt=1))
        finish_stage(self.scene, PROJECTED)
        changed = Refiner()
        self.temporal(changed)
        self.assertEqual(changed.calls, 2)
        self.cameras.reverse()
        reordered = Refiner()
        self.temporal(reordered)
        self.assertEqual(reordered.calls, 2)
        reseeded = Refiner()
        reseeded.generator.manual_seed(123)
        self.temporal(reseeded)
        self.assertEqual(reseeded.calls, 2)

    def test_no_reuse_without_the_projected_stage_or_for_legacy_wan(self):
        self.prepare(3)
        self.temporal(Refiner())
        (self.scene / PROJECTED).unlink()
        fresh = Refiner()
        self.temporal(fresh)
        self.assertEqual(fresh.calls, 2)
        self.assertIn("disabling partial Wan recovery", self.log.getvalue())
        finish_stage(self.scene, PROJECTED)
        legacy = Refiner()
        with patch.object(views, "verify_appearance"):
            views.refine_views(legacy, self.scene, self.cameras, self.frames, guidance=True)
        self.assertEqual(legacy.calls, 2)


if __name__ == "__main__":
    unittest.main()
