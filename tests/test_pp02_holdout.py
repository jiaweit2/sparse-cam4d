from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from preprocess import views
from preprocess.motion import motion_confidence
from scripts import pp02_holdout as trial
from scripts import pp02_metrics as metrics
from tests.test_arc import rig


SIZE = (64, 32)


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for module, key, value in ((trial, "CAPTURE_SIZE", SIZE), (trial, "SUBJECT", (32, 0, 64, 32)),
                                   (metrics, "SUBJECT", (32, 0, 64, 32))):
            self.enterContext(patch.object(module, key, value))
        self.enterContext(patch.object(torch.cuda, "device", return_value=nullcontext()))
        self.enterContext(patch.object(views, "projection_device", return_value=None))
        self.enterContext(patch.object(views, "tqdm", side_effect=lambda iterable, **kw: iterable))

    def test_no_03_decode_before_scoring_and_original_gauge_for_three_sources(self):
        videos = {c: f"video-{c}" for c in trial.RIG}
        poses, k = rig([0, 25, 82, 122])
        refined = poses.copy()
        refined[1:, 0, 3] += .01
        colors = np.arange(24).reshape(4, 2, 3)
        frames = []

        def read(model, paths, size, grid, reference=None):
            frames.append(tuple(p.name for p in paths))
            if len(paths) == 3:
                np.testing.assert_array_equal([r["position"] for r in reference], poses[[0, 2, 3], :3, 3])
                self.assertTrue(all(p.parent.name == "sources" for p in paths))
            return poses, k, None

        def project(scene, output, diagnostics, times, read, sources, targets, color, *, holdout):
            if holdout:
                self.assertEqual([c["id"] for c in sources], [0, 18, 27])
                self.assertEqual([c["id"] for c in targets], [8, 9, 10])
                np.testing.assert_array_equal(color, colors[[0, 2, 3]])
                diagnostics["subject_pose_match_upper_bound"] = [1000] * 7
                for t in range(44, 55):
                    read(t)
            else:
                self.assertEqual((len(sources), len(targets)), (4, 24))
                self.assertLess(max(times) + 1, 45)
            return True

        calibration = refined, k, colors, {"photometric": {"accepted": True}}
        with (patch.object(trial, "decode", return_value={"fps": "24000/1001", "size": (1920, 1080)}) as decode,
              patch.object(views, "load_vggt", return_value=None), patch.object(views, "_rig_frame", read),
              patch.object(trial, "refine_rig", return_value=calibration) as refine, patch.object(trial, "project", project)):
            with self.assertRaisesRegex(ValueError, "reserved"):
                trial.extract(videos, self.root / "invalid", trial.RIG, 46)
            sweep, endpoints, gains = trial.geometry(self.root, self.root, videos, {"four_camera": {}})
            self.assertEqual([(c.args[0], c.args[1]) for c in decode.call_args_list],
                             [(["video-2", "video-3", "video-4", "video-5"], 44),
                              (["video-2", "video-4", "video-5"], 55)])
            self.assertEqual(len(refine.call_args.args[0][3]), 44)
        self.assertEqual([f[0] for f in frames[1:]], [f"cam00_{t:04d}.png" for t in range(44, 55)])
        self.assertEqual(list(endpoints), [2, 4])
        self.assertEqual([p.name for p in endpoints[4]], [f"cam01_{t:04d}.png" for t in trial.TIMES])
        self.assertEqual([c["is_true_image"] for c in sweep], [1, 0, 0, 0, 1])
        np.testing.assert_array_equal(sweep[2]["transform_matrix"], refined[1])
        self.assertEqual(sweep[2]["fx"], k[1, 0, 0])
        np.testing.assert_array_equal(gains, colors[[0, 2]])

    def test_projection_matches_native_and_zero_coverage_still_emits_diagnostics(self):
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[:, 0, 3] = [-1, 0, 1]
        k = np.tile([[32., 0, 32], [0, 32., 16], [0, 0, 1]], (3, 1, 1))
        cameras = views.camera_path(poses, k, SIZE, SIZE, 1)
        anchors, targets = cameras[::2], cameras[1::2]
        images = np.full((3, 32, 64, 3), 100, np.uint8)
        paths = [self.root / f"{i}.png" for i in range(3)]
        for path, image in zip(paths, images, strict=True):
            Image.fromarray(image).save(path)
        depth = np.full(images.shape[:3], 2., np.float32)
        depth[:, 0] = 2.01
        frame = views.RigFrame(paths, images, images, depth, np.ones_like(depth, bool))
        colors = np.tile([[1., 1., 1.], [1., 2., 3.]], (3, 1, 1))
        native, trial_scene = self.root / "native", self.root / "holdout"
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        views._project_frames(native, cameras, lambda t: frame, range(1, 2), 3, SIZE, "cpu", colors,
                              wan=True, matched_video=True)
        read = Mock(return_value=frame)
        self.assertTrue(trial.project(trial_scene, self.root, {}, [45], read, anchors, targets, colors, holdout=True))
        self.assertEqual([c.args[0] for c in read.call_args_list], [44, 45, 46])
        for target in targets:
            actual = views.read_projection(trial_scene, 0, target, guidance=True)
            expected = views.read_projection(native, 1, target, guidance=True)
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)
            self.assertTrue(actual[2].any())
            key = Path(target["file_path"]).with_suffix(".npy").name
            np.testing.assert_array_equal(np.load(trial_scene / "preprocess/time_0000/guidance" / key),
                                          np.load(native / "preprocess/time_0001/guidance" / key))
        images[0] = 0
        images[2] = 255
        report = {}
        self.assertFalse(trial.project(self.root / "rig", self.root, report, [0], read, anchors, targets, None,
                                       holdout=False))
        self.assertEqual(report["rejected"], [[0, 1], [0, 3]])
        self.assertEqual([v["measured"] for v in report["views"]], [0, 0])
        self.assertGreater((self.root / "rig" / views.CLOUD_FILE).stat().st_size, 0)
        self.assertTrue((self.root / "rig-0.png").is_file())

    def test_failed_gate_never_downloads_or_calls_wan(self):
        report = dict(timings={}, calls=[])
        with (patch.object(trial, "gpu_profile", return_value="dual-t4"),
              patch.object(trial, "geometry_options", return_value=dict(
                  trajectory="arc150", virtual_supervision="wan-enhanced", vggt_edge=518, projection="auto")),
              patch.object(trial, "preflight_cuda"), patch.object(trial, "recordings"),
              patch.object(trial, "torch") as fake, patch.object(trial, "download_weights") as download,
              patch.object(trial, "geometry", return_value=None)):
            fake.__version__, fake.version.cuda = "2.6.0", "12.4"
            fake.cuda.get_device_name.return_value = "Tesla T4"
            fake.cuda.max_memory_allocated.return_value = fake.cuda.max_memory_reserved.return_value = 0
            trial.evaluate(self.root, self.root, report, wan=True, download=True)
        download.assert_called_once_with(wan=False, lpips=False)
        self.assertEqual(report["calls"], [])

    def test_native_wide_sweep_motion_and_adjacent_verification_with_echo_refiner(self):
        poses, k = rig([0, 25, 82, 122])
        sweep = trial.sweep_path(views.camera_path(poses, k, SIZE, SIZE, 8, subject_arc=True))
        endpoints = {2: [], 4: []}
        measured = np.zeros((32, 64, 4), np.uint8)
        measured[:, :32] = (30, 40, 50, 255)
        hints = np.zeros_like(measured)
        hints[:, 32:60] = (100, 120, 140, 255)
        for i, t in enumerate(trial.TIMES):
            for c in endpoints:
                path = self.root / f"{c}-{t}.png"
                Image.new("RGB", SIZE, (t, c, 0)).save(path)
                endpoints[c].append(path)
            for cam in sweep[1:-1]:
                keys = np.arange(32 * 64, dtype=np.int32)
                # Center-only point IDs cannot pass either neighboring pose.
                if cam["id"] == 9:
                    keys[keys % 64 >= 50] += 32 * 64
                keys[hints[..., 3].ravel() == 0] = -1
                stable = np.tile(np.arange(64) >= 36, 32 * 2)
                trial._save_projection(self.root, i, cam, measured, hints, keys, stable)
        echo = Mock(side_effect=lambda video, *a, **kw: video.copy(), generator=torch.Generator())
        calls = []
        refine = trial.BoundedWan(echo, endpoints, None, calls)
        views.refine_views(refine, self.root, sweep, 9, guidance=True, enhanced=True)
        views.spatial_views(refine, self.root, sweep, endpoints, 9)
        self.assertEqual([c["frames"] for c in calls], [9] * 3 + [5] * 18)
        self.assertEqual([c["t"] for c in calls[3:]], np.repeat(list(trial.TIMES), 2).tolist())
        with self.assertRaisesRegex(ValueError, "call count"):
            refine(np.empty(5), None, hints=None, spatial=True)
        with patch("preprocess.motion.motion_confidence", wraps=motion_confidence) as motion:
            views.verify_appearance(self.root, sweep[1:-1], 9, enhanced=True)
            self.assertEqual(motion.call_count, 21)
        report = {}
        seed, observed, mask, temporal, selected, confidence, appearance = trial.results(self.root, sweep[1:-1], report)
        self.assertTrue(appearance[1:-1, 1:-1, 36:50, 0].all())
        self.assertFalse(appearance[:, :, 50:].any())
        self.assertFalse(appearance[[0, -1]].any())
        scores = metrics.score(self.root, trial.TIMES, seed, seed, observed, mask, temporal, refine.proposals(),
                               selected, confidence, appearance)
        self.assertTrue(metrics.review_blockers(scores))
        self.assertEqual(scores["all"]["admitted"]["changed_by_frame"], [0] * 9)
        self.assertEqual(scores["all"]["holes"], 9 * 32 * 4)
        self.assertTrue((self.root / "subject.png").is_file())
        json.dumps(scores, allow_nan=False)


class MetricTests(unittest.TestCase):
    def test_support_matched_edges_drift_copy_and_lag_controls(self):
        truth = np.random.default_rng(7).integers(10, 230, (9, 32, 64, 3), dtype=np.uint8)
        seed = np.roll(truth, 1, axis=2)
        mask = np.zeros(truth.shape[:3], bool)
        mask[1:-1, :, :32] = True

        def check(proposal, support=mask):
            result = metrics.compare(truth, seed, proposal, support)
            group = {"pixels": mask.size, "admitted": result}
            return result, metrics.review_blockers(dict(subject_motion=group, quiet_background=group))

        perfect = truth.copy()
        perfect[~mask] = 255
        result, reasons = check(perfect)
        self.assertFalse(reasons)
        self.assertEqual(result["temporal_pairs"], 6 * 32 * 32)
        self.assertEqual(result["edge_pairs"], 7 * 2 * 31 * 32)
        for key in ("rgb", "edge", "drift"):
            self.assertEqual(result["proposal"][key], 0)
            self.assertGreater(result["evidence"][key], 0)
        for shift in (-1, 1):
            result, reasons = check(np.roll(truth, shift, axis=0))
            self.assertEqual(result["proposal"]["lag_rgb"][1 - shift], 0)
            self.assertTrue(any("lag" in reason for reason in reasons))
        self.assertTrue(check(seed)[1])
        self.assertTrue(check(np.roll(truth, 1, axis=1))[1])
        self.assertTrue(check(truth, mask & (np.arange(64) < 2))[1])
        empty, reasons = check(truth, np.zeros_like(mask))
        self.assertTrue(reasons)
        self.assertIsNone(empty["proposal"]["rgb"])
        self.assertIsNone(empty["proposal"]["edge"])
        self.assertIsNone(empty["proposal"]["drift"])


if __name__ == "__main__":
    unittest.main()
