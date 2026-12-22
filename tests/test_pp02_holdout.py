from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

import run
from preprocess import views
from preprocess.motion import motion_confidence
from preprocess.utils.sfm_utils import load_ply
from scripts import pp02_holdout as trial
from scripts import pp02_metrics as metrics
from scripts import pp02_real as real
from tests.test_arc import rig
from utils import checkpoints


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

    def mock_runtime(self, mode):
        self.enterContext(patch.object(trial, "gpu_profile", return_value="dual-t4"))
        self.enterContext(patch.object(trial, "geometry_options", return_value=dict(
            trajectory="arc150", virtual_supervision=mode, vggt_edge=518, projection="auto")))
        self.enterContext(patch.object(trial, "preflight_cuda"))
        fake = self.enterContext(patch.object(trial, "torch"))
        fake.__version__, fake.version.cuda = "2.6.0", "12.4"
        fake.cuda.get_device_name.return_value = "Tesla T4"
        fake.cuda.max_memory_allocated.return_value = fake.cuda.max_memory_reserved.return_value = 0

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

        def project(scene, output, diagnostics, times, read, sources, targets, color, *, holdout, direct=False):
            if holdout:
                self.assertEqual([c["id"] for c in sources], [0, 18, 27])
                self.assertEqual([c["id"] for c in targets], [8, 9, 10])
                np.testing.assert_array_equal(color, colors[[0, 2, 3]])
                diagnostics["subject_support_upper_bound"] = dict(
                    by_frame=[0] + [512] * 5 + [0] * 3, lag_pixels=2560, edge_pairs=512, temporal_pairs=512)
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

    @patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4")
    def test_real_scene_initializes_and_trains_only_on_action_sources_without_projection(self):
        root = self.root.resolve()
        videos = {c: root / f"camera{c}" for c in trial.RIG}
        for c, path in videos.items():
            path.write_bytes(bytes([c]))
        poses, k = rig([0, 25, 82, 122])
        fitted = poses.copy()
        fitted[2, 1, 3] += .01
        calibration = dict(accepted=True, reason="test fit", poses=fitted.tolist(), intrinsics=k.tolist())

        def decode(paths, stop, folder):
            for i, path in enumerate(paths):
                for t in ([0] if stop == 44 else trial.TIMES):
                    Image.new("RGB", SIZE, (path.read_bytes()[0], t, 12)).save(folder / f"cam{i:02d}_{t:04d}.png")
            return {"fps": "24000/1001", "size": (1920, 1080)}

        def predict(model, rgb):
            ids = [trial.RIG.index(c) for c in rgb[:, 0, 0, 0]]
            self.assertEqual(ids, [0, 1, 2, 3] if rgb[0, 0, 0, 1] == 0 else [0, 2, 3])
            depth = np.full(rgb.shape[:3], 2., dtype=np.float32)
            return poses[ids], k[ids], depth, np.ones_like(depth)

        scene = root / "real"
        with (patch.object(real.runtime, "preflight_cuda"), patch.object(real.runtime, "CAPTURE_SIZE", SIZE),
              patch.object(trial, "recordings", return_value=videos), patch.object(trial, "GRID", SIZE),
              patch.object(trial, "decode", side_effect=decode) as decoder, patch.object(views, "load_vggt"),
              patch.object(views, "predict_geometry", side_effect=predict) as vggt,
              patch.object(trial, "refine_rig", return_value=(fitted, k, None, calibration)),
              patch.object(views, "project_consensus", side_effect=AssertionError("virtual projection"))):
            real.prepare(scene)
            with self.assertRaisesRegex(ValueError, "Evaluation outputs"):
                run.resume_scene(scene, {})
        self.assertEqual(vggt.call_count, 2)
        self.assertEqual([(c.args[0], c.args[1]) for c in decoder.call_args_list],
                         [(list(videos.values()), 44), ([videos[c] for c in (2, 4, 5)], 54)])
        cfg = OmegaConf.load(scene / "train.yaml")
        self.assertLess(cfg.OptimizationParams.iterations, cfg.OptimizationParams.cam_optim_from_iter)
        self.assertFalse(cfg.ModelParams.wan_appearance or cfg.ModelHiddenParams.train_distortion)
        self.assertEqual((scene / checkpoints.PREPARED).read_text().strip(),
                         checkpoints.stage_digest(scene, checkpoints.PREPARED))
        records = json.loads((scene / views.TRANSFORMS_FILE).read_text())
        self.assertEqual(len(records), 27)
        for record in records:
            cid = record["id"]
            self.assertTrue(record["is_true_image"])
            np.testing.assert_array_equal(record["transform_matrix"], fitted[[0, 2, 3][cid]])
            with Image.open(scene / record["file_path"]) as image:
                self.assertEqual(image.getpixel((0, 0)), (trial.SOURCES[cid], 45 + round(record["time"] * 9), 12))
        colors = load_ply(scene / views.CLOUD_FILE)[1]
        self.assertEqual(set(colors[:, 0]), {2, 4, 5})
        self.assertEqual(set(colors[:, 1]), {45})

    def test_real_score_freezes_both_predictions_before_reading_camera_03(self):
        videos = {c: self.root / f"camera{c}" for c in trial.RIG}
        for c, path in videos.items():
            path.write_bytes(bytes([c]))
        truth = np.full((9, *SIZE[::-1], 3), 50, np.uint8)
        truth[1::2, :, 40:] = 100
        predictions = self.root / "predictions.npz"
        np.savez(predictions, initial=truth + 10, trained=truth)
        receipt = dict(stage="complete", evaluation=real.EVALUATION, gpu=["Tesla T4", "Tesla T4"],
                       times=list(trial.TIMES), sources=trial.SOURCES,
                       calibration=dict(accepted=False, reason="insufficient tracks", fit_frames=[0, 21],
                                        validation_frames=[43]),
                       real=[401, 401], virtual=[0, 0], nonzero_pairs=[401, 401], updates=400, changed_dc=3,
                       points=10, peak_bytes=[10, 11],
                       source_sha256={str(c): checkpoints.sha256(videos[c]) for c in trial.SOURCES},
                       predictions_sha256=checkpoints.sha256(predictions))

        def decode(paths, stop, folder):
            self.assertEqual((paths, stop), ([videos[3]], 54))
            for t, frame in zip(trial.TIMES, truth, strict=True):
                Image.fromarray(frame).save(folder / f"cam00_{t:04d}.png")
            return {"fps": "24000/1001", "size": (1920, 1080)}

        with (patch.object(trial, "recordings", return_value=videos),
              patch.object(trial, "decode", side_effect=decode) as decoder,
              patch.object(sys, "argv", ["pp02_real", "--score-only", str(self.root)]),
              patch.object(real.runtime, "ensure_python", side_effect=AssertionError("GPU setup"))):
            for invalid in (dict(nonzero_pairs=[401, 0]), dict(updates=0), dict(changed_dc=31),
                            dict(gpu=["Tesla T4"]), dict(evaluation="other"),
                            dict(calibration=dict(fit_frames=[0], validation_frames=[0])),
                            dict(calibration=dict(fit_frames=[0], validation_frames=[45]))):
                (self.root / "control.json").write_text(json.dumps({**receipt, **invalid}))
                with self.assertRaises(ValueError):
                    real.main()
            decoder.assert_not_called()
            (self.root / "control.json").write_text(json.dumps(receipt))
            real.main()
            predictions.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "mismatched"):
                real.score(self.root)
            decoder.assert_called_once()
        scores = json.loads((self.root / "report.json").read_text())["scores"]
        self.assertEqual(scores["all"]["pixels"], 9 * 64 * 32)
        for name in ("all", "quiet_background", "subject_motion"):
            self.assertEqual((scores[name]["initial"]["rgb"], scores[name]["trained"]["rgb"]), (10, 0))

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

    def test_subject_bound_preserves_both_paths_and_full_frame_neighbors(self):
        frames = []
        for t in range(5):
            keys = np.full((32, 64), -1, np.int32)
            # Only the center of this static stencil survives, even though
            # its left column is outside the ROI and its 7x7 patch has holes.
            keys[3:6, 31:34] = np.arange(9).reshape(3, 3)
            # Moving hints can change keys and have strong measured neighbors.
            keys[12, 45] = 9 + t
            keys[22, 45] = 14  # Unsupported surroundings.
            observed = np.zeros_like(keys, bool)
            observed[9:16, 42:49] = True
            observed[12, 45] = False
            left = np.full_like(keys, -1)
            left[0, :3] = [4, 9 + t, 14]  # Only one side matches, outside its ROI.
            frames.append(trial._subject_frame([(left, None), (keys, observed), (np.full_like(keys, -1), None)],
                                               np.arange(15) < 9))
        bound = trial._subject_ceiling(frames)
        self.assertEqual(bound["by_frame"], [0, 2, 2, 2, 0])
        self.assertEqual(bound["temporal_pairs"], 4)

    def test_impossible_support_stops_before_wan_download_or_scoring(self):
        poses, k = rig([0, 25, 82, 122])
        project = trial.project

        def project_holdout(scene, output, diagnostics, times, read, sources, targets, colors, *, holdout, direct=False):
            return not holdout or project(scene, output, diagnostics, times, lambda t: t, sources, targets,
                                          colors, holdout=True)

        y, x = np.indices((32, 64))
        roi = (x >= 4) & (x < 60) & (y >= 4) & (y < 28)
        rgba = np.zeros((32, 64, 4), np.uint8)
        hints = np.zeros_like(rgba)
        rgba[~roi, 3] = hints[roi, 3] = 255

        def projection(cam, t, **kwargs):
            keys = np.where(roi, y * 64 + x, -1).astype(np.int32)
            if cam["id"] != 9:
                # Fail exactly one floor: disjoint halves, a checkerboard, or
                # only four eligible frames despite a well-supported endpoint.
                keep = {"temporal": (x < 32) == (t % 2 == 0), "edge": (x + y) % 2 == 0,
                        "frame": (x < 32) & (t <= 49)}[missing]
                keys[roi & ~keep] += keys.size
            return rgba, hints, keys.ravel()

        self.mock_runtime("wan-enhanced")
        with (patch.object(trial, "recordings"),
              patch.object(trial, "decode", return_value={"fps": "24000/1001", "size": (1920, 1080)}),
              patch.object(views, "load_vggt"), patch.object(views, "_rig_frame", return_value=(poses, k, None)),
              patch.object(trial, "refine_rig", return_value=(poses, k, None, {"photometric": {"accepted": False}})),
              patch.object(trial, "SUBJECT", (4, 4, 60, 28)), patch.object(trial, "project", project_holdout),
              patch.object(trial, "_clouds", side_effect=lambda s, f, d: (f[1], np.zeros(4096, bool))),
              patch.object(views, "project_consensus", projection), patch.object(trial, "sheet")):
            for missing in ("temporal", "edge", "frame"):
                with self.subTest(missing=missing), patch.object(trial, "download_weights") as download:
                    work = self.root / missing
                    work.mkdir()
                    report = dict(timings={}, calls=[], four_camera={})
                    trial.evaluate(work, self.root, report, wan=True, download=True)
                    bound = report["three_source"]["subject_support_upper_bound"]
                    n = 4 if missing == "frame" else 7
                    self.assertEqual(bound["by_frame"], [0] + [672] * n + [0] * (8 - n))
                    for kind in ("temporal", "edge"):
                        self.assertEqual(bound[kind + "_pairs"] >= metrics.MIN_PAIRS, kind != missing)
                    self.assertFalse(report["three_source"]["passed"])
                    self.assertIn("before Wan", report["reason"])
                    download.assert_called_once_with(wan=False, lpips=False)
                    self.assertEqual(report["calls"], [])
                    self.assertFalse((work / "truth").exists())

    def test_direct_counts_rejected_holdout_support_without_refinement_or_truth(self):
        poses, k = rig([0, 25, 82, 122])
        measured = np.zeros((32, 64, 4), np.uint8)
        hints = np.zeros_like(measured)
        measured[:, :8, 3] = hints[:, 32:, 3] = 255
        depth = (measured[..., 3] | hints[..., 3]).astype(np.float32) / 255
        keys = np.where(hints[..., 3].ravel(), np.arange(32 * 64), -1).astype(np.int32)
        project = trial.project

        def reject_rig(scene, output, diagnostics, times, read, sources, targets, colors, *, holdout, direct=False):
            if not holdout:
                return False
            self.assertTrue(direct)
            self.assertEqual([c["id"] for c in sources], [0, 18, 27])
            return project(scene, output, diagnostics, times, read, sources, targets, colors, holdout=True, direct=True)

        report = dict(verdict="NO-GO", timings={}, calls=[], four_camera={})
        self.mock_runtime("direct")
        with (patch.object(trial, "recordings", return_value={k: k for k in trial.RIG}),
              patch.object(trial, "download_weights") as download,
              patch.object(trial, "decode", return_value={"fps": "24000/1001", "size": (1920, 1080)}) as decode,
              patch.object(views, "load_vggt"), patch.object(views, "_rig_frame", return_value=(poses, k, None)),
              patch.object(trial, "refine_rig", return_value=(poses, k, None, {"photometric": {"accepted": False}})),
              patch.object(trial, "project", reject_rig), patch.object(trial, "sheet"),
              patch.object(trial, "_clouds", return_value=(None, np.ones(keys.size, bool))),
              patch.object(views, "project_consensus", return_value=(measured, hints, keys, depth))):
            with self.assertRaisesRegex(ValueError, "wan-enhanced"):
                trial.evaluate(self.root, self.root, report, wan=True, download=True)
            trial.evaluate(self.root, self.root, report, wan=False, download=True)
            download.assert_called_once_with(wan=False, lpips=False)
            self.assertEqual([(c.args[0], c.args[1]) for c in decode.call_args_list],
                             [([2, 3, 4, 5], 44), ([2, 4, 5], 55)])
        self.assertEqual(report["verdict"], "NO-GO")
        self.assertIn("Four-camera", report["reason"])
        self.assertEqual(len(report["three_source"]["rejected"]), 27)
        counts = report["direct_support"]
        self.assertEqual((counts["pose"], counts["measured"], counts["unsupported"]), (9, 9 * 256, 9 * 768))
        self.assertEqual(counts["hints"], 9 * 1024)
        self.assertEqual(counts["hints_rejected_by_coverage"], counts["hints"])
        self.assertFalse(report["calls"] or (self.root / "holdout/preprocess").exists())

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
