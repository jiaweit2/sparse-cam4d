"""CPU integration tests: real video I/O and scene creation, no model downloads."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

import run
from preprocess import runtime, views
from utils.video_options import LEGACY_PINS, real_options


def record(path, camera, length=3, rate=6, size=(72, 128), color_step=80):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=rate)
        stream.width, stream.height = size
        for t in range(length):
            image = Image.new("RGB", size, (camera * color_step, t * 80, 25))
            if size == (1280, 720):
                # Single-pixel texture at the bottom detects a crop or a lower-resolution round trip.
                for x in range(0, 1280, 2):
                    image.paste((255, 255, 255), (x, 704, x + 1, 720))
            container.mux(stream.encode(av.VideoFrame.from_image(image)))
        container.mux(stream.encode())


def geometry(model, rgb):
    n, h, w, _ = rgb.shape
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 0, 3] = 0.1 * np.arange(n)
    k = np.tile([[w, 0, w / 2], [0, h, h / 2], [0, 0, 1]], (n, 1, 1))
    depth = np.full((n, h, w), 3.0)
    depth[:, h // 2:] = 2.0
    confidence = np.ones_like(depth)
    confidence[:, :h // 8] = 0
    return poses, k, depth, confidence


def offline_artifixer(case):
    """Keep the native camera path and real reprojections; replace only model inference and CUDA setup."""
    from preprocess import artifixer, feedback, novel_views
    from utils import video_options

    case.enterContext(patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4", SPARSECAM4D_PROJECTION="cpu"))
    os.environ.pop("SPARSECAM4D_VIRTUAL_SUPERVISION", None)
    for module in (runtime, run):
        case.enterContext(patch.object(module, "CAPTURE_SIZE", (96, 64)))
    case.enterContext(patch.object(feedback, "SIZE", (64, 32)))
    case.enterContext(patch.object(video_options, "ARTIFIXER_SIZE", feedback.SIZE))
    case.enterContext(patch.object(run, "ensure_python"))
    case.enterContext(patch.object(run, "prepare_runtime"))
    case.enterContext(patch.object(novel_views, "devices", return_value=(torch.device("cpu"),)))
    case.enterContext(patch.object(novel_views, "download_assets"))
    case.enterContext(patch.object(views, "load_vggt"))
    case.enterContext(patch.object(views, "predict_geometry", side_effect=geometry))
    factory = case.enterContext(patch.object(artifixer, "ArtiFixer"))

    def generate(jobs):
        results = []
        for rgb, opacity, refs, seed in jobs:
            case.assertEqual(rgb.shape, (25, 32, 64, 3))
            case.assertEqual(opacity.shape, rgb.shape[:3])
            case.assertEqual(opacity.dtype, np.float32)
            np.testing.assert_array_equal(rgb[[0, -1]], refs)
            case.assertTrue(opacity[12].any())
            result = np.full_like(rgb, 255)
            result[12] = np.minimum(rgb[12].astype(int) + 6, 255)
            result[12, :, :8] = 255
            results.append(result)
        return results

    factory.return_value.batch.side_effect = generate
    return factory


def trained_output(output):
    (output / "model").mkdir()
    (output / "train.yaml").write_text("fixture")
    (output / "vggt.ply").write_text("fixture")
    (output / views.CALIBRATION).write_text("{}")
    (output / views.TRANSFORMS_FILE).write_text('[{"file_path":"images/cam00_0000.png","is_true_image":1}]')
    run.finish_stage(output, run.PREPARED)
    digest = (output / run.PREPARED).read_text().strip()
    final = output / "model/chkpnt30000.pth"
    final.write_bytes(b"fixture")
    final.with_suffix(".sha256").write_text(f"{digest} 30000 {run.sha256(final)}\n")


class VideoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.videos = Path(tmp.name) / "raw videos"
        self.videos.mkdir()
        self.scene = Path(tmp.name).resolve() / "test scene"
        for i in (2, 0, 1):
            record(self.videos / f"view {i}.mp4", i)

    def test_cli_and_mismatched_recordings(self):
        cmd = [sys.executable, str(run.ROOT / "run.py"), str(self.videos), "--check-input"]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        self.assertIn("3 cameras, 3 frames each, 6 fps, 72x128", result.stdout)
        files = sorted(self.videos.iterdir())
        record(files[2], 2, length=2)
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            run.decode(files, None)
        self.assertEqual(run.decode(files, 2)["frames"], 2)
        record(files[2], 2, rate=12)
        with self.assertRaisesRegex(ValueError, "rates differ"):
            run.decode(files, None)

    def test_refuse_unsafe_output(self):
        self.scene.mkdir()
        for path in (self.videos, self.videos / "result", self.scene):
            with self.subTest(path=path), patch.object(sys, "argv", ["run.py", str(self.videos), "--output", str(path)]):
                with self.assertRaisesRegex(SystemExit, "separate output|already exists"):
                    run.main()
        args = ["run.py", str(self.videos), "--output", str(self.scene), "--resume"]
        with patch.object(sys, "argv", args), patch.object(run, "ensure_python") as ensure:
            with self.assertRaisesRegex(SystemExit, "Not a resumable"):
                run.main()
            self.scene.rmdir()
            with self.assertRaisesRegex(SystemExit, "No scene to resume"):
                run.main()
            ensure.assert_not_called()

    def test_killed_stage_points_to_host_memory_diagnostics(self):
        killed = subprocess.CalledProcessError(-9, ["python", "-m", "preprocess.views", "project"])
        with (patch.object(sys, "argv", ["run.py", str(self.videos)]), patch.object(run, "run", side_effect=killed),
              self.assertRaisesRegex(SystemExit, "host/container memory limits and OOM logs")):
            run.main()

    def test_gpu_profile_is_part_of_recovery_and_legacy_is_single_only(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene)]
        with (patch.object(run, "ensure_python"), patch.object(run, "prepare_runtime") as prepare,
              patch.object(run, "train_scene"), patch.object(sys, "argv", args),
              patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4", SPARSECAM4D_VIRTUAL_SUPERVISION="real")):
            run.main()
            os.environ.pop("SPARSECAM4D_VIRTUAL_SUPERVISION")
            self.assertEqual(run.resume_scene(self.scene, {}), ("project", None))
            args.append("--resume")
            os.environ["SPARSECAM4D_GPU_PROFILE"] = "single"
            with self.assertRaisesRegex(SystemExit, "saved GPU profile"):
                run.main()
            prepare.assert_called_once()
            manifest = self.scene / "capture.json"
            capture = json.loads(manifest.read_text())
            del capture["gpu_profile"]
            manifest.write_text(json.dumps(capture))
            with self.assertRaisesRegex(ValueError, "corrupt scene"):
                run.resume_scene(self.scene, {})
            run.finish_stage(self.scene, run.EXTRACTED)
            self.assertEqual(run.resume_scene(self.scene, {}), ("project", None))
            os.environ["SPARSECAM4D_GPU_PROFILE"] = "dual-t4"
            with self.assertRaisesRegex(SystemExit, "saved GPU profile"):
                run.main()

    def test_check_input_never_prepares_models_and_rejects_old_sampling_options(self):
        args = ["run.py", str(self.videos), "--check-input"]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python") as ensure,
              patch.object(run, "prepare_runtime") as prepare):
            run.main()
            with patch.object(sys, "stderr"), self.assertRaises(SystemExit) as error:
                args.extend(["--steps", "4"])
                run.main()
            self.assertEqual(error.exception.code, 2)
            ensure.assert_called_once_with(True)
            prepare.assert_not_called()

    def test_batch_accepts_a_single_scene_and_rejects_mixed_inputs(self):
        args = ["run.py", str(self.videos), "--batch", "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime"), patch.object(run, "train_scene") as train):
            run.main()
            train.assert_called_once_with(self.scene / self.videos.name, "project", None)
            child = self.videos / "another"
            child.mkdir()
            record(child / "01.mp4", 0)
            with self.assertRaisesRegex(SystemExit, "Mixed videos"):
                run.main()

    def test_batch_preflights_later_scenes_before_training(self):
        root = self.videos.parent / "4DGS"
        root.mkdir()
        self.videos.rename(root / "first")
        last = root / "last"
        last.mkdir()
        for i in range(3):
            record(last / f"{i}.mp4", i, length=2 if i == 2 else 3)
        args = ["run.py", str(root), "--batch", "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python") as ensure,
              patch.object(run, "prepare_runtime") as prepare):
            with self.assertRaisesRegex(SystemExit, "lengths differ"):
                run.main()
            self.assertEqual(list(self.scene.iterdir()), [])
            existing = self.scene / "last"
            existing.mkdir()
            with self.assertRaisesRegex(SystemExit, "already exists"):
                run.main()
            self.assertEqual(list(self.scene.iterdir()), [existing])
            ensure.assert_called_once_with(False)
            prepare.assert_not_called()

    def test_artifixer_prefetch_overlaps_training_and_failure_preserves_completed_scene(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene), "--prefetch-artifixer"]

        def launch(command, *, cwd, check):
            if command[1] == "train.py":
                start.assert_called_once_with([sys.executable, "-S", "download_models.py", "--artifixer", "14b"],
                                              cwd=run.ROOT)
                download.wait.assert_not_called()
                trained_output(command[-1].parent)
            else:
                self.assertEqual(command[2], "preprocess.views")
                start.assert_not_called()

        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run.subprocess, "run", launch),
              patch.object(run.subprocess, "Popen") as start,
              patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="single", SPARSECAM4D_VIRTUAL_SUPERVISION="real")):
            download = start.return_value.__enter__.return_value
            download.wait.return_value = download.poll.return_value = 1
            with self.assertRaisesRegex(SystemExit, "dual-t4"):
                run.main()
            os.environ["SPARSECAM4D_GPU_PROFILE"] = "dual-t4"
            with (patch.object(sys, "argv", [*args, "--check-input"]), patch.object(sys, "stderr"),
                  self.assertRaises(SystemExit)):
                run.main()
            prepare.assert_not_called()
            start.assert_not_called()
            with self.assertRaisesRegex(SystemExit, "prefetch failed"):
                run.main()
            download.wait.assert_called_once()
            download.terminate.assert_not_called()
            self.assertEqual(run.resume_scene(self.scene, {})[0], "done")
            args.append("--resume")
            run.main()
            start.assert_called_once()
            prepare.assert_called_once_with(training_only=False)

    def test_interrupted_training_stops_the_optional_downloader(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene), "--prefetch-artifixer"]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"), patch.object(run, "prepare_runtime"),
              patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4", SPARSECAM4D_VIRTUAL_SUPERVISION="real"),
              patch.object(run.subprocess, "Popen") as start,
              patch.object(run.subprocess, "run", side_effect=[None, KeyboardInterrupt])):
            download = start.return_value.__enter__.return_value
            download.poll.return_value = None
            with self.assertRaises(KeyboardInterrupt):
                run.main()
            download.terminate.assert_called_once()
            download.wait.assert_not_called()

    def test_five_independent_scenes_share_one_runtime(self):
        root = self.videos.parent.resolve() / "4DGS"
        root.mkdir()
        (root / ".ipynb_checkpoints").mkdir()
        folders = [root / f"take {i}" for i in range(5)]
        for folder in reversed(folders):
            folder.mkdir()
            for camera in range(5):
                record(folder / f"{camera + 1:02}.mp4", camera)

        stages = []

        def launch(cmd, *, cwd, check):
            if cmd[1] == "train.py":
                output = cmd[-1].parent
                stages.append((output, "train"))
                trained_output(output)
            else:
                stages.append((cmd[-1], cmd[3]))

        args = ["run.py", str(root), "--batch", "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run.subprocess, "Popen", side_effect=AssertionError("unexpected prefetch")),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run.subprocess, "run", launch)):
            with (patch.object(run, "train_scene", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt)):
                run.main()
            prepare.assert_called_once_with(training_only=False)
            prepare.reset_mock()
            with patch.object(run, "decode") as decode:
                args.append("--resume")
                run.main()
                run.main()
                decode.assert_not_called()
        prepare.assert_called_once_with(training_only=False)
        self.assertEqual(stages, [(self.scene / f.name, stage) for f in folders
                                  for stage in ("project", "train")])
        for folder in folders:
            output = self.scene / folder.name
            self.assertFalse(list((output / "model").glob("*.mp4")))
            capture = json.loads((output / "capture.json").read_text())
            self.assertEqual(capture["videos"], [str(p) for p in sorted(folder.iterdir())])
            self.assertEqual(capture["size"], [72, 128])
            self.assertEqual(capture["capture_size"], [1280, 720])
            with Image.open(output / "images/cam00_0000.png") as portrait:
                self.assertEqual(portrait.size, (405, 720))
            self.assertEqual((capture["frames"], capture["views_per_gap"]), (3, 0))
            self.assertEqual(capture["virtual_supervision"], "real")
            self.assertNotIn("wan_refinement", capture)
            self.assertTrue(LEGACY_PINS.keys().isdisjoint(capture))
            self.assertEqual(len(list((output / "images").glob("*.png"))), 15)

    def test_calibrated_arc_profile_preserves_anchors_and_never_wraps(self):
        yaw = np.array([0., 39., 64., 140.])
        poses = np.tile(np.eye(4), (4, 1, 1))
        poses[:, :3, :3] = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
        poses[:, :3, 3] = -3 * poses[:, :3, 2]
        k = np.tile([[50., 0, 32], [0, 50., 16], [0, 0, 1]], (4, 1, 1))
        cameras = views.camera_path(poses, k, (64, 32), (128, 64), 8, subject_arc=True)
        self.assertEqual([c["id"] for c in cameras if c["is_true_image"]], [0, 9, 18, 27])
        self.assertEqual(sum(not c["is_true_image"] for c in cameras) * 114, 2736)
        generated = np.array([c["transform_matrix"] for c in cameras])
        np.testing.assert_array_equal(generated[::9], poses)
        np.testing.assert_allclose(np.linalg.norm(generated[:, :3, 3], axis=1), 3.)
        azimuth = np.degrees(np.unwrap(np.arctan2(-generated[:, 0, 3], -generated[:, 2, 3])))
        self.assertTrue((np.diff(azimuth) > 0).all())
        np.testing.assert_allclose(azimuth[[0, -1]], [0, 140], atol=1e-6)
        self.assertTrue(all(c["fx"] == 100 and c["cy"] == 32 for c in cameras))
        poses[-1, :3, :3] = Rotation.from_euler("y", 160, degrees=True).as_matrix()
        poses[-1, :3, 3] = -3 * poses[-1, :3, 2]
        with self.assertRaises(ValueError):
            views.camera_path(poses, k, (64, 32), (128, 64), 8, subject_arc=True)

    def test_resume_refuses_legacy_and_different_capture_profiles_before_any_stage(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run, "train_scene") as train):
            run.main()
            args.append("--resume")
            manifest = self.scene / "capture.json"
            capture = json.loads(manifest.read_text())
            self.assertEqual(capture.pop("capture_size"), [1280, 720])
            prepare.reset_mock()
            train.reset_mock()
            for profile in (None, [832, 480], [1280, 704]):
                with self.subTest(profile=profile):
                    if profile is not None:
                        capture["capture_size"] = profile
                    manifest.write_text(json.dumps(capture))
                    run.finish_stage(self.scene, run.EXTRACTED)
                    before = {p: run.sha256(p) for p in self.scene.rglob("*") if p.is_file()}
                    with self.assertRaisesRegex(SystemExit, "1280x720.*new results directory"):
                        run.main()
                    self.assertEqual(before, {p: run.sha256(p) for p in self.scene.rglob("*") if p.is_file()})
            prepare.assert_not_called()
            train.assert_not_called()

    def test_geometry_resume_reuses_recorded_choices_and_rejects_conflicts_before_gpu_setup(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run, "train_scene") as train):
            for option, value in (("VIRTUAL_SUPERVISION", "invalid"), ("VGGT_EDGE", "640"), ("PROJECTION", "gpu"), ("PREFETCH", "2"),
                                  ("CONCURRENT_VIEWS", "yes"), ("COMPILE", "on")):
                with patch.dict(os.environ, {"SPARSECAM4D_" + option: value}), self.assertRaisesRegex(SystemExit, option):
                    run.main()
            prepare.assert_not_called()
            with patch.dict(os.environ, SPARSECAM4D_VGGT_EDGE="672", SPARSECAM4D_PROJECTION="cpu"):
                run.main()
            manifest = self.scene / "capture.json"
            original = manifest.read_bytes()
            args.append("--resume")
            run.main()
            train.assert_called_with(self.scene, "project", None)
            self.assertEqual(real_options(json.loads(original)),
                             {"virtual_supervision": "real", "projection": "cpu", "vggt_edge": 672,
                              "trajectory": "linear"})
            prepare.reset_mock()
            for mode in ("wan", "wan-enhanced", "direct", "consensus"):
                with (patch.dict(os.environ, SPARSECAM4D_VIRTUAL_SUPERVISION=mode),
                      self.assertRaisesRegex(SystemExit, "VIRTUAL_SUPERVISION=real")):
                    run.main()
            for option, value in (("VGGT_EDGE", "518"), ("PROJECTION", "auto")):
                with (patch.dict(os.environ, {"SPARSECAM4D_" + option: value}),
                      self.assertRaisesRegex(SystemExit, "geometry overrides")):
                    run.main()
            self.assertEqual(original, manifest.read_bytes())
            prepare.assert_not_called()

    def test_never_convert_legacy_or_smoke_captures_to_a_real_run(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run, "train_scene")):
            for flag in (["--smoke"], ["--views-per-gap", "0"]):
                with patch.object(sys, "argv", args + flag), patch.object(sys, "stderr"), self.assertRaises(SystemExit):
                    run.main()
            run.main()
            prepare.reset_mock()
            manifest = self.scene / "capture.json"
            original = json.loads(manifest.read_text())
            args.append("--resume")
            for changes, error in ((dict(virtual_supervision="wan"), "virtual"), (dict(smoke=True), "Smoke"),
                                   (dict(views_per_gap=1), "virtual"), (dict(revision="wrong"), "pinned Wan"),
                                   (dict(virtual_supervision=None), "unmarked")):
                capture = dict(original, **changes)
                if capture["virtual_supervision"] is None:
                    del capture["virtual_supervision"]
                manifest.write_text(json.dumps(capture))
                run.finish_stage(self.scene, run.EXTRACTED)
                with self.assertRaisesRegex(SystemExit, error):
                    run.main()
                self.assertEqual(json.loads(manifest.read_text()), capture)
            prepare.assert_not_called()

    def test_resume_skips_finished_stages_and_rejects_changed_input_or_views(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run, "train_scene") as train):
            run.main()
            # Older real captures also pinned the unused model. Preserve their exact digest.
            manifest = self.scene / "capture.json"
            capture = json.loads(manifest.read_text())
            capture.update(LEGACY_PINS)
            manifest.write_text(json.dumps(capture))
            original = manifest.read_bytes()
            run.finish_stage(self.scene, run.EXTRACTED)
            args.append("--resume")
            with patch.object(run, "decode", side_effect=AssertionError("decoded twice")):
                prepare.reset_mock()
                train.reset_mock()
                with (patch.object(views, "load_vggt"), patch.object(views, "predict_geometry", side_effect=geometry) as predict,
                      patch.object(views, "project_consensus", side_effect=AssertionError("virtual views")),
                      patch("preprocess.photometric.fit_photometric", side_effect=AssertionError("color fitting")),
                      patch.object(sys, "argv", ["views", "project", str(self.scene)])):
                    views.main()
                predict.assert_called_once()
                records = json.loads((self.scene / views.TRANSFORMS_FILE).read_text())
                self.assertEqual([(r["file_path"], r["time"], r["is_true_image"]) for r in records],
                                 [(f"images/cam{i:02d}_{t:04d}.png", t / 3, 1) for i in range(3) for t in range(3)])
                cfg = OmegaConf.load(self.scene / "train.yaml")
                self.assertFalse(cfg.ModelHiddenParams.train_distortion or cfg.OptimizationParams.lambda_lpips)
                digest = (self.scene / run.PREPARED).read_text()
                (self.scene / run.PREPARED).unlink()
                (self.scene / "train.yaml").unlink()
                run.main()
                train.assert_called_with(self.scene, "finish", None)
                prepare.assert_called_once_with(training_only=True)
                with patch.object(sys, "argv", ["views", "finish", str(self.scene)]):
                    views.main()
                self.assertEqual((self.scene / run.PREPARED).read_text(), digest)
                run.main()
                train.assert_called_with(self.scene, "train", None)
                self.assertEqual(manifest.read_bytes(), original)
                prepare.assert_called_with(training_only=True)
                model = self.scene / "model"
                model.mkdir()
                checkpoint = model / "chkpnt7000.pth"
                checkpoint.write_bytes(b"valid")
                digest = (self.scene / run.PREPARED).read_text().strip()
                checkpoint.with_suffix(".sha256").write_text(f"{digest} 7000 {run.sha256(checkpoint)}\n")
                legacy = model / "recovery-8000.pth"
                legacy.write_bytes(b"partial")
                run.main()
                train.assert_called_with(self.scene, "train", checkpoint)
                legacy.write_bytes(b"verified legacy checkpoint")
                legacy.with_suffix(".sha256").write_text(f"{digest} 8000 {run.sha256(legacy)}\n")
                (model / "chkpnt15000.pth").write_bytes(b"partial")
                run.main()
                train.assert_called_with(self.scene, "train", legacy)
                prepare.reset_mock()
                train.reset_mock()
                (self.scene / "images/cam00_0000.png").write_bytes(b"changed")
                with self.assertRaisesRegex(SystemExit, "corrupt scene"):
                    run.main()
                record(self.videos / "view 0.mp4", 0, length=4)
                with self.assertRaisesRegex(SystemExit, "Recordings"):
                    run.main()
                prepare.assert_not_called()
                train.assert_not_called()
        with patch.object(run.subprocess, "run") as launch, self.assertRaisesRegex(RuntimeError, "final checkpoint"):
            run.train_scene(self.scene, "train", checkpoint)
        launch.assert_called_once_with([sys.executable, "train.py", "--config", self.scene / "train.yaml",
                                        "--start_checkpoint", checkpoint], cwd=run.ROOT, check=True)

    def test_dual_prefit_auto_scale_partial_generation_and_stage_recovery(self):
        from preprocess import metric_scale, novel_views
        from utils import checkpoints

        factory = offline_artifixer(self)
        for i, file in enumerate(sorted(self.videos.iterdir())):
            record(file, i, size=(96, 64), color_step=6)
        args = ["run.py", str(self.videos), "--output", str(self.scene), "--caption", "A test scene."]
        with (patch.object(sys, "argv", args), patch.object(run.subprocess, "run") as process,
              patch.object(run, "train_scene")):
            run.main()
        self.assertEqual([call.args[0][3] for call in process.call_args_list], ["project", "generate"])
        run.prepare_runtime.assert_called_once_with(training_only=False, artifixer=True)
        manifest = json.loads((self.scene / "capture.json").read_text())
        self.assertEqual(manifest["virtual_supervision"], "artifixer")
        self.assertEqual(manifest["artifixer"]["quantization"]["type"], "nf4")
        self.assertEqual(run.resume_scene(self.scene, {}), ("project", None))

        def metric(cameras, photos, workers):
            self.assertEqual(len(list(cameras)), 3)
            with np.load(checkpoints.rig_depth(self.scene, 1)) as rig:
                np.testing.assert_array_equal(np.stack(list(photos)), rig["rgb"])
                return [(z * 2, np.ones_like(z, dtype=bool)) for z in rig["depth"]]

        with patch.object(metric_scale, "predict", side_effect=metric):
            novel_views.project([self.scene])
        self.assertEqual(views.predict_geometry.call_count, 3)
        self.assertEqual(run.resume_scene(self.scene, {}), ("generate", None))
        controls = json.loads((self.scene / checkpoints.CONTROLS).read_text())
        np.testing.assert_allclose(controls["baselines_m"], [.2, .2])
        with self.assertRaisesRegex(ValueError, "caption"):
            run.resume_scene(self.scene, {}, caption="A different scene.")
        with self.assertRaisesRegex(ValueError, "baseline"):
            run.resume_scene(self.scene, {}, baseline_m=.2)

        batch = factory.return_value.batch
        generate = batch.side_effect

        def interrupt(jobs):
            if batch.call_count == 2:
                raise KeyboardInterrupt
            return generate(jobs)

        batch.side_effect = interrupt
        with self.assertRaises(KeyboardInterrupt):
            novel_views.generate([self.scene])
        self.assertFalse((self.scene / checkpoints.GENERATED).exists())
        first = self.scene / "generated/cam03_0000.png"
        original = first.read_bytes()
        first.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "mismatched ArtiFixer"):
            novel_views.generate([self.scene])
        first.write_bytes(original)
        batch.reset_mock()
        batch.side_effect = generate
        novel_views.generate([self.scene])
        self.assertEqual([[job[-1] for job in call.args[0]] for call in batch.call_args_list],
                         [[44], [42, 43], [44]])
        self.assertEqual(run.resume_scene(self.scene, {}), ("finish", None))
        with patch.object(sys, "argv", ["views", "finish", str(self.scene)]):
            views.main()
        self.assertEqual(run.resume_scene(self.scene, {}), ("train", None))
        with (patch.object(sys, "argv", [*args, "--resume"]), patch.object(run.subprocess, "run") as worker,
              patch.object(run, "train_scene") as train):
            run.main()
            worker.assert_not_called()
            train.assert_called_once_with(self.scene, "train", None)
        first.with_suffix(".npy").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "corrupt scene"):
            run.resume_scene(self.scene, {})

    def test_mixed_batch_reuses_one_model_and_does_not_train_or_regenerate_a_rejected_gap(self):
        from preprocess import novel_views

        factory = offline_artifixer(self)
        root = self.videos.parent / "batch"
        for take in ("a", "b"):
            (root / take).mkdir(parents=True)
            for i in range(3):
                record(root / take / f"{i}.mp4", i, length=2, size=(96, 64), color_step=6)
        batch = factory.return_value.batch
        predict = batch.side_effect

        def reject_last_gap(jobs):
            if batch.call_count == 4:
                return [np.broadcast_to(refs[0], rgb.shape) for rgb, _, refs, _ in jobs]
            return predict(jobs)

        def launch(command, *, cwd, check):
            with patch.object(sys, "argv", list(map(str, command[2:]))):
                novel_views.main()

        batch.side_effect = reject_last_gap
        args = ["run.py", str(root), "--batch", "--output", str(self.scene), "--baseline-m", ".4"]
        with (patch.object(sys, "argv", args), patch.object(run, "train_scene") as train,
              patch.object(run, "subprocess", SimpleNamespace(run=launch, CalledProcessError=subprocess.CalledProcessError))):
            for attempt in range(2):
                with self.assertRaisesRegex(SystemExit, "gap 1-2.*Refusing real-only"):
                    run.main()
                train.assert_not_called()
                self.assertEqual(run.resume_scene(self.scene / "a", {})[0], "finish")
                self.assertEqual(run.resume_scene(self.scene / "b", {})[0], "generate")
                factory.assert_called_once()
                self.assertEqual(batch.call_count, 4)
                if not attempt:
                    args.append("--resume")

    def test_interpolate_camera_centers_not_w2c_translation(self):
        poses = np.tile(np.eye(4), (4, 1, 1))
        poses[:, :3, :3] = Rotation.from_euler("y", [0, 60, 70, 80], degrees=True).as_matrix()
        poses[:, 0, 3] = [0, 3, 4, 5]
        k = np.tile([[100., 0, 49], [0, 105, 29], [0, 0, 1]], (4, 1, 1))
        k[1, 0, 0] = 130
        calibrated = views.camera_poses(np.linalg.inv(poses)[:, :3], k)
        cameras = views.camera_path(calibrated, k, (100, 60), (800, 480), 2)
        self.assertEqual([c["id"] for c in cameras if c["is_true_image"]], [0, 3, 6, 9])
        np.testing.assert_allclose(cameras[1]["position"], [1, 0, 0], atol=1e-7)
        np.testing.assert_allclose(cameras[1]["rotation"], Rotation.from_euler("y", 20, degrees=True).as_matrix())
        self.assertAlmostEqual(cameras[1]["fx"], 880)
        self.assertEqual(cameras[1]["cy"], 232)
        with self.assertRaisesRegex(ValueError, "baseline"):
            views.camera_poses(np.tile(np.eye(4)[:3], (4, 1, 1)), k)


class ProjectionTests(unittest.TestCase):
    def test_midpoint_rejects_wrong_views_and_endpoint_copies_but_keeps_sparse_agreement(self):
        from preprocess import novel_views

        measured = np.full((32, 64, 4), 100, np.uint8)
        measured[..., 3] = 255
        depth = np.full((32, 64), 2., np.float32)
        photos = np.full((2, 32, 64, 3), 102, np.uint8)
        photos[0, :, :12] = 0
        photos[1, :, :12] = 255
        unrelated = np.full_like(photos[0], 240)
        unrelated[8:16, 8:16] = 100
        for prediction in (unrelated, *photos):
            target, z = novel_views.admit(prediction, measured, depth, photos)
            self.assertFalse(target[..., 3].any() or z.any())
        measured[..., 3] = 0
        measured[10, 10, 3] = 255
        target, z = novel_views.admit(unrelated, measured, depth, photos)
        self.assertEqual(np.count_nonzero(target[..., 3]), 1)
        self.assertEqual(z.sum(), 2.)
        with self.assertRaisesRegex(ValueError, "gap 1-2"):
            novel_views._check_support([dict(id=3, left=0, pixels=[1, 0]), dict(id=4, left=1, pixels=[0, 0])],
                                       dict(videos=["a", "b", "c"], frames=2))

    @patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4")
    def test_t4_preflight_checks_each_card_and_preserves_single_gpu_guard(self):
        card = SimpleNamespace(name="Tesla T4", major=7, minor=5, total_memory=14911 << 20)
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "device_count", return_value=2) as count,
              patch.object(torch.cuda, "get_device_properties", return_value=card) as properties,
              patch.object(torch.cuda, "mem_get_info", return_value=(14806 << 20, card.total_memory)) as memory,
              patch.object(torch.cuda, "is_bf16_supported", return_value=False) as bf16):
            runtime.preflight_cuda()
            self.assertEqual([c.args[0].index for c in memory.call_args_list], [0, 1])
            for n in (1, 3):
                count.return_value = n
                with self.assertRaisesRegex(RuntimeError, "exactly two"):
                    runtime.preflight_cuda()
            count.return_value = 2
            for field in (dict(major=8), dict(name="Other")):
                properties.side_effect = [card, SimpleNamespace(**{**vars(card), **field})]
                with self.assertRaisesRegex(RuntimeError, "cuda:1"):
                    runtime.preflight_cuda()
            properties.side_effect = None
            for insufficient in ((13 << 30, card.total_memory), (13900 << 20, 14000 << 20)):
                memory.side_effect = [(14806 << 20, card.total_memory), insufficient]
                with self.assertRaisesRegex(RuntimeError, "cuda:1"):
                    runtime.preflight_cuda()
            bf16.assert_not_called()
            os.environ["SPARSECAM4D_GPU_PROFILE"] = "single"
            with self.assertRaisesRegex(RuntimeError, "BF16"):
                runtime.preflight_cuda()
            bf16.return_value = True
            with self.assertRaisesRegex(RuntimeError, "24 GB"):
                runtime.preflight_cuda()

    @patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4")
    def test_t4_vggt_no_autocast_and_nonfinite_predictions_fail(self):
        model = torch.nn.Linear(1, 1)
        rgb = np.zeros((3, 28, 56, 3), np.uint8)
        poses, k, z, conf = geometry(None, rgb)
        decode = SimpleNamespace(pose_encoding_to_extri_intri=lambda *_: (
            torch.tensor(poses[None, :, :3]), torch.tensor(k[None])))
        prediction = dict(pose_enc=torch.zeros(1), depth=torch.tensor(z[None, ..., None]),
                          depth_conf=torch.tensor(conf[None]))
        with (patch.dict(sys.modules, {"vggt.utils.pose_enc": decode}),
              patch.object(torch, "autocast", side_effect=AssertionError("autocast on T4")),
              patch.object(model, "forward", return_value=prediction) as forward):
            views.predict_geometry(model, rgb)
            self.assertEqual(forward.call_args.args[0].dtype, torch.float32)
            prediction["depth_conf"][0, 2, 5, 4] = float("nan")
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                views.predict_geometry(model, rgb)

    def check_consensus(self, device):
        camera = dict(width=9, height=1, fx=1, fy=1, cx=0, cy=0, transform_matrix=np.eye(4).tolist())
        for n in (3, 5):
            # Each tuple is (pixel, depth, red, trusted). Only pixels 0, 5 and 8 have support.
            sources = [
                [(1, 1, 20, True), (1, 1, 22, True),  # Many samples but only one camera.
                 (2, 1, 20, True), (3, .999, 20, False), (4, 1, 20, True),
                 (5, 1.01, 24, True), (6, 1, 20, True), (8, 1, 10, True)],
                [(2, 2, 20, True), (3, 1, 20, True), (4, 1, 22, True),
                 (5, 1, 20, True), (6, 1.03, 20, True), (8, 1.02, 34, True)],
                [(2, 2, 20, True), (3, 1, 20, True), (4, 1, 45, True),
                 (5, 2, 200, True), (7, -1, 20, True)],
            ] + [[] for _ in range(n - 3)]
            clouds = []
            for i, samples in enumerate(sources):
                samples.append((0, 1 + i * .004, 20 + 4 * i, True))
                clouds.append((torch.tensor([[x * z, 0, z] for x, z, _, _ in samples], device=device, dtype=torch.float32),
                               torch.tensor([[r, 130, 250] for _, _, r, _ in samples], device=device, dtype=torch.uint8),
                               torch.tensor([valid for *_, valid in samples], device=device)))
            expected = np.zeros((1, 9, 4), np.uint8)
            expected[0, 0] = [20 + 2 * (n - 1), 130, 250, 255]
            expected[0, [5, 8]] = [22, 130, 250, 255]
            for order, chunk in ((clouds, 1), (clouds[::-1], 3), (clouds, 100)):
                np.testing.assert_array_equal(views.project_consensus(camera, order, chunk), expected)
            self.assertFalse(views.project_consensus(camera, clouds[:1]).any())

    def test_consensus_blends_distinct_sources_and_respects_occlusion_and_disagreement(self):
        self.check_consensus("cpu")

    def test_subpixel_reprojection_on_two_textured_planes(self):
        y, x = np.indices((24, 96))
        camera = dict(width=96, height=24, fx=64, fy=64, cx=48, cy=12, transform_matrix=np.eye(4).tolist())

        def image(shift):
            # Ray-trace the near half-plane at Z=2 and exposed background at Z=4.
            near = x + shift < 47.75
            u = x + np.where(near, shift, shift / 2)
            rgb = np.stack((100 + 70 * np.sin(.4 * u + .1 * y), 128 + 84 * np.cos(.25 * u - .3 * y),
                            np.where(near, 20, 245)), axis=-1)
            return rgb.round().astype(np.uint8), np.where(near, 2., 4.)

        sources, clouds = [], []
        for i, shift in enumerate((-2.65, 3.28)):
            pose = np.eye(4)
            pose[0, 3] = shift * 2 / camera["fx"]
            source = dict(camera, id=i, transform_matrix=pose.tolist())
            rgb, depth = image(shift)
            sources.append(source)
            clouds.append(views.unproject(source, rgb, depth, np.ones_like(depth), "cpu"))
        truth, _ = image(0)
        rounded = views.project_consensus(camera, clouds)
        refined, hints, support = views.project_consensus(camera, clouds, chunk=101, sources=sources, return_hints=True)
        np.testing.assert_array_equal(support >= 0, hints[..., 3].ravel() > 0)
        common = (rounded[..., 3] > 0) & (refined[..., 3] > 0)
        self.assertGreater(common.mean(), .9)
        old_error, new_error = (np.abs(im[common, :3].astype(float) - truth[common]).mean()
                                for im in (rounded, refined))
        self.assertLess(new_error, old_error / 4)
        self.assertLess(new_error, .5)
        self.assertFalse((refined[..., 3] & hints[..., 3]).any())
        self.assertTrue(hints[..., 3].any())
        for im in (refined, hints):
            visible = im[..., 3] > 0
            np.testing.assert_array_equal(im[visible, 2], truth[visible, 2])
        reverse = views.project_consensus(camera, clouds[::-1], sources=sources[::-1])
        np.testing.assert_array_equal(reverse, refined)

    def test_rejected_footprints_conflicts_and_foregrounds_are_not_wan_hints(self):
        camera = dict(width=8, height=1, id=0, fx=1, fy=1, cx=0, cy=0, transform_matrix=np.eye(4).tolist())
        rgb = np.full((1, 8, 3), 80, dtype=np.uint8)
        z = np.ones((1, 8))
        other = rgb.copy()
        other[:, 1] = 200
        depth = z.copy()
        depth[:, 2:5] = [2., .5, np.nan]
        confidence = np.ones_like(z)
        confidence[:, 3] = 0
        clouds = [views.unproject(camera, rgb, z, np.ones_like(z), "cpu"),
                  views.unproject(camera, other, depth, confidence, "cpu")]
        rgba, hints, keys, surface = views.project_consensus(camera, clouds, sources=[camera, camera],
                                                            return_hints=True, return_depth=True)
        np.testing.assert_array_equal(rgba[0, :, 3], [255, 0, 0, 0, 0, 255, 255, 255])
        np.testing.assert_array_equal(hints[0, :, 3], [0, 0, 0, 0, 255, 0, 0, 0])
        np.testing.assert_array_equal(surface[0], [1, 0, 0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(keys, [-1, -1, -1, -1, 4, -1, -1, -1])
        for order, single in ((clouds, 4), (clouds[::-1], 12)):
            measured, guide, tracked, zbuffer = views.project_consensus(
                camera, order, chunk=3, sources=[camera, camera], return_hints=True, return_depth=True,
                include_measured_keys=True)
            np.testing.assert_array_equal(measured, rgba)
            np.testing.assert_array_equal(guide, hints)
            np.testing.assert_array_equal(zbuffer, surface)
            np.testing.assert_array_equal(tracked, [0, -1, -1, -1, single, 5, 6, 7])
        # A fractional footprint straddling the depth edge must not mix colors.
        pose = np.eye(4)
        pose[0, 3] = .25
        target = dict(camera, transform_matrix=pose.tolist())
        rgba, hints, _ = views.project_consensus(target, clouds[1:], sources=[camera], return_hints=True)
        self.assertFalse(rgba.any())
        self.assertFalse(hints[0, 1:5].any())
        self.assertEqual(hints[0, 5, 3], 255)

    def test_depth_upsampling_interpolates_only_in_reliable_surface_interiors(self):
        camera = dict(width=16, height=2, fx=1, fy=1, cx=0, cy=0, transform_matrix=np.eye(4).tolist())
        depth = np.array([[1, 1.005, 1.01, 1.015, 2, 2.01, 2.02, 2.03]], np.float32)
        trusted = np.ones_like(depth, dtype=bool)
        trusted[0, 6] = False
        points, _, valid = views._unproject(camera, np.zeros((2, 16, 3), np.uint8), depth, trusted, "cpu", smooth=True)
        z = points[:16, 2].numpy()
        self.assertAlmostEqual(z[2], 1.00375, places=6)
        np.testing.assert_array_equal(z[6:14], np.repeat(depth[0, 3:7], 2))
        self.assertFalse(valid[12:14].any())

    def test_mapped_vggt_load_keeps_generated_buffers_and_only_required_heads(self):
        class TinyVGGT(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.camera_head = torch.nn.Linear(3, 2)
                self.depth_head = torch.nn.Linear(3, 1)
                self.point_head = torch.nn.Linear(3, 3)
                self.track_head = torch.nn.Linear(3, 4)
                self.register_buffer("mean", torch.tensor([0.5]), persistent=False)

        with (tempfile.TemporaryDirectory() as tmp, patch.object(views, "VGGT_DIR", Path(tmp)),
              patch.dict(sys.modules, {"vggt.models.vggt": SimpleNamespace(VGGT=TinyVGGT)}),
              patch.object(torch, "load", wraps=torch.load) as load):
            original = TinyVGGT()
            torch.save(original.state_dict(), Path(tmp) / "model.pt")
            model = views.load_vggt(device="cpu")
            self.assertTrue(load.call_args.kwargs["mmap"])
            self.assertFalse(model.training)
            self.assertIsNone(model.point_head)
            self.assertIsNone(model.track_head)
            torch.testing.assert_close(model.mean, original.mean)
            x = torch.ones(2, 3)
            torch.testing.assert_close(model.camera_head(x), original.camera_head(x))
            torch.testing.assert_close(model.depth_head(x), original.depth_head(x))

    def test_source_and_target_intrinsics_rotations_and_z_buffer(self):
        source = dict(width=3, height=3, fx=2, fy=4, cx=1, cy=1, id=0,
                      transform_matrix=[[0, 0, 1, 1], [0, 1, 0, 2], [-1, 0, 0, 3], [0, 0, 0, 1]])
        rgb = np.zeros((3, 3, 3), dtype=np.uint8)
        rgb[2, 2] = [5, 80, 255]
        depth = np.full((3, 3), np.nan)
        depth[2, 2] = 4
        points, colors, trusted = views.unproject(source, rgb, depth, np.ones_like(depth))
        np.testing.assert_allclose(points, [[5, 3, 1]])
        cloud, pixels, mask = views.unproject(source, rgb, depth, np.ones_like(depth), "cpu")
        np.testing.assert_array_equal(cloud[mask], points)
        np.testing.assert_array_equal(pixels[mask], colors)
        target = dict(width=7, height=5, fx=6, fy=8, cx=2, cy=3,
                      transform_matrix=[[0, -1, 0, 4], [1, 0, 0, 1], [0, 0, 1, -3], [0, 0, 0, 1]])
        # Same target ray at twice the distance, a point behind and one outside.
        points = np.vstack([points, [6, 5, 5], [4, 1, -4], [100, 1, 1]])
        colors = np.vstack([colors, np.zeros((3, 3), dtype=np.uint8)])
        trusted = np.append(trusted, [True, True, True])
        rgba = views.project(target, points, colors, trusted)
        self.assertEqual(np.count_nonzero(rgba[..., 3]), 1)
        np.testing.assert_array_equal(rgba[1, 5], [5, 80, 255, 255])
        np.testing.assert_array_equal(views.project_tensor(target, cloud, pixels, mask, chunk=2), rgba)
        trusted[0] = False
        self.assertFalse(views.project(target, points, colors, trusted).any())
        with self.assertRaisesRegex(ValueError, "No valid VGGT depth"):
            views.unproject(source, rgb, depth, np.zeros_like(depth))

    def test_projection_device_selection(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertIsNone(views.projection_device("auto"))
            with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
                views.projection_device("cuda")
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "mem_get_info", return_value=(2**29, 24 * 2**30)) as memory):
            self.assertIsNone(views.projection_device("auto"))
            self.assertEqual(views.projection_device("cuda"), "cuda")
            memory.return_value = 2**32, 24 * 2**30
            self.assertEqual(views.projection_device("auto"), "cuda")
            self.assertIsNone(views.projection_device("cpu"))

    def test_tensor_occluders_ties_and_pixel_rounding(self):
        self.check_tensor_projection("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA scatter-reduce")
    def test_cuda_occluders_ties_and_pixel_rounding(self):
        self.check_tensor_projection("cuda")
        self.check_consensus("cuda")

    def check_tensor_projection(self, device):
        camera = dict(width=5, height=2, fx=1, fy=1, cx=0, cy=0, transform_matrix=np.eye(4).tolist())
        points = np.array([[0, 0, 2], [1, 0, 1], [0, 0, 1], [1.5, 0, 1], [1, 0, 1],
                           [1, 0, 1], [0, 1, -1], [0, 1, 0], [np.nan, 1, 1], [5, 1, 1],
                           [3.5, 0, 1], [4, 0, 1.00001]], dtype=np.float32)
        colors = np.arange(len(points) * 3, dtype=np.uint8).reshape(-1, 3)
        trusted = np.ones(len(points), dtype=bool)
        trusted[[2, 5]] = False
        expected = views.project(camera, points, colors, trusted)
        self.assertEqual(expected[0, :, 3].tolist(), [0, 255, 255, 0, 255])
        np.testing.assert_array_equal(expected[0, [1, 2, 4], :3], colors[[4, 3, 10]])
        inputs = [torch.as_tensor(x, device=device) for x in (points, colors, trusted)]
        for chunk in (1, 3, 17):
            np.testing.assert_array_equal(views.project_tensor(camera, *inputs, chunk=chunk), expected)

    def test_independent_depth_scales_align_to_fixed_baselines(self):
        poses, k, *_ = geometry(None, np.zeros((3, 10, 10, 3)))
        anchors = views.camera_path(poses, k, (10, 10), (10, 10), 0)
        poses[:, :3, 3] *= 4
        poses[:, :3, 3] += 7
        self.assertAlmostEqual(views.depth_scale(anchors, poses), 0.25)
        poses[-1, 0, 3] += 8
        with self.assertRaisesRegex(ValueError, "baseline ratios"):
            views.depth_scale(anchors, poses)

    def test_temporal_veto_uses_aligned_depth_and_only_current_rgb(self):
        def predict(model, rgb):
            poses, k, depth, confidence = geometry(model, rgb)
            t = int(rgb[0, 0, 0, 1])
            scale = (1, 3, 2)[t]
            poses[:, 0, 3] *= scale
            if t == 1:
                depth[:, :, 8:48] *= 1.5
                confidence[:, :, 38:46] = 0
            if t == 2:
                depth[:, :, 28:36] *= 1.5
            return poses, k, depth * scale, confidence

        with (tempfile.TemporaryDirectory() as tmp, patch.object(views, "predict_geometry", side_effect=predict)):
            scene = Path(tmp)
            files = {i: [scene / f"{i}_{t}.png" for t in range(3)] for i in range(3)}
            for paths in files.values():
                for t, path in enumerate(paths):
                    rgb = np.full((28, 56, 3), (10, t, 30), dtype=np.uint8)
                    if t == 1:
                        rgb[:, 18:26, 0] = 200
                    Image.fromarray(rgb).save(path)
            groups = list(zip(*files.values()))
            poses, k, first = views._rig_frame(None, groups[0], (56, 28), (56, 28))
            cameras = views.camera_path(poses, k, (56, 28), (56, 28), 0)
            current, following = [views._rig_frame(None, g, (56, 28), (56, 28), cameras)[2] for g in groups[1:]]
            trusted, _ = views.temporal_trust(first, current, following, 0)
            self.assertFalse(trusted[20, 12])  # isolated depth spike
            self.assertTrue(trusted[20, 21])   # motion
            self.assertTrue(trusted[20, 31])   # changed surface
            self.assertFalse(trusted[20, 41])  # low confidence

if __name__ == "__main__":
    unittest.main()
