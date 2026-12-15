"""CPU integration tests: real video I/O and scene creation, no model downloads."""
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import av
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from plyfile import PlyData
from scipy.spatial.transform import Rotation
import torch

import download_models as models
import run
from preprocess import projection, runtime, views, wan
from preprocess.views import project_worker, refine_worker
from utils.data_utils import SharedCameraDataset


def record(path, camera, length=3, rate=6, size=(72, 128)):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=rate)
        stream.width, stream.height = size
        for t in range(length):
            image = Image.new("RGB", size, (camera * 80, t * 80, 25))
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


class T4RuntimeTests(unittest.TestCase):
    def test_tuning_switches_reject_ambiguous_values(self):
        for name in ("PREFETCH", "COMPILE", "OVERLAP"):
            with patch.dict(os.environ, {f"SPARSECAM4D_{name}": "yes"}), self.assertRaisesRegex(ValueError, name):
                runtime.preflight_cuda(training_only=True)
        for name in ("VGGT_EDGE", "PROJECTION", "WAN_PRECISION", "WAN_TILE"):
            with patch.dict(os.environ, {f"SPARSECAM4D_{name}": "invalid"}), self.assertRaisesRegex(ValueError, name):
                runtime.capture_settings()

    def test_preflight_checks_each_selected_worker_even_on_training_resume(self):
        gpu = SimpleNamespace(name="Tesla T4", major=7, minor=5, total_memory=15360 * 1024**2)
        with (patch.dict(os.environ, SPARSECAM4D_TRAIN_GPUS="1"),
              patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "device_count", return_value=2) as count,
              patch.object(torch.cuda, "get_device_properties", return_value=gpu) as props,
              patch.object(torch.cuda, "mem_get_info", side_effect=lambda i: ((14 - 3 * i) * 1024**3, gpu.total_memory))):
            with self.assertRaisesRegex(RuntimeError, "cuda:1"):
                runtime.preflight_cuda(training_only=False)
            self.assertEqual(props.call_args_list, [call(0), call(1)])
            runtime.preflight_cuda(training_only=True)
            os.environ["SPARSECAM4D_TRAIN_GPUS"] = "invalid"
            with self.assertRaisesRegex(ValueError, "SPARSECAM4D_TRAIN_GPUS"):
                runtime.preflight_cuda(training_only=True)
            os.environ["SPARSECAM4D_TRAIN_GPUS"] = "auto"
            with patch.dict(os.environ, SPARSECAM4D_TRAIN_MEMORY="invalid"):
                with self.assertRaisesRegex(ValueError, "SPARSECAM4D_TRAIN_MEMORY"):
                    runtime.preflight_cuda(training_only=True)
            with self.assertRaisesRegex(RuntimeError, "cuda:1"):
                runtime.preflight_cuda(training_only=True)
            count.return_value = 1
            self.assertEqual(runtime.training_workers(), 1)
            runtime.preflight_cuda(training_only=False)
            count.return_value = 0
            with self.assertRaisesRegex(RuntimeError, "CUDA_VISIBLE_DEVICES"):
                runtime.preflight_cuda(training_only=False)

    def test_visible_t4_memory_and_architecture_checks(self):
        gpu = SimpleNamespace(name="Tesla T4", major=7, minor=5, total_memory=15360 * 1024**2)
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "get_device_properties", return_value=gpu),
              patch.object(torch.cuda, "mem_get_info", return_value=(14 * 1024**3, gpu.total_memory)) as memory,
              patch.object(torch.cuda, "is_bf16_supported", return_value=False)):
            runtime.check_cuda()
            gpu.minor = 0
            with self.assertRaisesRegex(RuntimeError, "SM 7.5"):
                runtime.check_cuda()
            gpu.minor = 5
            gpu.total_memory = 8 * 1024**3
            with self.assertRaisesRegex(RuntimeError, "16 GB"):
                runtime.check_cuda()
            gpu.total_memory = 15360 * 1024**2
            memory.return_value = (9 * 1024**3, gpu.total_memory)
            with self.assertRaisesRegex(RuntimeError, "Free other GPU"):
                runtime.check_cuda()

    def test_build_overrides_provider_arch_for_knn_and_rasterizer(self):
        with (tempfile.TemporaryDirectory() as tmp, patch.object(runtime, "RUNTIME", Path(tmp)),
              patch.object(runtime, "ENV", Path(tmp)), patch.object(runtime, "download_weights"),
              patch.dict(os.environ, TORCH_CUDA_ARCH_LIST="8.9"), patch.object(runtime, "command") as command):
            (Path(tmp) / "cuda-12.4.1").mkdir()
            builds = []

            def record_build(*args):
                if args[-1] in (runtime.ROOT / "simple-knn", "import train"):
                    builds.append((args[-1], os.environ["TORCH_CUDA_ARCH_LIST"]))

            command.side_effect = record_build
            runtime.prepare_runtime(training_only=True)
            self.assertEqual(builds, [(runtime.ROOT / "simple-knn", "7.5"), ("import train", "7.5")])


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
        killed = subprocess.CalledProcessError(-9, ["python", "-m", "preprocess.views", "refine"])
        with (patch.object(sys, "argv", ["run.py", str(self.videos)]), patch.object(run, "run", side_effect=killed),
              self.assertRaisesRegex(SystemExit, "host/container memory limits and OOM logs")):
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
                (output / "model").mkdir()
                (output / "train.yaml").write_text("fixture")
                (output / "vggt.ply").write_text("fixture")
                (output / "sfm_transforms_extend.json").write_text('[{"file_path":"images/cam00_0000.png"}]')
                run.finish_stage(output, run.PREPARED)
                digest = (output / run.PREPARED).read_text().strip()
                final = output / "model/chkpnt30000.pth"
                final.write_bytes(b"fixture")
                final.with_suffix(".sha256").write_text(f"{digest} 30000 {run.sha256(final)}\n")
            else:
                stages.append((cmd[-1], cmd[3]))

        args = ["run.py", str(root), "--batch", "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run.subprocess, "run", launch)):
            with patch.object(run, "train_scene", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                run.main()
            prepare.assert_called_once_with()
            prepare.reset_mock()
            with patch.object(run, "decode") as decode:
                args.append("--resume")
                run.main()
                run.main()
                decode.assert_not_called()
        prepare.assert_called_once_with()
        self.assertEqual(stages, [(self.scene / f.name, stage) for f in folders
                                  for stage in ("project", "refine", "train")])
        for folder in folders:
            output = self.scene / folder.name
            capture = json.loads((output / "capture.json").read_text())
            self.assertEqual(capture["videos"], [str(p) for p in sorted(folder.iterdir())])
            self.assertEqual((capture["frames"], capture["views_per_gap"]), (3, 1))
            self.assertEqual(capture["size"], [72, 128])
            self.assertEqual(capture["capture_size"], [1280, 720])
            with Image.open(output / "images/cam00_0000.png") as portrait:
                self.assertEqual(portrait.size, (405, 720))
            self.assertEqual(capture["model"], models.WAN_REPO)
            self.assertEqual(capture["revision"], models.WAN_REVISION)
            self.assertEqual(capture["lora"], models.LORA_REPO)
            self.assertEqual(capture["lora_revision"], models.LORA_REVISION)
            self.assertEqual(len(list((output / "images").glob("*.png"))), 15)

    def test_wrapper_to_native_trainer(self):
        for i, path in enumerate(sorted(self.videos.iterdir())):
            record(path, i, size=(1920, 1080))
        originals = {p: p.read_bytes() for p in self.videos.iterdir()}

        def complete(video, observed):
            self.assertEqual(video.shape, (5, 736, 1280, 3))
            self.assertEqual(observed.shape, (5, 736, 1280))
            for array in (video, observed):
                np.testing.assert_array_equal(array[:, 720:], np.broadcast_to(array[:, 719:720], array[:, 720:].shape))
            self.assertFalse(observed[:, 0].any())
            np.testing.assert_allclose(video[:, 200, 140, 1], [0, 80, 80, 80, 80], atol=6)
            return np.full_like(video, 255)  # Must never replace trusted RGB.

        stages = []

        def launch(cmd, *, cwd, check):
            self.assertEqual(cwd, run.ROOT)
            self.assertTrue(check)
            if cmd[1] == "train.py":
                self.assertEqual(cmd[2:], ["--config", self.scene / "train.yaml"])
                stages.append("train")
                return  # No real GPU trainer, so there must be no success report.
            self.assertEqual(cmd[1:3], ["-m", "preprocess.views"])
            stages.append(cmd[3])
            with patch.object(sys, "argv", [str(arg) for arg in cmd[2:]]):
                views.main()

        args = ["run.py", str(self.videos), "--output", str(self.scene), "--frames", "2"]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare,
              patch.object(run, "subprocess", SimpleNamespace(run=launch, CalledProcessError=subprocess.CalledProcessError)),
              patch.object(views, "load_vggt") as load, patch.object(views, "predict_geometry", side_effect=geometry) as predict,
              patch.object(views, "refinement_workers", return_value=1), patch.object(views, "check_cuda"),
              patch.object(torch.cuda, "set_device"),
              patch.object(wan, "WanRefiner") as refiner):
            refiner.return_value.side_effect = complete
            with self.assertRaisesRegex(SystemExit, "without the final checkpoint"):
                run.main()

        self.assertEqual(stages, ["project", "refine", "train"])
        refiner.assert_called_once_with(device="cuda:0", precision="fp32", tile="auto")
        prepare.assert_called_once_with()
        load.assert_called_once_with(device="cuda:0")
        self.assertEqual(predict.call_count, 2)
        for t, call in enumerate(predict.call_args_list):
            self.assertEqual(call.args[1].shape, (3, 294, 518, 3))
            np.testing.assert_allclose(call.args[1][:, 0, 0, 1], [80 * t] * 3, atol=6)
        self.assertEqual(refiner.return_value.call_count, 2)
        self.assertEqual(originals, {p: p.read_bytes() for p in self.videos.iterdir()})
        capture = json.loads((self.scene / "capture.json").read_text())
        self.assertEqual(capture["capture_size"], [1280, 720])
        self.assertEqual((capture["vggt_edge"], capture["projection"], capture["wan_precision"], capture["wan_tile"]),
                         (518, "auto", "fp32", "auto"))
        self.assertEqual((capture["size"], capture["fps"], capture["frames"]), ([1920, 1080], "6", 2))
        self.assertEqual(run.resume_scene(self.scene, capture), ("train", None))
        cfg = OmegaConf.load(self.scene / "train.yaml")
        self.assertEqual(cfg.gaussian_dim, 4)
        self.assertEqual(cfg.batch_size, 2)
        self.assertEqual(cfg.OptimizationParams.iterations, 30_000)
        self.assertEqual(cfg.OptimizationParams.densify_until_num_points, 600_000)
        self.assertGreater(cfg.ModelHiddenParams.distortion_chunk_size, 0)
        self.assertTrue(cfg.ModelParams.video_recovery)
        self.assertTrue(cfg.ModelHiddenParams.train_distortion)
        self.assertEqual(cfg.ModelParams.Ntime, 2)
        self.assertEqual(cfg.target_ts_train, [0, 1])
        self.assertEqual(cfg.ModelParams.resolution, 1)
        self.assertEqual(cfg.ModelParams.camera_downsample, 1)
        self.assertTrue(cfg.ModelParams.dataloader)
        self.assertEqual(cfg.ModelParams.loader_workers, 0)
        self.assertLess(cfg.ModelParams.rgb_cache_mib * 1024**2, 9 * 204 * 1280 * 720 * 3)
        cloud = PlyData.read(self.scene / cfg.ModelParams.ply_file)["vertex"]
        self.assertGreater(len(cloud), 0)
        self.assertLessEqual(len(cloud), cfg.num_pts)
        records = json.loads((self.scene / cfg.ModelParams.transforms_file).read_text())
        self.assertEqual(len(records), 10)
        for t in range(2):
            same_time = [c for c in records if c["time"] == t / 2]
            self.assertEqual([c["id"] for c in same_time], list(range(5)))
            self.assertEqual([c["is_true_image"] for c in same_time], [1, 1, 1, 0, 0])
            np.testing.assert_allclose([c["time_pseudo"] for c in same_time], [0, 0, 0, .2, .6])
            diffusion = self.scene / f"preprocess/time_{t:04d}/diffusion"
            self.assertEqual(len(list(diffusion.glob("*.png"))), 5 if t == 0 else 2)
            for i, c in enumerate(same_time):
                self.assertNotIn("depth_path", c)
                self.assertEqual((c["width"], c["height"]), (1280, 720))
                np.testing.assert_allclose([c["fx"], c["fy"], c["cx"], c["cy"]], [1280, 720, 640, 360])
                with Image.open(self.scene / c["file_path"]) as image:
                    self.assertEqual(image.size, (1280, 720))
                    self.assertEqual(image.mode, "RGB")
                if i < 3:
                    self.assertEqual(c["file_path"], f"images/cam{i:02d}_{t:04d}.png")
                    if t == 0:
                        self.assertEqual((self.scene / c["file_path"]).read_bytes(),
                                         (diffusion / f"frame_{2*i:05d}.png").read_bytes())
                else:
                    self.assertEqual(self.scene / c["file_path"], diffusion / f"frame_{2*(i-3)+1:05d}.png")
                    np.testing.assert_allclose(c["position"], [0.05 + 0.1 * (i - 3), 0, 0])
                    with Image.open(self.scene / c["file_path"]) as image:
                        completed = np.asarray(image)
                    with Image.open(diffusion.parent / "projected" / Path(c["file_path"]).name) as image:
                        rgba = np.asarray(image)
                    self.assertEqual(rgba.shape, (720, 1280, 4))
                    observed = rgba[..., 3] == 255
                    np.testing.assert_array_equal(completed[observed], rgba[observed, :3])
                    self.assertTrue((completed[~observed] == 255).all())
        cameras = [SimpleNamespace(image_path=self.scene / c["file_path"], meta_only=True,
                                   is_true_image=c["is_true_image"], resolution=(c["width"], c["height"]))
                   for c in records]
        data = SharedCameraDataset(cameras, True, None, None, cache_activate=False, rgb_cache_mib=1)
        for rgb, _, mask in data.__getitems__([0, len(data) - 1]):
            self.assertEqual(rgb.shape, (3, 720, 1280))
            self.assertEqual(mask.shape, (1, 720, 1280))

    def test_stored_preprocessing_policy_survives_resume_without_changing_old_720p_receipts(self):
        options = dict(SPARSECAM4D_VGGT_EDGE="672", SPARSECAM4D_PROJECTION="cuda",
                       SPARSECAM4D_WAN_PRECISION="fp16", SPARSECAM4D_WAN_TILE="256")
        args = ["run.py", str(self.videos), "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime"), patch.object(run, "train_scene") as train):
            with patch.dict(os.environ, options):
                run.main()
            args.append("--resume")
            manifest = self.scene / "capture.json"
            capture = json.loads(manifest.read_text())
            self.assertEqual(runtime.capture_settings(capture),
                             dict(vggt_edge=672, projection="cuda", wan_precision="fp16", wan_tile="256"))
            run.main()
            train.assert_called_with(self.scene, "project", None)
            train.reset_mock()
            for var, conflict in zip(options, ("518", "cpu", "fp32", "auto")):
                with patch.dict(os.environ, {var: conflict}), self.assertRaisesRegex(SystemExit, var):
                    run.main()
            train.assert_not_called()
            for key in runtime.capture_settings(capture):
                del capture[key]
            manifest.write_text(json.dumps(capture))
            run.finish_stage(self.scene, run.EXTRACTED)
            digest = run.stage_digest(self.scene, run.EXTRACTED)
            run.main()
            self.assertEqual(runtime.capture_settings(capture),
                             dict(vggt_edge=518, projection="cpu", wan_precision="fp32", wan_tile="256"))
            with patch.dict(os.environ, SPARSECAM4D_PROJECTION="auto"), self.assertRaisesRegex(SystemExit, "conflicts"):
                run.main()
            self.assertEqual(run.stage_digest(self.scene, run.EXTRACTED), digest)

    def test_resume_refuses_legacy_or_different_capture_profile_even_with_a_valid_receipt(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run, "train_scene") as train):
            run.main()
            manifest = self.scene / "capture.json"
            capture = json.loads(manifest.read_text())
            del capture["capture_size"]
            train.reset_mock()
            prepare.reset_mock()
            args.append("--resume")
            for profile in (None, [832, 480], [1280, 704]):
                if profile:
                    capture["capture_size"] = profile
                manifest.write_text(json.dumps(capture))
                run.finish_stage(self.scene, run.EXTRACTED)
                before = run.stage_digest(self.scene, run.EXTRACTED)
                with self.assertRaisesRegex(SystemExit, "1280x720.*fresh --output"):
                    run.main()
                self.assertEqual(run.stage_digest(self.scene, run.EXTRACTED), before)
            prepare.assert_not_called()
            train.assert_not_called()

    def test_resume_skips_finished_stages_and_rejects_changed_input_or_views(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run, "train_scene") as train):
            run.main()
            args.append("--resume")
            with patch.object(run, "decode", side_effect=AssertionError("decoded twice")):
                run.main()
                train.assert_called_with(self.scene, "project", None)
                (self.scene / "vggt.ply").write_bytes(b"ply")
                anchor = self.scene / views.ANCHOR_FILE
                anchor.parent.mkdir(parents=True)
                anchor.write_text('[{"file_path":"diffusion/frame_00001.png","is_true_image":0}]')
                for t in range(3):
                    path = self.scene / f"preprocess/time_{t:04d}/projected/frame_00001.png"
                    path.parent.mkdir(parents=True)
                    path.write_bytes(b"projection")
                run.finish_stage(self.scene, run.PROJECTED)
                run.main()
                train.assert_called_with(self.scene, "refine", None)
                (self.scene / "train.yaml").write_text("fixture")
                (self.scene / views.TRANSFORMS_FILE).write_text('[{"file_path":"images/cam00_0000.png"}]')
                run.finish_stage(self.scene, run.PREPARED)
                run.main()
                train.assert_called_with(self.scene, "train", None)
                prepare.assert_called_with(training_only=True)
                model = self.scene / "model"
                model.mkdir()
                checkpoint = model / "chkpnt7000.pth"
                checkpoint.write_bytes(b"valid")
                digest = (self.scene / run.PREPARED).read_text().strip()
                checkpoint.with_suffix(".sha256").write_text(f"{digest} 7000 {run.sha256(checkpoint)}\n")
                legacy = model / "recovery-8000.pth"
                legacy.write_bytes(b"legacy")
                legacy.with_suffix(".sha256").write_text(f"{digest} 8000 {run.sha256(legacy)}\n")
                run.main()
                train.assert_called_with(self.scene, "train", legacy)
                legacy.write_bytes(b"partial")
                run.main()
                train.assert_called_with(self.scene, "train", checkpoint)
                prepare.reset_mock()
                train.reset_mock()
                args.extend(["--views-per-gap", "2"])
                with self.assertRaisesRegex(SystemExit, "settings changed"):
                    run.main()
                del args[-2:]
                (self.scene / "images/cam00_0000.png").write_bytes(b"changed")
                with self.assertRaisesRegex(SystemExit, "corrupt scene"):
                    run.main()
                record(self.videos / "view 0.mp4", 0, length=4)
                with self.assertRaisesRegex(SystemExit, "Recordings"):
                    run.main()
                prepare.assert_not_called()
                train.assert_not_called()
        (model / "preview15000.mp4").write_bytes(b"old export")
        (model / "chkpnt30000.pth").write_bytes(b"incomplete final checkpoint without receipt")
        with patch.object(run.subprocess, "run") as launch, self.assertRaisesRegex(RuntimeError, "final checkpoint"):
            run.train_scene(self.scene, "train", checkpoint)
        launch.assert_called_once_with([sys.executable, "train.py", "--config", self.scene / "train.yaml",
                                        "--start_checkpoint", checkpoint], cwd=run.ROOT, check=True)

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


def cpu_project_worker(rank, scene, frames, views_per_gap, size, groups, rig_ready, settings, *, barrier=None, failure=None):
    """Keep the actual scheduling, calibration, scale alignment, masking and writes."""
    seen = []

    def predict(model, rgb):
        t = int(rgb[0, 0, 0, 1])
        seen.append(t)
        np.testing.assert_array_equal(rgb[:, 0, 0, 0], np.arange(5))
        np.testing.assert_array_equal(rgb[:, 0, 0, 1], [t] * 5)
        if barrier is not None and t in (1, 2):
            barrier.wait()  # Both workers must be doing inference concurrently.
        if failure == "calibration" and t == 0:
            raise KeyboardInterrupt
        poses, k, depth, confidence = geometry(model, rgb)
        poses[:, 0, 3] = poses[:, 0, 3] * (t + 1) + 3 * t
        k[:, 0, 0] *= t + 1
        depth *= t + 1
        if failure == "coverage" and t == 1:
            confidence[:, rgb.shape[1] // 8 + 1:] = 0
        return poses, k, depth, confidence

    with (patch.object(torch.cuda, "set_device") as select, patch.object(views, "check_cuda") as check,
          patch.object(views, "load_vggt") as load, patch.object(views, "predict_geometry", predict),
          patch.object(views, "save_calibration", wraps=views.save_calibration) as save):
        project_worker(rank, scene, frames, views_per_gap, size, groups, rig_ready, settings)
        select.assert_called_once_with(rank)
        check.assert_called_once_with(rank)
        load.assert_called_once_with(device=f"cuda:{rank}")
        if rank == 0:
            save.assert_called_once()
        else:
            save.assert_not_called()
        (scene / f"vggt-{rank}").write_text(json.dumps([os.environ["CUDA_VISIBLE_DEVICES"], seen]))


def cpu_worker(rank, scene, groups, frames, load_lock, settings):
    """Run the real worker in a spawned CPU process with only CUDA and inference replaced."""
    generator = torch.Generator()

    def complete(video, mask):
        return torch.randint(256, video.shape, dtype=torch.uint8, generator=generator).numpy()

    with (patch.object(torch.cuda, "set_device") as select, patch.object(views, "check_cuda") as check,
          patch.object(wan, "WanRefiner", return_value=Mock(generator=generator, side_effect=complete)) as load):
        refine_worker(rank, scene, groups, frames, load_lock, settings)
        select.assert_called_once_with(rank)
        check.assert_called_once_with(rank)
        load.assert_called_once_with(device=f"cuda:{rank}", precision=settings["wan_precision"], tile=settings["wan_tile"])
        (scene / f"worker-{rank}").write_text(json.dumps({
            "mask": os.environ["CUDA_VISIBLE_DEVICES"], "ids": [c["id"] for c in groups[rank]],
        }))


class ProjectionTests(unittest.TestCase):
    def test_tensor_unprojection_filters_invalid_rows_before_calibration(self):
        camera = dict(width=4, height=2, fx=1, fy=1, cx=0, cy=0, transform_matrix=np.eye(4).tolist())
        depth = np.array([[1, 0, np.nan, 3], [np.inf, -1, 2, np.finfo(np.float32).max]], np.float32)
        colors = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        trusted = np.ones((2, 4), bool)
        trusted[0, 3] = False
        xyz, rgb, mask = projection.unproject_tensor(camera, colors, depth, trusted, "cpu")
        np.testing.assert_array_equal(xyz, [[0, 0, 1], [9, 0, 3], [4, 2, 2]])
        np.testing.assert_array_equal(rgb, colors.reshape(-1, 3)[[0, 3, 6]])
        self.assertEqual(mask.tolist(), [True, False, True])
        blank = projection.project_tensor(camera, xyz[:0], rgb[:0], mask[:0])
        np.testing.assert_array_equal(blank, np.zeros((2, 4, 4), dtype=np.uint8))

    def test_tensor_rasterizer_matches_cpu_across_chunk_ties_occluders_and_invalid_depth(self):
        camera = dict(width=4, height=2, fx=1, fy=1, cx=0, cy=0, transform_matrix=np.eye(4).tolist())
        points = np.array([[0, 0, 1], [2, 0, 2], [2, 0, 1], [0, 0, 1], [1, 0, 1],
                           [2, 0, 1], [0, 0, -1], [np.nan, 0, 1], [90, 0, 1]], np.float32)
        colors = np.arange(3 * len(points), dtype=np.uint8).reshape(-1, 3)
        trusted = np.array([True, True, True, True, False, False, True, True, True])
        reference = views.project(camera, points, colors, trusted)
        self.assertEqual(reference[0, :, 3].tolist(), [255, 0, 255, 0])
        np.testing.assert_array_equal(reference[0, 0, :3], colors[3])
        for chunk in (1, 3, len(points)):
            actual = projection.project_tensor(camera, *(torch.tensor(x) for x in (points, colors, trusted)),
                                               chunk_size=chunk)
            np.testing.assert_array_equal(actual, reference)

    def compare_group(self, device):
        images = np.random.default_rng(42).integers(0, 256, (5, 90, 160, 3), dtype=np.uint8)
        poses, k, depth, conf = geometry(None, images[:, ::2, ::2])
        depth[1, 3:6] = np.nan
        cameras = views.camera_path(poses, k, (80, 45), (160, 90), 1)
        group = cameras[::2], images, depth, conf, cameras[1::2], True
        reference, masks = views.project_group(*group)
        calibration, projected = views.project_group(*group, device=device)
        np.testing.assert_allclose(calibration[0], reference[0], atol=1e-6)
        np.testing.assert_array_equal(calibration[1], reference[1])
        np.testing.assert_array_equal(projected, masks)

    def test_tensor_calibration_depth_scaling_and_projection(self):
        self.compare_group("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_projection(self):
        self.compare_group("cuda:0")

    def test_auto_retries_only_projection_oom_and_explicit_cuda_fails_closed(self):
        with (patch.object(views, "project_group", side_effect=[torch.cuda.OutOfMemoryError(), "cpu"]) as project,
              patch.object(torch.cuda, "empty_cache")):
            self.assertEqual(views.project_with_fallback(("same",), "auto", "cuda:1", 42), "cpu")
            self.assertEqual(project.call_args_list, [call("same", device="cuda:1"), call("same")])
        with patch.object(views, "project_group", side_effect=torch.cuda.OutOfMemoryError):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                views.project_with_fallback((), "cuda", "cuda:0", 0)

    def test_high_detail_targets_correct_worker_and_patch_aligned_shape(self):
        settings = dict(vggt_edge=672, projection="auto")
        with (patch.object(torch.cuda, "set_device"), patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(views, "load_vggt"), patch.object(views, "check_cuda"),
              patch.object(views, "project_timestamp") as project):
            project_worker(0, None, [[0] * 5], 1, (1280, 720), [range(1)], None, settings)
            self.assertEqual(project.call_args.args[5], (672, 378))
            self.assertEqual(project.call_args.args[-2:], ("auto", "cuda:0"))

    def test_vggt_parallel_projection_failures_resume_and_match_serial_for_uneven_groups(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-b,GPU-a"):
            scene = Path(tmp).resolve()
            capture = dict(model=models.WAN_REPO, revision=models.WAN_REVISION, lora=models.LORA_REPO,
                           lora_revision=models.LORA_REVISION, videos=list(range(5)), frames=5, views_per_gap=1,
                           capture_size=list(runtime.CAPTURE_SIZE))
            (scene / "capture.json").write_text(json.dumps(capture))
            (scene / "images").mkdir()
            for camera in range(5):
                for t in range(5):
                    Image.new("RGB", (32, 16), (camera, t, 42)).save(scene / f"images/cam{camera:02d}_{t:04d}.png")
            run.finish_stage(scene, run.EXTRACTED)

            def project(workers, **options):
                with (patch.object(sys, "argv", ["views", "project", str(scene)]),
                      patch.object(views, "refinement_workers", return_value=workers),
                      patch.object(views, "project_worker", partial(cpu_project_worker, **options))):
                    views.main()

            for failure, error in (("calibration", "Interrupted VGGT worker on cuda:0"),
                                   ("coverage", "Insufficient projection coverage.*time 1")):
                with self.assertRaisesRegex(torch.multiprocessing.ProcessRaisedException, error):
                    project(2, failure=failure)
                self.assertFalse((scene / run.PROJECTED).exists())
                self.assertEqual(run.resume_scene(scene, capture), ("project", None))

            (scene / views.ANCHOR_FILE).write_text("stale calibration")
            project(2, barrier=torch.multiprocessing.get_context("spawn").Barrier(2, timeout=20))
            self.assertEqual(run.resume_scene(scene, capture), ("refine", None))
            for rank, expected in enumerate(([0, 2, 4], [1, 3])):
                self.assertEqual(json.loads((scene / f"vggt-{rank}").read_text()), ["GPU-b,GPU-a", expected])
            digest = (scene / run.PROJECTED).read_text()
            copies = {p: run.sha256(p) for p in scene.glob("preprocess/*/diffusion/*.png")}
            self.assertEqual(len(copies), 5)
            self.assertTrue(all(p.parent.parent.name == "time_0000" for p in copies))
            self.assertEqual(len(list(scene.glob("preprocess/*/projected/*.png"))), 20)
            for path in [*copies, *scene.glob("preprocess/*/projected/*.png"), scene / views.CLOUD_FILE,
                         scene / views.ANCHOR_FILE, scene / run.PROJECTED]:
                path.unlink()
            project(1)
            self.assertEqual((scene / run.PROJECTED).read_text(), digest)
            self.assertEqual({p: run.sha256(p) for p in copies}, copies)

    def test_two_workers_fail_closed_then_replay_the_same_views_as_one_worker(self):
        poses, k, *_ = geometry(None, np.zeros((5, 8, 8, 3)))
        cameras = views.camera_path(poses, k, (8, 8), (8, 8), 1)
        frames = 204  # Cookie Toy: 13 overlapping windows per virtual camera, including a padded tail
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-b,GPU-a"):
            scene = Path(tmp).resolve()
            capture = dict(model=models.WAN_REPO, revision=models.WAN_REVISION, lora=models.LORA_REPO,
                           lora_revision=models.LORA_REVISION, videos=list(range(5)), frames=frames, views_per_gap=1,
                           capture_size=list(runtime.CAPTURE_SIZE))
            (scene / "capture.json").write_text(json.dumps(capture))
            (scene / "vggt.ply").write_bytes(b"cloud")
            (scene / "images").mkdir()
            rgba = Image.new("RGBA", (8, 8), (12, 34, 56, 255))
            rgba.putpixel((0, 0), (0, 0, 0, 0))
            for t in range(frames):
                workspace = scene / f"preprocess/time_{t:04d}"
                (workspace / "diffusion").mkdir(parents=True)
                (workspace / "projected").mkdir()
                for cam in cameras:
                    if cam["is_true_image"]:
                        (scene / f"images/cam{cam['id']//2:02d}_{t:04d}.png").write_bytes(b"anchor")
                    else:
                        rgba.save(views.projection_path(scene, t, cam))
            (scene / views.ANCHOR_FILE).write_text(json.dumps(cameras))
            run.finish_stage(scene, run.PROJECTED)
            broken = views.projection_path(scene, 17, cameras[7])
            broken.write_bytes(b"corrupt")
            with (patch.object(sys, "argv", ["views", "refine", str(scene)]),
                  patch.object(views, "refinement_workers", return_value=2),
                  patch.object(views, "refine_worker", cpu_worker),
                  patch.object(views, "finish_scene", wraps=views.finish_scene) as finish):
                with self.assertRaisesRegex(torch.multiprocessing.ProcessRaisedException, "cannot identify image"):
                    views.main()
                finish.assert_not_called()
                self.assertFalse((scene / run.PREPARED).exists())
                rgba.save(broken)
                self.assertEqual(run.resume_scene(scene, capture), ("refine", None))
                views.main()
                finish.assert_called_once()
            for rank, ids in enumerate(([1, 5], [3, 7])):
                self.assertEqual(json.loads((scene / f"worker-{rank}").read_text()),
                                 {"mask": "GPU-b,GPU-a", "ids": ids})
            dual = (scene / run.PREPARED).read_text().strip()
            files = sorted(scene.glob("preprocess/*/diffusion/*.png"))
            self.assertEqual(len(files), 4 * frames)
            self.assertEqual(len({run.sha256(p) for p in files[:4]}), 4)
            for path in files:
                path.unlink()
            with (patch.object(views, "refinement_workers", return_value=1),
                  patch.object(views, "refine_worker", cpu_worker)):
                views.refine_scene(scene, cameras, frames)
            self.assertEqual(run.stage_digest(scene, run.PREPARED), dual)

    def test_geometry_uses_all_five_views_in_fp32_with_native_attention(self):
        class Geometry(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(()))

            def forward(self, images):
                self.inputs = images
                self.backends = (torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.math_sdp_enabled())
                depth = images[:, 0].unsqueeze(0) * self.scale
                return {"pose_enc": torch.ones(1, len(images), 9), "depth": depth[..., None], "depth_conf": depth}

        model = Geometry()
        poses = torch.eye(4).repeat(1, 5, 1, 1)
        poses[0, :, 0, 3] = torch.arange(5)
        intrinsics = torch.eye(3).repeat(1, 5, 1, 1)
        pose = SimpleNamespace(pose_encoding_to_extri_intri=lambda *args: (poses[:, :, :3], intrinsics))
        with patch.dict(sys.modules, {"vggt.utils.pose_enc": pose}):
            _, _, depth, confidence = views.predict_geometry(model, np.full((5, 14, 28, 3), 255, np.uint8))
        self.assertEqual(model.backends, (False, True))
        torch.testing.assert_close(model.inputs, torch.ones(5, 3, 14, 28))
        np.testing.assert_array_equal(depth, np.ones((5, 14, 28)))
        np.testing.assert_array_equal(confidence, depth)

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
        target = dict(width=7, height=5, fx=6, fy=8, cx=2, cy=3,
                      transform_matrix=[[0, -1, 0, 4], [1, 0, 0, 1], [0, 0, 1, -3], [0, 0, 0, 1]])
        # Same target ray at twice the distance, a point behind and one outside.
        points = np.vstack([points, [6, 5, 5], [4, 1, -4], [100, 1, 1]])
        colors = np.vstack([colors, np.zeros((3, 3), dtype=np.uint8)])
        trusted = np.append(trusted, [True, True, True])
        rgba = views.project(target, points, colors, trusted)
        self.assertEqual(np.count_nonzero(rgba[..., 3]), 1)
        np.testing.assert_array_equal(rgba[1, 5], [5, 80, 255, 255])
        trusted[0] = False
        self.assertFalse(views.project(target, points, colors, trusted).any())
        with self.assertRaisesRegex(ValueError, "No valid VGGT depth"):
            views.unproject(source, rgb, depth, np.zeros_like(depth))

    def test_independent_depth_scales_align_to_fixed_baselines(self):
        poses, k, *_ = geometry(None, np.zeros((3, 10, 10, 3)))
        anchors = views.camera_path(poses, k, (10, 10), (10, 10), 0)
        poses[:, :3, 3] *= 4
        poses[:, :3, 3] += 7
        self.assertAlmostEqual(views.depth_scale(anchors, poses), 0.25)
        poses[-1, 0, 3] += 8
        with self.assertRaisesRegex(ValueError, "baseline ratios"):
            views.depth_scale(anchors, poses)

    def test_motion_uses_fresh_depth_but_not_a_new_rig(self):
        def predict(model, rgb):
            poses, k, depth, confidence = geometry(model, rgb)
            t = int(rgb[0, 0, 0, 1])
            scale = 1 + 2 * t
            poses[:, 0, 3] = np.arange(3) * scale + t * 10
            k[:, 0, 0] *= t + 1
            depth[:] = 8 * scale
            depth[0] = (4 if t == 0 else 2) * scale
            return poses, k, depth, np.ones_like(confidence)

        with (tempfile.TemporaryDirectory() as tmp, patch.object(views, "load_vggt") as load,
              patch.object(views, "refinement_workers", return_value=2), patch.object(views, "check_cuda"),
              patch.object(torch.cuda, "set_device"),
              patch.object(views, "predict_geometry", side_effect=predict)):
            scene = Path(tmp)
            files = {i: [scene / f"{i}_{t}.png" for t in range(2)] for i in range(3)}
            for i, paths in files.items():
                for t, path in enumerate(paths):
                    image = Image.new("RGB", (32, 16), (0, t, 0))
                    if i == 0:
                        image.putpixel((18, 8), (255, t, 0))
                    image.save(path)
            views.project_scene(scene, files, 1)
            load.assert_called_once_with(device="cuda:0")  # Only one timestamp follows calibration.
            for t, x in enumerate([14, 10]):
                path = scene / f"preprocess/time_{t:04d}/projected/frame_00001.png"
                with Image.open(path) as image:
                    self.assertEqual(image.getpixel((x, 8)), (255, t, 0, 255))

    def test_overlap_and_padded_tail_are_not_extra_training_frames(self):
        cam = dict(width=37, height=16, is_true_image=0, file_path="diffusion/frame_00001.png", id=1)
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp)
            for t in range(18):
                path = views.projection_path(scene, t, cam)
                path.parent.mkdir(parents=True)
                (path.parent.parent / "diffusion").mkdir()
                rgba = np.full((16, 37, 4), (t, 0, 0, 255), dtype=np.uint8)
                rgba[:, 0] = 0
                Image.fromarray(rgba).save(path)

            def refine(video, mask):
                if len(video) == 17:
                    self.assertEqual(video.shape, (17, 32, 64, 3))
                    np.testing.assert_array_equal(video[:, 0, 0, 0], np.arange(17))
                    return np.full_like(video, 200)
                self.assertEqual(video.shape, (5, 32, 64, 3))
                self.assertTrue(mask[0].all())
                np.testing.assert_array_equal(video[:, 0, 0, 0], [200, 17, 17, 17, 17])
                return np.full_like(video, 210)

            with self.assertRaisesRegex(RuntimeError, "Invalid Wan2.2 output"):
                views.refine_views(Mock(side_effect=lambda video, mask: video[:-1]), scene, [cam], 18)
            self.assertEqual(list(scene.glob("preprocess/*/diffusion/*.png")), [])
            views.refine_views(Mock(side_effect=refine), scene, [cam], 18)
            paths = sorted(scene.glob("preprocess/*/diffusion/*.png"))
            self.assertEqual(len(paths), 18)
            for t, path in enumerate(paths):
                with Image.open(path) as image:
                    self.assertEqual(image.size, (37, 16))
                    self.assertEqual(image.getpixel((1, 0)), (t, 0, 0))
                    self.assertEqual(image.getpixel((0, 0))[0], 200 if t < 17 else 210)
            Image.new("RGBA", (37, 16)).save(views.projection_path(scene, 0, cam))
            with self.assertRaisesRegex(ValueError, "Insufficient observed"):
                views.read_projection(scene, 0, cam)


if __name__ == "__main__":
    unittest.main()
