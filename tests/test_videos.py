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
from plyfile import PlyData
from scipy.spatial.transform import Rotation
import torch

import download_models as models
import run
from preprocess import views, wan
from utils.data_utils import DeviceImageCache, SharedCameraDataset


def record(path, camera, length=3, rate=6, size=(72, 128)):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=rate)
        stream.width, stream.height = size
        for t in range(length):
            image = Image.new("RGB", size, (camera * 80, t * 80, 25))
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
            prepare.assert_called_once_with(training_only=False, wan=False, lpips=False)
            prepare.reset_mock()
            with patch.object(run, "decode") as decode:
                args.append("--resume")
                run.main()
                run.main()
                decode.assert_not_called()
        prepare.assert_called_once_with(training_only=False, wan=False, lpips=False)
        self.assertEqual(stages, [(self.scene / f.name, stage) for f in folders
                                  for stage in ("project", "refine", "train")])
        for folder in folders:
            output = self.scene / folder.name
            self.assertFalse(list((output / "model").glob("*.mp4")))
            capture = json.loads((output / "capture.json").read_text())
            self.assertEqual(capture["videos"], [str(p) for p in sorted(folder.iterdir())])
            self.assertEqual(capture["size"], [72, 128])
            self.assertEqual(capture["capture_size"], [1280, 720])
            with Image.open(output / "images/cam00_0000.png") as portrait:
                self.assertEqual(portrait.size, (405, 720))
            self.assertEqual((capture["frames"], capture["views_per_gap"]), (3, 1))
            self.assertEqual(capture["virtual_supervision"], "consensus")
            self.assertEqual(capture["model"], models.WAN_REPO)
            self.assertEqual(capture["revision"], models.WAN_REVISION)
            self.assertEqual(capture["lora"], models.LORA_REPO)
            self.assertEqual(capture["lora_revision"], models.LORA_REVISION)
            self.assertEqual(len(list((output / "images").glob("*.png"))), 15)

    def test_default_consensus_uses_verified_rgba_targets_without_wan(self):
        for path in self.videos.iterdir():
            record(path, 0, size=(1280, 720))
        args = ["run.py", str(self.videos), "--output", str(self.scene), "--frames", "2"]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run, "train_scene"),
              patch.object(views, "load_vggt"), patch.object(views, "predict_geometry", side_effect=geometry),
              patch.object(wan, "WanRefiner") as refine, patch.dict(os.environ, SPARSECAM4D_PROJECTION="cpu")):
            run.main()
            prepare.assert_called_once_with(training_only=False, wan=False, lpips=False)
            capture = json.loads((self.scene / "capture.json").read_text())
            self.assertEqual(capture["virtual_supervision"], "consensus")
            for stage in ("project", "refine"):
                with patch.object(sys, "argv", ["views", stage, str(self.scene)]):
                    views.main()
            refine.assert_not_called()
            self.assertEqual(run.resume_scene(self.scene, capture), ("train", None))
            args.append("--resume")
            run.main()
            prepare.assert_called_with(training_only=True, wan=False, lpips=False)
        cfg = OmegaConf.load(self.scene / "train.yaml")
        self.assertTrue(cfg.ModelParams.consensus_views)
        self.assertEqual(cfg.OptimizationParams.lambda_lpips, 0)
        self.assertEqual(cfg.OptimizationParams.iterations, 30_000)
        self.assertEqual(cfg.OptimizationParams.densify_until_num_points, 600_000)
        records = json.loads((self.scene / views.TRANSFORMS_FILE).read_text())
        real = [r for r in records if r["is_true_image"]]
        virtual = [r for r in records if not r["is_true_image"]]
        self.assertEqual([r["file_path"] for r in real],
                         [f"images/cam{i:02d}_{t:04d}.png" for i in range(3) for t in range(2)])
        self.assertEqual(len(virtual), 4)
        self.assertTrue(all("/projected/" in r["file_path"] for r in virtual))
        path = self.scene / virtual[-1]["file_path"]
        with Image.open(path) as image:
            self.assertEqual((image.size, image.mode), ((1280, 720), "RGBA"))
            rgba = torch.from_numpy(np.array(image)).permute(2, 0, 1)
        self.assertEqual(set(np.unique(rgba[3].numpy())), {0, 255})
        view = SimpleNamespace(image_path=path, resolution=(1280, 720), meta_only=True, is_true_image=False)
        data = SharedCameraDataset([view], True, None, None, cache_activate=False, rgb_cache_mib=4, consensus=True)
        cache = DeviceImageCache("cpu", [view], consensus=True)
        self.assertEqual(cache.demand, rgba.nbytes)
        cache.resize(cache.demand)
        for rgb, _, mask in (data[0], cache.sample(data, view), cache.sample(data, view)):
            torch.testing.assert_close(torch.cat((rgb, mask)), rgba / 255., rtol=0, atol=0)
        self.assertFalse(data.rgb_cache)
        self.assertEqual((cache.hits["RGB"], cache.used), (1, rgba.nbytes))
        cache.resize(rgba.nbytes - 1)
        self.assertFalse(cache.entries)
        cache.sample(data, view)
        self.assertEqual(data.rgb_cache_free, 4 * 1024**2 - rgba.nbytes)
        Image.new("RGB", view.resolution).save(path)
        with self.assertRaisesRegex(ValueError, "corrupt scene"):
            run.resume_scene(self.scene, capture)
        with self.assertRaisesRegex(ValueError, "RGBA projection"):
            data.decode_image(view, True)

    def test_720p_wrapper_to_native_trainer(self):
        self.check_720p_scene(518)

    def test_high_detail_720p_wrapper_uses_patch_aligned_grid_and_tensor_projection(self):
        with (patch.dict(os.environ, SPARSECAM4D_VGGT_EDGE="672", SPARSECAM4D_PROJECTION="cuda"),
              patch.object(views, "projection_device", return_value="cpu") as select,
              patch.object(views, "project", side_effect=AssertionError("NumPy rasterizer ran"))):
            self.check_720p_scene(672)
            select.assert_called_once_with("cuda")

    @patch.dict(os.environ, SPARSECAM4D_VIRTUAL_SUPERVISION="wan")
    def check_720p_scene(self, edge):
        for path in self.videos.iterdir():
            record(path, 0, size=(1280, 720))
        originals = {p: p.read_bytes() for p in self.videos.iterdir()}
        with av.open(str(self.videos / "view 0.mp4")) as source:
            first = np.asarray(next(source.decode(video=0)).to_image())

        def complete(video, observed):
            self.assertEqual(video.shape, (5, 736, 1280, 3))
            self.assertEqual(observed.shape, video.shape[:3])
            self.assertFalse(observed[:, 0].any())
            self.assertTrue(observed[:2, 719, 128:-128].all())
            self.assertTrue((video[:, 720:] == video[:, 719:720]).all())
            self.assertFalse(observed[:, 720:].any())
            self.assertFalse(observed[2:].any())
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
            self.assertEqual(run.resume_scene(self.scene, {}), (cmd[3], None))
            with patch.object(sys, "argv", [str(arg) for arg in cmd[2:]]):
                views.main()

        args = ["run.py", str(self.videos), "--output", str(self.scene), "--frames", "2"]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run.subprocess, "run", launch),
              patch.object(views, "load_vggt") as load, patch.object(views, "predict_geometry", side_effect=geometry) as predict,
              patch.object(wan, "WanRefiner") as refiner):
            refiner.return_value.side_effect = complete
            with self.assertRaisesRegex(SystemExit, "without the final checkpoint"):
                run.main()

        capture = json.loads((self.scene / "capture.json").read_text())
        self.assertEqual(capture["wan_refinement"], run.WAN_REFINEMENT)
        self.assertEqual(capture["vggt_edge"], edge)
        self.assertEqual(capture["projection"], "cuda" if edge == 672 else "auto")
        self.assertEqual(stages, ["project", "refine", "train"])
        prepare.assert_called_once_with(training_only=False, wan=True, lpips=False)
        with (patch.object(sys, "argv", [*args, "--resume"]), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run, "train_scene") as train):
            run.main()
            train.assert_called_once_with(self.scene, "train", None)
            prepare.assert_called_once_with(training_only=True, wan=False, lpips=False)
        load.assert_called_once_with()
        self.assertEqual(predict.call_count, 2)
        for t, call in enumerate(predict.call_args_list):
            self.assertEqual(call.args[1].shape, (3, 378 if edge == 672 else 294, edge, 3))
            np.testing.assert_allclose(call.args[1][:, 0, 0, 1], [80 * t] * 3, atol=6)
        self.assertEqual(refiner.return_value.call_count, 2)
        for call in refiner.return_value.call_args_list:
            np.testing.assert_allclose(call.args[0][:, 200, 140, 1], [0, 80, 80, 80, 80], atol=6)
        self.assertEqual(originals, {p: p.read_bytes() for p in self.videos.iterdir()})
        with Image.open(self.scene / "images/cam00_0000.png") as anchor:
            np.testing.assert_array_equal(np.asarray(anchor), first)
        cfg = OmegaConf.load(self.scene / "train.yaml")
        self.assertEqual(cfg.gaussian_dim, 4)
        self.assertEqual(cfg.OptimizationParams.iterations, 30_000)
        self.assertEqual((cfg.batch_size, cfg.ModelParams.resolution), (2, 1))
        self.assertTrue(cfg.ModelParams.video_recovery)
        self.assertTrue(cfg.ModelParams.consensus_views)
        self.assertEqual(cfg.OptimizationParams.lambda_lpips, 0)
        self.assertTrue(cfg.ModelHiddenParams.train_distortion)
        self.assertEqual(cfg.ModelParams.Ntime, 2)
        self.assertEqual(cfg.target_ts_train, [0, 1])
        self.assertEqual(cfg.ModelParams.camera_downsample, 1)
        self.assertTrue(cfg.ModelParams.dataloader)
        self.assertEqual(cfg.ModelParams.loader_workers, 0)
        self.assertEqual(cfg.ModelParams.rgb_cache_mib, 2304)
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
            for i, c in enumerate(same_time):
                self.assertNotIn("depth_path", c)
                self.assertEqual((c["width"], c["height"]), (1280, 720))
                np.testing.assert_allclose([c["fx"], c["fy"], c["cx"], c["cy"]], [1280, 720, 640, 360])
                with Image.open(self.scene / c["file_path"]) as image:
                    self.assertEqual(image.size, (1280, 720))
                if i < 3:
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
                    if i == 3 and t == 0:
                        # The two nearest cameras shift by +/-32 pixels. One vote is insufficient.
                        self.assertFalse(rgba[719, :32, 3].any())
                        mean = np.stack((first[719, 64:128], first[719, :64])).mean(0).round()
                        np.testing.assert_array_equal(rgba[719, 32:96, :3], mean)
                    self.assertTrue((rgba[0, :, 3] == 0).all())
                    observed = rgba[..., 3] == 255
                    np.testing.assert_array_equal(completed[..., 3], rgba[..., 3])
                    np.testing.assert_array_equal(completed[observed], rgba[observed])
                    self.assertTrue((completed[~observed, :3] == 255).all())

        with patch.dict(sys.modules, {"simple_knn._C": SimpleNamespace(distCUDA2=None)}):
            from scene.dataset_readers import readCamerasFromTransforms2
            from utils.camera_utils import cameraList_from_camInfos

        infos = readCamerasFromTransforms2(str(self.scene), cfg.ModelParams.transforms_file, False,
                                          dataloader=True, camera_downsample=cfg.ModelParams.camera_downsample)
        cfg.ModelParams.data_device = "cpu"
        cameras = cameraList_from_camInfos(infos, 1, cfg.ModelParams)
        data = SharedCameraDataset(cameras, False, None, None, cache_activate=False, rgb_cache_mib=1,
                                   consensus=cfg.ModelParams.consensus_views)
        self.assertEqual(len(data), 10)
        for idx in (0, -1):
            rgb, cam, mask = data[idx]
            self.assertEqual(cam.is_true_image, idx == 0)
            self.assertEqual(rgb.shape, (3, 720, 1280))
            self.assertEqual(mask.shape, (1, 720, 1280))
            if cam.is_true_image:
                self.assertTrue(mask.all())
            else:
                with Image.open(cam.image_path) as image:
                    target = np.array(image)
                np.testing.assert_array_equal(mask[0].numpy(), target[..., 3] == 255)
                self.assertTrue((rgb[:, target[..., 3] == 0] == 1).all())
                target[0, 0, 3] = 255
                Image.fromarray(target).save(cam.image_path)
        with self.assertRaisesRegex(ValueError, "corrupt scene"):
            run.resume_scene(self.scene, capture)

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
            self.assertEqual(views.geometry_options(json.loads(original)),
                             {"virtual_supervision": "consensus", "projection": "cpu", "vggt_edge": 672})
            prepare.reset_mock()
            with (patch.dict(os.environ, SPARSECAM4D_VIRTUAL_SUPERVISION="wan"),
                  self.assertRaisesRegex(SystemExit, "VIRTUAL_SUPERVISION conflicts")):
                run.main()
            for option, value in (("VGGT_EDGE", "518"), ("PROJECTION", "auto")):
                with (patch.dict(os.environ, {"SPARSECAM4D_" + option: value}),
                      self.assertRaisesRegex(SystemExit, "geometry overrides")):
                    run.main()
            self.assertEqual(original, manifest.read_bytes())
            prepare.assert_not_called()

    def test_resume_skips_finished_stages_and_rejects_changed_input_or_views(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run, "train_scene") as train):
            run.main()
            # A pre-options 720p scene must keep its exact original checkpoint digest.
            manifest = self.scene / "capture.json"
            capture = json.loads(manifest.read_text())
            del capture["projection"], capture["vggt_edge"], capture["virtual_supervision"]
            manifest.write_text(json.dumps(capture))
            original = manifest.read_bytes()
            run.finish_stage(self.scene, run.EXTRACTED)
            self.assertEqual(views.geometry_options(capture),
                             {"virtual_supervision": "wan", "projection": "cpu", "vggt_edge": 518})
            args.append("--resume")
            with (patch.dict(os.environ, SPARSECAM4D_VIRTUAL_SUPERVISION="consensus"),
                  self.assertRaisesRegex(SystemExit, "VIRTUAL_SUPERVISION conflicts")):
                run.main()
            with patch.object(run, "decode", side_effect=AssertionError("decoded twice")):
                prepare.reset_mock()
                train.reset_mock()
                with self.assertRaisesRegex(SystemExit, "Legacy Wan preprocessing"):
                    run.main()
                (self.scene / "vggt.ply").write_bytes(b"ply")
                anchor = self.scene / views.ANCHOR_FILE
                anchor.parent.mkdir(parents=True)
                anchor.write_text('[{"file_path":"diffusion/frame_00001.png","is_true_image":0}]')
                for t in range(3):
                    path = self.scene / f"preprocess/time_{t:04d}/projected/frame_00001.png"
                    path.parent.mkdir(parents=True)
                    path.write_bytes(b"projection")
                run.finish_stage(self.scene, run.PROJECTED)
                with self.assertRaisesRegex(SystemExit, "Legacy Wan preprocessing"):
                    run.main()
                prepare.assert_not_called()
                train.assert_not_called()
                (self.scene / "train.yaml").write_text("fixture")
                (self.scene / views.TRANSFORMS_FILE).write_text('[{"file_path":"images/cam00_0000.png"}]')
                run.finish_stage(self.scene, run.PREPARED)
                run.main()
                train.assert_called_with(self.scene, "train", None)
                self.assertEqual(manifest.read_bytes(), original)
                prepare.assert_called_with(training_only=True, wan=False, lpips=True)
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


class ProjectionTests(unittest.TestCase):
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

    def test_motion_uses_fresh_depth_but_not_a_new_rig(self):
        def predict(model, rgb):
            poses, k, depth, confidence = geometry(model, rgb)
            t = int(rgb[0, 0, 0, 1])
            scale = 1 + 2 * t
            poses[:, 0, 3] = np.arange(3) * scale + t * 10
            k[:, 0, 0] *= t + 1
            depth[:] = 8 * scale
            depth[:2] = (4 if t == 0 else 2) * scale
            return poses, k, depth, np.ones_like(confidence)

        with (tempfile.TemporaryDirectory() as tmp, patch.object(views, "load_vggt"),
              patch.object(views, "predict_geometry", side_effect=predict)):
            scene = Path(tmp)
            files = {i: [scene / f"{i}_{t}.png" for t in range(2)] for i in range(3)}
            for i, paths in files.items():
                for t, path in enumerate(paths):
                    image = Image.new("RGB", (32, 16), (0, t, 0))
                    if i == 0:
                        image.putpixel((18, 8), (250, t, 0))
                        image.putpixel((17, 8), (255, t, 0))
                    elif i == 1:
                        image.putpixel((10 if t == 0 else 2, 8), (240, t, 0))
                    image.save(path)
            views.project_scene(scene, files, 1, virtual_supervision="wan")
            for t, x in enumerate([14, 10]):
                path = scene / f"preprocess/time_{t:04d}/projected/frame_00001.png"
                with Image.open(path) as image:
                    self.assertEqual(image.getpixel((x, 8)), (245, t, 0, 255))
                    self.assertEqual(image.getpixel((x - 1, 8)), (0, 0, 0, 0))

    def test_wan_rejects_high_coverage_from_disagreeing_cameras(self):
        with (tempfile.TemporaryDirectory() as tmp, patch.object(views, "load_vggt"),
              patch.object(views, "predict_geometry", side_effect=geometry)):
            scene = Path(tmp)
            files = {i: [scene / f"{i}.png"] for i in range(3)}
            for i, paths in files.items():
                Image.new("RGB", (32, 16), (i * 80, 0, 0)).save(paths[0])
            with self.assertRaisesRegex(ValueError, "Insufficient corroborated coverage .*time 0, camera 1"):
                views.project_scene(scene, files, 1, projection="cpu", virtual_supervision="wan")

    def test_wan_windows_share_real_time_and_never_promote_fills_or_padding(self):
        targets = [dict(width=37, height=16, is_true_image=0, file_path=f"diffusion/frame_{i:05d}.png", id=i)
                   for i in (1, 3)]
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp)
            for t in range(30):
                for cam in targets:
                    path = views.projection_path(scene, t, cam)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    (path.parent.parent / "diffusion").mkdir(exist_ok=True)
                    rgba = np.full((16, 37, 4), (t, cam["id"], 0, 255), dtype=np.uint8)
                    rgba[:, [0, t + 1]] = 0
                    Image.fromarray(rgba).save(path)

            calls = []

            def refine(video, mask):
                start, camera = video[0, 0, 0, :2].tolist()
                calls.append((start, camera))
                times = np.arange(start, min(start + 17, 30))
                padded = 9 if start == 24 else 17
                self.assertEqual(video.shape, (padded, 32, 64, 3))
                expected = np.zeros_like(mask)
                expected[:len(times), :16, 1:37] = True
                expected[np.arange(len(times)), :16, times + 1] = False
                np.testing.assert_array_equal(mask, expected)
                # Even in holes, seeds must come from this camera and timestamp.
                for i in range(padded):
                    self.assertTrue((video[i] == [min(start + i, 29), camera, 0]).all())
                return np.full_like(video, 200 + start)

            with self.assertRaisesRegex(RuntimeError, "Invalid Wan2.2 output"):
                views.refine_views(lambda video, mask: video[:-1], scene, targets, 30)
            self.assertEqual(list(scene.glob("preprocess/*/diffusion/*.png")), [])
            with patch.object(Image.Image, "save", autospec=True, side_effect=Image.Image.save) as save:
                views.refine_views(refine, scene, [dict(is_true_image=1), *targets], 30)
            self.assertEqual(calls, [(start, cam) for start in (0, 12, 24) for cam in (1, 3)])
            self.assertEqual(save.call_count, 60)
            for cam in targets:
                for t in range(30):
                    source = views.projection_path(scene, t, cam)
                    with Image.open(source) as projection, Image.open(source.parent.parent / cam["file_path"]) as image:
                        expected = np.array(projection)
                        expected[expected[..., 3] == 0, :3] = 200 if t < 15 else 212 if t < 27 else 224
                        np.testing.assert_array_equal(np.asarray(image), expected)
            Image.new("RGBA", (37, 16)).save(views.projection_path(scene, 0, cam))
            with self.assertRaisesRegex(ValueError, "Insufficient observed"):
                views.read_projection(scene, 0, cam)
            Image.new("RGBA", (37, 16), (1, 2, 3, 254)).save(views.projection_path(scene, 0, cam))
            with self.assertRaisesRegex(ValueError, "binary projection mask"):
                views.read_projection(scene, 0, cam)


if __name__ == "__main__":
    unittest.main()
