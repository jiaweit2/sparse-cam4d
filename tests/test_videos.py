"""CPU integration tests: real video I/O and scene creation, no model downloads."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import av
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from plyfile import PlyData
from scipy.spatial.transform import Rotation

import run
from preprocess import framecrafter as fc, runtime


def record(path, camera, length=3, rate=6):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=rate)
        stream.width, stream.height = 72, 128
        for t in range(length):
            image = Image.new("RGB", (72, 128), (camera * 80, t * 80, 25))
            container.mux(stream.encode(av.VideoFrame.from_image(image)))
        container.mux(stream.encode())


def geometry(rgb):
    n, h, w, _ = rgb.shape
    poses = np.tile(np.eye(4)[:3], (n, 1, 1))
    poses[:, 0, 3] = -np.arange(n)
    k = np.tile([[w, 0, w / 2], [0, h, h / 2], [0, 0, 1]], (n, 1, 1))
    points = np.random.default_rng(1).random(rgb.shape)
    return poses, k, points, points[..., 2], np.ones((n, h, w))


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

    def test_turbo_check_input_never_prepares_models_and_steps_excludes_presets(self):
        args = ["run.py", str(self.videos), "--preset", "turbo", "--check-input"]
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
            train.assert_called_once_with(self.scene / self.videos.name)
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
                (output / "model/chkpnt30000.pth").write_bytes(b"fixture")
            else:
                stages.append((cmd[-1], cmd[3]))

        args = ["run.py", str(root), "--batch", "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run.subprocess, "run", launch)):
            run.main()
        prepare.assert_called_once_with(lightx2v=True)
        self.assertEqual(stages, [(self.scene / f.name, stage) for f in folders
                                  for stage in ("calibrate", "generate", "train")])
        for folder in folders:
            output = self.scene / folder.name
            capture = json.loads((output / "capture.json").read_text())
            self.assertEqual(capture["videos"], [str(p) for p in sorted(folder.iterdir())])
            self.assertEqual((capture["frames"], capture["steps"], capture["views_per_gap"]), (3, 4, 1))
            self.assertEqual(capture["preset"], "turbo")
            self.assertEqual(len(list((output / "images").glob("*.png"))), 15)

    def test_missing_generated_target_is_not_replaced_by_a_context(self):
        files = {}
        for i in range(3):
            path = self.videos / f"real{i}.png"
            Image.new("RGB", (270, 480)).save(path)
            files[i] = [path]
        poses, k, *_ = geometry(np.zeros((3, 10, 10, 3)))
        cameras = fc.camera_path(poses, k, (10, 10), (270, 480), 1)
        model = Mock()
        model.generate.side_effect = lambda **kwargs: kwargs["images"]
        with self.assertRaisesRegex(RuntimeError, "Invalid FrameCrafter output"):
            fc.generate_views(model, self.scene, cameras, files, steps=10)
        self.assertFalse((self.scene / "preprocess/time_0000/diffusion/frame_00001.png").exists())

    def test_wrapper_to_native_trainer(self):
        for options, steps, turbo in [([], 4, True), (["--preset", "quality"], 50, False),
                                      (["--preset", "balanced"], 10, False), (["--steps", "4"], 4, False),
                                      (["--steps", "12"], 12, False)]:
            with self.subTest(options=options):
                self.scene = self.videos.parent.resolve() / ("test scene " + " ".join(options or ["default"]))
                self.check_training(options, steps, turbo)

    def check_training(self, options, steps, turbo):
        originals = {p: p.read_bytes() for p in self.videos.iterdir()}
        model = Mock()
        calls = []

        def generate(*, images, w2c_poses, intrinsics, width, height, resize_mode, num_inference_steps, seed, cfg_scale):
            t, gap = divmod(len(calls), 2)
            calls.append((t, gap))
            self.assertEqual((width, height, resize_mode, num_inference_steps, cfg_scale), (832, 480, None, steps, 1.0))
            self.assertEqual(enable.called, turbo)
            self.assertEqual(w2c_poses.shape, (4, 4, 4))
            np.testing.assert_allclose(w2c_poses[:, 0, 3], [0, -1, -2, -gap - 0.5])
            np.testing.assert_allclose(intrinsics, np.tile([[270, 0, 416], [0, 480, 240], [0, 0, 1]], (4, 1, 1)))
            for i, image in enumerate(images):
                self.assertEqual(image.size, (832, 480))
                self.assertEqual(image.getpixel((0, 0)), (0, 0, 0))
                np.testing.assert_allclose(image.getpixel((416, 240)), [i * 80, t * 80, 25], atol=6)
            # Deliberately corrupt reconstructed contexts: none should become anchors.
            return [Image.new("RGB", (832, 480), "white")] * 3 + [images[gap]]

        model.FrameCrafter.return_value.generate.side_effect = generate
        stages = []

        def launch(cmd, *, cwd, check):
            self.assertEqual(cwd, run.ROOT)
            self.assertTrue(check)
            if cmd[1] == "train.py":
                self.assertEqual(cmd[2:], ["--config", self.scene / "train.yaml"])
                stages.append("train")
                return  # No real GPU trainer, so there must be no success report.
            self.assertEqual(cmd[1:3], ["-m", "preprocess.framecrafter"])
            stages.append(cmd[3])
            with patch.object(sys, "argv", [str(arg) for arg in cmd[2:]]):
                fc.main()

        args = ["run.py", str(self.videos), "--output", str(self.scene), "--frames", "2", *options]
        # Initialize tqdm's multiprocessing lock before patching the module cache.
        fc.tqdm.get_lock()
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run.subprocess, "run", launch),
              patch("preprocess.lightx2v.enable_lightx2v") as enable,
              patch.object(fc, "predict_geometry", geometry), patch.dict(sys.modules, model=model)):
            with self.assertRaisesRegex(SystemExit, "without the final checkpoint"):
                run.main()

        self.assertEqual(stages, ["calibrate", "generate", "train"])
        self.assertEqual(len(calls), 4)
        prepare.assert_called_once_with(lightx2v=turbo)
        if turbo:
            enable.assert_called_once_with(model.FrameCrafter.return_value.pipe,
                                           runtime.WEIGHTS / runtime.LIGHTX2V_REPO / runtime.LIGHTX2V_FILE)
        else:
            enable.assert_not_called()
        self.assertTrue(model.FrameCrafter.call_args.args[0].endswith("szqwu/FrameCrafter/framecrafter.safetensors"))
        self.assertEqual(model.FrameCrafter.call_args.kwargs["vram_limit"], 22)
        self.assertEqual(originals, {p: p.read_bytes() for p in self.videos.iterdir()})
        cfg = OmegaConf.load(self.scene / "train.yaml")
        self.assertEqual(cfg.gaussian_dim, 4)
        self.assertTrue(cfg.ModelHiddenParams.train_distortion)
        self.assertEqual(cfg.ModelParams.Ntime, 2)
        self.assertEqual(cfg.target_ts_train, [0, 1])
        self.assertEqual(cfg.ModelParams.camera_downsample, 1)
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
                self.assertEqual((c["cx"], c["cy"]), (135, 240))
                with Image.open(self.scene / c["file_path"]) as image:
                    self.assertEqual(image.size, (270, 480))
                if i < 3:
                    self.assertEqual((self.scene / c["file_path"]).read_bytes(),
                                     (diffusion / f"frame_{2*i:05d}.png").read_bytes())
                else:
                    self.assertEqual(self.scene / c["file_path"], diffusion / f"frame_{2*(i-3)+1:05d}.png")

    def test_interpolate_camera_centers_not_w2c_translation(self):
        poses = np.tile(np.eye(4), (4, 1, 1))
        poses[:, :3, :3] = Rotation.from_euler("y", [0, 60, 70, 80], degrees=True).as_matrix()
        poses[:, 0, 3] = [0, 3, 4, 5]
        k = np.tile([[100., 0, 49], [0, 105, 29], [0, 0, 1]], (4, 1, 1))
        k[1, 0, 0] = 130
        cameras = fc.camera_path(np.linalg.inv(poses)[:, :3], k, (100, 60), (800, 480), 2)
        self.assertEqual([c["id"] for c in cameras if c["is_true_image"]], [0, 3, 6, 9])
        np.testing.assert_allclose(cameras[1]["position"], [1, 0, 0], atol=1e-7)
        np.testing.assert_allclose(cameras[1]["rotation"], Rotation.from_euler("y", 20, degrees=True).as_matrix())
        self.assertAlmostEqual(cameras[1]["fx"], 880)
        self.assertEqual(cameras[1]["cy"], 232)
        with self.assertRaisesRegex(ValueError, "baseline"):
            fc.camera_path(np.tile(np.eye(4)[:3], (4, 1, 1)), k, (100, 60), (800, 480), 2)


if __name__ == "__main__":
    unittest.main()
