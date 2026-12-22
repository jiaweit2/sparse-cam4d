"""CPU integration tests: real video I/O and scene creation, no model downloads."""
import argparse
from io import StringIO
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
from preprocess import runtime, views, wan
from utils.checkpoints import stage_digests
from utils.data_utils import DeviceImageCache, SharedCameraDataset
from utils.video_options import appearance_path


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

    def test_smoke_requires_a_fresh_enhanced_dual_scene(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene), "--smoke"]
        with (patch.object(run, "ensure_python") as ensure, patch.object(sys, "stderr"),
              patch.object(sys, "argv", args), patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="single")):
            with self.assertRaisesRegex(SystemExit, "dual-t4"):
                run.main()
            os.environ["SPARSECAM4D_GPU_PROFILE"] = "dual-t4"
            for extra in (["--batch"], ["--check-input"], ["--resume"], ["--frames", "18"]):
                with patch.object(sys, "argv", args + extra), self.assertRaises(SystemExit) as error:
                    run.main()
                self.assertEqual(error.exception.code, 2)
            os.environ.pop("SPARSECAM4D_VIRTUAL_SUPERVISION", None)
            with self.assertRaisesRegex(SystemExit, "wan-enhanced"):
                run.main()
            ensure.assert_not_called()

    @patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4", SPARSECAM4D_PROJECTION="cpu",
                SPARSECAM4D_VIRTUAL_SUPERVISION="wan-enhanced")
    def test_smoke_builds_both_wan_passes_and_requires_a_matching_two_device_receipt(self):
        from PIL import ImageOps

        for i in range(4):
            record(self.videos / f"view {i}.mp4", 0, length=18, size=(64, 48))
        args = ["run.py", str(self.videos), "--output", str(self.scene)]
        with (patch.object(run, "ensure_python"), patch.object(run, "prepare_runtime") as prepare,
              patch.object(run, "train_scene") as train, patch.object(sys, "argv", args + ["--smoke"]),
              patch.object(ImageOps, "contain", side_effect=lambda image, *a: image)):
            run.main()
            prepare.assert_called_once_with(training_only=False, wan=True, lpips=True)
            train.assert_called_once_with(self.scene, "project", None, smoke=True)
            with patch.object(sys, "argv", [*args, "--resume"]), self.assertRaisesRegex(SystemExit, "cannot be resumed"):
                run.main()
        capture = json.loads((self.scene / "capture.json").read_text())
        self.assertEqual((capture["frames"], capture["views_per_gap"], capture["gpu_profile"]), (17, 8, "dual-t4"))
        self.assertIs(capture["smoke"], True)
        with (patch.object(views, "load_vggt", side_effect=lambda device: device),
              patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "device"),
              patch.object(torch.cuda, "max_memory_allocated", return_value=1024),
              patch.object(sys, "argv", ["views", "project", str(self.scene)])):
            def fail_on_second(device, rgb):
                if device == "cuda:1":
                    raise RuntimeError("second shard failed")
                return geometry(device, rgb)

            with patch.object(views, "predict_geometry", fail_on_second), self.assertRaisesRegex(RuntimeError, "second shard"):
                views.main()
            self.assertFalse((self.scene / run.PROJECTED).exists())
            with patch.object(views, "predict_geometry", geometry):
                views.main()
        with (patch.object(wan, "WanRefiner") as factory,
              patch.object(sys, "argv", ["views", "refine", str(self.scene)])):
            factory.return_value.generator = torch.Generator().manual_seed(42)
            factory.return_value.side_effect = lambda video, mask, **kw: video
            views.main()
            calls = factory.return_value.call_args_list
            self.assertEqual(sum(not call.kwargs.get("spatial") for call in calls), 24)
            self.assertGreaterEqual(sum(bool(call.kwargs.get("spatial")) for call in calls), 3 * 17)
        cfg = OmegaConf.load(self.scene / "train.yaml")
        self.assertEqual((cfg.ModelParams.Ntime, cfg.OptimizationParams.iterations, cfg.OptimizationParams.cam_optim_from_iter,
                          cfg.ModelHiddenParams.distortion_optim_from_iter), (17, 4, 1, 1))
        model = self.scene / "model"
        model.mkdir()
        with patch.dict(sys.modules, {"simple_knn._C": SimpleNamespace(distCUDA2=None)}):
            from arguments import ModelParams
            from scene import Scene
            from utils.data_utils import generate_dataloader

            parser = argparse.ArgumentParser()
            params = ModelParams(parser)
            args = parser.parse_args([])
            vars(args).update(cfg.ModelParams, data_device="cpu")
            dataset = params.extract(args)
            self.assertEqual(dataset.camera_downsample, 1)
            step = 1.0 / dataset.Ntime / dataset.frame_ratio
            times = [i * step for i in cfg.target_ts_train]
            scene = Scene(dataset, num_pts=cfg.num_pts, time_duration=[t / dataset.frame_ratio for t in cfg.time_duration],
                          target_time_train=times, target_time_test=[0])
            data, _, _, sampler = generate_dataloader(dataset, scene, SimpleNamespace(min_timestep=step),
                                                      cfg.batch_size, times, [0])
            self.assertEqual((scene.n_differentiable_cameras, len(data), len(sampler.pseudo_idxs)), (28, 476, 408))
            self.assertEqual(len({data.viewpoint_stack[i].camera_id for i in sampler.pseudo_idxs}), 24)
            self.assertEqual(len({data.viewpoint_stack[i].timestamp for i in sampler.pseudo_idxs}), 17)
        digest, _ = stage_digests(self.scene, run.PREPARED)
        receipt = dict(scene=digest, steps=4, finite=True, peak_bytes=[512, 1024])
        proof = dict(measured_pixels=80, static_pixels=3, moving_pixels=0, generated_dc_nonzero=9)
        with patch.object(run.subprocess, "run"):
            with self.assertRaisesRegex(RuntimeError, "without a dual-T4 smoke receipt"):
                run.train_scene(self.scene, "train", smoke=True)
            (model / "smoke.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(RuntimeError, "Invalid dual-T4 smoke receipt"):
                run.train_scene(self.scene, "train", smoke=True)
            receipt["wan"] = proof
            for bad in (dict(steps=3), dict(scene="other"), dict(finite=False), dict(peak_bytes=[1, 0])):
                (model / "smoke.json").write_text(json.dumps({**receipt, **bad}))
                with self.assertRaisesRegex(RuntimeError, "Invalid dual-T4 smoke receipt"):
                    run.train_scene(self.scene, "train", smoke=True)
            for bad in (None, {}, dict(proof, measured_pixels=0), dict(proof, static_pixels=0),
                        dict(proof, moving_pixels=-1), dict(proof, measured_pixels=1280 * 720),
                        dict(proof, generated_dc_nonzero=0), dict(proof, generated_dc_nonzero=True)):
                (model / "smoke.json").write_text(json.dumps(dict(receipt, wan=bad)))
                with self.assertRaisesRegex(RuntimeError, "Invalid dual-T4 smoke receipt"):
                    run.train_scene(self.scene, "train", smoke=True)
            (model / "smoke.json").write_text(json.dumps(receipt))
            run.train_scene(self.scene, "train", smoke=True)
            with self.assertRaisesRegex(RuntimeError, "without the final checkpoint"):
                run.train_scene(self.scene, "train")

    def test_gpu_profile_is_part_of_recovery_and_legacy_is_single_only(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene)]
        with (patch.object(run, "ensure_python"), patch.object(run, "prepare_runtime") as prepare,
              patch.object(run, "train_scene"), patch.object(sys, "argv", args),
              patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4")):
            run.main()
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
                (output / views.CALIBRATION).write_text("{}")
                (output / "sfm_transforms_extend.json").write_text('[{"file_path":"images/cam00_0000.png","is_true_image":1}]')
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
            with (patch.dict(os.environ, SPARSECAM4D_VIRTUAL_SUPERVISION="wan-enhanced"),
                  patch.object(run, "train_scene", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt)):
                run.main()
            prepare.assert_called_once_with(training_only=False, wan=True, lpips=True)
            prepare.reset_mock()
            with patch.object(run, "decode") as decode:
                args.append("--resume")
                run.main()
                run.main()
                decode.assert_not_called()
        prepare.assert_called_once_with(training_only=False, wan=True, lpips=True)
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
            self.assertEqual(capture["virtual_supervision"], "wan-enhanced")
            self.assertEqual(capture["wan_refinement"], "spatiotemporal-v1")
            self.assertEqual(capture["model"], models.WAN_REPO)
            self.assertEqual(capture["revision"], models.WAN_REVISION)
            self.assertEqual(capture["lora"], models.LORA_REPO)
            self.assertEqual(capture["lora_revision"], models.LORA_REVISION)
            self.assertEqual(len(list((output / "images").glob("*.png"))), 15)

    @patch.dict(os.environ, SPARSECAM4D_VIRTUAL_SUPERVISION="consensus")
    def test_explicit_consensus_uses_verified_rgba_targets_without_wan(self):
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

    def test_real_launch_matches_consensus_calibration_and_resumes_without_virtual_files(self):
        def prepare(mode, output):
            args = ["run.py", str(self.videos), "--batch", "--output", str(output)]
            scene = output / self.videos.name
            with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
                  patch.object(run, "prepare_runtime") as runtime, patch.object(run, "train_scene") as train,
                  patch.object(views, "load_vggt"), patch.object(views, "predict_geometry", side_effect=geometry) as predict,
                  patch.object(wan, "WanRefiner") as wan_model, patch.dict(os.environ, SPARSECAM4D_PROJECTION="cpu")):
                with patch.dict(os.environ):
                    if mode == "real":
                        os.environ.pop("SPARSECAM4D_VIRTUAL_SUPERVISION", None)
                    else:
                        os.environ["SPARSECAM4D_VIRTUAL_SUPERVISION"] = mode
                    run.main()
                capture = json.loads((scene / "capture.json").read_text())
                self.assertEqual(capture["virtual_supervision"], mode)
                self.assertEqual(capture["views_per_gap"], 0 if mode == "real" else 1)
                self.assertTrue(run.WAN_CAPTURE.keys().isdisjoint(capture))
                self.assertNotIn("wan_refinement", capture)
                runtime.assert_called_once_with(training_only=False, wan=False, lpips=False)
                for stage in ("project", "refine"):
                    self.assertEqual(run.resume_scene(scene, {}), (stage, None))
                    with patch.object(sys, "argv", ["views", stage, str(scene)]):
                        views.main()
                self.assertEqual(predict.call_count, 1 if mode == "real" else 3)
                wan_model.assert_not_called()
                args.append("--resume")
                run.main()
                train.assert_called_with(scene, "train", None)
                runtime.assert_called_with(training_only=True, wan=False, lpips=False)
                with (patch.dict(os.environ, SPARSECAM4D_VIRTUAL_SUPERVISION="wan"),
                      self.assertRaisesRegex(SystemExit, f"conflicts with saved mode {mode}")):
                    run.main()
                # Pre-switch captures had Wan pins even when no Wan model was used.
                manifest = scene / "capture.json"
                manifest.write_text(json.dumps(dict(capture, **run.WAN_CAPTURE)))
                run.finish_stage(scene, run.PREPARED)
                run.main()
                runtime.assert_called_with(training_only=True, wan=False, lpips=False)
                manifest.write_text(json.dumps(dict(capture, revision="wrong")))
                with self.assertRaisesRegex(SystemExit, "pinned Wan"):
                    run.main()
                manifest.write_text(json.dumps(dict(capture, **run.WAN_CAPTURE)))
            self.assertEqual(json.loads((scene / "capture.json").read_text())["video_policy"], run.VIDEO_POLICY)
            return (OmegaConf.load(scene / "train.yaml"), json.loads((scene / views.TRANSFORMS_FILE).read_text()),
                    (scene / views.CLOUD_FILE).read_bytes())

        with patch.object(views, "project_consensus", side_effect=AssertionError("projected virtual views")):
            real, records, cloud = prepare("real", self.scene)
        self.assertFalse(list(self.scene.rglob("frame_*.png")))
        self.assertEqual(len(records), 9)
        self.assertTrue(all(r["is_true_image"] for r in records))
        self.assertFalse(real.ModelHiddenParams.train_distortion)
        masked, mixed, reference = prepare("consensus", self.scene.parent / "masked")
        self.assertEqual(records, [r for r in mixed if r["is_true_image"]])
        self.assertEqual(cloud, reference)
        self.assertTrue(real.ModelParams.matched_video and masked.ModelParams.matched_video)
        self.assertEqual(real.OptimizationParams, masked.OptimizationParams)
        for key in ("batch_size", "num_pts", "target_ts_train", "time_duration"):
            self.assertEqual(real[key], masked[key])
        for key in ("resolution", "Ntime", "frame_ratio", "camera_downsample"):
            self.assertEqual(real.ModelParams[key], masked.ModelParams[key])

    def test_direct_keeps_consensus_targets_and_binds_evidence_to_both_stages(self):
        from PIL import ImageOps
        from preprocess import direct

        for path in self.videos.iterdir():
            record(path, 0, size=(64, 48))
        args = ["run.py", str(self.videos), "--output", str(self.scene), "--views-per-gap", "2"]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as runtime, patch.object(run, "train_scene"),
              patch.object(views, "load_vggt"), patch.object(views, "predict_geometry", side_effect=geometry),
              patch.object(wan, "WanRefiner") as wan_model, patch.dict(os.environ, SPARSECAM4D_PROJECTION="cpu"),
              patch.object(ImageOps, "contain", side_effect=lambda image, *a: image)):
            with patch.dict(os.environ, SPARSECAM4D_VIRTUAL_SUPERVISION="direct"):
                run.main()
            runtime.assert_called_once_with(training_only=False, wan=False, lpips=False)
            for stage in ("project", "refine"):
                with patch.object(sys, "argv", ["views", stage, str(self.scene)]):
                    views.main()
                path = next(self.scene.rglob("*.npz"))
                data = path.read_bytes()
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "corrupt scene"):
                    run.resume_scene(self.scene, {})
                path.write_bytes(data)
                with patch.object(sys, "argv", [*args, "--resume"]):
                    run.main()
                runtime.assert_called_with(training_only=True, wan=False, lpips=False)
            wan_model.assert_not_called()
        self.assertFalse(list(self.scene.rglob("diffusion")))
        cfg = OmegaConf.load(self.scene / "train.yaml")
        self.assertTrue(cfg.ModelParams.consensus_views and cfg.ModelHiddenParams.train_distortion)
        self.assertFalse(cfg.ModelParams.wan_appearance or cfg.OptimizationParams.lambda_lpips)
        records = json.loads((self.scene / views.TRANSFORMS_FILE).read_text())
        virtual = [r for r in records if not r["is_true_image"]]
        self.assertEqual(len(virtual), 12)
        hints = 0
        for target in virtual:
            path = self.scene / target["file_path"]
            view = SimpleNamespace(image_path=path, image_width=64, image_height=48, is_true_image=False)
            evidence = direct._evidence(view, 3)
            hints += len(evidence.keys)
            rgb, measured = views._read_rgba(path, target)
            np.testing.assert_array_equal(measured, evidence.observed)
            self.assertFalse((measured & evidence.hints).any() or rgb[~measured].any())
            self.assertTrue((evidence.depth[evidence.hints] > 0).all())
        self.assertGreater(hints, 0)

    def test_four_camera_default_explicit_overrides_and_pre_policy_resume(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as runtime, patch.object(run, "train_scene") as train):
            record(self.videos / "view 3.mp4", 3)
            with patch.dict(os.environ, SPARSECAM4D_CAMERA_PATH="arc150", SPARSECAM4D_VIRTUAL_SUPERVISION="wan-enhanced"):
                run.main()
            manifest = self.scene / "capture.json"
            capture = json.loads(manifest.read_text())
            self.assertEqual((capture["trajectory"], capture["views_per_gap"]), ("arc150", 8))
            self.assertEqual(capture["virtual_supervision"], "wan-enhanced")
            args.append("--resume")
            run.main()
            train.assert_called_with(self.scene, "project", None)
            with (patch.dict(os.environ, SPARSECAM4D_CAMERA_PATH="linear"),
                  self.assertRaisesRegex(SystemExit, "CAMERA_PATH conflicts")):
                run.main()
            capture["video_policy"] = "matched-v1"
            manifest.write_text(json.dumps(capture))
            run.finish_stage(self.scene, run.EXTRACTED)
            run.main()
            with (patch.object(sys, "argv", ["views", "project", str(self.scene)]),
                  patch.object(views, "project_scene") as project, patch.object(views, "finish_stage")):
                views.main()
                self.assertFalse(project.call_args.kwargs["calibrate"])
            del capture["trajectory"], capture["video_policy"]
            capture.update(views_per_gap=1, virtual_supervision="wan", wan_refinement="consensus-v1")
            manifest.write_text(json.dumps(capture))
            run.finish_stage(self.scene, run.EXTRACTED)
            run.main()
            runtime.assert_called_with(training_only=False, wan=True, lpips=False)
            self.assertEqual(json.loads(manifest.read_text()), capture)
            args.extend(["--views-per-gap", "2"])
            with self.assertRaisesRegex(SystemExit, "settings changed"):
                run.main()
            args.remove("--resume")
            args[3] = str(self.scene.parent / "override")
            with self.assertRaisesRegex(SystemExit, "explicit virtual supervision"):
                run.main()
            with patch.dict(os.environ, SPARSECAM4D_VIRTUAL_SUPERVISION="consensus"):
                run.main()
            self.assertEqual(json.loads((Path(args[3]) / "capture.json").read_text())["views_per_gap"], 2)
            args[3] = str(self.scene.parent / "five")
            record(self.videos / "view 4.mp4", 4)
            with (patch.dict(os.environ, SPARSECAM4D_CAMERA_PATH="arc150"),
                  self.assertRaisesRegex(SystemExit, "exactly four")):
                run.main()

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

    def test_enhanced_recovery_keeps_temporal_outputs_and_checks_each_pass(self):
        from preprocess import spatial

        args = ["run.py", str(self.videos), "--output", str(self.scene), "--frames", "2"]
        for path in self.videos.iterdir():
            record(path, 0)

        def stage(name):
            with patch.object(sys, "argv", ["views", name, str(self.scene)]):
                views.main()

        def sweep(refine, cameras, t, load):
            for i, cam in enumerate(c for c in cameras if c["is_true_image"]):
                rgb, observed, hints = load(t, cam)
                self.assertTrue(observed.all() and not hints.any())
                with Image.open(self.scene / f"images/cam{i:02d}_{t:04d}.png") as original:
                    np.testing.assert_array_equal(rgb, np.asarray(original))
            for cam in cameras:
                if not cam["is_true_image"]:
                    rgb, _, _ = load(t, cam)
                    yield cam, (rgb + 4,)

        def corrupt(path):
            original = path.read_bytes()
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "corrupt scene"):
                run.resume_scene(self.scene, {})
            path.write_bytes(original)

        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as runtime, patch.object(run, "train_scene") as train,
              patch.object(views, "load_vggt"), patch.object(views, "predict_geometry", side_effect=geometry),
              patch.object(wan, "WanRefiner") as factory, patch.dict(os.environ, SPARSECAM4D_PROJECTION="cpu")):
            with patch.dict(os.environ, SPARSECAM4D_VIRTUAL_SUPERVISION="wan-enhanced"):
                run.main()
            runtime.assert_called_once_with(training_only=False, wan=True, lpips=True)
            args.append("--resume")
            capture = json.loads((self.scene / "capture.json").read_text())
            for version in (None, "appearance-v1", "consensus-v1"):
                with self.assertRaisesRegex(ValueError, "Invalid wan_refinement"):
                    views.geometry_options(dict(capture, wan_refinement=version))
            with self.assertRaisesRegex(ValueError, "Invalid wan_refinement"):
                views.geometry_options(dict(capture, virtual_supervision="wan"))
            stage("project")
            corrupt(self.scene / views.CALIBRATION)
            factory.return_value.side_effect = lambda video, mask, **kw: video + 5
            with patch.object(spatial, "spatial_candidates", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                stage("refine")
            factory.assert_called_once_with(enhanced=True)
            folder = self.scene / "preprocess/time_0000"
            temporal = folder / "temporal/frame_00001.png"
            self.assertTrue((self.scene / run.TEMPORAL).is_file())
            self.assertFalse((self.scene / run.SPATIAL).exists())
            corrupt(temporal)
            corrupt(self.scene / views.CALIBRATION)
            temporal_digest = run.sha256(temporal)
            (folder / "diffusion/frame_00000.png").write_bytes(b"not a source")
            self.assertEqual(run.resume_scene(self.scene, {}), ("refine", None))
            run.main()
            runtime.assert_called_with(training_only=False, wan=True, lpips=True)
            factory.return_value.side_effect = AssertionError("temporal inference ran twice")
            with (patch.object(spatial, "spatial_candidates", sweep),
                  patch.object(views, "verify_appearance", side_effect=KeyboardInterrupt),
                  self.assertRaises(KeyboardInterrupt)):
                stage("refine")
            self.assertEqual(run.sha256(temporal), temporal_digest)
            self.assertTrue((self.scene / run.SPATIAL).is_file())
            corrupt(folder / "spatial/frame_00001.png")
            corrupt(self.scene / views.CALIBRATION)
            corrupt(folder / "diffusion/frame_00001.png")
            run.main()
            runtime.assert_called_with(training_only=True, wan=False, lpips=True)
            train.assert_called_with(self.scene, "refine", None)
            factory.reset_mock()
            stage("refine")
            factory.assert_not_called()
            cfg = OmegaConf.load(self.scene / "train.yaml")
            self.assertTrue(cfg.ModelParams.wan_enhanced and cfg.ModelParams.wan_appearance)
            self.assertEqual(cfg.OptimizationParams.lambda_lpips, .02)
            corrupt(folder / "appearance/frame_00001.png")
            corrupt(self.scene / views.CALIBRATION)
            run.main()
            runtime.assert_called_with(training_only=True, wan=False, lpips=True)
            train.assert_called_with(self.scene, "train", None)

            # Both prior verifiers can produce byte-identical masks.
            prepared = self.scene / run.PREPARED
            current, previous = stage_digests(self.scene, run.PREPARED)
            self.assertEqual(prepared.read_text().strip(), current)
            self.assertCountEqual(previous.values(), ["original", "motion-only"])
            for legacy, verifier in previous.items():
                prepared.write_text(legacy + "\n")
                corrupt(temporal)
                temporal.rename(temporal.with_suffix(".old"))
                with self.assertRaisesRegex(ValueError, "Missing or unsafe.*temporal"):
                    run.resume_scene(self.scene, {})
                temporal.with_suffix(".old").rename(temporal)
                corrupt(folder / "appearance/frame_00001.png")
                corrupt(folder / "spatial/frame_00001.png")
                with patch.object(sys, "stdout", StringIO()) as log:
                    run.main()
                    self.assertIn(f"rechecking legacy Wan appearance masks ({verifier})", log.getvalue())
                runtime.assert_called_with(training_only=True, wan=False, lpips=True)
                train.assert_called_with(self.scene, "refine", None)
                self.assertEqual(prepared.read_text().strip(), legacy)
                with (patch.object(views, "verify_appearance", side_effect=KeyboardInterrupt),
                      self.assertRaises(KeyboardInterrupt)):
                    stage("refine")
                self.assertFalse(prepared.exists())
                self.assertEqual(run.resume_scene(self.scene, {}), ("refine", None))
                stage("refine")
                factory.assert_not_called()
                self.assertEqual(prepared.read_text().strip(), current)

            model = self.scene / "model"
            model.mkdir()
            checkpoint = model / "chkpnt7000.pth"
            checkpoint.write_bytes(b"legacy")
            for legacy, verifier in previous.items():
                prepared.write_text(legacy + "\n")
                checkpoint.with_suffix(".sha256").write_text(f"{legacy} 7000 {run.sha256(checkpoint)}\n")
                with patch.object(sys, "stderr", StringIO()) as log:
                    self.assertEqual(run.resume_scene(self.scene, {}), ("train", checkpoint))
                    self.assertIn(f"retaining legacy Wan appearance masks ({verifier})", log.getvalue())
                    self.assertIn("temporal-to-camera check", log.getvalue())
                    self.assertEqual("generated-hole masking" in log.getvalue(), verifier == "original")
                with self.assertRaisesRegex(ValueError, "existing model"):
                    stage("refine")
                self.assertEqual(prepared.read_text().strip(), legacy)
                prepared.write_text(current + "\n")
                with self.assertRaisesRegex(ValueError, "No valid recovery checkpoint"):
                    run.resume_scene(self.scene, {})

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

        def complete(video, observed, *, hints):
            self.assertEqual(video.shape, (5, 736, 1280, 3))
            self.assertEqual(observed.shape, video.shape[:3])
            self.assertFalse(observed[:, 0].any())
            self.assertTrue(observed[:2, 719, 128:-128].all())
            self.assertTrue((video[:, 720:] == video[:, 719:720]).all())
            self.assertFalse(observed[:, 720:].any())
            self.assertFalse(observed[2:].any())
            self.assertTrue(hints[:2].any())
            self.assertFalse(hints[:, 720:].any() or hints[2:].any() or (hints & observed).any())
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
            if cmd[3] == "refine":
                guidance = self.scene / "preprocess/time_0001/guidance/frame_00001.png"
                for hint in (guidance, guidance.with_suffix(".npy")):
                    original = hint.read_bytes()
                    hint.write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, "corrupt scene"):
                        run.resume_scene(self.scene, {})
                    hint.write_bytes(original)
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
        self.assertEqual(capture["wan_refinement"], run.WAN_REFINEMENTS["wan"])
        self.assertEqual(capture["vggt_edge"], edge)
        self.assertEqual(capture["projection"], "cuda" if edge == 672 else "auto")
        self.assertEqual(stages, ["project", "refine", "train"])
        prepare.assert_called_once_with(training_only=False, wan=True, lpips=True)
        with (patch.object(sys, "argv", [*args, "--resume"]), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run, "train_scene") as train):
            run.main()
            train.assert_called_once_with(self.scene, "train", None)
            prepare.assert_called_once_with(training_only=True, wan=False, lpips=True)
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
        self.assertTrue(cfg.ModelParams.wan_appearance)
        self.assertGreater(cfg.OptimizationParams.lambda_lpips, 0)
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
                    with Image.open(diffusion.parent / "appearance" / Path(c["file_path"]).name) as mask:
                        self.assertFalse(np.asarray(mask).any())  # no bracketed timestamp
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
                                   consensus=cfg.ModelParams.consensus_views, wan_appearance=cfg.ModelParams.wan_appearance)
        self.assertEqual(len(data), 10)
        for idx in (0, -1):
            rgb, cam, mask = data[idx]
            self.assertEqual(cam.is_true_image, idx == 0)
            self.assertEqual(rgb.shape, (3, 720, 1280))
            self.assertEqual(mask.shape, (1 if cam.is_true_image else 2, 720, 1280))
            if cam.is_true_image:
                self.assertTrue(mask.all())
            else:
                with Image.open(cam.image_path) as image:
                    target = np.array(image)
                np.testing.assert_array_equal(mask[0].numpy(), target[..., 3] == 255)
                self.assertFalse(mask[1].any())
                self.assertTrue((rgb[:, target[..., 3] == 0] == 1).all())
                appearance = appearance_path(cam.image_path)
                original = appearance.read_bytes()
                Image.fromarray(target[..., 3]).save(appearance)
                with self.assertRaisesRegex(ValueError, "corrupt scene"):
                    run.resume_scene(self.scene, capture)
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    data.decode_image(cam, True)
                appearance.write_bytes(original)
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

    @patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4")
    def test_batch_combines_spatial_recheck_and_other_scene_requirements(self):
        root = self.videos.parent / "batch"
        args = ["run.py", str(root), "--batch", "--output", str(self.scene), "--resume"]
        root.mkdir()
        self.videos.rename(root / "other")
        (root / "verify").mkdir()
        for i in range(3):
            record(root / "verify" / f"{i}.mp4", i)
        for name in ("other", "verify"):
            (self.scene / name).mkdir(parents=True)
        enhanced = dict(virtual_supervision="wan-enhanced", video_policy="matched-v2",
                        gpu_profile="dual-t4", wan_refinement="spatiotemporal-v1")
        (self.scene / "verify/capture.json").write_text(json.dumps(enhanced))
        (self.scene / "verify" / run.SPATIAL).write_text("verified")
        real = dict(virtual_supervision="real", video_policy="matched-v2", gpu_profile="dual-t4")
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run, "train_scene") as train):
            for capture, stage, training_only, wan_needed in (
                    (real, "train", True, False), (real, "project", False, False),
                    (enhanced, "refine", False, True)):
                (self.scene / "other/capture.json").write_text(json.dumps(capture))
                with patch.object(run, "resume_scene", side_effect=[(stage, None), ("refine", None)]):
                    run.main()
                prepare.assert_called_with(training_only=training_only, wan=wan_needed, lpips=True)
                train.assert_called_with(self.scene / "verify", "refine", None)

    def test_geometry_resume_reuses_recorded_choices_and_rejects_conflicts_before_gpu_setup(self):
        args = ["run.py", str(self.videos), "--output", str(self.scene)]
        with (patch.object(sys, "argv", args), patch.object(run, "ensure_python"),
              patch.object(run, "prepare_runtime") as prepare, patch.object(run, "train_scene") as train):
            for option, value in (("VIRTUAL_SUPERVISION", "invalid"), ("VGGT_EDGE", "640"), ("PROJECTION", "gpu"), ("PREFETCH", "2"),
                                  ("CONCURRENT_VIEWS", "yes"), ("COMPILE", "on")):
                with patch.dict(os.environ, {"SPARSECAM4D_" + option: value}), self.assertRaisesRegex(SystemExit, option):
                    run.main()
            prepare.assert_not_called()
            with patch.dict(os.environ, SPARSECAM4D_VGGT_EDGE="672", SPARSECAM4D_PROJECTION="cpu",
                            SPARSECAM4D_VIRTUAL_SUPERVISION="wan-enhanced"):
                run.main()
            manifest = self.scene / "capture.json"
            original = manifest.read_bytes()
            args.append("--resume")
            run.main()
            train.assert_called_with(self.scene, "project", None)
            self.assertEqual(views.geometry_options(json.loads(original)),
                             {"virtual_supervision": "wan-enhanced", "projection": "cpu", "vggt_edge": 672,
                              "trajectory": "linear"})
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
            with patch.dict(os.environ, SPARSECAM4D_VIRTUAL_SUPERVISION="wan-enhanced"):
                run.main()
            # A pre-options 720p scene must keep its exact original checkpoint digest.
            manifest = self.scene / "capture.json"
            capture = json.loads(manifest.read_text())
            for key in ("projection", "vggt_edge", "virtual_supervision", "video_policy", "trajectory", "wan_refinement"):
                del capture[key]
            manifest.write_text(json.dumps(capture))
            original = manifest.read_bytes()
            run.finish_stage(self.scene, run.EXTRACTED)
            self.assertEqual(views.geometry_options(capture),
                             {"virtual_supervision": "wan", "projection": "cpu", "vggt_edge": 518, "trajectory": "linear"})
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

    def test_dual_shards_match_single_with_unadjusted_scale_and_depth_spikes_at_the_seam(self):
        reads = {"cuda:0": [], "cuda:1": [], "cuda": []}

        def predict(device, rgb):
            poses, k, depth, confidence = geometry(None, rgb)
            t = int(rgb[0, 0, 0, 1])
            reads[device].append(t)
            poses[:, 0, 3] *= t + 1
            if t in (2, 3):
                start = 8 if t == 2 else 32
                depth[:, :, start:start + 12] *= 1.5
            return poses, k, depth * (t + 1), confidence

        with (tempfile.TemporaryDirectory() as tmp, patch.object(views, "predict_geometry", predict),
              patch.object(views, "load_vggt", side_effect=lambda device="cuda": device),
              patch.object(torch.cuda, "device"), patch.object(torch.cuda, "synchronize"),
              patch.object(torch.cuda, "max_memory_allocated", return_value=1024),
              patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="single")):
            root = Path(tmp)
            files = {i: [root / f"{i}_{t}.png" for t in range(5)] for i in range(3)}
            for paths in files.values():
                for t, path in enumerate(paths):
                    Image.new("RGB", (56, 28), (100, t, 10)).save(path)
            kwargs = dict(vggt_edge=56, projection="cpu", calibrate=True)
            single, dual, real = [root / name for name in ("single", "dual", "real")]
            for directory in (single, dual, real):
                directory.mkdir()
            views.project_scene(single, files, 1, virtual_supervision="wan-enhanced", **kwargs)
            os.environ["SPARSECAM4D_GPU_PROFILE"] = "dual-t4"
            with patch.object(views, "projection_path", wraps=views.projection_path) as writes:
                views.project_scene(dual, files, 1, virtual_supervision="wan-enhanced", **kwargs)
            self.assertEqual(writes.call_count, 10)
            self.assertEqual(reads, {"cuda:0": [0, 1, 2, 3], "cuda:1": [2, 3, 4], "cuda": [0, 1, 2, 3, 4]})
            for path in single.rglob("*"):
                if path.is_file():
                    self.assertEqual(path.read_bytes(), (dual / path.relative_to(single)).read_bytes(), path)
            for t, x in ((2, 12), (3, 36)):
                with Image.open(dual / f"preprocess/time_{t:04d}/projected/frame_00001.png") as frame:
                    self.assertEqual(frame.getpixel((x, 20))[-1], 0)
            views.project_scene(real, files, 0, virtual_supervision="real", **kwargs)
            self.assertEqual((real / views.CLOUD_FILE).read_bytes(), (dual / views.CLOUD_FILE).read_bytes())
            self.assertEqual(reads["cuda:0"][-1], 0)
            self.assertEqual(reads["cuda:1"], [2, 3, 4])

    def test_refined_rig_uses_original_depth_gauge_and_only_corrects_virtual_rgb(self):
        from preprocess import calibration

        colors = np.array([90, 105, 120])
        correction = np.zeros((3, 2, 3))
        correction[:, 0] = 1
        correction[:, 1] = (105 - colors)[:, None]
        size = (112, 56)
        raw = np.stack([np.full((*size[::-1], 3), c, np.uint8) for c in colors])
        poses, k, depth, confidence = geometry(None, raw)
        refined = poses.copy()
        refined[2, 0, 3] += .003
        report = {"accepted": True, "reason": "fixture", "color_model": correction.tolist(),
                  "photometric": {"accepted": True, "reason": "verified"}}
        seen = []

        def predict(_, images):
            np.testing.assert_array_equal(images, raw)
            return poses, k, depth, confidence

        def unproject(cam, rgb, z, *args, **kwargs):
            np.testing.assert_array_equal(z, depth[0])
            return original(cam, rgb, z, *args, **kwargs)

        def complete(video, observed, *, hints, spatial=False):
            self.assertTrue((video[observed | hints] == 105).all())
            seen.append(spatial)
            return video

        complete.generator = torch.Generator()
        original = views._unproject
        with (tempfile.TemporaryDirectory() as tmp, patch.object(views, "load_vggt"),
              patch.object(views, "predict_geometry", predict), patch.object(views, "_unproject", unproject),
              patch.object(calibration, "refine_rig", return_value=(refined, k, correction, report)) as solve):
            root = Path(tmp)
            files = {i: [root / f"{i}_{t}.png" for t in range(3)] for i in range(3)}
            for i, paths in files.items():
                for path in paths:
                    Image.fromarray(raw[i]).save(path)
            for mode in ("real", "wan-enhanced"):
                scene = root / mode
                scene.mkdir()
                views.project_scene(scene, files, 1, vggt_edge=112, projection="cpu",
                                    virtual_supervision=mode, calibrate=True)
                cameras = json.loads((scene / views.ANCHOR_FILE).read_text())
                np.testing.assert_array_equal([c["transform_matrix"] for c in cameras if c["is_true_image"]], refined)
            self.assertEqual(solve.call_count, 2)
            self.assertEqual((root / "real" / views.CLOUD_FILE).read_bytes(), (scene / views.CLOUD_FILE).read_bytes())
            cloud = PlyData.read(scene / views.CLOUD_FILE)["vertex"]
            np.testing.assert_array_equal(np.unique(cloud["red"]), colors)
            views.refine_views(complete, scene, cameras, 3, guidance=True, enhanced=True)
            views.spatial_views(complete, scene, cameras, files, 3, color_model=correction)
            self.assertEqual(set(seen), {True, False})
            for i, paths in files.items():
                for path in paths:
                    with Image.open(path) as image:
                        np.testing.assert_array_equal(np.asarray(image), raw[i])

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
        rgba, hints, _, surface = views.project_consensus(camera, clouds, sources=[camera, camera],
                                                         return_hints=True, return_depth=True)
        np.testing.assert_array_equal(rgba[0, :, 3], [255, 0, 0, 0, 0, 255, 255, 255])
        np.testing.assert_array_equal(hints[0, :, 3], [0, 0, 0, 0, 255, 0, 0, 0])
        np.testing.assert_array_equal(surface[0], [1, 0, 0, 0, 1, 1, 1, 1])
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

        with (tempfile.TemporaryDirectory() as tmp, patch.object(views, "load_vggt"),
              patch.object(views, "predict_geometry", side_effect=predict)):
            scene = Path(tmp)
            files = {i: [scene / f"{i}_{t}.png" for t in range(3)] for i in range(3)}
            for paths in files.values():
                for t, path in enumerate(paths):
                    rgb = np.full((28, 56, 3), (10, t, 30), dtype=np.uint8)
                    if t == 1:
                        rgb[:, 18:26, 0] = 200
                    Image.fromarray(rgb).save(path)
            views.project_scene(scene, files, 1, projection="cpu", vggt_edge=56)
            for t in range(3):
                with Image.open(scene / f"preprocess/time_{t:04d}/projected/frame_00001.png") as image:
                    if t == 1:
                        self.assertEqual(image.getpixel((12, 20)), (0, 0, 0, 0))  # isolated depth spike
                        self.assertEqual(image.getpixel((21, 20)), (200, t, 30, 255))  # motion
                        self.assertEqual(image.getpixel((31, 20)), (10, t, 30, 255))  # changed surface
                        self.assertEqual(image.getpixel((41, 20)), (0, 0, 0, 0))  # low confidence
                    else:
                        self.assertEqual(image.getpixel((12, 20)), (10, t, 30, 255))
                        self.assertEqual(image.getpixel((21, 20)), (10, t, 30, 255))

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

    def test_texture_modes_reject_high_coverage_from_disagreeing_cameras(self):
        with (tempfile.TemporaryDirectory() as tmp, patch.object(views, "load_vggt"),
              patch.object(views, "predict_geometry", side_effect=geometry)):
            scene = Path(tmp)
            files = {i: [scene / f"{i}.png"] for i in range(3)}
            for i, paths in files.items():
                Image.new("RGB", (32, 16), (i * 80, 0, 0)).save(paths[0])
            for mode in ("wan", "direct"):
                with self.subTest(mode=mode), self.assertRaisesRegex(
                        ValueError, "Insufficient corroborated coverage .*time 0, camera 1"):
                    views.project_scene(scene, files, 1, projection="cpu", virtual_supervision=mode)

    def test_wan_open_arc_propagates_all_poses_and_original_times(self):
        # Inward-looking cameras on a sphere, viewing the opposite interior wall.
        width, height = 112, 56
        poses = np.tile(np.eye(4), (4, 1, 1))
        poses[:, :3, :3] = Rotation.from_euler("y", [0, 39, 64, 140], degrees=True).as_matrix()
        poses[:, :3, 3] = -3 * poses[:, :3, 2]
        k = np.tile([[90., 0, 56], [0, 90., 28], [0, 0, 1]], (4, 1, 1))
        y, x = np.indices((height, width))
        depth = np.tile(6 / (1 + ((x - 56) ** 2 + (y - 28) ** 2) / 90**2), (4, 1, 1))
        with (tempfile.TemporaryDirectory() as tmp, patch.object(views, "load_vggt"),
              patch.object(views, "predict_geometry", return_value=(poses, k, depth, np.ones_like(depth)))):
            scene = Path(tmp).resolve()
            files = {i: [scene / f"{i}_{t}.png" for t in range(3)] for i in range(4)}
            for paths in files.values():
                for t, path in enumerate(paths):
                    Image.new("RGB", (width, height), (100 + t, 110, 120)).save(path)
            views.project_scene(scene, files, 8, vggt_edge=112, projection="cpu",
                                virtual_supervision="wan-enhanced", trajectory="arc150")
            cameras = json.loads((scene / views.ANCHOR_FILE).read_text())
            spatial_times = []

            def complete(video, observed, *, hints, spatial=False):
                if spatial:
                    t = len(spatial_times) // 4
                    spatial_times.append(t)
                    self.assertTrue((video[..., 0][observed | hints] == 100 + t).all())
                    self.assertTrue(observed[[0, 9], :height, :width].all())
                    self.assertFalse(observed[10:].any() or hints[10:].any())
                    return video + 8
                for t in range(3):
                    self.assertTrue((video[t, ..., 0][observed[t] | hints[t]] == 100 + t).all())
                self.assertFalse(observed[3:].any() or hints[3:].any())
                return video + 5

            complete.generator = torch.Generator()
            views.refine_views(complete, scene, cameras, 3, guidance=True, enhanced=True)
            views.spatial_views(complete, scene, cameras, files, 3)
            self.assertEqual(len(spatial_times), 12)  # Three gaps + reverse sweep of the 76-degree gap per time.
            views.verify_appearance(scene, [c for c in cameras if not c["is_true_image"]], 3, enhanced=True)
            views.finish_scene(scene, files, 3, len(cameras), wan=True, enhanced=True)
            records = json.loads((scene / views.TRANSFORMS_FILE).read_text())
            self.assertEqual(len(records), 28 * 3)
            for t in range(3):
                group = [r for r in records if r["time"] == t / 3]
                np.testing.assert_array_equal([r["transform_matrix"] for r in group[:4]], poses)
                self.assertEqual(len({r["time_pseudo"] for r in group[4:]}), 24)
                admitted = 0
                for record in group[4:]:
                    path = scene / record["file_path"]
                    with Image.open(path) as image, Image.open(appearance_path(path)) as mask:
                        accepted = np.asarray(mask)[..., 0] > 0
                        self.assertFalse(np.asarray(mask)[..., 1].any())
                        admitted += accepted.sum()
                        self.assertTrue((np.asarray(image)[accepted] == [108 + t, 118, 128, 0]).all())
                self.assertEqual(admitted > 0, t == 1)

    def test_enhanced_dual_pass_tracks_moving_texture_and_rejects_frozen_motion(self):
        from scipy.ndimage import gaussian_filter
        from utils.loss_utils import enhanced_texture_loss

        # Three rectified cameras, 120 pixels apart. Only the top half moves.
        width, height = 336, 168
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[:, 0, 3] = np.arange(3)
        k = np.tile([[360., 0, width / 2], [0, 360., height / 2], [0, 0, 1]], (3, 1, 1))
        depth = np.full((3, height, width), 3.)
        depth[:, -8:] = 4.
        texture = np.random.default_rng(91).normal(125., 80., (height, width + 240))
        texture = gaussian_filter(texture, .8).clip(20, 225).round().astype(np.uint8)
        calls = []

        def predict(video, observed, *, hints, **kwargs):
            calls.append(video.shape)
            # Add a spatially varying detail that moves with the surface.
            residual = 4 + (video[..., :1] // 32) % 5
            return np.clip(video.astype(np.int16) + residual, 0, 255).astype(np.uint8)

        predict.generator = torch.Generator()
        with (tempfile.TemporaryDirectory() as tmp, patch.object(views, "load_vggt"),
              patch.object(views, "predict_geometry", return_value=(poses, k, depth, np.ones_like(depth)))):
            scene = Path(tmp).resolve()
            files = {i: [scene / f"{i}_{t}.png" for t in range(3)] for i in range(3)}
            for t in range(3):
                atlas = texture.copy()
                atlas[:84] = np.roll(texture[:84], 3 * t, axis=1)
                for i, paths in files.items():
                    Image.fromarray(atlas[:, 120 * i:120 * i + width]).convert("RGB").save(paths[t])
            views.project_scene(scene, files, 3, vggt_edge=width, projection="cpu", virtual_supervision="wan-enhanced")
            cameras = json.loads((scene / views.ANCHOR_FILE).read_text())
            targets = [c for c in cameras if not c["is_true_image"]]
            views.refine_views(predict, scene, cameras, 3, guidance=True, enhanced=True)
            self.assertEqual(len(calls), len(targets))
            views.spatial_views(predict, scene, cameras, files, 3)
            self.assertGreater(len(calls), len(targets))
            views.verify_appearance(scene, targets, 3, enhanced=True)
            path = scene / "preprocess/time_0001" / targets[0]["file_path"]
            source, measured, hints = views.read_projection(scene, 1, targets[0], guidance=True)
            view = SimpleNamespace(image_path=path, meta_only=True, is_true_image=False, resolution=(width, height))
            dataset = SharedCameraDataset([view], False, None, None, cache_activate=False, consensus=True,
                                          wan_appearance=True, wan_enhanced=True)
            target, _, masks = dataset[0]
            np.testing.assert_array_equal(masks[0].numpy(), measured)
            static, moving = (masks[1:] > 0).numpy()
            self.assertFalse((static & moving).any() or ((static | moving) & ~hints).any())
            self.assertGreater(static[100:140].sum(), 100)
            self.assertGreater(moving[20:65, :65].sum(), 100)
            self.assertFalse(static[20:65].any() or moving[100:140].any())
            self.assertTrue(((masks[1:] > 0) & (masks[1:] < 1)).any())
            prediction = (torch.tensor(source).permute(2, 0, 1) / 255.).requires_grad_()
            torch.testing.assert_close(target[:, measured], prediction[:, measured])
            for accepted in (static, moving):
                delta = ((target - prediction)[:, accepted] * 255).round()
                self.assertGreater(delta.min(), 0)
                self.assertGreater(delta.unique().numel(), 1)
            loss = enhanced_texture_loss(prediction, target, masks, lambda a, b, **kw: kw["mask"] * (a-b).abs(),
                                         .02, .8)
            grad, = torch.autograd.grad(loss, prediction)
            self.assertTrue(grad[:, static].any() and grad[:, moving].any())
            self.assertFalse(grad[:, ~(static | moving)].any())
            self.assertGreater(grad[:, static].abs().mean(), grad[:, moving].abs().mean())
            # Keep the spatial detail and its motion intact but make the temporal
            # reference disagree with one previously admitted moving hint.
            y, x = np.argwhere(moving[20:65, :65] & (source[20:65, :65, 0] <= 223))[0]
            y += 20
            temporal = path.parent.parent / "temporal" / path.name
            with Image.open(temporal) as image:
                rgba = np.array(image)
            rgba[y, x, 0] = int(source[y, x, 0]) + 32
            Image.fromarray(rgba).save(temporal)
            views.spatial_views(predict, scene, cameras, files, 3)
            with Image.open(path.parent.parent / "spatial" / path.name) as image:
                self.assertGreater(image.getpixel((int(x), int(y))), 0)
            views.verify_appearance(scene, targets, 3, enhanced=True)
            checked, _, revised = dataset[0]
            torch.testing.assert_close(checked, target, rtol=0, atol=0)
            self.assertFalse(revised[1:, y, x].any())
            self.assertTrue(revised[2, 20:65, :65].any())
            torch.testing.assert_close(revised[1], masks[1], rtol=0, atol=0)
            # Freeze the moving strip in the two neighboring outputs without
            # touching either source geometry or the center-frame proposal.
            with Image.open(path) as image:
                center = np.asarray(image)
            for t in (0, 2):
                neighbor = scene / f"preprocess/time_{t:04d}" / targets[0]["file_path"]
                with Image.open(neighbor) as image:
                    rgba = np.array(image)
                rgba[:84, :85, :3] = center[:84, :85, :3]
                Image.fromarray(rgba).save(neighbor)
            views.verify_appearance(scene, targets, 3, enhanced=True)
            _, _, rejected = dataset[0]
            self.assertFalse(rejected[1:, 20:65, :65].any())
            torch.testing.assert_close(rejected[1, 100:140], masks[1, 100:140], rtol=0, atol=0)
            with Image.open(path) as image:
                rgba = np.array(image)
            rgba[hints, :3] = 255
            Image.fromarray(rgba).save(path)
            views.verify_appearance(scene, targets, 3, enhanced=True)
            self.assertFalse(dataset[0][2][1:].any())

    def test_final_wan_appearance_needs_stable_real_geometry_time_and_neighbor_pose(self):
        def predict(model, rgb):
            poses, k, depth, confidence = geometry(model, rgb)
            poses[:, 0, 3] = np.arange(3) * .35
            return poses, k, depth, confidence

        with (tempfile.TemporaryDirectory() as tmp, patch.object(views, "load_vggt"),
              patch.object(views, "predict_geometry", side_effect=predict)):
            scene = Path(tmp).resolve()
            files = {i: [scene / f"{i}_{t}.png" for t in range(5)] for i in range(3)}
            for paths in files.values():
                for path in paths:
                    Image.new("RGB", (112, 56), (100, 110, 120)).save(path)
            views.project_scene(scene, files, 3, vggt_edge=112, projection="cpu", virtual_supervision="wan")
            cameras = json.loads((scene / views.ANCHOR_FILE).read_text())
            targets = [c for c in cameras if not c["is_true_image"]]
            def complete(video, observed, *, hints):
                self.assertTrue((video[:5, :56, :112][~(observed | hints)[:5, :56, :112]] == 127).all())
                return video + 8
            views.refine_views(complete, scene, cameras, 5, guidance=True)
            folder = scene / "preprocess/time_0002"
            frame = folder / targets[0]["file_path"]
            mask = appearance_path(frame)
            with Image.open(frame) as generated, Image.open(mask) as accepted:
                self.assertEqual(generated.getpixel((10, 40)), (108, 118, 128, 0))
                self.assertEqual(accepted.getpixel((10, 40)), 255)
                self.assertFalse((np.asarray(generated)[..., 3] & np.asarray(accepted)).any())
                self.assertFalse(np.asarray(accepted)[:7].any())
            for t in (0, 4):
                with Image.open(appearance_path(scene / f"preprocess/time_{t:04d}" / targets[0]["file_path"])) as edge:
                    self.assertFalse(np.asarray(edge).any())
            # The same 3D point lands at different coordinates in the two poses.
            a, b = [np.load((folder / "guidance" / Path(c["file_path"]).name).with_suffix(".npy"))
                    for c in targets[:2]]
            key = a[1, a[0] == 40 * 112 + 10].item()
            other = b[0, b[1] == key].item()
            self.assertNotEqual(other, 40 * 112 + 10)
            for kind in ("flicker", "view", "real motion", "hallucination", "conflicting hints"):
                changes = []
                for t in ((1,) if kind in ("flicker", "real motion") else (1, 2, 3)):
                    neighbor = kind in ("view", "conflicting hints")
                    path = scene / f"preprocess/time_{t:04d}" / targets[int(neighbor)]["file_path"]
                    if kind in ("real motion", "conflicting hints"):
                        path = path.parent.parent / "guidance" / path.name
                    changes.append((path, path.read_bytes()))
                    with Image.open(path) as image:
                        xy = (other % 112, other // 112) if neighbor else (10, 40)
                        color = {"hallucination": 240, "conflicting hints": 130}.get(kind, 85)
                        image.putpixel(xy, (color, 118, 128, image.getpixel(xy)[3]))
                        image.save(path)
                views.verify_appearance(scene, targets, 5)
                with Image.open(mask) as accepted:
                    self.assertEqual(accepted.getpixel((10, 40)), 0, kind)
                for path, original in changes:
                    path.write_bytes(original)
            # A same-color occluder can pass both RGB checks, but changes the source point.
            path = scene / "preprocess/time_0001/guidance" / Path(frame.name).with_suffix(".npy")
            matches = np.load(path)
            index = np.flatnonzero(matches[1] == key).item()
            matches[1, [index, index + 1]] = matches[1, [index + 1, index]]
            np.save(path, matches)
            views.verify_appearance(scene, targets, 5)
            with Image.open(mask) as accepted:
                self.assertEqual(accepted.getpixel((10, 40)), 0)
            matches[1, index] = key
            np.save(path, matches)
            with self.assertRaisesRegex(ValueError, "Ambiguous source"):
                views.verify_appearance(scene, targets, 5)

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
