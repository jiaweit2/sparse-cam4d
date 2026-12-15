"""Exercise the native trainer, Adam, camera poses, HexPlane and PyAV on CPU."""
from argparse import ArgumentParser
from contextlib import ExitStack
from fractions import Fraction
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import av
import numpy as np
from PIL import Image
import torch

from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams
from preprocess.utils.sfm_utils import store_ply_with_time
from utils import checkpoints as saves


def cpu_torch():
    module = SimpleNamespace(**vars(torch))
    module.cuda = Mock()

    def cpu(factory):
        def allocate(*args, **kwargs):
            kwargs.pop("device", None)
            return factory(*args, **kwargs)
        return allocate

    for name in ("rand", "zeros", "ones", "zeros_like", "tensor"):
        setattr(module, name, cpu(getattr(torch, name)))
    return module


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.model = self.root / "model"
        self.model.mkdir()

    def test_retention_corruption_and_interrupted_publication(self):
        def save(step):
            path = saves.checkpoint_path(self.model, step)
            params = (None,) * 11 + ({"sparsecam4d": {"scene": "abc"}},)
            saves.save_checkpoint(path, params, step, "abc")
            return path

        for step in range(1000, 17000, 1000):
            save(step)
        self.assertEqual(sorted(p.name for p in self.model.glob("*.pth")), [
            "chkpnt15000.pth", "chkpnt7000.pth", "recovery-14000.pth", "recovery-16000.pth",
        ])
        latest = saves.latest_checkpoint(self.model, "abc")
        with patch.object(torch, "save", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            save(17000)
        self.assertFalse(list(self.model.glob("*.tmp")))
        self.assertEqual(saves.latest_checkpoint(self.model, "abc"), latest)
        with patch.object(Path, "write_text", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "disk full"):
            save(17000)
        self.assertEqual(saves.latest_checkpoint(self.model, "abc"), latest)
        latest.write_bytes(b"truncated")
        self.assertEqual(saves.latest_checkpoint(self.model, "abc").name, "chkpnt15000.pth")
        with self.assertRaisesRegex(ValueError, "No valid recovery"):
            saves.latest_checkpoint(self.model, "wrong scene")
        for step in range(16000, 31000, 1000):
            save(step)
        self.assertEqual(sorted(p.name for p in self.model.glob("*.pth")), [
            "chkpnt15000.pth", "chkpnt30000.pth", "chkpnt7000.pth", "recovery-28000.pth", "recovery-29000.pth",
        ])
        self.assertEqual(saves.latest_checkpoint(self.model, "abc").name, "chkpnt30000.pth")

    def tiny_scene(self):
        parser = ArgumentParser()
        for group in (ModelParams, OptimizationParams, PipelineParams, ModelHiddenParams):
            group(parser)
        args = parser.parse_args([])
        args.source_path, args.model_path = str(self.root), str(self.model)
        args.config = str(self.root / "train.yaml")
        args.transforms_file, args.ply_file = "sfm_transforms_extend.json", "vggt.ply"
        args.video_recovery = args.train_distortion = args.eval = args.dataloader = True
        args.data_device, args.rgb_cache_mib, args.loader_workers = "cpu", 1, 0
        args.iterations, args.Ntime, args.frame_ratio, args.resolution = 6, 3, 0.1, 1
        args.lambda_pose, args.cam_optim_until_iter, args.densify_until_iter = 1., 4, 5
        args.distortion_optim_from_iter, args.sh_increase_interval = 1, 2
        args.net_width, args.multires, args.apply_film_modulate = 8, [1], True
        args.distortion_chunk_size = 2
        args.kplanes_config.update(input_coordinate_dim=5, output_coordinate_dim=2, resolution=[4, 4, 4, 4, 3])
        args.lambda_hexplane = 0
        (self.root / "capture.json").write_text(json.dumps({"frames": 3, "fps": "30000/1001"}))
        Path(args.config).write_text("fixture")
        xyz = np.array([[0., 0., 1.], [.1, .2, 1.1], [.3, .1, .8]], dtype=np.float32)
        store_ply_with_time(self.root / args.ply_file, xyz, np.full_like(xyz, 123))
        records = []
        for cid in range(3):
            pose = np.eye(4)
            pose[0, 3] = cid / 10
            for t in range(3):
                name = f"preprocess/time_{t:04d}/diffusion/frame_{cid:05d}.png"
                path = self.root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (19, 17), (30, 0, 50)).save(path)
                records.append(dict(file_path=name, time=t / 3, id=cid, is_true_image=cid < 2,
                                    width=19, height=17, cx=9., cy=8., fx=14., fy=14., transform_matrix=pose.tolist()))
        (self.root / args.transforms_file).write_text(json.dumps(records))
        saves.finish_stage(self.root, saves.PREPARED)
        return args

    def test_native_resume_replays_updates_and_retries_interrupted_live_playback(self):
        def rasterizer(raster_settings):
            def rasterize(means3D, means2D, viewmatrix, ts, **kwargs):
                value = means3D.mean() + means2D.mean() + ts.mean() / 100 + viewmatrix[0, 1] + viewmatrix[3, 1]
                image = (value + raster_settings.timestamp).expand(3, raster_settings.image_height,
                                                                     raster_settings.image_width) / 10
                return image, torch.ones(len(means3D)), None, None, None, None
            return rasterize

        extensions = {
            "simple_knn._C": SimpleNamespace(distCUDA2=lambda pts: torch.ones(len(pts))),
            "gaussian_renderer.diff_gaussian_rasterization": SimpleNamespace(
                GaussianRasterizationSettings=SimpleNamespace, GaussianRasterizer=rasterizer),
        }
        # Restore only these modules: unloading Torch's lazy imports re-registers native operators.
        for name in [*extensions, "train", "gaussian_renderer"]:
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules.pop(name))
            else:
                self.addCleanup(sys.modules.pop, name, None)
        sys.modules.update(extensions)
        with patch.object(torch.cuda, "synchronize"):
            import gaussian_renderer
            import train
            from scene import mix_gaussian_model

        args = self.tiny_scene()
        train.args, train.TENSORBOARD_FOUND = args, False
        train.torch = cpu_torch()
        train.PerceptualLoss = Mock()  # Disabled on this fixture; do not download AlexNet.
        samples, playback = [], []
        movie = self.model / saves.PREVIEW
        interrupt = True

        def render(view, camera, model, pipe, bg, **kwargs):
            if not torch.is_grad_enabled():
                self.assertTrue((self.model / f"chkpnt{train.PREVIEW_STEP}.pth").is_file())
                self.assertFalse((self.model / f"chkpnt{args.iterations}.pth").exists())
                self.assertTrue(view.is_true_image)
                self.assertEqual(camera.camera_id, 1)
                playback.append(view.timestamp)
                if interrupt and len(playback) == 2:
                    raise RuntimeError("render interrupted")
            else:
                samples.append((view.uid, random.random(), np.random.rand(), torch.rand(()).item(),
                                camera.q.requires_grad, next(model._distortion_list.parameters()).requires_grad))
            return gaussian_renderer.differentiable_render_with_hexplane(view, camera, model, pipe, bg, **kwargs)

        train.differentiable_render_with_hexplane = render

        def run(checkpoint=None, short_schedule=True):
            with (patch.object(mix_gaussian_model, "torch", train.torch),
                  patch.object(gaussian_renderer, "torch", train.torch),
                  patch.object(torch.Tensor, "cuda", lambda self, *a, **kw: self),
                  patch.object(torch.nn.Module, "cuda", lambda self: self),
                  ExitStack() as stack):
                if short_schedule:
                    stack.enter_context(patch.object(train, "SAVE_EVERY", 2))
                    stack.enter_context(patch.object(train, "PREVIEW_STEP", 4))
                    stack.enter_context(patch.object(saves, "MILESTONES", (2, 4, 6)))
                train.training(args, args, args, [], [], checkpoint, True, -1, 4, [0, 1], 3, 1,
                               True, False, 2, [], [0, 2], [0], args)

        with self.assertRaisesRegex(RuntimeError, "render interrupted"):
            run()
        self.assertFalse(movie.exists())
        self.assertFalse(list(self.model.glob("*.tmp")))
        expected_samples = samples[4:]
        original, step = torch.load(self.model / "chkpnt4.pth", weights_only=True)
        self.assertEqual(step, 4)
        self.assertEqual(len(original[-2]), 1)
        reader = train.MixGaussianModel(args.sh_degree, gaussian_dim=4, distortion_args=args)
        reader.restore(original, None)
        reader.restore(original, None)
        self.assertEqual(len(reader._distortion_list), 1)
        torch.testing.assert_close(reader._distortion_list.state_dict(), original[-1], rtol=0, atol=0)
        self.assertAlmostEqual(reader._distortion_list[0].deformation_net.max_dx.item(), original[12])
        self.assertGreater(original[10].sum().item(), 0)
        optimizer = original[11]
        for name in ("xyz", "deformation_0", "grid_0", "cam_rotation", "cam_translation"):
            group = next(g for g in optimizer["param_groups"] if g["name"] == name)
            self.assertTrue(any(i in optimizer["state"] for i in group["params"]), name)
        self.assertTrue(any(not torch.equal(q, torch.tensor([1., 0., 0., 0.]))
                            for q, _ in optimizer["sparsecam4d"]["poses"].values()))

        interrupt = False
        samples.clear()
        playback.clear()
        run(self.model / "chkpnt2.pth")
        self.assertEqual(samples[:4], expected_samples)
        self.assertTrue(all(s[-2:] == (True, True) for s in samples[:4]))
        self.assertTrue(all(s[-2:] == (False, False) for s in samples[4:]))
        continued, _ = torch.load(self.model / "chkpnt4.pth", weights_only=True)
        torch.testing.assert_close(continued[:11], original[:11], rtol=0, atol=0)
        torch.testing.assert_close(continued[12:], original[12:], rtol=0, atol=0)
        torch.testing.assert_close(continued[11]["state"], optimizer["state"], rtol=0, atol=0)
        torch.testing.assert_close(continued[11]["sparsecam4d"]["poses"], optimizer["sparsecam4d"]["poses"], rtol=0, atol=0)
        self.assertEqual(continued[11]["param_groups"], optimizer["param_groups"])

        # Resume at the playback boundary itself, across a sampler epoch transition.
        expected_samples = samples[4:]
        samples.clear()
        playback.clear()
        (self.model / "chkpnt6.pth").unlink()
        movie.unlink()
        run(self.model / "chkpnt4.pth")
        self.assertEqual(samples, expected_samples)
        self.assertTrue((self.model / "chkpnt6.pth").exists())
        np.testing.assert_allclose(playback, [0, 10 / 3, 20 / 3])

        # Cross the real 15k boundary without doing 15k updates: advance just the fixture cursor.
        state = continued[11]["sparsecam4d"]
        seed, batch, length, *_ = state["sampling"]
        state["sampling"] = (seed, batch, length, *divmod(14_999, length))
        torch.save((continued, 14_999), self.root / "cursor.pth")
        args.iterations, args.densify_until_iter, args.cam_optim_until_iter = 15_001, 15_000, 7_000
        samples.clear()
        playback.clear()
        movie.unlink()
        run(self.root / "cursor.pth", short_schedule=False)
        self.assertEqual(saves.latest_checkpoint(self.model, state["scene"]).name, "chkpnt15000.pth")
        self.assertEqual(len(samples), 4)  # 15,000 and 15,001, two views each
        np.testing.assert_allclose(playback, [0, 10 / 3, 20 / 3])
        with av.open(str(movie)) as video:
            stream = video.streams.video[0]
            self.assertEqual(stream.codec_context.name, "h264")
            self.assertEqual((stream.width, stream.height, stream.pix_fmt), (20, 18, "yuv420p"))
            self.assertEqual(stream.average_rate, Fraction(30000, 1001))
            frames = list(video.decode(video=0))
            self.assertEqual([f.pts * f.time_base for f in frames], [Fraction(i * 1001, 30000) for i in range(3)])
            levels = [f.to_ndarray(format="rgb24").mean() for f in frames]
            self.assertTrue(np.all(np.diff(levels) > 65))
