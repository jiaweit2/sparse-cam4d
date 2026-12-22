"""Offline paired training parity and optional real two-device CUDA checks."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.utils.cpp_extension import CUDA_HOME

from tests import test_recovery
from utils import checkpoints
from utils.data_utils import EpochAwareStratifiedSampler
from utils.dual_training import DualTraining, check_smoke_texture, require_dual_t4
from utils.video_options import DIRECT, ENHANCED, VIDEO_POLICY, WAN_REFINEMENTS, appearance_path, direct_path


class PairedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_recovery.RecoveryTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.train, self.renderer, self.args = self.fixture.cpu_trainer()
        self.enterContext(patch.object(self.train, "require_dual_t4", return_value=torch.device("cpu")))
        self.enterContext(patch.object(torch.cuda, "synchronize"))
        self.enterContext(patch.object(torch.cuda, "max_memory_allocated", side_effect=lambda rank: rank + 10))
        self.enterContext(patch.object(torch.cuda, "max_memory_reserved", return_value=100))
        self.enterContext(patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4"))
        self.enterContext(torch.random.fork_rng(devices=[]))
        (self.fixture.root / checkpoints.CALIBRATION).write_text("{}")
        self.capture("consensus")

    def capture(self, mode, *, smoke=False):
        manifest = {"frames": self.args.Ntime, "gpu_profile": "dual-t4", "video_policy": VIDEO_POLICY,
                    "virtual_supervision": mode}
        if mode in WAN_REFINEMENTS:
            manifest["wan_refinement"] = WAN_REFINEMENTS[mode]
        if smoke:
            manifest["smoke"] = True
        (self.fixture.root / "capture.json").write_text(json.dumps(manifest))

    def run_scene(self, checkpoint=None):
        torch.random.default_generator.manual_seed(42)
        self.train.training(self.args, self.args, self.args, [], [], checkpoint, True, -1, 4, [0, 1],
                            3, 1, True, False, 2, [], [0, self.args.Ntime - 1], [0], self.args)

    def test_enhanced_and_wan_texture_remain_dc_only_and_replay(self):
        # Exercise the actual masked losses, both backwards, reduction, Adam and resume.
        for enhanced in (True, False):
            with self.subTest(enhanced=enhanced), patch.object(
                    self.fixture, "cpu_trainer", return_value=(self.train, None, self.args)):
                self.capture(ENHANCED if enhanced else "wan")
                self.fixture.check_wan_gradients(enhanced)

    def test_real_only_uses_both_caches_with_independent_memory_pressure(self):
        args = self.args
        args.consensus_views = args.matched_video = True
        args.train_distortion = False
        self.capture("real")
        path = self.fixture.root / args.transforms_file
        path.write_text(json.dumps([v for v in json.loads(path.read_text()) if v["is_true_image"]]))
        checkpoints.finish_stage(self.fixture.root, checkpoints.PREPARED)
        caches = {}
        plan = self.train.adjust_training_memory

        def budget(model, cache, *params, **kwargs):
            owner = model.optimizer is not None
            caches[owner] = cache
            self.fixture.memory.return_value = (15 << 30 if owner else 256 << 20, 15 << 30)
            plan(model, cache, *params, **kwargs)

        with patch.object(self.train, "adjust_training_memory", budget):
            self.run_scene()
        self.assertGreater(caches[True].used, 0)
        self.assertEqual(caches[False].used, 0)
        for cache in caches.values():
            self.assertEqual(cache.hits["RGB"] + cache.misses["RGB"], args.iterations)
        self.train.PerceptualLoss.assert_not_called()

    def test_pp02_frozen_holdout_tracks_both_real_gradients_and_never_checkpoints(self):
        from scripts import pp02_holdout as h, pp02_real as real

        args, root = self.args, self.fixture.root
        args.consensus_views = args.matched_video = True
        args.train_distortion = False
        args.Ntime, args.iterations, args.cam_optim_from_iter = len(h.TIMES), real.STEPS, 3000
        args.densify_until_iter, args.sh_increase_interval = 15000, 1000
        self.train.torch.cuda.max_memory_allocated.return_value = 10
        self.train.torch.cuda.max_memory_reserved.return_value = 100
        self.enterContext(patch.object(h, "CAPTURE_SIZE", (19, 17)))
        self.enterContext(patch.object(checkpoints, "MILESTONES", (2, 4)))
        self.enterContext(patch.object(torch.cuda, "get_device_name", return_value="fixture"))
        self.capture("real")
        manifest = root / "capture.json"
        capture = json.loads(manifest.read_text())
        capture.update(evaluation=real.EVALUATION, sources=h.SOURCES, times=list(h.TIMES), source_sha256={})
        manifest.write_text(json.dumps(capture))
        poses = np.tile(np.eye(4), (4, 1, 1))
        poses[:, 0, 3] = [0, .15, .2, .3]
        k = np.tile([[14., 0, 9], [0, 14., 8], [0, 0, 1]], (4, 1, 1))
        (root / checkpoints.CALIBRATION).write_text(json.dumps(dict(poses=poses.tolist(), intrinsics=k.tolist())))
        path = root / args.transforms_file
        template = json.loads(path.read_text())[0]
        (root / "images").mkdir()
        records = []
        for j, c in enumerate(h.SOURCES):
            for i, t in enumerate(h.TIMES):
                name = f"images/cam{j:02d}_{t:04d}.png"
                Image.new("RGB", (19, 17), (30, t, c)).save(root / name)
                records.append(dict(template, file_path=name, time=i / args.Ntime, id=j,
                                    transform_matrix=poses[h.RIG.index(c)].tolist()))
        path.write_text(json.dumps(records))
        checkpoints.finish_stage(root, checkpoints.PREPARED)
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.run_scene(self.fixture.model / "invalid.pth")
        with patch.object(args, "iterations", 30000), self.assertRaisesRegex(ValueError, "bounded"):
            self.run_scene()
        original = self.train.differentiable_render_with_hexplane
        times = []
        silent_peer = True

        def render(view, camera, model, pipe, bg, **kwargs):
            if "batch_idx" in kwargs:
                result = original(view, camera, model, pipe, bg, **kwargs)
                if silent_peer and kwargs["batch_idx"] == 1:
                    result["render"] = result["render"] * 0
                return result
            self.assertFalse(torch.is_grad_enabled() or kwargs["apply_distortion"] or kwargs["screen_grad"])
            torch.testing.assert_close(camera.T, torch.tensor([-.15, 0., 0.]))
            times.append(view.timestamp)
            return dict(render=torch.full((3, 17, 19), .1 if not model.optimizer.state else .8),
                        alpha=torch.ones(1, 17, 19))

        with patch.object(self.train, "differentiable_render_with_hexplane", render):
            with self.assertRaisesRegex(FloatingPointError, "device 1"):
                self.run_scene()
            self.assertFalse((self.fixture.model / "control.json").exists())
            silent_peer = False
            times.clear()
            self.run_scene()
        self.assertEqual(times, [i / 9 / .1 for i in range(9)] * 2)
        receipt = json.loads((self.fixture.model / "control.json").read_text())
        self.assertEqual((receipt["real"], receipt["virtual"], receipt["nonzero_pairs"]),
                         ([401, 401], [0, 0], [401, 401]))
        self.assertEqual(receipt["updates"], 400)
        self.assertGreater(receipt["changed_dc"], 0)
        self.assertEqual(receipt["opaque_pixels_by_frame"]["trained"], [19 * 17] * 9)
        with np.load(self.fixture.model / "predictions.npz") as data:
            self.assertTrue((data["initial"] == 26).all() and (data["trained"] == 204).all())
        self.assertFalse(list(self.fixture.model.glob("*.pth")))
        self.train.PerceptualLoss.assert_not_called()

    def test_direct_postpass_only_changes_dc_and_replays_the_same_frozen_baseline(self):
        from utils.sh_utils import C0

        args, root = self.args, self.fixture.root
        args.consensus_views = args.matched_video = True
        self.enterContext(patch.object(checkpoints, "MILESTONES", (2, 4, 6)))
        records = json.loads((root / args.transforms_file).read_text())
        examples = [r for r in records if not r["is_true_image"]]
        records = [r for r in records if r["is_true_image"]]
        for cid in (2, 3):
            for t, example in enumerate(examples):
                name = f"preprocess/time_{t:04d}/projected/frame_{cid:05d}.png"
                records.append(dict(example, id=cid, file_path=name))
                path = root / name
                path.parent.mkdir(exist_ok=True)
                image = Image.new("RGBA", (19, 17))
                image.paste((30, 40, 50, 255), (0, 0, 7, 17))
                image.save(path)
                sidecar = direct_path(path)
                sidecar.parent.mkdir(exist_ok=True)
                x = np.indices((17, 19))[1]
                pixels = np.flatnonzero((x >= 7) & (x < 17)).astype(np.int32)
                np.savez(sidecar, pixels=pixels, keys=pixels, stationary=np.ones(len(pixels), bool),
                         rgb=np.full((len(pixels), 3), 110, np.uint8), depth=np.where(x < 17, 2., 0.).astype(np.float32))
        (root / args.transforms_file).write_text(json.dumps(records))
        checkpoints.finish_stage(root, checkpoints.PREPARED)
        self.run_scene()
        final = self.fixture.model / "chkpnt6.pth"
        baseline = torch.load(final, weights_only=True)[0]
        self.capture(DIRECT)
        checkpoints.finish_stage(root, checkpoints.PREPARED)
        original = self.train.differentiable_render_with_hexplane
        renders = []
        occluded = False

        def render(view, camera, model, pipe, bg, **kwargs):
            if "batch_idx" in kwargs:
                return original(view, camera, model, pipe, bg, **kwargs)
            self.assertFalse(kwargs["apply_distortion"] or kwargs["screen_grad"] or view.is_true_image)
            torch.testing.assert_close(camera.T, camera.T_origin)
            torch.testing.assert_close(camera.q, camera.q_origin)
            renders.append((view.timestamp, torch.is_grad_enabled()))

            def rasterize(shs, means3D, opacities, ts, **inputs):
                torch.testing.assert_close(shs[:, :1], baseline[2])
                color = shs[0, 0, :, None, None] * C0 + means3D.mean() + opacities.mean() + ts.mean()
                rgb = (color - color.detach() + 100 / 255).expand(3, 17, 19)
                # A nearer surface in one temporal neighbor at one pose must veto both poses.
                z = 1. if occluded and view.timestamp == 0 and view.camera_id == 3 else 2.
                alpha = torch.full((1, 17, 19), .96)
                return rgb, torch.ones(len(ts)), z * alpha, alpha, None, None

            with patch.object(self.renderer, "GaussianRasterizer", return_value=rasterize):
                return original(view, camera, model, pipe, bg, **kwargs)

        with patch.object(self.train, "differentiable_render_with_hexplane", render):
            for checkpoint in (None, self.fixture.model / "chkpnt4.pth"):
                self.run_scene(checkpoint)
                result = torch.load(final, weights_only=True)[0]
                info = result[11]["sparsecam4d"]["direct_texture"]
                self.assertEqual((info["static"], info["moving"], info["changed_dc"]), (2 * 8 * 15, 0, 3))
                self.assertEqual(info["hints"], 6 * 10 * 17)
                torch.testing.assert_close(info["baseline_dc"], baseline[2])
                self.assertTrue((result[2][0] > baseline[2][0]).all())
                self.assertLessEqual(float((result[2][0] - baseline[2][0]).max() * C0 * 255), 3.0001)
                torch.testing.assert_close(result[2][1:], baseline[2][1:])
                torch.testing.assert_close(result[:2] + result[3:11] + result[12:], baseline[:2] + baseline[3:11] + baseline[12:])
                torch.testing.assert_close(result[11]["state"], baseline[11]["state"])
                for key in ("poses", "sampling", "torch"):
                    torch.testing.assert_close(result[11]["sparsecam4d"][key], baseline[11]["sparsecam4d"][key])
                self.assertNotIn("direct_texture", torch.load(self.fixture.model / "chkpnt4.pth",
                                                              weights_only=True)[0][11]["sparsecam4d"])
            occluded = True
            self.run_scene(self.fixture.model / "chkpnt4.pth")
            rejected = torch.load(final, weights_only=True)[0]
            info = rejected[11]["sparsecam4d"]["direct_texture"]
            self.assertEqual(info["rejected"], info["hints"])
            self.assertEqual(info["changed_dc"], 0)
            torch.testing.assert_close(rejected[2], baseline[2], rtol=0, atol=0)
        self.assertEqual(sum(grad for _, grad in renders), 4)
        self.assertTrue(all(0 < t < 6 for t, grad in renders if grad))
        self.train.PerceptualLoss.assert_not_called()

    def test_matches_serial_poses_field_topology_stats_and_adam_across_resume(self):
        args = self.args
        self.fixture.consensus_targets(args)
        args.matched_video = True
        args.lambda_hexplane = 1.
        args.densify_until_num_points = 5
        args.densify_from_iter, args.densification_interval, args.opacity_reset_interval = 1, 2, 4
        args.densify_grad_threshold = 0.
        self.enterContext(patch.object(checkpoints, "MILESTONES", (2, 4, 6)))

        def pairs(sampler):
            # Distinct timestamps are legal for the real pair, even on one pose.
            a, b, c = sampler.real_idxs[:3]
            v = sampler.pseudo_idxs[-1]
            r = sampler.real_by_time[sampler.times[v]][0]
            return iter([a, b, r, v, c, a, r, v][sampler.offset:])

        self.enterContext(patch.object(EpochAwareStratifiedSampler, "__iter__", pairs))

        def read(step):
            return torch.load(self.fixture.model / f"chkpnt{step}.pth", weights_only=True)[0]

        with patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="single"):
            self.run_scene()
            expected = [read(step) for step in (2, 4, 6)]
        self.assertEqual(len(expected[0][1]), 5)
        self.assertTrue(expected[0][11]["state"])
        for start, prefetch in ((None, "1"), (self.fixture.model / "chkpnt2.pth", "0")):
            with patch.dict(os.environ, SPARSECAM4D_PREFETCH=prefetch):
                self.run_scene(start)
            for step, reference in zip((2, 4, 6), expected, strict=True):
                actual = read(step)
                torch.testing.assert_close(actual[:11], reference[:11])
                torch.testing.assert_close(actual[12:], reference[12:])
                torch.testing.assert_close(actual[11]["state"], reference[11]["state"])
                for key in ("poses", "sampling", "torch"):
                    torch.testing.assert_close(actual[11]["sparsecam4d"][key], reference[11]["sparsecam4d"][key])

    def test_tv_only_updates_reach_warmup_field_when_reused_after_freeze(self):
        from scene.deformation import deform_network
        args = self.args
        self.fixture.consensus_targets(args)
        args.matched_video, args.lambda_hexplane = True, 1.
        setup = self.train.MixGaussianModel.setup_distortion_fields
        forward = deform_network.forward
        rendered = []

        def pairs(sampler):
            early, late = sorted(sampler.pseudo_idxs, key=sampler.times.__getitem__)
            # The first field is used frozen at steps 1 and 5, never at steps 2-4.
            return iter(i for v in (early, late, late, late)
                        for i in (sampler.real_by_time[sampler.times[v]][0], v))

        def record(field, *inputs):
            output = forward(field, *inputs)
            plane = field.deformation_net.grid.grids[0][0]
            rendered.append((plane.detach().clone(), output[0].detach().clone()))
            return output

        self.enterContext(patch.object(self.train.MixGaussianModel, "setup_distortion_fields",
                                       lambda model, ts, piece_length: setup(model, ts, 1)))
        self.enterContext(patch.object(EpochAwareStratifiedSampler, "__iter__", pairs))
        self.enterContext(patch.object(deform_network, "forward", record))
        with patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="single"):
            self.run_scene()
            expected = rendered.copy()
        self.assertFalse(torch.equal(expected[0][0], expected[4][0]))
        rendered.clear()
        self.run_scene()
        torch.testing.assert_close(rendered, expected)

    def prepare_smoke(self, *, moving=True, static=True):
        args = self.args
        self.fixture.consensus_targets(args)
        args.matched_video = args.wan_appearance = args.wan_enhanced = True
        args.iterations, args.cam_optim_from_iter, args.Ntime = 4, 1, 17
        args.lambda_hexplane, args.lambda_lpips = 1., .02
        args.densify_until_iter = 15_000
        perceptual = self.train.PerceptualLoss.return_value
        perceptual.side_effect = lambda a, b, *, normalize, mask: (a - b).square().mean(1) * mask
        for t in range(3):
            image = self.fixture.root / f"preprocess/time_{t:04d}/diffusion/frame_00002.png"
            path = appearance_path(image)
            path.parent.mkdir(exist_ok=True)
            with Image.open(image) as rgba:
                rgba.putpixel((0, 0), (25, 40, 30, 0))
                rgba.save(image)
            mask = Image.new("LA", (19, 17))
            if t == 0 and moving:
                mask.putpixel((0, 0), (0, 148))
            if t == 1:
                # More moving support, but no simultaneous measured coverage.
                mask.paste((0, 255), (0, 0, 19, 17))
            if t == 2 and static:
                mask.putpixel((0, 0), (185, 0))
            mask.save(path)
        self.capture(ENHANCED, smoke=True)
        checkpoints.finish_stage(self.fixture.root, checkpoints.PREPARED)

        def pairs(sampler):
            # Step two is already mixed, but its high-coverage partner has no moving confidence.
            v = max(sampler.pseudo_idxs, key=sampler.coverage.__getitem__)
            return iter(sampler.real_idxs[:2] + [sampler.real_by_time[sampler.times[v]][0], v]
                        + sampler.real_idxs[:2] * 2)

        self.enterContext(patch.object(EpochAwareStratifiedSampler, "__iter__", pairs))
        self.enterContext(patch.object(checkpoints, "MILESTONES", (2, 4)))
        return self.fixture.model / "smoke.json"

    def test_smoke_prefers_moving_and_publishes_only_after_real_updates(self):
        import run
        receipt = self.prepare_smoke()
        digest = (self.fixture.root / checkpoints.PREPARED).read_text().strip()
        with patch.object(self.train, "enhanced_texture_loss", wraps=self.train.enhanced_texture_loss) as texture:
            self.run_scene()
            texture.assert_called_once()
            self.train.PerceptualLoss.return_value.assert_called_once()
            self.assertTrue(texture.call_args.args[2][0].any())
        result = json.loads(receipt.read_text())
        wan = result.pop("wan")
        self.assertGreater(wan.pop("generated_dc_nonzero"), 0)
        self.assertEqual(wan, {"measured_pixels": 1, "static_pixels": 0, "moving_pixels": 1})
        self.assertEqual(result, {"steps": 4, "scene": digest, "peak_bytes": [10, 11], "finite": True})
        with patch.object(run.subprocess, "run"):
            run.train_scene(self.fixture.root, "train", smoke=True)
        self.assertFalse(list(self.fixture.model.glob("*.pth")))
        with patch.object(torch.optim.Adam, "step", return_value=None), self.assertRaisesRegex(RuntimeError, "Adam"):
            self.run_scene()
        self.assertFalse(receipt.exists())
        with patch.object(self.train, "enhanced_texture_loss", side_effect=lambda image, *a: image.sum() * float("nan")):
            with self.assertRaisesRegex(FloatingPointError, "non-finite"):
                self.run_scene()
        self.assertFalse(receipt.exists())

    def test_smoke_selects_admitted_static_when_no_measured_view_has_motion(self):
        receipt = self.prepare_smoke(moving=False)
        with patch.object(EpochAwareStratifiedSampler, "__iter__", lambda s: iter(s.real_idxs[:2] * 4)):
            self.run_scene()
        wan = json.loads(receipt.read_text())["wan"]
        self.assertEqual((wan["measured_pixels"], wan["static_pixels"], wan["moving_pixels"]), (322, 1, 0))
        self.assertGreater(wan["generated_dc_nonzero"], 0)

    def test_smoke_rejects_measured_only_even_when_an_unmeasured_view_has_motion(self):
        receipt = self.prepare_smoke(moving=False, static=False)
        with self.assertRaisesRegex(ValueError, "no admitted Wan appearance"):
            self.run_scene()
        self.assertFalse(receipt.exists())

    def test_smoke_rejects_measured_only_gradient_despite_admitted_mask(self):
        receipt = self.prepare_smoke()
        enhanced = self.train.enhanced_texture_loss

        def measured_only(image, target, masks, *args):
            observed = masks.clone()
            observed[1:] = 0
            return enhanced(image, target, observed, *args)

        with (patch.object(self.train, "enhanced_texture_loss", measured_only),
              self.assertRaisesRegex(RuntimeError, "admitted Wan pixels produced no DC gradient")):
            self.run_scene()
        self.assertFalse(receipt.exists())

    def test_smoke_checks_generated_gradient_at_dc_not_just_at_pixels_or_in_history(self):
        dc = torch.tensor(2., requires_grad=True)
        dc.grad = torch.tensor(7.)
        masks = torch.tensor([[[1., 0.]], [[0., 0.]], [[0., .4]]])
        image = torch.stack((dc, dc * 0)).view(1, 1, 2)
        texture = image.sum()
        self.assertTrue(torch.autograd.grad(texture, dc, retain_graph=True)[0].item())
        with self.assertRaisesRegex(RuntimeError, "no DC gradient"):
            check_smoke_texture(texture, image, masks, dc)
        image = torch.stack((dc, (dc - 2).sqrt())).view(1, 1, 2)
        with self.assertRaisesRegex(FloatingPointError, "non-finite"):
            check_smoke_texture(image.sum(), image, masks, dc)
        image = torch.stack((dc, 3 * dc)).view(1, 1, 2)
        texture = image.sum()
        self.assertEqual(check_smoke_texture(texture, image, masks, dc)["generated_dc_nonzero"], 1)
        self.assertEqual(dc.grad.item(), 7.)
        texture.backward()
        self.assertEqual(dc.grad.item(), 11.)


class DeviceTests(unittest.TestCase):
    @patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4")
    def test_rejects_unavailable_or_wrong_devices(self):
        self.enterContext(patch.object(torch.cuda, "is_available", return_value=True))
        self.enterContext(patch.object(torch.cuda, "mem_get_info", return_value=(15 << 30, 15 << 30)))
        with patch.object(torch.cuda, "device_count", return_value=1), self.assertRaisesRegex(RuntimeError, "two"):
            require_dual_t4()
        wrong = SimpleNamespace(name="NVIDIA A100", total_memory=40 << 30, major=8, minor=0)
        with (patch.object(torch.cuda, "device_count", return_value=2),
              patch.object(torch.cuda, "get_device_properties", return_value=wrong),
              self.assertRaisesRegex(RuntimeError, "T4")):
            require_dual_t4()

    @unittest.skipUnless(torch.cuda.device_count() >= 2 and CUDA_HOME, "requires two CUDA devices and nvcc")
    def test_concurrent_rasterizer_on_nondefault_streams_and_guarded_devices(self):
        from tests.test_rasterizer import binding, render
        native = binding()
        flags = (False, False, True, True, True)
        reference = render(native, "cuda:0", flags, rgb_only=True)
        barrier = Barrier(2, timeout=30)

        def run(rank):
            stream = torch.cuda.Stream(device=rank)
            with torch.cuda.stream(stream), torch.cuda.device(1 - rank):
                barrier.wait()
                result = render(native, f"cuda:{rank}", flags, rgb_only=True)
                self.assertEqual(torch.cuda.current_device(), 1 - rank)
            stream.synchronize()
            self.assertEqual(result[0].device.index, rank)
            torch.testing.assert_close(result[:4], reference[:4], check_device=False, atol=1e-6, rtol=1e-4)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run, range(2)))

    def test_full_sh_reduction_and_refresh(self):
        self.check_reduction(torch.device("cpu"), torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
    def test_dual_cuda_adam(self):
        self.check_reduction(torch.device("cuda:0"), torch.device("cuda:1"))

    def check_reduction(self, primary, secondary):
        if "simple_knn._C" not in sys.modules:
            sys.modules["simple_knn._C"] = SimpleNamespace(distCUDA2=lambda pts: pts.new_ones(len(pts)))
            self.addCleanup(sys.modules.pop, "simple_knn._C")
        from scene.mix_gaussian_model import MixGaussianModel
        model = MixGaussianModel(3, gaussian_dim=4, sh_degree_t=2, video_training=True)
        model.active_sh_degree, model.active_sh_degree_t = 3, 2
        colors = torch.ones(4, 48, 3, device=primary)
        model._set_features(colors)
        model._xyz = torch.nn.Parameter(colors.new_ones(4, 3))
        model.optimizer = torch.optim.Adam([model._xyz, model._features_dc, model._features_rest], lr=.01)
        camera = SimpleNamespace(q=colors.new_zeros(4, requires_grad=True), T=colors.new_zeros(3, requires_grad=True))
        class Cameras:
            def get_camera(self, cid):
                return self.cameras[cid]

        cameras = Cameras()
        cameras.cameras = {0: camera}
        dual = DualTraining(model, cameras, colors.new_zeros(3), secondary)
        self.assertIsNone(dual.peer.optimizer)
        view = SimpleNamespace(camera_id=0, is_true_image=True)
        barrier = Barrier(2, timeout=10)

        def backward(rank, sample, replica, cams, bg):
            barrier.wait()
            sh = replica.get_features
            self.assertTrue(sh.is_contiguous())
            self.assertEqual(sh.device, bg.device)
            self.assertEqual(cams.get_camera(0).q.device, bg.device)
            radii = sh.new_tensor([1, rank, 0, 1 - rank])
            loss = ((sh.sum((1, 2)) + replica._xyz.sum(1)) * radii).sum() * (rank + 1) / 2
            loss.backward()
            return SimpleNamespace(loss=loss.detach(), radii=radii)

        with ThreadPoolExecutor(max_workers=1) as pool:
            for _ in range(2):
                dual.backward(pool, backward, [(None, view)] * 2)
                expected = colors.new_tensor([1.5, 1., 0., .5])[:, None]
                for p in (model._xyz, model._features_dc, model._features_rest):
                    torch.testing.assert_close(p.grad, expected.reshape(4, *([1] * (p.ndim - 1))).expand_as(p))
                model.optimizer.step()
                dual.after_step()
                model.optimizer.zero_grad(set_to_none=True)
                torch.testing.assert_close(dual.peer.get_features.to(primary), model.get_features)
                self.assertIsNone(dual.peer._features_dc.grad)
                self.assertIsNone(dual.peer._features_rest.grad)
