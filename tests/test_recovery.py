"""Exercise the native trainer, Adam, camera poses and HexPlane on CPU."""
from argparse import ArgumentParser
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch
import warnings

import lpips
import numpy as np
from PIL import Image
import torch

from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams
from preprocess.utils.sfm_utils import store_ply_with_time
from utils import checkpoints as saves
from utils.data_utils import DeviceImageCache, EpochAwareStratifiedSampler, SharedCameraDataset
from utils.loss_utils import PerceptualLoss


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

    def test_legacy_recovery_is_read_only_and_corrupt_milestones_fall_back(self):
        def save(step):
            path = saves.checkpoint_path(self.model, step)
            params = (None,) * 11 + ({"sparsecam4d": {"scene": "abc"}},)
            saves.save_checkpoint(path, params, step, "abc")
            return path

        self.assertIsNone(saves.latest_checkpoint(self.model, "abc"))
        first = save(7000)
        for step in (13000, 14000):
            legacy = self.model / f"recovery-{step}.pth"
            legacy.write_bytes(b"legacy")
            legacy.with_suffix(".sha256").write_text(f"abc {step} {saves.sha256(legacy)}\n")
        preserved = {p: p.read_bytes() for p in self.model.glob("recovery-*")}
        with self.assertRaisesRegex(ValueError, "Video checkpoints"):
            save(14000)
        self.assertEqual(saves.latest_checkpoint(self.model, "abc"), legacy)
        with patch.object(torch, "save", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            save(15000)
        self.assertFalse(list(self.model.glob("*.tmp")))
        self.assertEqual(saves.latest_checkpoint(self.model, "abc"), legacy)
        with patch.object(Path, "write_text", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "disk full"):
            save(15000)
        self.assertEqual(saves.latest_checkpoint(self.model, "abc"), legacy)
        second = save(15000)
        final = save(30000)
        self.assertEqual(saves.latest_checkpoint(self.model, "abc"), final)
        self.assertEqual({p: p.read_bytes() for p in self.model.glob("recovery-*")}, preserved)
        final.write_bytes(b"truncated")
        self.assertEqual(saves.latest_checkpoint(self.model, "abc"), second)
        second.write_bytes(b"truncated")
        self.assertEqual(saves.latest_checkpoint(self.model, "abc"), legacy)
        for path in self.model.glob("recovery-*.pth"):
            path.write_bytes(b"corrupt")
        self.assertEqual(saves.latest_checkpoint(self.model, "abc"), first)
        with self.assertRaisesRegex(ValueError, "No valid recovery"):
            saves.latest_checkpoint(self.model, "wrong scene")
        other = self.model / "chkpnt500.pth"
        saves.save_checkpoint(other, (), 500)
        self.assertEqual(torch.load(other, weights_only=True), ((), 500))
        self.assertFalse(other.with_suffix(".sha256").exists())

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

    def cpu_trainer(self, rasterizer):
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
        self.enterContext(patch.object(mix_gaussian_model, "torch", train.torch))
        self.enterContext(patch.object(gaussian_renderer, "torch", train.torch))
        self.memory = self.enterContext(patch.object(torch.cuda, "mem_get_info", return_value=(13 * 1024**3, 15 * 1024**3)))
        self.enterContext(patch.object(torch.cuda, "memory_stats", return_value={
            "allocated_bytes.all.current": 0, "active_bytes.all.current": 0,
            "allocated_bytes.all.peak": 0, "active_bytes.all.peak": 0,
            "reserved_bytes.all.current": 0, "inactive_split_bytes.all.current": 0}))
        self.enterContext(patch.object(torch.Tensor, "cuda", lambda self, *a, **kw: self))
        self.enterContext(patch.object(torch.nn.Module, "cuda", lambda self: self))
        return train, gaussian_renderer, args

    def test_resume_only_promotes_live_state_and_one_packed_color_buffer(self):
        train, _, args = self.cpu_trainer(Mock())
        args.cam_optim_until_iter, args.densify_until_iter = 7000, 15000
        device = torch.device("cuda:0" if torch.cuda.is_available() else "meta")

        def cameras(where):
            camera = SimpleNamespace(T=torch.ones(3, device=where, requires_grad=True),
                                     q=torch.ones(4, device=where, requires_grad=True))
            return SimpleNamespace(cameras={0: camera}, get_camera=lambda cid: camera)

        def model():
            return train.MixGaussianModel(args.sh_degree, gaussian_dim=4, rot_4d=True, distortion_args=args)

        source = model()
        source.setup_distortion_fields([0, 2], 50)
        cloud = SimpleNamespace(points=np.ones((3, 3)), colors=np.full((3, 3), 0.4), time=np.ones((3, 1)))
        source.create_from_pcd(cloud, 1.)
        source.training_setup(args, cameras("cpu"))
        sum(p.sum() for g in source.optimizer.param_groups for p in g["params"]).backward()
        source.optimizer.step()
        path = self.root / "resume.pth"
        shape = source.get_features.shape
        to = torch.Tensor.to

        def observe_copy(tensor, *args, **kwargs):
            result = to(tensor, *args, **kwargs)
            if tensor.device.type == "cpu" and result.device == device:
                if tensor.shape == shape or tensor.untyped_storage().data_ptr() in color_storage:
                    transfers.append(tensor.shape)
            return result

        for packed in (False, True):
            if packed:
                source.pack_sh()
            torch.save(source.capture(), path)
            for step in (6999, 7000, 8000, 14999, 15000):
                saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
                original = saved[11]["state"]
                color_storage = {value.untyped_storage().data_ptr() for value in saved[2:4]}
                transfers = []
                resumed = model()
                with (self.subTest(packed=packed, step=step), warnings.catch_warnings(),
                      patch.object(torch.Tensor, "to", observe_copy),
                      patch.object(torch.optim.Adam, "load_state_dict", autospec=True,
                                   side_effect=torch.optim.Adam.load_state_dict) as load):
                    warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*to a meta parameter")
                    resumed.restore(saved, args, cameras(device), iteration=step, video_device=device)
                    promoted = load.call_args.args[1]["state"]
                    self.assertEqual(transfers, [shape])
                    self.assertTrue(resumed.get_features.is_contiguous())
                    self.assertIs(resumed._features_dc.untyped_storage(), resumed._features_rest.untyped_storage())
                    self.assertIs(resumed._packed_sh.untyped_storage(), resumed._features_dc.untyped_storage())
                    for group, stored in zip(resumed.optimizer.param_groups, saved[11]["param_groups"], strict=True):
                        name = group["name"]
                        retired = ((name.startswith("cam_") and step >= 7000)
                                   or (name.startswith(("grid_", "deformation_")) and step >= 14999))
                        for leaf, key in zip(group["params"], stored["params"], strict=True):
                            self.assertTrue(leaf.is_leaf)
                            self.assertEqual(leaf.device, device)
                            if key not in original:
                                self.assertNotIn(leaf, resumed.optimizer.state)
                                continue
                            self.assertEqual(key in promoted, not retired)
                            state = resumed.optimizer.state[leaf]
                            if retired:
                                self.assertIs(state, original[key])  # No temporary promotion or copy back.
                            for moment in ("exp_avg", "exp_avg_sq"):
                                self.assertEqual(state[moment].device.type, "cpu" if retired else device.type)
                    for value in resumed.capture()[7:11]:
                        self.assertEqual(value.device.type, "cpu" if step >= 14999 else device.type)

    def test_dual_training_matches_serial_adam_topology_and_cross_device_resume(self):
        def rasterizer(raster_settings):
            def rasterize(means3D, means2D, viewmatrix, ts, shs, opacities, **kwargs):
                self.assertEqual(raster_settings.rgb_only, not args.lambda_depth)
                self.assertEqual(kwargs["flow_2d"] is None, raster_settings.rgb_only)
                # Match native SH support, including invisible rows and inactive bands.
                frame = round(raster_settings.timestamp * 0.3)
                radii = (torch.arange(len(ts)) + frame).remainder(3)
                mask = radii > 0
                width = (raster_settings.sh_degree + 1) ** 2 * (raster_settings.sh_degree_t + 1)
                value = (means3D[mask].mean() + means2D[mask].mean() + ts[mask].mean() / 100
                         + shs[mask, :width].mean() + opacities[mask].mean()
                         + viewmatrix[0, 1] + viewmatrix[3, 1])
                image = value.expand(3, raster_settings.image_height, raster_settings.image_width) / 10
                return image, radii, None, None, None, None
            return rasterize

        class Perceptual(torch.nn.Module):
            def forward(self, pred, gt, **kwargs):
                return (pred - gt).square().mean(1)

        def ordered(sampler):
            path = lambda i: sampler.data_source.viewpoint_stack[i].image_path
            a, b = sorted(sampler.real_idxs, key=path)[:2]
            c, d = sorted(sampler.pseudo_idxs, key=path)[:2]
            # Reverse ownership for every pair kind, then use the normal orientation.
            order = [b, a, d, a, d, c, b, c] if not sampler.epoch else [a, b, c, b, c, d, a, d]
            sampler.order = order[sampler.offset:]
            return iter(sampler.order)

        train, _, args = self.cpu_trainer(rasterizer)
        train.PerceptualLoss = Mock(side_effect=lambda *a, **kw: Perceptual())
        args.lambda_lpips, args.lambda_hexplane, args.eval_shfs_4d = 0.2, 1., True
        args.iterations, args.cam_optim_until_iter, args.densify_until_iter = 8, 5, 7
        args.sh_increase_interval, args.opacity_reset_interval = 1, 5
        args.densify_from_iter, args.densification_interval, args.densify_grad_threshold = 1, 4, 0.
        self.enterContext(patch.object(EpochAwareStratifiedSampler, "__iter__", ordered))
        self.enterContext(patch.object(saves, "MILESTONES", tuple(range(1, 9))))
        setup = train.MixGaussianModel.setup_distortion_fields
        self.enterContext(patch.object(train.MixGaussianModel, "setup_distortion_fields",
                                       lambda model, times, piece_length: setup(model, times, 1)))
        regulation = train.MixGaussianModel.compute_regulation

        def run(workers, start, mode="auto", overlap=False):
            train.setup_seed(42)
            penalties, metrics = [], []

            def compute(model, *weights):
                penalties.append(id(model))
                return regulation(model, *weights)

            def report(writer, iteration, loss, *args):
                metrics.append((loss, args[-1]))

            self.memory.reset_mock()
            with (patch.object(train, "training_workers", return_value=workers),
                  patch.dict(os.environ, SPARSECAM4D_TRAIN_MEMORY=mode, SPARSECAM4D_OVERLAP=str(int(overlap))),
                  patch.object(train.MixGaussianModel, "compute_regulation", compute),
                  patch.object(train, "training_report", report)):
                train.training(args, args, args, range(1, 9), [], start, True, -1, 4, [0, 1], 3, 1,
                               True, False, 2, [], [0, 2], [0], args)
            self.assertEqual(len(set(penalties)), 1)  # No global grid penalty on the replica.
            if mode == "conservative":
                self.memory.assert_not_called()
            else:
                # Startup, one topology change, then pose and distortion freeze.
                self.assertEqual(self.memory.call_count, 4 * workers)
            return metrics, len(penalties)

        def read(i):
            return torch.load(self.model / f"chkpnt{i}.pth", weights_only=True)[0]

        def comparable(state):
            continuation = state[11]["sparsecam4d"]
            return (state[:11], state[12:], state[11]["state"],
                    continuation["poses"], continuation["torch"], continuation["cuda"])

        # Force the original RGB-only autograd.grad path for the reference.
        args.lambda_depth = 1.  # No depth priors in this scene.
        with patch.object(train.MixGaussianModel, "pack_sh"):
            reference_metrics, calls = run(1, None, "conservative")
        self.assertEqual(calls, 6)  # Only one constant TV calculation after the fields freeze.
        expected = [read(i) for i in range(1, 9)]
        self.assertEqual(len(expected[0][-2]), 2)
        self.assertEqual(len(expected[3][1]), 6)  # split and prune before the optimizer
        self.assertGreater(expected[4][3][:, 31:].abs().sum().item(), 0)
        self.assertGreater(expected[1][9].abs().sum().item(), 0)
        torch.testing.assert_close(expected[1][7:11], expected[2][7:11])  # pseudo-only batch
        args.lambda_depth = 0.
        for workers, start, overlap in ((2, 1, True), (1, 3, False), (2, 0, False)):
            with (self.subTest(workers=workers), patch("utils.dual_training.MIN_TRANSFER_ELEMENTS", 1),
                  patch("utils.dual_training.GradientTransfers") as transfers):
                transfers.return_value.copy.side_effect = lambda grad: grad.clone()
                for i in range(start + 1, 9):
                    (self.model / f"chkpnt{i}.pth").unlink()
                metrics, calls = run(workers, self.model / f"chkpnt{start}.pth" if start else None, overlap=overlap)
                if overlap:
                    self.assertGreater(transfers.return_value.copy.call_count, 7)
                    self.assertEqual(transfers.return_value.join.call_count, 7)
                else:
                    transfers.assert_not_called()
                self.assertEqual(calls, 5 if workers == 2 else 3)
                torch.testing.assert_close(metrics, reference_metrics[start:], rtol=1e-5, atol=1e-7)
                for i in range(start + 1, 9):
                    actual, reference = read(i), expected[i - 1]
                    self.assertEqual(actual[2].untyped_storage().data_ptr(), actual[3].untyped_storage().data_ptr())
                    self.assertEqual(actual[11]["param_groups"], reference[11]["param_groups"])
                    for key in ("scene", "sampling", "python", "numpy"):
                        self.assertEqual(actual[11]["sparsecam4d"][key], reference[11]["sparsecam4d"][key])
                    torch.testing.assert_close(comparable(actual), comparable(reference), rtol=1e-5, atol=1e-7)

    def test_both_views_run_concurrently_and_worker_failure_cannot_publish(self):
        train, _, args = self.cpu_trainer(Mock())
        barrier = Barrier(2, timeout=5)
        fail_worker = True

        def render(view, camera, model, *unused, batch_idx, **kwargs):
            barrier.wait()
            if batch_idx and fail_worker:
                raise RuntimeError("second render failed")
            points = torch.ones(3, 3, requires_grad=True)
            image = (points.mean() + model._t.mean()).expand(3, 17, 19)
            return dict(render=image, viewspace_points=points, visibility_filter=torch.ones(3, dtype=torch.bool),
                        radii=torch.ones(3))

        self.enterContext(patch.object(saves, "MILESTONES", (1,)))
        with (patch.object(train, "training_workers", return_value=2),
              patch.object(train, "differentiable_render_with_hexplane", render),
              self.assertRaisesRegex(RuntimeError, "second render failed")):
            train.training(args, args, args, [], [], None, True, -1, 4, [0, 1], 3, 1,
                           True, False, 2, [], [0, 2], [0], args)
        self.assertFalse(list(self.model.glob("*.pth*")))
        self.assertFalse(list(self.model.glob("*.mp4")))

        fail_worker = False
        with (patch.object(train, "training_workers", return_value=2),
              patch.object(train, "differentiable_render_with_hexplane", render),
              patch.dict(os.environ, SPARSECAM4D_OVERLAP="1"),
              patch("utils.dual_training.MIN_TRANSFER_ELEMENTS", 1),
              patch("utils.dual_training.GradientTransfers") as transfers):
            transfers.return_value.copy.side_effect = RuntimeError("peer copy failed")
            with self.assertRaisesRegex(RuntimeError, "peer copy failed"):
                train.training(args, args, args, [], [], None, True, -1, 4, [0, 1], 3, 1,
                               True, False, 2, [], [0, 2], [0], args)
        self.assertFalse(list(self.model.glob("*.pth*")))

        after_step = train.DualTraining.after_step

        def corrupt_mirror(dual):
            after_step(dual)
            with torch.no_grad():
                dual.peer._features_rest[0, 0, 0].add_(1.)

        with (patch.object(train, "training_workers", return_value=2),
              patch.object(train.DualTraining, "after_step", corrupt_mirror),
              patch.object(train, "differentiable_render_with_hexplane", render),
              self.assertRaisesRegex(RuntimeError, "SH mismatch: coefficients")):
            train.training(args, args, args, [], [], None, True, -1, 4, [0, 1], 3, 1,
                           True, False, 2, [], [0, 2], [0], args)
        self.assertFalse(list(self.model.glob("*.pth*")))

    def test_warm_dual_targets_follow_sample_slots_and_match_cold_resume(self):
        def rasterizer(raster_settings):
            def rasterize(means3D, means2D, ts, shs, **kwargs):
                value = means3D.mean() + means2D.mean() + ts.mean() / 100 + shs[:, :1].mean()
                image = value.expand(3, raster_settings.image_height, raster_settings.image_width) / 10
                return image, torch.ones(len(ts)), None, None, None, None
            return rasterize

        def ordered(sampler):
            path = lambda i: sampler.data_source.viewpoint_stack[i].image_path
            a, b = sorted(sampler.real_idxs, key=path)[:2]
            c, d = sorted(sampler.pseudo_idxs, key=path)[:2]
            sampler.order = [a, d, c, b, b, a, d, c][sampler.offset:]
            return iter(sampler.order)

        train, _, args = self.cpu_trainer(rasterizer)
        args.iterations, args.resolution = 24, 64
        args.lambda_dssim, args.lambda_lpips, args.densify_until_iter = 0.2, 0.2, 30
        net = lpips.LPIPS(net="alex", spatial=True, pnet_rand=True, verbose=False)
        with patch.object(lpips, "LPIPS", return_value=net):
            train.PerceptualLoss.return_value = PerceptualLoss(device="cpu", spatial=True)
        caches = []

        def create_cache(*args, **kwargs):
            cache = DeviceImageCache(*args, **kwargs)
            caches.append(cache)
            return cache

        def run(workers, checkpoint=None):
            caches.clear()
            with patch.object(train, "training_workers", return_value=workers):
                train.training(args, args, args, [], [], checkpoint, True, -1, 4, [0, 1], 3, 1,
                               True, False, 2, [], [0, 2], [0], args)
            return torch.load(self.model / "chkpnt24.pth", weights_only=True)[0]

        with (patch.object(train, "DeviceImageCache", create_cache),
              patch.object(saves, "MILESTONES", (16, 24)), patch.object(EpochAwareStratifiedSampler, "__iter__", ordered)):
            expected = run(2)
            left, right = caches
            self.assertTrue(left.entries.keys().isdisjoint(right.entries))
            self.assertTrue(left.targets.keys().isdisjoint(right.targets))
            self.assertEqual(len(left.entries) + len(right.entries), 4)
            for cache in caches:
                self.assertEqual((cache.hits["RGB"], cache.misses["RGB"]), (22, 2))
                self.assertEqual({(path, size) for _, path, size in cache.targets}, cache.entries.keys())
                # Each GPU renders seven real and seven generated views after warmup.
                self.assertEqual((cache.hits["SSIM"], cache.hits["LPIPS"]), (6, 6))
            for workers in (2, 1):
                (self.model / "chkpnt24.pth").unlink()
                with patch.dict(os.environ, SPARSECAM4D_PREFETCH="0"):
                    resumed = run(workers, self.model / "chkpnt16.pth")
                self.assertEqual(len(caches), workers)
                for cache in caches:
                    self.assertEqual(cache.misses["RGB"], 4 // workers)
                    for kind in ("RGB", "SSIM", "LPIPS"):
                        self.assertGreater(cache.misses[kind], 0)
                    self.assertEqual(cache.target_used, 0)  # Eight steps left: still warming up.
                torch.testing.assert_close(resumed[:11], expected[:11], rtol=0, atol=0)
                torch.testing.assert_close(resumed[11]["state"], expected[11]["state"], rtol=0, atol=0)
                torch.testing.assert_close(resumed[12:], expected[12:], rtol=0, atol=0)

    def test_active_phase_resume_times_both_devices_without_per_step_memory_queries(self):
        def rasterizer(raster_settings):
            def rasterize(means3D, means2D, ts, **kwargs):
                value = means3D.mean() + means2D.mean() + ts.mean()
                return value.expand(3, 17, 19), torch.ones(len(ts)), None, None, None, None
            return rasterize

        train, _, args = self.cpu_trainer(rasterizer)
        args.iterations, args.lambda_dssim = 1, 0.2
        with patch.object(saves, "MILESTONES", (1,)):
            train.training(args, args, args, [], [], None, True, -1, 4, [0, 1], 3, 1,
                           True, False, 2, [], [0, 2], [0], args)
        state, _ = torch.load(self.model / "chkpnt1.pth", weights_only=True)
        continuation = state[11]["sparsecam4d"]
        seed, batch, length, *_ = continuation["sampling"]
        continuation["sampling"] = (seed, batch, length, *divmod(3000, length))
        cursor = self.model / "recovery-3000.pth"
        torch.save((state, 3000), cursor)
        digest = saves.sha256(cursor)
        cursor.with_suffix(".sha256").write_text(f"{continuation['scene']} 3000 {digest}\n")
        self.assertEqual(saves.latest_checkpoint(self.model, continuation["scene"]), cursor)
        args.iterations, args.distortion_optim_from_iter, args.densify_until_iter = 3060, 1000, 15000
        cuda = train.torch.cuda
        cuda.reset_peak_memory_stats.reset_mock()
        cuda.max_memory_allocated.side_effect = lambda i: (3 + i) * 1024**3
        cuda.max_memory_reserved.return_value = 6 * 1024**3
        self.memory.reset_mock()

        def ordered(sampler):
            path = lambda i: sampler.data_source.viewpoint_stack[i].image_path
            return iter(([min(sampler.real_idxs, key=path), sorted(sampler.pseudo_idxs, key=path)[1]] * 4)[sampler.offset:])

        with (patch.object(train, "training_workers", return_value=2),
              patch.object(EpochAwareStratifiedSampler, "__iter__", ordered),
              patch.object(train, "perf_counter", side_effect=[100., 110.]),
              patch.object(train.logger, "info") as info):
            train.training(args, args, args, [], [], cursor, True, -1, 4, [0, 1], 3, 1,
                           True, False, 2, [], [0, 2], [0], args)
        self.assertEqual(self.memory.call_count, 6)  # Each device at startup, after warmup and after timing.
        self.assertEqual(cuda.synchronize.call_args_list, [call(0), call(1)] * 2)
        self.assertEqual(cuda.reset_peak_memory_stats.call_args_list, [call(0), call(1)] * 3)
        messages = "\n".join(c.args[0] for c in info.call_args_list)
        self.assertIn("steps 3011-3060, 3 points): 5.00 steps/s", messages)
        for rank in (0, 1):
            self.assertIn(f"cuda:{rank} PyTorch peak {3 + rank}.00 GiB allocated, 6.00 GiB reserved", messages)
        self.assertIn("RGB 50 hits/0 misses, SSIM 49 hits/1 misses, LPIPS 0 hits/0 misses", messages)
        self.assertIn("RGB 50 hits/0 misses, SSIM 0 hits/0 misses, LPIPS 0 hits/0 misses", messages)
        self.assertEqual(messages.count("demand "), 2)
        self.assertEqual(saves.sha256(cursor), digest)

    def test_single_view_densification_retains_both_passes_only_for_full_rendering(self):
        def rasterizer(raster_settings):
            def rasterize(means2D, ts, **kwargs):
                # Positive unit L1 derivative for the first point's x coordinate.
                image = (1 + means2D[0, 0] + ts.mean() * 0).expand(3, 17, 19)
                return image, torch.ones(len(ts)), None, None, None, None
            return rasterize

        train, _, args = self.cpu_trainer(rasterizer)
        args.iterations, args.lambda_dssim = 1, 0.
        from scene.cameras import Camera
        self.enterContext(patch.object(Camera, "flow", None, create=True))
        self.enterContext(patch("utils.general_utils.torch", train.torch))
        self.enterContext(patch.object(EpochAwareStratifiedSampler, "__iter__", lambda s: iter(s.real_idxs)))
        self.enterContext(patch.object(train, "training_workers", return_value=1))
        original = train.MixGaussianModel.add_densification_stats
        observed = []

        def record(model, points, *values):
            original(model, points, *values)
            observed.append((points.is_leaf, model.xyz_gradient_accum[0, 0].item()))

        self.enterContext(patch.object(train.MixGaussianModel, "add_densification_stats", record))
        for video, aux in ((False, None), (True, None), (True, "depth"), (True, "flow"),
                           (True, "motion"), (True, "lifespan")):
            with self.subTest(video=video, aux=aux):
                args.video_recovery = video
                for name in ("depth", "flow", "motion", "lifespan"):
                    setattr(args, f"lambda_{name}", float(name == aux))
                observed.clear()
                train.training(args, args, args, [], [], None, True, -1, 4, [0, 1], 3, 1,
                               True, False, 1, [], [0, 2], [0], args)
                (leaf, accumulated), = observed
                one_pass = video and aux is None
                self.assertAlmostEqual(accumulated, 1. if one_pass else 2., places=5)
                self.assertEqual(leaf, one_pass)

    def test_only_real_views_contribute_to_visibility_and_per_point_normalization(self):
        train, _, _ = self.cpu_trainer(Mock())

        def sample(radii, grad=None):
            grad = torch.tensor(grad) if grad is not None else None
            radii = torch.tensor(radii)
            return SimpleNamespace(radii=radii, visible=radii > 0, point_grad=grad,
                                   time_grad=-grad if grad is not None else None)

        a = sample([4, 1, 0], [1., 2., 0.])
        b = sample([3, 0, 5], [2., 0., 3.])
        pseudo = sample([8, 9, 7])
        self.assertIsNone(train.real_view_stats([pseudo, pseudo], "cpu"))
        for batch, radii, grads, denom in (([a, b], [4, 1, 5], [3., 4., 6.], 2),
                                           ([pseudo, a], [4, 1, 0], [2., 4., 0.], 1)):
            expected = torch.tensor(grads)[:, None]
            radii = torch.tensor(radii)
            torch.testing.assert_close(train.real_view_stats(batch, "cpu"),
                                       (radii > 0, radii, expected, -expected, denom))

    def test_native_resume_replays_updates_and_saves_milestones_without_video(self):
        def rasterizer(raster_settings):
            def rasterize(means3D, means2D, viewmatrix, ts, **kwargs):
                value = means3D.mean() + means2D.mean() + ts.mean() / 100 + viewmatrix[0, 1] + viewmatrix[3, 1]
                image = (value + raster_settings.timestamp).expand(3, raster_settings.image_height,
                                                                     raster_settings.image_width) / 10
                return image, torch.ones(len(means3D)), None, None, None, None
            return rasterize

        train, gaussian_renderer, args = self.cpu_trainer(rasterizer)
        samples = []
        screen_grads = []
        movie = self.model / "preview15000.mp4"
        self.enterContext(patch("av.open", side_effect=AssertionError("training must not open videos")))

        def render(view, camera, model, pipe, bg, **kwargs):
            self.assertTrue(torch.is_grad_enabled(), "only training renders should run")
            samples.append((view.uid, random.random(), np.random.rand(), torch.rand(()).item(),
                            camera.q.requires_grad, next(model._distortion_list.parameters()).requires_grad))
            result = gaussian_renderer.differentiable_render_with_hexplane(view, camera, model, pipe, bg, **kwargs)
            self.assertTrue(result["viewspace_points"].is_leaf)
            screen_grads.append(result["viewspace_points"].requires_grad)
            if not view.is_true_image:
                self.assertFalse(screen_grads[-1])
            torch.testing.assert_close(camera.raster_tangents, (torch.tan(camera.FoVx / 2), torch.tan(camera.FoVy / 2)),
                                       rtol=0, atol=0)
            return result

        train.differentiable_render_with_hexplane = render

        def run(checkpoint=None, short_schedule=True):
            with ExitStack() as stack:
                if short_schedule:
                    stack.enter_context(patch.object(saves, "MILESTONES", (2, 4, 6)))
                train.training(args, args, args, [], [], checkpoint, True, -1, 4, [0, 1], 3, 1,
                               True, False, 2, [], [0, 2], [0], args)

        with patch.dict(os.environ, SPARSECAM4D_PREFETCH="0"):
            run()
        self.assertTrue(any(screen_grads[:8]))
        self.assertFalse(any(screen_grads[8:]))  # Densification stops before step five.
        self.assertFalse(movie.exists())
        self.assertFalse(list(self.model.glob("*.tmp")))
        expected_samples = samples[4:8]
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

        expected_reads = [[s[0] for s in samples[6:8]], [], [s[0] for s in samples[10:12]]]
        reads = []
        prefetch = SharedCameraDataset.prefetch

        def observe(data, indices, pool):
            reads.append([data.viewpoint_stack[i].uid for i in indices])
            prefetch(data, indices, pool)

        samples.clear()
        with (patch.dict(os.environ, SPARSECAM4D_PREFETCH="1"),
              patch.object(SharedCameraDataset, "prefetch", observe)):
            run(self.model / "chkpnt2.pth")
        self.assertEqual(reads, expected_reads)
        self.assertEqual(samples[:4], expected_samples)
        self.assertTrue(all(s[-2:] == (True, True) for s in samples[:4]))
        self.assertTrue(all(s[-2:] == (False, False) for s in samples[4:]))
        continued, _ = torch.load(self.model / "chkpnt4.pth", weights_only=True)
        torch.testing.assert_close(continued[:11], original[:11], rtol=0, atol=0)
        torch.testing.assert_close(continued[12:], original[12:], rtol=0, atol=0)
        torch.testing.assert_close(continued[11]["state"], optimizer["state"], rtol=0, atol=0)
        torch.testing.assert_close(continued[11]["sparsecam4d"]["poses"], optimizer["sparsecam4d"]["poses"], rtol=0, atol=0)
        self.assertEqual(continued[11]["param_groups"], optimizer["param_groups"])

        # Resume across a sampler epoch transition.
        expected_samples = samples[4:]
        samples.clear()
        (self.model / "chkpnt6.pth").unlink()
        run(self.model / "chkpnt4.pth")
        self.assertEqual(samples, expected_samples)
        self.assertTrue((self.model / "chkpnt6.pth").exists())
        # Advance only the fixture cursor to exercise the actual milestones.
        state = continued[11]["sparsecam4d"]
        seed, batch, length, *_ = state["sampling"]
        args.densify_until_iter, args.cam_optim_until_iter = 15_000, 7_000
        for milestone in (1_000, 7_000, 8_000, 15_000, 29_000, 30_000):
            state["sampling"] = (seed, batch, length, *divmod(milestone - 1, length))
            # Emulate the legacy CUDA storage tags without requiring CUDA to write them.
            with patch.object(torch.serialization, "location_tag", return_value="cuda:0"):
                torch.save((continued, milestone - 1), self.root / "cursor.pth")
            args.iterations = min(milestone + 1, 30_000)
            samples.clear()
            run(self.root / "cursor.pth", short_schedule=False)
            checkpoint = saves.latest_checkpoint(self.model, state["scene"])
            if milestone in (1_000, 8_000, 29_000):
                previous = {1_000: None, 8_000: "chkpnt7000.pth", 29_000: "chkpnt15000.pth"}
                self.assertEqual(checkpoint and checkpoint.name, previous[milestone])
                self.assertFalse(list(self.model.glob("recovery-*")))
                continue
            self.assertEqual(checkpoint.name, f"chkpnt{milestone}.pth")
            self.assertEqual(len(samples), 2 if milestone == 30_000 else 4)
            if milestone == 7_000:
                self.assertTrue((self.model / "pose/pose_7000_final.json").is_file())
            if milestone == 15_000:
                self.assertFalse(movie.exists())
                expected_samples = samples[2:]
                for existing in (False, True):
                    if existing:
                        movie.write_bytes(b"legacy export")
                    samples.clear()
                    run(checkpoint, short_schedule=False)
                    self.assertEqual(samples, expected_samples)
                    self.assertEqual(movie.exists(), existing)
        self.assertEqual(movie.read_bytes(), b"legacy export")
