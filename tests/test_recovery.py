"""Exercise the native trainer, Adam, camera poses and HexPlane on CPU."""
from argparse import ArgumentParser
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams
from preprocess import views
from preprocess.utils.sfm_utils import store_ply_with_time
from utils import checkpoints as saves
from utils.data_utils import DeviceImageCache, EpochAwareStratifiedSampler
from utils.video_options import appearance_path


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

    def test_milestone_integrity_and_interrupted_publication(self):
        def save(step):
            path = saves.checkpoint_path(self.model, step)
            params = (None,) * 11 + ({"sparsecam4d": {"scene": "abc"}},)
            saves.save_checkpoint(path, params, step, "abc")
            return path

        with self.assertRaisesRegex(ValueError, "step 1000"):
            save(1000)
        self.assertIsNone(saves.latest_checkpoint(self.model, "abc"))
        latest = save(7000)
        self.assertEqual(latest.with_suffix(".sha256").read_text(), f"abc 7000 {saves.sha256(latest)}\n")
        with patch.object(torch, "save", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            save(15000)
        self.assertFalse(list(self.model.glob("*.tmp")))
        self.assertEqual(saves.latest_checkpoint(self.model, "abc"), latest)
        with patch.object(Path, "write_text", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "disk full"):
            save(15000)
        self.assertEqual(saves.latest_checkpoint(self.model, "abc"), latest)
        middle = save(15000)
        final = save(30000)
        self.assertEqual(saves.latest_checkpoint(self.model, "abc"), final)
        final.write_bytes(b"truncated")
        self.assertEqual(saves.latest_checkpoint(self.model, "abc"), middle)
        with self.assertRaisesRegex(ValueError, "No valid recovery"):
            saves.latest_checkpoint(self.model, "wrong scene")
        legacy = self.model / "chkpnt1000.pth"
        saves.save_checkpoint(legacy, (), 1000)
        self.assertEqual(torch.load(legacy, weights_only=True), ((), 1000))
        self.assertFalse(legacy.with_suffix(".sha256").exists())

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

    def cpu_trainer(self):
        def rasterizer(raster_settings):
            def rasterize(means3D, means2D, viewmatrix, ts, shs, **kwargs):
                auxiliary = args.lambda_depth or args.lambda_flow or args.lambda_motion or args.lambda_lifespan
                self.assertEqual(raster_settings.rgb_only, args.video_recovery and not auxiliary)
                self.assertEqual(kwargs["flow_2d"] is None, raster_settings.rgb_only)
                if raster_settings.rgb_only:
                    self.assertTrue(means2D.is_leaf)
                    self.assertEqual(means2D.untyped_storage().nbytes(), means2D.element_size())
                frame = round(raster_settings.timestamp * 0.3)
                radii = (torch.arange(len(ts)) + frame).remainder(3)
                visible = radii > 0
                value = (means3D[visible].mean() + means2D[visible].mean() + ts[visible].mean() / 100 + shs[visible].mean()
                         + kwargs["opacities"][visible].mean()
                         + viewmatrix[0, 1] + viewmatrix[3, 1])
                image = (value + raster_settings.timestamp).expand(3, raster_settings.image_height,
                                                                     raster_settings.image_width) / 10
                return image, radii, None, None, image[:2] if args.lambda_flow else None, None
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
        self.enterContext(patch.object(mix_gaussian_model, "torch", train.torch))
        self.enterContext(patch.object(gaussian_renderer, "torch", train.torch))
        self.enterContext(patch.object(torch.Tensor, "cuda", lambda self, *a, **kw: self))
        self.enterContext(patch.object(torch.nn.Module, "cuda", lambda self: self))
        self.memory = self.enterContext(patch.object(torch.cuda, "mem_get_info", return_value=(19 * 1024**3, 24 * 1024**3)))
        self.enterContext(patch.object(torch.cuda, "memory_stats", return_value={
            "allocated_bytes.all.current": 0, "active_bytes.all.current": 0,
            "allocated_bytes.all.peak": 0, "active_bytes.all.peak": 0,
            "reserved_bytes.all.current": 0, "inactive_split_bytes.all.current": 0}))
        self.enterContext(patch.object(torch.cuda, "reset_peak_memory_stats"))
        return train, gaussian_renderer, args

    def test_packed_colors_match_split_adam_after_growth_pruning_and_legacy_reload(self):
        train, _, args = self.cpu_trainer()

        def create(packed):
            return train.MixGaussianModel(args.sh_degree, gaussian_dim=4, rot_4d=True, sh_degree_t=2,
                                          distortion_args=args, video_training=packed)

        legacy, packed = create(False), create(True)
        cloud = SimpleNamespace(points=np.arange(12, dtype=np.float32).reshape(4, 3),
                                colors=np.full((4, 3), 0.25), time=np.ones((4, 1)))
        for model in (legacy, packed):
            model.create_from_pcd(cloud, 1.)
            model.training_setup(args)

        def update():
            self.assertTrue(packed._features_dc.is_leaf and packed._features_rest.is_leaf)
            pointer = packed.get_features.data_ptr()
            self.assertEqual(packed._features_rest.data_ptr(), pointer + 3 * 4)
            for _ in range(2):
                reference = legacy.get_features
                with patch.object(torch, "cat", side_effect=AssertionError("assembled SH for a render")):
                    current = packed.get_features
                    self.assertEqual(current.contiguous().data_ptr(), pointer)
                    torch.testing.assert_close(current, reference, rtol=0, atol=0)
                    weights = torch.linspace(-1, 1, current.numel()).reshape_as(current)
                    (current * weights).sum().backward()
                (reference * weights).sum().backward()
            for idx in (1, 2):
                first, second = [m.optimizer.param_groups[idx] for m in (legacy, packed)]
                self.assertEqual(second["lr"], args.feature_lr if idx == 1 else args.feature_lr / 20)
                torch.testing.assert_close(first["params"][0].grad, second["params"][0].grad, rtol=0, atol=0)
            for model in (legacy, packed):
                model.optimizer.step()
                model.optimizer.zero_grad(set_to_none=True)
            self.assertEqual(packed.get_features.data_ptr(), pointer)
            torch.testing.assert_close(packed.get_features, legacy.get_features, rtol=0, atol=0)
            torch.testing.assert_close(packed.optimizer.state_dict()["state"], legacy.optimizer.state_dict()["state"],
                                       rtol=0, atol=0)
            self.assertEqual(packed.optimizer.state_dict()["param_groups"], legacy.optimizer.state_dict()["param_groups"])

        update()
        with torch.no_grad():
            for model in (legacy, packed):
                model.densification_postfix(*(x[:2] for x in (
                    model._xyz, model._features_dc, model._features_rest, model._opacity, model._scaling,
                    model._rotation, model._t, model._scaling_t, model._rotation_r)))
        update()
        with torch.no_grad():
            for model in (legacy, packed):
                model.prune_points(torch.tensor([True, False, False, True, False, True]))
        update()
        for packed_source in (False, True):
            source = packed if packed_source else legacy
            path = self.root / "colors.pth"
            torch.save(source.capture(), path)
            saved = torch.load(path, weights_only=True, mmap=True)
            packed = create(True)
            packed.restore(saved, args, iteration=100)
            if source.video_training:
                self.assertEqual(saved[2].data_ptr(), packed.get_features.data_ptr())
            update()

    def test_video_budget_ranks_clones_and_splits_together_and_recycles_pruned_rows(self):
        train, _, args = self.cpu_trainer()
        args.densify_until_num_points = 6
        model = train.MixGaussianModel(1, gaussian_dim=4, rot_4d=True, distortion_args=args, video_training=True)
        cloud = SimpleNamespace(points=np.arange(12).reshape(4, 3), colors=np.full((4, 3), .4), time=np.ones((4, 1)))
        model.create_from_pcd(cloud, 1.)
        model.training_setup(args)
        params = [g["params"][0] for g in model.optimizer.param_groups]
        for p in params:
            p.grad = torch.arange(1., 5.).reshape(4, *([1] * (p.ndim - 1))).expand_as(p)
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            model._features_dc[:, 0, 0] = torch.arange(4.)
            model._scaling[::2] = -6  # Small: clone.
            model._scaling[1::2] = -3  # Large: split.
        before = model.get_features.detach().clone()
        moments = [model.optimizer.state[p].copy() for p in params]

        def update(grad, denom):
            model.xyz_gradient_accum[:, 0] = torch.tensor(grad)
            model.denom[:, 0] = torch.tensor(denom)
            model.t_gradient_accum.fill_(1)
            with patch.object(model, "_set_features", wraps=model._set_features) as allocations:
                model.densify_and_prune(1., .005, 1., 20)
            self.assertTrue(all(len(call.args[0]) <= 6 for call in allocations.call_args_list))
            self.assertTrue(model.get_features.is_contiguous())
            for stat in model.capture()[7:11]:
                self.assertEqual(len(stat), len(model.get_xyz))
                self.assertEqual(stat.count_nonzero().item(), 0)

        # Mean scores [2, 5, 4, 1] compete for two slots. Only row 1 splits and row 2 clones.
        update([20, 10, 12, 8], [10, 2, 3, 8])
        torch.testing.assert_close(model.get_features, before[[0, 2, 3, 2, 1, 1]])
        self.assertTrue((model.get_scaling[-2:] < .04).all())
        for g, old in zip(model.optimizer.param_groups, moments, strict=True):
            state = model.optimizer.state[g["params"][0]]
            self.assertEqual(state["step"], old["step"])
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(state[key][:3], old[key][[0, 2, 3]])
                self.assertEqual(state[key][3:].count_nonzero().item(), 0)

        # A full healthy cloud must not churn, draw split samples or drop this step's gradients.
        xyz = model.get_xyz
        xyz.sum().backward()
        rng = torch.get_rng_state()
        update([10] * 6, [1] * 6)
        self.assertIs(model.get_xyz, xyz)
        torch.testing.assert_close(xyz.grad, torch.ones_like(xyz))
        torch.testing.assert_close(torch.get_rng_state(), rng)

        # Prune weak and oversized rows first, even when they have the largest gradients.
        with torch.no_grad():
            model._opacity[0] = -20
        model.max_radii2D[2] = 21
        update([99, 2, 90, 8, 6, 3], [1, 1, 1, 0, 1, 1])
        torch.testing.assert_close(model.get_features, before[[2, 2, 1, 1, 1, 1]])
        model.get_features.sum().backward()
        model.optimizer.step()

    def test_oversized_video_resume_trims_only_excess_after_pruning(self):
        train, _, args = self.cpu_trainer()
        args.densify_until_num_points = 3
        model = train.MixGaussianModel(1, gaussian_dim=4, rot_4d=True, distortion_args=args, video_training=True)
        model.create_from_pcd(SimpleNamespace(points=np.arange(15).reshape(5, 3),
                                              colors=np.full((5, 3), .4), time=np.ones((5, 1))), 1.)
        model.training_setup(args)
        with torch.no_grad():
            model._opacity[:, 0] = torch.tensor([-2., -20., 2., 1., 0.])
        model.denom.fill_(1)
        model.xyz_gradient_accum.fill_(10)
        path = self.root / "oversized.pth"
        torch.save(model.capture(), path)
        resumed = train.MixGaussianModel(1, gaussian_dim=4, rot_4d=True, distortion_args=args, video_training=True)
        resumed.restore(torch.load(path, weights_only=True, mmap=True), args, iteration=2)
        torch.testing.assert_close(resumed.get_xyz, model.get_xyz)
        resumed.densify_and_prune(1., .005, 1., None)
        torch.testing.assert_close(resumed.get_xyz, model.get_xyz[2:])

    def test_restore_places_only_live_training_state_on_camera_device(self):
        train, _, args = self.cpu_trainer()
        args.densify_until_num_points = 2
        device = "cuda" if torch.cuda.is_available() else "meta"

        def cameras(where):
            camera = SimpleNamespace(T=torch.ones(3, device=where, requires_grad=True),
                                     q=torch.ones(4, device=where, requires_grad=True))
            return SimpleNamespace(cameras={0: camera}, get_camera=lambda i: camera)

        model = train.MixGaussianModel(args.sh_degree, gaussian_dim=4, rot_4d=True, distortion_args=args)
        cloud = SimpleNamespace(points=np.ones((3, 3)), colors=np.full((3, 3), 0.4), time=np.ones((3, 1)))
        model.create_from_pcd(cloud, 1.)
        model.training_setup(args, cameras("cpu"))
        sum(p.sum() for g in model.optimizer.param_groups for p in g["params"]).backward()
        model.optimizer.step()
        path = self.root / "legacy.pth"
        torch.save(model.capture(), path)
        for step in (2, 4):
            saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            resumed = train.MixGaussianModel(args.sh_degree, gaussian_dim=4, rot_4d=True, distortion_args=args,
                                              video_training=True)
            resumed.restore(saved, args, cameras(device), iteration=step)
            self.assertTrue(resumed.get_features.is_contiguous())
            self.assertEqual(resumed.get_features.device.type, device)
            for group in resumed.optimizer.param_groups:
                for param in group["params"]:
                    self.assertTrue(param.is_leaf)
                    self.assertEqual(param.device.type, device)
                    retired = step == 4 and group["name"].startswith("cam_")
                    moment = resumed.optimizer.state[param]["exp_avg"]
                    self.assertEqual(moment.device.type, "cpu" if retired else device)
            for t in resumed.capture()[7:11]:
                self.assertEqual(t.device.type, "cpu" if step == 4 else device)
            if device == "cuda" and step == 4:
                reference = model.get_features
                model.optimizer.zero_grad(set_to_none=True)
                reference.sum().backward()
                resumed.get_features.sum().backward()
                model.optimizer.step()
                resumed.optimizer.step()
                torch.testing.assert_close(resumed.get_features.cpu(), model.get_features)

    def consensus_targets(self, args):
        args.consensus_views, args.lambda_lpips = True, 0.
        for t in range(3):
            path = self.root / f"preprocess/time_{t:04d}/diffusion/frame_00002.png"
            image = Image.new("RGBA", (19, 17), (255, 255, 255, 0))
            if t == 0:
                image.putpixel((5, 6), (0, 0, 0, 255))
            elif t == 2:
                image = Image.new("RGBA", image.size, (0, 0, 0, 255))
            image.save(path)
        saves.finish_stage(self.root, saves.PREPARED)

    def test_consensus_gradients_are_weak_and_confined_to_supported_pixels(self):
        train, _, args = self.cpu_trainer()
        self.consensus_targets(args)
        masks = torch.zeros(3, 17, 19)
        masks[0, 6, 5] = 1
        masks[2] = 1
        self.check_masked_gradients(train, args, masks)

    def test_wan_training_ignores_generated_pixels_even_next_to_observations(self):
        train, _, args = self.cpu_trainer()
        cameras = json.loads((self.root / args.transforms_file).read_text())[::3]
        target = cameras[-1]
        target["file_path"] = "diffusion/frame_00002.png"
        (self.root / views.ANCHOR_FILE).write_text(json.dumps(cameras))
        (self.root / "images").mkdir()
        files = {i: [self.root / f"images/cam{i:02d}_{t:04d}.png" for t in range(3)] for i in range(2)}
        masks = torch.zeros(3, 17, 19, dtype=torch.uint8)
        for t in range(3):
            for paths in files.values():
                Image.new("RGB", (19, 17), (30, 0, 50)).save(paths[t])
            masks[t, :, t::3] = 1
            path = views.projection_path(self.root, t, target)
            path.parent.mkdir()
            image = Image.new("RGB", (19, 17))
            image.putalpha(Image.fromarray(masks[t].numpy() * 255))
            image.save(path)
        views.refine_views(lambda video, mask: np.full_like(video, 255), self.root, cameras, 3)
        views.finish_scene(self.root, files, 3, len(cameras), wan=True, matched_video=False)
        saves.finish_stage(self.root, saves.PREPARED)
        cfg = OmegaConf.load(args.config)
        args.consensus_views = cfg.ModelParams.consensus_views
        args.lambda_lpips = cfg.OptimizationParams.lambda_lpips
        self.check_masked_gradients(train, args, masks)

    def check_masked_gradients(self, train, args, masks):
        args.iterations, args.densify_until_iter = 2, 0
        images = {}

        def ordered(sampler):
            a, b, c = sorted(sampler.pseudo_idxs, key=lambda i: sampler.timestamps[i])
            return iter([sampler.real_idxs[0], a, b, c])

        def render(view, *unused, **kwargs):
            image = torch.full((3, 17, 19), .5, requires_grad=True)
            images["real" if view.is_true_image else round(view.timestamp * .3)] = image
            return dict(render=image, viewspace_points=None, visibility_filter=None, radii=None)

        reference = torch.full((3, 17, 19), .5, requires_grad=True)
        target = torch.tensor([30., 0., 50.])[:, None, None].expand_as(reference) / 255
        real_loss = .8 * train.l1_loss(reference, target) + .2 * (1 - train.ssim(reference, target))
        (real_loss / 2).backward()
        weak = torch.full_like(reference, .02 * .8 / (2 * reference.numel()))
        with (patch.object(EpochAwareStratifiedSampler, "__iter__", ordered),
              patch.object(train, "differentiable_render_with_hexplane", render),
              patch.object(train, "ssim", wraps=train.ssim) as structural):
            train.training(args, args, args, [], [], None, True, -1, 4, [0, 1], 3, 1,
                           True, False, 2, [], [0, 2], [0], args)
        structural.assert_called_once()
        train.PerceptualLoss.assert_not_called()
        torch.testing.assert_close(images["real"].grad, reference.grad, atol=1e-10, rtol=1e-5)
        for t, mask in enumerate(masks):
            torch.testing.assert_close(images[t].grad, weak * mask, atol=1e-10, rtol=1e-5)

    def test_consensus_cold_resume_with_density_control_at_capacity(self):
        train, _, args = self.cpu_trainer()
        self.consensus_targets(args)
        args.densify_until_num_points = 3
        args.densify_from_iter, args.densification_interval = 1, 2
        model = train.MixGaussianModel
        with (patch.object(saves, "MILESTONES", (2, 4, 6)),
              patch.object(model, "densify_and_prune", autospec=True, side_effect=model.densify_and_prune) as update):
            for checkpoint in (None, self.model / "chkpnt2.pth"):
                train.training(args, args, args, [], [], checkpoint, True, -1, 4, [0, 1], 3, 1,
                               True, False, 2, [], [0, 2], [0], args)
                saved, step = torch.load(self.model / "chkpnt6.pth", weights_only=True)
                self.assertEqual(step, 6)
                self.assertLessEqual(len(saved[1]), 3)
                if checkpoint is None:
                    original = saved
                    (self.model / "chkpnt6.pth").unlink()
        self.assertEqual(update.call_count, 3)
        train.PerceptualLoss.assert_not_called()
        torch.testing.assert_close(saved[:11], original[:11], rtol=0, atol=0)
        torch.testing.assert_close(saved[11]["state"], original[11]["state"], rtol=0, atol=0)
        torch.testing.assert_close(saved[12:], original[12:], rtol=0, atol=0)

    def test_matched_real_only_and_masked_share_initialization_and_replay(self):
        train, _, args = self.cpu_trainer()
        self.consensus_targets(args)
        args.matched_video = True
        args.densify_until_num_points = 3
        transforms = self.root / args.transforms_file
        initialize = train.initialize_gaussians
        initial = []

        def capture(model, scene, *rest):
            initialize(model, scene, *rest)
            check = scene.getTestCameras()
            self.assertEqual(len(check), 2)
            self.assertTrue(all(check[i][1].is_true_image and check[i][1].timestamp == 0 for i in range(2)))
            initial.append((scene.cameras_extent, model._xyz.detach().clone(), model._t.detach().clone(),
                            torch.get_rng_state()))

        with (patch.object(train, "initialize_gaussians", capture), patch.object(saves, "MILESTONES", (2, 6)),
              torch.random.fork_rng(devices=[])):
            for real in (False, True):
                if real:
                    args.train_distortion = False
                    transforms.write_text(json.dumps([r for r in json.loads(transforms.read_text()) if r["is_true_image"]]))
                    saves.finish_stage(self.root, saves.PREPARED)
                torch.random.default_generator.manual_seed(12)
                for checkpoint in (None, self.model / "chkpnt2.pth"):
                    train.training(args, args, args, [], [], checkpoint, True, -1, 4, [0, 1], 3, 1,
                                   True, False, 2, [], [0, 2], [0], args)
                    saved, _ = torch.load(self.model / "chkpnt6.pth", weights_only=True)
                    if checkpoint is None:
                        original = saved
                    self.assertEqual(len(saved[-2]), 0 if real else 1)
                    torch.testing.assert_close(saved[:11], original[:11], rtol=0, atol=0)
                    torch.testing.assert_close(saved[11]["state"], original[11]["state"], rtol=0, atol=0)
                    torch.testing.assert_close(saved[12:], original[12:], rtol=0, atol=0)
        torch.testing.assert_close(initial[0], initial[1], rtol=0, atol=0)
        train.PerceptualLoss.assert_not_called()

    def test_accepted_wan_texture_only_changes_dc_gradients_and_replays(self):
        self.check_wan_gradients(enhanced=False)

    def test_graded_wan_texture_only_changes_dc_gradients_and_replays(self):
        self.check_wan_gradients(enhanced=True)

    def check_wan_gradients(self, enhanced):
        train, _, args = self.cpu_trainer()
        args.consensus_views = args.matched_video = args.wan_appearance = True
        args.wan_enhanced = enhanced
        args.iterations, args.densify_until_num_points = 6, 3
        args.lambda_lpips = .02 if enhanced else .002
        gradients = []
        model = train.MixGaussianModel
        setup = model.training_setup
        lpips = train.PerceptualLoss.return_value

        def perceptual(prediction, reference, *, normalize, mask):
            self.assertTrue(normalize)
            self.assertEqual(mask.count_nonzero(), 2 if enhanced else 1)
            for value in (prediction, reference):
                self.assertTrue((value[..., ~mask[0].bool()] == .5).all())
            # A spatial feature that would otherwise mix in rejected neighbors.
            delta = torch.nn.functional.avg_pool2d(prediction - reference, 3, 1, 1)
            return mask * delta.square().mean(1)

        lpips.side_effect = perceptual

        def record(self, *params, **kwargs):
            setup(self, *params, **kwargs)
            def before_step(optimizer, *unused):
                gradients.append({group["name"]: [None if p.grad is None else p.grad.clone() for p in group["params"]]
                                  for group in optimizer.param_groups})
            self.optimizer.register_step_pre_hook(before_step)

        def run(rejected, checkpoint=None, *, admit=True):
            for t in range(3):
                path = self.root / f"preprocess/time_{t:04d}/diffusion/frame_00002.png"
                rgba = np.full((17, 19, 4), (50, 50, 50, 255), np.uint8)
                rgba[6, 5:7] = [(58, 58, 58, 0), (rejected, rejected, rejected, 0)]
                accepted = Image.new("LA" if enhanced else "L", (19, 17))
                if enhanced:
                    rgba[6, 7] = (42, 42, 42, 0)
                Image.fromarray(rgba).save(path)
                if t == 1 and admit:
                    if enhanced:
                        accepted.putpixel((5, 6), (185, 0))
                        accepted.putpixel((7, 6), (0, 133))
                    else:
                        accepted.putpixel((5, 6), 255)
                appearance_path(path).parent.mkdir(exist_ok=True)
                accepted.save(appearance_path(path))
            saves.finish_stage(self.root, saves.PREPARED)
            gradients.clear()
            torch.random.default_generator.manual_seed(123)
            train.training(args, args, args, [], [], checkpoint, True, -1, 4, [0, 1], 3, 1,
                           True, False, 2, [], [0, 2], [0], args)
            return list(gradients), torch.load(self.model / "chkpnt6.pth", weights_only=True)[0]

        with (patch.object(model, "training_setup", record), patch.object(saves, "MILESTONES", (2, 6)),
              torch.random.fork_rng(devices=[])):
            original, final = run(0)
            self.assertGreater(lpips.call_count, 0)
            replay, restored = run(0, self.model / "chkpnt2.pth")
            torch.testing.assert_close(replay, original[2:], atol=0, rtol=0)
            torch.testing.assert_close(restored[:11], final[:11], atol=0, rtol=0)
            rejected, _ = run(255)
            torch.testing.assert_close(rejected, original, atol=0, rtol=0)
            changed, _ = run(0, admit=False)
        step = next(i for i, (a, b) in enumerate(zip(original, changed))
                    if not torch.equal(a["f_dc"][0], b["f_dc"][0]))
        self.assertGreaterEqual(step, args.distortion_optim_from_iter)
        for group in original[step].keys() - {"f_dc"}:
            torch.testing.assert_close(changed[step][group], original[step][group], atol=0, rtol=0)

    def test_native_resume_replays_updates_without_extra_renders_or_video(self):
        train, gaussian_renderer, args = self.cpu_trainer()
        args.densify_until_num_points = 3
        samples = []
        screen_grads = []

        def render(view, camera, model, pipe, bg, **kwargs):
            self.assertTrue(torch.is_grad_enabled(), "Unexpected render outside the optimization step")
            samples.append((view.uid, random.random(), np.random.rand(), torch.rand(()).item(),
                            camera.q.requires_grad, next(model._distortion_list.parameters()).requires_grad))
            result = gaussian_renderer.differentiable_render_with_hexplane(view, camera, model, pipe, bg, **kwargs)
            screen_grads.append(result["viewspace_points"].requires_grad)
            if not view.is_true_image:
                self.assertFalse(screen_grads[-1])
            self.assertEqual(result["visibility_filter"] is None, kwargs["rgb_only"] and not screen_grads[-1])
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
            self.assertFalse(list(self.root.rglob("*.mp4")))

        # No depth priors here: force the full rasterizer and two-pass gradients for comparison.
        args.lambda_depth = 1.
        with (patch.dict(os.environ, SPARSECAM4D_PREFETCH="0"),
              patch.object(torch.autograd, "grad", wraps=torch.autograd.grad) as extra):
            run()
        self.assertGreater(extra.call_count, 0)
        self.assertEqual(len(samples), 12)
        self.assertTrue(any(screen_grads[:8]))
        self.assertFalse(any(screen_grads[8:]))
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
        for name in ("xyz", "f_dc", "f_rest", "deformation_0", "grid_0", "cam_rotation", "cam_translation"):
            group = next(g for g in optimizer["param_groups"] if g["name"] == name)
            self.assertTrue(any(i in optimizer["state"] for i in group["params"]), name)
        self.assertTrue(any(not torch.equal(q, torch.tensor([1., 0., 0., 0.]))
                            for q, _ in optimizer["sparsecam4d"]["poses"].values()))

        args.lambda_depth = 0.
        samples.clear()
        screen_grads.clear()
        with (patch.dict(os.environ, SPARSECAM4D_PREFETCH="1"),
              patch.object(torch.autograd, "grad", side_effect=AssertionError("second rasterizer backward"))):
            run(self.model / "chkpnt2.pth")
        self.assertEqual(samples, expected_samples)
        self.assertTrue(any(screen_grads[:4]))
        self.assertFalse(any(screen_grads[4:]))
        self.assertTrue(all(s[-2:] == (True, True) for s in samples[:4]))
        self.assertTrue(all(s[-2:] == (False, False) for s in samples[4:]))
        continued, _ = torch.load(self.model / "chkpnt4.pth", weights_only=True)
        torch.testing.assert_close(continued[:11], original[:11], rtol=0, atol=0)
        torch.testing.assert_close(continued[12:], original[12:], rtol=0, atol=0)
        torch.testing.assert_close(continued[11]["state"], optimizer["state"], rtol=0, atol=0)
        torch.testing.assert_close(continued[11]["sparsecam4d"]["poses"], optimizer["sparsecam4d"]["poses"], rtol=0, atol=0)
        self.assertEqual(continued[11]["param_groups"], optimizer["param_groups"])

        # Resume at the milestone itself, across a sampler epoch transition.
        expected_samples = samples[4:]
        samples.clear()
        (self.model / "chkpnt6.pth").unlink()
        run(self.model / "chkpnt4.pth")
        self.assertEqual(samples, expected_samples)
        self.assertTrue((self.model / "chkpnt6.pth").exists())

        # Exercise the production save gate by advancing only the fixture cursor.
        state = continued[11]["sparsecam4d"]
        seed, batch, length, *_ = state["sampling"]
        args.densify_until_iter, args.cam_optim_until_iter = 15_000, 7_000
        args.densify_from_iter = 15_000
        legacy = self.model / "recovery-8000.pth"
        for step in (1_000, 7_000, 8_000, 8_001, 15_000, 16_000, 29_000, 30_000):
            cursor = step - 1
            state["sampling"] = (seed, batch, length, *divmod(cursor, length))
            checkpoint = legacy if cursor == 8_000 else self.root / "cursor.pth"
            torch.save((continued, cursor), checkpoint)
            if checkpoint == legacy:
                receipt = legacy.with_suffix(".sha256")
                receipt.write_text(f"{state['scene']} 8000 {saves.sha256(legacy)}\n")
                original_files = {p: p.read_bytes() for p in (legacy, receipt)}
                self.assertEqual(saves.latest_checkpoint(self.model, state["scene"]), legacy)
            args.iterations = step + 1 if step == 15_000 else step
            samples.clear()
            with patch.object(train, "training_state", wraps=train.training_state) as capture:
                run(checkpoint, short_schedule=False)
            self.assertEqual(len(samples), (args.iterations - cursor) * 2)
            if step not in (7_000, 15_000, 30_000):
                capture.assert_not_called()
                continue
            capture.assert_called_once()
            latest = saves.latest_checkpoint(self.model, state["scene"])
            self.assertEqual(latest.name, f"chkpnt{step}.pth")
            if step == 7_000:
                self.assertTrue((self.model / "pose/pose_7000_final.json").is_file())
            if step == 15_000:
                expected = samples[2:]
                samples.clear()
                run(latest, short_schedule=False)
                self.assertEqual(samples, expected)
        self.assertEqual({p: p.read_bytes() for p in self.model.glob("recovery-*")}, original_files)

    def test_video_point_cap_keeps_real_stats_pruning_and_opacity_resets_until_cutoff(self):
        train, renderer, args = self.cpu_trainer()
        args.iterations = args.densify_until_iter = 6
        args.densify_from_iter, args.densification_interval, args.opacity_reset_interval = 1, 2, 4
        flags = []

        def render(view, *inputs, **kwargs):
            result = renderer.differentiable_render_with_hexplane(view, *inputs, **kwargs)
            if args.lambda_flow:
                # The video fixtures normally have no flow supervision.
                view.flow = torch.ones(view.image_height, view.image_width, 2)
                self.assertIsNotNone(result["flow"])
            flags.append((view.is_true_image, result["viewspace_points"].requires_grad))
            return result

        train.differentiable_render_with_hexplane = render
        model = train.MixGaussianModel
        for batch, cap, flow in ((1, -1, 0.), (1, 3, 0.), (2, 3, 0.), (2, 3, 1.), (2, 0, 0.)):
            args.densify_until_num_points = cap
            args.lambda_flow = flow
            flags.clear()
            with (patch.object(model, "densify_and_prune", autospec=True, side_effect=model.densify_and_prune) as update,
                  patch.object(model, "reset_opacity", autospec=True, side_effect=model.reset_opacity) as reset):
                train.training(args, args, args, [], [], None, True, -1, 4, [0, 1], 3, 1,
                               True, False, batch, [], [0, 2], [0], args)
            self.assertEqual(update.call_count, 2 if cap else 0)
            self.assertEqual(reset.call_count, 1 if cap else 0)
            for i, (real, tracked) in enumerate(flags):
                self.assertEqual(tracked, cap != 0 and i // batch < 5 and (real or (batch == 1 and cap < 0)))

    def test_single_view_retains_all_screen_gradients_with_the_full_renderer(self):
        train, renderer, args = self.cpu_trainer()
        args.iterations, args.densify_until_iter = 8, 9
        self.enterContext(patch("utils.general_utils.torch", train.torch))
        samples = []

        def render(view, *inputs, **kwargs):
            result = renderer.differentiable_render_with_hexplane(view, *inputs, **kwargs)
            if view.is_true_image:
                points = result["viewspace_points"]
                contributions = []
                points.register_hook(lambda grad: contributions.append(grad.clone()))
                samples.append((points, contributions))
            return result

        train.differentiable_render_with_hexplane = render
        for video, motion, lifespan in ((False, 0., 0.), (True, 1., 0.), (True, 0., 1.)):
            with self.subTest(video=video, motion=motion, lifespan=lifespan):
                args.video_recovery, args.lambda_motion, args.lambda_lifespan = video, motion, lifespan
                samples.clear()
                train.training(args, args, args, [], [], None, False, -1, 4, [0, 1], 3, 1,
                               True, False, 1, [], [0, 2], [0], args)
                self.assertTrue(samples)
                for points, contributions in samples:
                    # 4090 video singletons use normal backward; legacy also takes an RGB-only grad.
                    self.assertEqual(len(contributions), 1 if video else 2)
                    torch.testing.assert_close(points.grad, sum(contributions), rtol=0, atol=0)

    def test_cold_resume_matches_warm_target_cache_updates(self):
        train, _, args = self.cpu_trainer()
        args.iterations, args.lambda_dssim = 24, 0.2
        caches = []

        def create_cache(*args, **kwargs):
            cache = DeviceImageCache(*args, **kwargs)
            caches.append(cache)
            return cache

        def run(checkpoint=None):
            train.training(args, args, args, [], [], checkpoint, True, -1, 4, [0, 1], 3, 1,
                           True, False, 2, [], [0, 2], [0], args)
            return torch.load(self.model / "chkpnt24.pth", weights_only=True)[0]

        with (patch.object(train, "DeviceImageCache", create_cache),
              patch.object(saves, "MILESTONES", (16, 24))):
            expected = run()
            self.assertGreater(caches[0].hits["SSIM"], 0)
            (self.model / "chkpnt24.pth").unlink()
            resumed = run(self.model / "chkpnt16.pth")
        self.assertGreater(caches[1].misses["RGB"], 0)
        self.assertGreater(caches[1].misses["SSIM"], 0)
        self.assertEqual(caches[1].target_used, 0)  # Only eight steps left, still in cache warmup.
        torch.testing.assert_close(resumed[:11], expected[:11], rtol=0, atol=0)
        torch.testing.assert_close(resumed[11]["state"], expected[11]["state"], rtol=0, atol=0)
        torch.testing.assert_close(resumed[12:], expected[12:], rtol=0, atol=0)

    def test_real_only_statistics_shared_grid_penalty_and_speed_logging(self):
        train, _, args = self.cpu_trainer()
        args.iterations, args.densify_until_iter = 60, 5
        args.lambda_hexplane, args.lambda_dssim = 1., 0.2
        args.plane_tv_weight = 0.1

        def ordered(sampler):
            real = sorted(sampler.real_idxs, key=lambda i: sampler.timestamps[i])
            a, b = real[0], real[-1]
            c, d = sampler.pseudo_idxs[0], sampler.pseudo_idxs[-1]
            return iter([a, b, c, a, c, d, b, c])

        cuda = train.torch.cuda
        cuda.max_memory_allocated.return_value = 3 * 1024**3
        cuda.max_memory_reserved.return_value = 6 * 1024**3
        regulation = train.MixGaussianModel.compute_regulation
        backward = train.backward_with_stats
        weights, gradients, stats = [], [], {}

        def collect(*inputs):
            result = backward(*inputs)
            gradients.append(torch.stack(result))
            return result

        def penalty(model, *args):
            tv, parts = regulation(model, *args)
            if tv.requires_grad:
                tv.register_hook(weights.append)
            return tv, parts

        def save(scene, model, step, state):
            if step <= 3:
                stats[step] = [x.clone() for x in model.capture(state)[7:11]]

        with (patch.object(EpochAwareStratifiedSampler, "__iter__", ordered),
              patch.object(train.MixGaussianModel, "compute_regulation", autospec=True, side_effect=penalty) as penalties,
              patch.object(train, "backward_with_stats", collect),
              patch.object(train, "perf_counter", side_effect=[100., 110.]),
              patch.object(train.logger, "info") as info,
              patch.object(saves, "MILESTONES", (1, 2, 3)),
              patch.object(train.Scene, "save", save)):
            train.training(args, args, args, [], [], None, True, -1, 4, [0, 1], 3, 1,
                           True, False, 2, [], [0, 2], [0], args)
        self.assertEqual(penalties.call_count, 4)  # Three trainable batches and one frozen penalty.
        torch.testing.assert_close(torch.stack(weights), torch.tensor([0.5, 1., 0.5]))
        # First pair sees rows [1, 2] and [0, 2]. The mixed pair sees only [1, 2] in its real view.
        pair = (gradients[0] + gradients[1]) * torch.tensor([2., 2., 1.])
        for step, expected, denom in ((1, pair, [2., 2., 2.]), (2, pair + 2 * gradients[2], [2., 3., 3.])):
            _, spatial, temporal, count = stats[step]
            torch.testing.assert_close(torch.cat([spatial, temporal], dim=1).T, expected)
            torch.testing.assert_close(count[:, 0], torch.tensor(denom))
        torch.testing.assert_close(stats[2], stats[3])  # Generated-only batch cannot densify.
        self.assertGreater(stats[2][2].abs().sum().item(), 0)
        self.assertEqual(self.memory.call_count, 4)  # Startup, phase switch, after warmup and after timing.
        self.assertEqual(cuda.synchronize.call_count, 2)
        messages = "\n".join(c.args[0] for c in info.call_args_list)
        self.assertIn("steps 11-60 (3 points): 5.00 steps/s", messages)
        self.assertIn("3.00 GiB allocated, 6.00 GiB reserved", messages)
        self.assertIn("RGB 100 hits/0 misses", messages)
        self.assertIn("SSIM 47 hits/2 misses", messages)
