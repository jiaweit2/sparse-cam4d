"""CPU checks for the video loader and the trainer's optional densification work."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import lpips
import numpy as np
from PIL import Image
import torch

from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams
from utils.data_utils import DeviceImageCache, SharedCameraDataset, storage_bytes
from utils.dual_training import DualTraining, POINT_PARAMETERS
from utils.loss_utils import CompiledSSIM, PerceptualLoss, ssim
from utils.video_training import adjust_training_memory, training_memory_plan


class TrainingTests(unittest.TestCase):
    def test_miss_prefetch_overlaps_work_without_uploading_or_changing_host_cache(self):
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as pool:
            views = []
            for i in range(3):
                path = Path(tmp) / f"{i}.png"
                Image.new("RGB", (19, 17), (i, 0, 0)).save(path)
                views.append(SimpleNamespace(image_path=path, meta_only=True, is_true_image=bool(i), resolution=(19, 17)))
            data = SharedCameraDataset(views, True, None, None, cache_activate=False, rgb_cache_mib=1)
            left, right = data.device_caches = [DeviceImageCache("cpu", views) for _ in range(2)]
            left.resize(left.demand)
            left.sample(data, 0)
            data.rgb_cache.clear()  # Keep only the first device's copy.
            started, release = Event(), Event()
            main = get_ident()
            decode = data._decode_image

            def worker(view, compact):
                self.assertNotEqual(main, get_ident())
                started.set()
                self.assertTrue(release.wait(5))
                return decode(view, compact)

            with patch.object(data, "_decode_image", side_effect=worker) as reads:
                data.prefetch([0, 1], pool)
                self.assertTrue(started.wait(5))
                self.assertEqual(len(data.prefetched), 1)
                self.assertFalse(data.rgb_cache)
                self.assertFalse(right.entries)
                release.set()
                batch = data.__getitems__([0, 1])
                self.assertEqual([cam for _, cam, _ in batch], views[:2])
                reads.assert_called_once_with(views[1], True)
                data.prefetch([0, 1], pool)
                self.assertFalse(data.prefetched)  # Device hit and host hit.
            views[2].image_path.unlink()
            data.prefetch([2, 2], pool)
            self.assertEqual(len(data.prefetched), 1)
            with self.assertRaises(FileNotFoundError):
                data.__getitems__([2, 2])

    def test_compiled_ssim_matches_eager_gradients_and_disables_failed_compiler_once(self):
        from torch._dynamo.exc import Unsupported

        compile_fn = torch.compile
        view = SimpleNamespace(image_path="image", is_true_image=True, meta_only=True, resolution=(19, 17))
        cache = DeviceImageCache("cpu", [view], ssim=True)
        cache.resize(cache.demand)
        target = torch.rand(3, 17, 19)
        for fail in (False, True):
            kernel = CompiledSSIM()

            def compile_graph(fn, **kwargs):
                if fail:
                    raise Unsupported("test backend")
                return compile_fn(fn, backend="aot_eager", **kwargs)

            with (patch.object(torch, "compile", side_effect=compile_graph) as compile_call,
                  patch("utils.loss_utils.logger.warning") as warning):
                for device_cache in (None, cache, cache):
                    image = torch.rand_like(target, requires_grad=True)
                    expected = ssim(image, target)
                    actual = ssim(image, target, kernel=kernel, cache=device_cache, view=view)
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(torch.autograd.grad(actual, image), torch.autograd.grad(expected, image))
                self.assertEqual(compile_call.call_count, 1)
                self.assertEqual(warning.call_count, int(fail))

    def check_gradient_overlap(self, primary, peer, simulate):
        tensors = {name: torch.nn.Parameter(torch.ones(65536 if name == "_xyz" else 1, device=primary))
                   for name in POINT_PARAMETERS}
        model = SimpleNamespace(**tensors, _distortion_list=torch.nn.ModuleList(),
                                active_sh_degree=0, active_sh_degree_t=0)
        model.optimizer = torch.optim.Adam([{"name": "f_rest", "params": [model._features_rest]}])
        with ThreadPoolExecutor(max_workers=1) as pool:
            if simulate:
                transfer = self.enterContext(patch("utils.dual_training.GradientTransfers")).return_value
                transfer.copy.side_effect = lambda grad: grad.clone()
            dual = DualTraining(pool, model, SimpleNamespace(cameras={}), torch.zeros((), device=primary),
                                torch.nn.Identity(), peer, overlap=True)
            with patch.object(dual.transfers, "copy", wraps=dual.transfers.copy) as copy:
                def backward(rank, weight, replica, *args):
                    (replica._xyz * weight).sum().backward()
                    if rank:
                        self.assertEqual(copy.call_count, weight - 1)  # Enqueued before backward returned.
                    return SimpleNamespace(visible=None)

                for weight in (2, 3):
                    model._xyz.grad = None
                    dual.backward(backward, (1, weight))
                    torch.testing.assert_close(model._xyz.grad, torch.full_like(model._xyz, weight + 1))
                    self.assertIsNone(dual.peer._xyz.grad)
                    self.assertIsNone(model._t.grad)
            self.assertEqual(copy.call_count, 2)

    def test_hook_stages_each_used_gradient_once_during_backward(self):
        self.check_gradient_overlap(torch.device("cpu"), torch.device("cpu"), True)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
    def test_cuda_gradient_overlap(self):
        self.check_gradient_overlap(torch.device("cuda:0"), torch.device("cuda:1"), False)

    def test_chunked_distortion_matches_full_cloud_outputs_and_gradients(self):
        with patch.dict(sys.modules, {"simple_knn._C": Mock()}):
            from scene.deformation import deform_network, poc_fre

        parser = ArgumentParser()
        ModelHiddenParams(parser)
        args = parser.parse_args([])
        args.net_width, args.multires, args.apply_film_modulate = 8, [1], True
        args.kplanes_config.update(input_coordinate_dim=5, output_coordinate_dim=2, resolution=[4, 4, 4, 4, 3])
        args.distortion_chunk_size = 3
        model = deform_network(args)
        inputs = [torch.rand(7, channels, requires_grad=True) for channels in (3, 3, 4, 1)]
        times = torch.rand(7, 2)
        params = [p for p in model.parameters() if p.requires_grad]

        def run(forward):
            outputs = forward(*inputs, None, times)
            loss = sum(x.square().sum() for x in outputs if x is not None)
            return outputs, torch.autograd.grad(loss, inputs + params, allow_unused=True)

        expected = run(model.forward_dynamic)
        with patch.object(model, "forward_dynamic", wraps=model.forward_dynamic) as forward:
            actual = run(model)
        sizes = [len(call.args[0]) for call in forward.call_args_list]
        self.assertEqual(sizes[:3], [3, 3, 1])
        self.assertEqual(sorted(sizes[3:]), [1, 3, 3])  # backward recomputes one chunk at a time
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

        # Old renderer repeated the time pair and materialized all positional encodings.
        def encoded(point, scales, rotations, opacity, shs, times):
            return model.deformation_net(poc_fre(point, model.pos_poc),
                                         poc_fre(scales, model.rotation_scaling_poc),
                                         poc_fre(rotations, model.rotation_scaling_poc),
                                         opacity, shs, None, times)

        times = times[:1].repeat(len(inputs[0]), 1)
        expected = run(encoded)
        times = times[:1].expand_as(times)
        film = model.deformation_net.film_layer
        with patch.object(film, "forward", wraps=film.forward) as forward:
            actual = run(model)
        self.assertTrue(all(len(call.args[0]) == 1 for call in forward.call_args_list))
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

        model.chunk_size, _ = training_memory_plan(len(inputs[0]), 12 * 1024**3, args.distortion_chunk_size, 0)
        with patch.object(model, "forward_dynamic", wraps=model.forward_dynamic) as forward:
            full = run(model)
        forward.assert_called_once()
        torch.testing.assert_close(full, actual, rtol=1e-5, atol=1e-5)

    def test_distortion_diagnostics_include_tail_and_all_planes_without_replay_readbacks(self):
        with patch.dict(sys.modules, {"simple_knn._C": Mock()}):
            from scene.deformation import deform_network
            from scene.hexplane import logger

        parser = ArgumentParser()
        ModelHiddenParams(parser)
        args = parser.parse_args([])
        args.net_width, args.multires, args.distortion_chunk_size = 8, [1, 2], 3
        args.kplanes_config.update(input_coordinate_dim=5, output_coordinate_dim=2, resolution=[4, 4, 4, 4, 3])
        field = deform_network(args)
        with torch.no_grad():
            field.deformation_net.grid.grids[1][0].fill_(float("nan"))
            field.deformation_net.pos_deform[-1].bias.fill_(float("nan"))
        points = torch.zeros(7, 3)
        points[-1, 0] = float("inf")
        times = torch.zeros(7, 2)
        times[-1, 1] = 2.
        readbacks = []
        tolist = torch.Tensor.tolist

        def read(value):
            readbacks.append(value.numel())
            return tolist(value)

        with patch.object(logger, "warning") as warning, patch.object(torch.Tensor, "tolist", read):
            output = field(points, torch.zeros(7, 3), torch.ones(7, 4), torch.ones(7, 1), None, times)
            output[0].sum().backward()
        self.assertEqual(len(readbacks), 1)
        messages = [call.args[0] for call in warning.call_args_list]
        self.assertIn("invalid points 1/1", messages)
        self.assertIn("invalid timestamps 1/1", messages)
        self.assertIn("points has inf", messages)
        self.assertIn("interpolated features has nan", messages)
        self.assertIn("1 dx has nan", messages)
        self.assertEqual(messages.count("grid plane #0 at level 1 has nan"), 1)

    def test_device_cache_hits_precede_image_loading_and_preserve_alpha_and_batch_order(self):
        with TemporaryDirectory() as tmp:
            cameras = []
            for i, channels in enumerate((3, 4)):
                path = Path(tmp) / f"{i}.png"
                pixels = np.arange(16 * 16 * channels, dtype=np.uint8).reshape(16, 16, channels)
                Image.fromarray(pixels).save(path)
                cameras.append(SimpleNamespace(image_path=path, meta_only=True, is_true_image=not i,
                                               resolution=(16, 16), image_width=16, image_height=16))
            data = SharedCameraDataset(cameras, True, None, None, cache_activate=False, rgb_cache_mib=1)
            expected = [data[0], data[1]]
            left, right = data.device_caches = [DeviceImageCache("cpu", cameras) for _ in range(2)]
            left.resize(16 * 16 * 3)
            right.resize(16 * 16 * 4 * 4)
            loader = torch.utils.data.DataLoader(data, batch_size=2, collate_fn=list, sampler=[0, 1, 0, 1, 1, 0])
            batches = iter(loader)
            first = next(batches)
            with (patch.object(data, "load_image", side_effect=AssertionError("CPU cache accessed on hit")),
                  patch.object(torch.Tensor, "to", side_effect=AssertionError("unexpected upload"))):
                second = next(batches)
            third = next(batches)
            for batch, order in ((first, (0, 1)), (second, (0, 1)), (third, (1, 0))):
                for (image, view, mask), i in zip(batch, order, strict=True):
                    self.assertIs(view, cameras[i])
                    torch.testing.assert_close((image, mask), (expected[i][0], expected[i][2]), rtol=0, atol=0)
            for cache in data.device_caches:
                self.assertEqual((cache.hits["RGB"], cache.misses["RGB"], cache.used), (1, 2, cache.limit))
                self.assertEqual(len(cache.entries), 1)
            right.resize(0)
            self.assertFalse(right.entries)
            self.assertEqual(right.used, 0)
            with patch.object(Image, "open", side_effect=AssertionError("shared host copy was dropped")):
                image, view, mask = data.__getitems__([0, 0])[1]
            self.assertIs(view, cameras[0])
            torch.testing.assert_close((image, mask), (expected[0][0], expected[0][2]), rtol=0, atol=0)
            self.assertEqual((right.misses["RGB"], right.used), (3, 0))

    def test_ssim_hits_skip_two_convolutions_and_evict_before_rgb(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.png"
            Image.fromarray(np.arange(23 * 19 * 3, dtype=np.uint8).reshape(19, 23, 3)).save(path)
            view = SimpleNamespace(image_path=path, meta_only=True, is_true_image=True, resolution=(23, 19))
            data = SharedCameraDataset([view], True, None, None, cache_activate=False, rgb_cache_mib=1)
            cache = DeviceImageCache("cpu", [view, view], ssim=True)
            cache.resize(cache.demand)
            self.assertEqual(cache.used, 0)
            target, _, _ = cache.sample(data, 0)
            mask = torch.rand(1, 19, 23)
            for calls in (5, 3):
                image = torch.rand_like(target, requires_grad=True)
                reference = ssim(image, target, mask=mask)
                with patch.object(torch.nn.functional, "conv2d", wraps=torch.nn.functional.conv2d) as conv:
                    actual = ssim(image, target, mask=mask, cache=cache, view=view)
                self.assertEqual(conv.call_count, calls)
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                torch.testing.assert_close(torch.autograd.grad(actual, image), torch.autograd.grad(reference, image),
                                           rtol=0, atol=0)
            self.assertEqual(cache.used, cache.demand)
            self.assertEqual(cache.target_used, target.nbytes * 2)
            self.assertTrue(all(t.grad_fn is None and not t.requires_grad
                                for values, _ in cache.targets.values() for t in values))
            trainable = target.clone().requires_grad_()
            value = ssim(image, trainable, cache=cache, view=view)
            self.assertTrue(torch.isfinite(torch.autograd.grad(value, trainable)[0]).all())
            self.assertEqual(cache.hits["SSIM"], 1)
            cache.resize(cache.demand - 1)
            self.assertEqual(cache.used, target.numel())
            self.assertFalse(cache.targets)
            with patch.object(data, "load_image", side_effect=AssertionError("RGB evicted first")):
                cache.sample(data, 0)
            with patch("utils.loss_utils._ssim_target", side_effect=AssertionError("target would not fit")):
                ssim(image, target, cache=cache, view=view)
            cache.resize(cache.demand)
            oversized = torch.empty(3, 20, 23)[:, :19]
            cache.target("SSIM", view, lambda: (oversized, torch.empty_like(target)))
            self.assertEqual(cache.target_used, 0)
            cache.resize(0)
            self.assertEqual(cache.used, 0)

    def test_lpips_skips_only_frozen_target_trunk_and_preserves_mask_and_gradients(self):
        # Real 0.1.4 spatial LPIPS with an offline, randomly initialized AlexNet trunk.
        model = lpips.LPIPS(net="alex", spatial=True, pnet_rand=True, verbose=False)
        with patch.object(lpips, "LPIPS", return_value=model):
            loss = PerceptualLoss(device="cpu", spatial=True)
        view = SimpleNamespace(image_path="generated", meta_only=True, is_true_image=False, resolution=(79, 64))
        cache = DeviceImageCache("cpu", [view], lpips=True)
        cache.resize(cache.demand)
        target = torch.rand(1, 3, 64, 79)
        mask = torch.rand(1, 64, 79)
        for calls in (2, 1):
            pred = torch.rand_like(target, requires_grad=True)
            reference = loss(pred, target, mask=mask)
            with patch.object(model.net, "forward", wraps=model.net.forward) as trunk:
                actual = loss(pred, target, mask=mask, cache=cache, view=view)
            self.assertEqual(trunk.call_count, calls)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            params = [pred, *model.lins.parameters()]
            torch.testing.assert_close(torch.autograd.grad(actual.mean(), params),
                                       torch.autograd.grad(reference.mean(), params), rtol=0, atol=0)
        self.assertEqual(cache.used, cache.demand - cache.rgb_demand)
        features, size = next(iter(cache.targets.values()))
        self.assertEqual(size, sum(x.untyped_storage().nbytes() for x in features))
        self.assertTrue(all(x.grad_fn is None and not x.requires_grad and x.dtype == torch.float32 for x in features))
        self.assertEqual(storage_bytes((target[:, :1], target[:, 1:])), target.nbytes)
        cache.resize(cache.demand - 1)
        self.assertFalse(cache.targets)
        uncached = loss(pred, target, mask=mask, cache=cache, view=view)
        torch.testing.assert_close(uncached, reference, rtol=0, atol=0)
        self.assertEqual(cache.used, 0)
        cache.resize(cache.demand)
        model.net.requires_grad_(True)
        result = loss(pred, target, mask=mask, cache=cache, view=view)
        self.assertTrue(torch.isfinite(torch.autograd.grad(result.mean(), next(model.net.parameters()))[0]).all())
        self.assertFalse(cache.targets)

    def test_independent_t4_budgets_account_for_pending_frees_cache_and_peak_pressure(self):
        gib = 1024**3
        views = [SimpleNamespace(image_path=i, resolution=(1280, 720), meta_only=True, is_true_image=i % 9 < 5)
                 for i in range(9 * 90)]
        caches = [DeviceImageCache("cpu", views, ssim=True, lpips=True) for _ in range(2)]
        models = [SimpleNamespace(get_xyz=range(440_000), _distortion_list=[SimpleNamespace(chunk_size=131072)])
                  for _ in caches]
        free = [10 * gib, 11 * gib]
        stats = [{"active_bytes.all.current": 2 * gib, "allocated_bytes.all.current": gib,
                  "reserved_bytes.all.current": 4 * gib, "inactive_split_bytes.all.current": gib,
                  "active_bytes.all.peak": 6 * gib, "allocated_bytes.all.peak": 5 * gib} for _ in caches]
        self.enterContext(patch.object(torch.cuda, "mem_get_info", side_effect=lambda d: (free[d.index], 15 * gib)))
        self.enterContext(patch.object(torch.cuda, "memory_stats", side_effect=lambda d: stats[d.index]))

        def adjust(warmup=False):
            for rank, cache in enumerate(caches):
                with patch.object(cache, "device", torch.device("cuda", rank)):
                    adjust_training_memory(models[rank], cache, 131072, warmup=warmup)
            return [c.limit for c in caches]

        left, right = caches
        self.assertEqual(adjust(warmup=True), [1.75 * gib, right.rgb_demand])
        # Only 1 GiB of each 4 GiB reservation is reusable. The peer can exceed the old 2.25 GiB cap.
        self.assertEqual(adjust(), [1.75 * gib, 2.75 * gib])
        self.assertIsNone(left.target("SSIM", views[0], Mock(side_effect=AssertionError("RGB not covered"))))
        # Simulate the driver and allocator changes from a resident target.
        right.target("SSIM", views[0], lambda: (torch.empty(3, 720, 1280), torch.empty(3, 720, 1280)))
        self.assertGreater(right.target_used, 0)
        free[1] -= right.used
        for key in stats[1]:
            if not key.startswith("inactive_split"):
                stats[1][key] += right.used
        self.assertEqual(adjust(), [1.75 * gib, 2.75 * gib])
        stats[1]["active_bytes.all.peak"] += gib
        self.assertEqual(adjust(), [1.75 * gib, 2 * gib])
        self.assertFalse(right.targets)
        free[:] = [7 * gib, 5 * gib]
        self.assertEqual(adjust(), [0, 0])
        self.assertEqual([m._distortion_list[0].chunk_size for m in models], [262144, 131072])
        free[0] = 11 * gib
        self.assertEqual(adjust(), [2.75 * gib, 0])
        self.assertEqual([m._distortion_list[0].chunk_size for m in models], [0, 131072])
        left.target("SSIM", views[0], lambda: (torch.empty(3, 720, 1280), torch.empty(3, 720, 1280)))
        self.assertGreater(left.target_used, 0)
        stats[0]["allocated_bytes.all.peak"] = 10 * gib
        self.assertEqual(adjust(), [0, 0])
        self.assertFalse(left.targets)
        self.assertEqual(models[0]._distortion_list[0].chunk_size, 262144)
        for n, available in ((440_000, 4 * gib), (1_200_000, 13 * gib)):
            self.assertEqual(training_memory_plan(n, available, 131072, left.demand), (131072, 0))

    def test_peer_pulls_only_the_next_used_field_including_updates_before_freezing(self):
        points = {name: torch.nn.Parameter(torch.zeros(1)) for name in POINT_PARAMETERS}
        fields = torch.nn.ModuleList([torch.nn.Linear(1, 1) for _ in range(2)])
        owner = SimpleNamespace(**points, _distortion_list=fields)
        owner.optimizer = torch.optim.Adam([{"params": [owner._features_rest], "name": "f_rest"},
                                            {"params": fields.parameters(), "name": "grid"}])
        dual = DualTraining(None, owner, SimpleNamespace(cameras={}), torch.ones(1),
                            torch.nn.Identity(), torch.device("cpu"))
        replicas = dual.peer._distortion_list
        before = [field.weight.detach().clone() for field in replicas]
        x = torch.ones(1, 1)
        for _ in range(2):
            sum(field(x).sum() for field in fields).backward()
            owner.optimizer.step()
            dual.after_step()
            owner.optimizer.zero_grad(set_to_none=True)
        fields.requires_grad_(False)
        self.assertFalse(torch.equal(fields[0].weight, before[0]))
        torch.testing.assert_close([f.weight for f in replicas], before, rtol=0, atol=0)
        torch.testing.assert_close(replicas[1](x), fields[1](x), rtol=0, atol=0)
        torch.testing.assert_close(replicas[0].weight, before[0], rtol=0, atol=0)
        torch.testing.assert_close(replicas[0](x), fields[0](x), rtol=0, atol=0)

    def test_compact_cache_covers_both_kinds_of_views_with_a_hard_byte_limit(self):
        with TemporaryDirectory() as tmp:
            cameras = []
            for i, mode in enumerate(("RGB", "RGB", "RGB", "RGBA")):
                path = Path(tmp) / f"{i}.png"
                pixels = np.arange(320 * 400 * len(mode), dtype=np.uint8).reshape(320, 400, -1)
                Image.fromarray(pixels).save(path)
                cameras.append(SimpleNamespace(
                    image_path=path, meta_only=True, is_true_image=i % 2 == 0,
                    image_width=400, image_height=320, resolution=(400, 320),
                ))
            original = SharedCameraDataset(cameras, True, None, None, cache_activate=False)
            compact = SharedCameraDataset(cameras, True, None, None, cache_activate=False, rgb_cache_mib=1)
            for i in range(len(cameras)):
                rgb, cam, alpha = compact[i]
                expected, _, mask = original[i]
                self.assertIs(cam, cameras[i])
                torch.testing.assert_close(rgb, expected, rtol=0, atol=0)
                torch.testing.assert_close(alpha, mask, rtol=0, atol=0)
            with patch.object(Image, "open", wraps=Image.open) as opened:
                for i in (0, 1, 0, 1):
                    compact[i]
                opened.assert_not_called()
                compact[2]
                opened.assert_called_once_with(cameras[2].image_path)
            self.assertTrue(all(t.dtype == torch.uint8 for t in compact.rgb_cache.values()))
            self.assertLessEqual(sum(t.nbytes for t in compact.rgb_cache.values()), 1024**2)

    def test_extra_gradient_stops_at_either_limit_but_loss_backward_always_runs(self):
        # Stub only the renderer, native scene and reporting dependencies; use real CPU autograd.
        stubs = {name: MagicMock() for name in (
            "gaussian_renderer", "scene", "utils.log_utils", "utils.image_utils", "utils.loss_utils",
        )}
        with patch.dict(sys.modules, stubs):
            import train

        parser = ArgumentParser()
        for group in (ModelParams, OptimizationParams, PipelineParams, ModelHiddenParams):
            group(parser)
        args = parser.parse_args([])
        args.iterations = 2
        args.lambda_dssim = 0
        train.args = args
        train.prepare_output_and_logger = Mock(return_value=None)
        train.save_pose = Mock()
        train.tqdm = Mock()
        train.l1_loss = lambda image, gt, mask=None: (image - gt).abs().mean()
        train.ssim = Mock(return_value=1.0)
        train.torch = Mock(wraps=torch, cuda=Mock())
        train.torch.tensor = lambda values, **kwargs: torch.tensor(values, dtype=torch.float32)

        def sample(real):
            cam = Mock(camera_id=0, is_true_image=real)
            cam.cuda.return_value = cam
            gt, mask = Mock(), Mock()
            gt.cuda.return_value = torch.zeros(3)
            mask.cuda.return_value = torch.ones(1)
            return gt, cam, mask

        batch = [sample(True), sample(False)]
        train.generate_dataloader = Mock(return_value=(None, None, [batch], None))
        with TemporaryDirectory() as tmp:
            args.model_path = train.Scene.return_value.model_path = tmp
            args.config = str(Path(tmp) / "configs.yaml")
            for end, cap, expected in ((2, -1, 1), (-1, 1, 0), (-1, -1, 2)):
                with self.subTest(end=end, cap=cap):
                    args.densify_until_iter, args.densify_until_num_points = end, cap
                    model = MagicMock(gaussian_dim=4, _distortion_list=[], max_radii2D=torch.zeros(1))
                    model.get_xyz = model._xyz = torch.ones(1, 3)
                    model._t = torch.ones(1, 1, requires_grad=True)
                    train.MixGaussianModel.return_value = model
                    train.torch.autograd.grad.reset_mock()

                    def render(*unused, **kwargs):
                        points = torch.ones(1, 3, requires_grad=True)
                        return dict(render=(points + model._t).squeeze(0), viewspace_points=points,
                                    visibility_filter=torch.tensor([True]), radii=torch.ones(1))

                    train.differentiable_render_with_hexplane = render
                    train.training(args, args, args, [], [], None, False, -1, 4, [0, 1], 1, 1, True, False,
                                   2, [], [0, 1], [0], args)
                    self.assertEqual(train.torch.autograd.grad.call_count, expected)
                    self.assertEqual(model.add_densification_stats_grad.call_count, expected)
                    torch.testing.assert_close(model._t.grad, torch.tensor([[2.0]]))
                    train.torch.cuda.empty_cache.assert_not_called()
