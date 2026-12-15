"""CPU checks for the video loader and the trainer's optional densification work."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from PIL import Image
import torch

from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams
from utils.data_utils import DeviceImageCache, SharedCameraDataset
from utils.video_training import adjust_training_memory, training_memory_plan


class TrainingTests(unittest.TestCase):
    def test_full_and_recomputed_distortion_match_original_encodings_and_gradients(self):
        with patch.dict(sys.modules, {"simple_knn._C": Mock()}):
            from scene.deformation import deform_network, poc_fre

        parser = ArgumentParser()
        ModelHiddenParams(parser)
        args = parser.parse_args([])
        args.net_width, args.multires, args.apply_film_modulate = 8, [1, 2], True
        args.kplanes_config.update(input_coordinate_dim=5, output_coordinate_dim=2, resolution=[4, 4, 4, 4, 3])
        model = deform_network(args)
        inputs = [torch.rand(7, channels, requires_grad=True) for channels in (3, 3, 4, 1)]
        params = [p for p in model.parameters() if p.requires_grad]
        time = torch.rand(1, 2)

        def results(outputs):
            loss = sum(x.square().sum() for x in outputs if x is not None)
            return outputs, torch.autograd.grad(loss, inputs + params, allow_unused=True)

        encoded = [poc_fre(value, frequencies) for value, frequencies in zip(
            inputs, (model.pos_poc, model.rotation_scaling_poc, model.rotation_scaling_poc))]
        reference = results(model.deformation_net(*encoded, inputs[-1], None, None, time.repeat(7, 1)))
        film = model.deformation_net.film_layer
        for chunk, sizes in ((0, [7]), (3, [3, 3, 1])):
            model.chunk_size = chunk
            with (patch.object(model, "forward_dynamic", wraps=model.forward_dynamic) as forward,
                  patch.object(film, "forward", wraps=film.forward) as conditioning):
                actual = results(model(*inputs, None, time.expand(7, -1)))
            calls = [len(c.args[0]) for c in forward.call_args_list]
            self.assertEqual(calls[:len(sizes)], sizes)
            self.assertEqual(sorted(calls[len(sizes):]), sorted(sizes) if chunk else [])
            self.assertTrue(all(len(c.args[0]) == 1 for c in conditioning.call_args_list))
            torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-5)

    def test_device_hits_skip_decode_and_upload_and_preserve_alpha_and_batch_order(self):
        with TemporaryDirectory() as tmp:
            cameras = []
            for i, channels in enumerate((3, 3, 4)):
                path = Path(tmp) / f"{i}.png"
                pixels = np.arange(16 * 16 * channels, dtype=np.uint8).reshape(16, 16, channels) + i
                Image.fromarray(pixels).save(path)
                cameras.append(SimpleNamespace(image_path=path, meta_only=True, is_true_image=i == 0,
                                               resolution=(16, 16), image_width=16, image_height=16))
            data = SharedCameraDataset(cameras, True, None, None, cache_activate=False, rgb_cache_mib=1)
            expected = [data[i] for i in range(3)]
            cache = data.device_cache = DeviceImageCache("cpu")
            cache.resize(16 * 16 * (3 + 3 + 4 * 4))
            batches = iter(torch.utils.data.DataLoader(data, batch_size=3, collate_fn=list, sampler=[0, 1, 2, 2, 1, 0]))
            first = next(batches)
            with (patch.object(data, "load_image", side_effect=AssertionError("CPU cache accessed on hit")),
                  patch.object(torch.Tensor, "to", side_effect=AssertionError("unexpected upload"))):
                second = next(batches)
            for batch, order in ((first, (0, 1, 2)), (second, (2, 1, 0))):
                for (image, view, mask), i in zip(batch, order):
                    self.assertIs(view, cameras[i])
                    torch.testing.assert_close((image, mask), (expected[i][0], expected[i][2]), rtol=0, atol=0)
            self.assertEqual((cache.hits, cache.misses, cache.used), (3, 3, cache.limit))
            self.assertFalse(data.rgb_cache)
            cache.resize(16 * 16 * 3)
            self.assertEqual(cache.used, cache.limit)
            data[1]
            self.assertEqual(cache.used, cache.limit)
            self.assertEqual(len(data.rgb_cache), 1)
            cache.resize(0)
            self.assertFalse(cache.entries)
            torch.testing.assert_close(data[0][0], expected[0][0], rtol=0, atol=0)
            with patch.object(Image, "open", side_effect=AssertionError("host fallback missed")):
                torch.testing.assert_close(data[1][0], expected[1][0], rtol=0, atol=0)

    def test_full_cloud_has_a_cache_and_memory_pressure_evicts_before_recomputation(self):
        gib = 1024**3
        cache = DeviceImageCache("cpu")
        fields = [SimpleNamespace(chunk_size=0) for _ in range(2)]
        model = SimpleNamespace(get_xyz=range(600_000), _distortion_list=fields)
        with (patch.object(torch.cuda, "mem_get_info", side_effect=[(18 * gib, 24 * gib), (9 * gib, 24 * gib),
                                                                  (6 * gib, 24 * gib), (18 * gib, 24 * gib)]),
              patch.object(torch.cuda, "memory_reserved", return_value=3 * gib),
              patch.object(torch.cuda, "memory_allocated", return_value=2 * gib)):
            for chunk, limit in ((0, 2304 * 1024**2), (262144, 0), (131072, 0), (0, 2304 * 1024**2)):
                adjust_training_memory(model, cache)
                self.assertEqual(cache.limit, limit)
                self.assertTrue(all(f.chunk_size == chunk for f in fields))
        self.assertEqual(training_memory_plan(1_200_000, 13 * gib), (131072, 0))
        chunk, reduced = training_memory_plan(600_000, 12 * gib)
        self.assertEqual(chunk, 0)
        self.assertTrue(0 < reduced < cache.limit)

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
