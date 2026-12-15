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
from utils.data_utils import SharedCameraDataset


class TrainingTests(unittest.TestCase):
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
