"""Exercise the autograd binding independently of scene loading and the KNN extension."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import torch
from torch.utils.cpp_extension import CUDA_HOME


def binding():
    path = Path(__file__).resolve().parents[1] / "gaussian_renderer" / "diff_gaussian_rasterization.py"
    spec = spec_from_file_location("rasterizer", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render(module, device, camera_grads, *, rgb_only=False, auxiliary_loss=False, force_sh_3d=False,
           screen_grad=True):
    def tensor(values):
        return torch.tensor(values, device=device, dtype=torch.float32)

    settings = module.GaussianRasterizationSettings(
        image_height=23, image_width=35, bg=tensor([.15, .27, .4]), scale_modifier=1.,
        sh_degree=1, sh_degree_t=0, timestamp=.3, time_duration=1., rot_4d=True,
        gaussian_dim=4, force_sh_3d=force_sh_3d, prefiltered=False, debug=False, rgb_only=rgb_only)
    cameras = [tensor(.8), tensor(.7), torch.eye(4, device=device), torch.eye(4, device=device),
               tensor([.01, -.03, .02])]
    if rgb_only and not any(camera_grads[:2]):
        cameras[:2] = [value.cpu() for value in cameras[:2]]
    for value, active in zip(cameras, camera_grads, strict=True):
        value.requires_grad_(active)
    # Two overlapping splats, one near-plane rejection, one temporal rejection.
    xyz = tensor([[.13, .18, 1.2], [.09, .14, 1.], [.1, .1, .1], [.1, .1, 1.]])
    inputs = dict(means3D=xyz, means2D=xyz.new_zeros(()).expand_as(xyz), opacities=tensor([[.6], [.8], [.7], [.5]]),
                  shs=torch.linspace(-.2, .3, 48, device=device).reshape(4, 4, 3),
                  ts=tensor([[.2], [.4], [.3], [5.]]), scales=tensor([[.14, .12, .2]] * 4),
                  scales_t=tensor([[.25]] * 4), rotations=tensor([[1., 0., 0., 0.]] * 4),
                  rotations_r=tensor([[1., 0., 0., 0.]] * 4))
    for value in inputs.values():
        value.requires_grad_(True)
    inputs["means2D"].requires_grad_(screen_grad)
    flow = None if rgb_only else tensor([[.4, -.2]] * 4).requires_grad_()
    color, radii, depth, alpha, motion, cov = module.GaussianRasterizer(settings)(*cameras, **inputs, flow_2d=flow)
    loss = color.square().mean()
    if auxiliary_loss:
        loss = loss + depth.sum() + alpha.sum() + motion.sum()
    loss.backward()
    return (color.detach(), radii, [v.grad for v in cameras], {k: v.grad for k, v in inputs.items()},
            (depth, alpha, motion, cov), flow.grad if flow is not None else None)


class RasterizerTests(unittest.TestCase):
    def test_binding_passes_only_requested_outputs_and_camera_gradients(self):
        native = Mock()
        with patch("torch.utils.cpp_extension.load", return_value=native):
            module = binding()
        empty = torch.empty(0)

        def forward(bg, means, colors, flow, *args):
            self.assertEqual(flow.numel(), 0 if args[-1] else 8)
            return (2, torch.ones(3, 23, 35), torch.ones(2, 23, 35), torch.ones(1, 23, 35),
                    torch.zeros(1, 23, 35), torch.ones(4, dtype=torch.int32), empty, empty, empty,
                    torch.ones(4, 6), means)

        def backward(*args):
            rgb_only, needs = args[-2:]
            self.assertEqual(needs, flags)
            for grad in args[19:22]:
                if rgb_only:
                    self.assertEqual(grad.numel(), 0)
                else:
                    torch.testing.assert_close(grad, torch.ones_like(grad))
            camera = [torch.ones_like(args[i]) if active else empty
                      for i, active in zip((16, 17, 14, 15, 25), needs, strict=True)]
            return (*camera, *(torch.ones_like(args[i]) for i in (1, 4, 6, 1, 13, 22, 5, 7, 8, 9, 10, 11)))

        native.rasterize_gaussians.side_effect = forward
        native.rasterize_gaussians_backward.side_effect = backward
        for flags in ((False,) * 5, (False, True, True, False, True), (True,) * 5):
            for rgb_only in (False, True):
                with self.subTest(flags=flags, rgb_only=rgb_only):
                    screen_grad = not rgb_only or any(flags)
                    _, _, cameras, grads, aux, flow = render(
                        module, "cpu", flags, rgb_only=rgb_only, auxiliary_loss=not rgb_only, screen_grad=screen_grad)
                    self.assertEqual(tuple(g is not None for g in cameras), flags)
                    self.assertTrue(all((value is None) == rgb_only for value in (*aux, flow)))
                    if not screen_grad:
                        self.assertIsNone(grads.pop("means2D"))
                    self.assertTrue(all(torch.equal(g, torch.ones_like(g)) for g in grads.values()))

    @unittest.skipUnless(torch.cuda.is_available() and CUDA_HOME, "requires CUDA and nvcc")
    def test_cuda_rgb_matches_full_and_preserves_auxiliary_losses(self):
        module = binding()
        for sh3d in (False, True):
            full = render(module, "cuda", (True,) * 5, force_sh_3d=sh3d)
            self.assertEqual((full[1] > 0).tolist(), [True, True, False, False])
            for grad in full[2]:
                self.assertGreater(grad.abs().sum().item(), 0)
            for flags in ((True,) * 5, (False, False, True, True, True), (False,) * 5):
                color, radii, cameras, grads, aux, _ = render(
                    module, "cuda", flags, rgb_only=True, force_sh_3d=sh3d, screen_grad=any(flags))
                torch.testing.assert_close((color, radii), full[:2], rtol=0, atol=0)
                self.assertEqual(aux, (None,) * 4)
                expected_grads = full[3] if any(flags) else dict(full[3], means2D=None)
                torch.testing.assert_close(grads, expected_grads, rtol=1e-4, atol=1e-6)
                expected = [g if active else None for g, active in zip(full[2], flags, strict=True)]
                torch.testing.assert_close(cameras, expected, rtol=1e-4, atol=1e-6)
        _, _, _, grads, (depth, alpha, motion, _), flow = render(module, "cuda", (False,) * 5, auxiliary_loss=True)
        self.assertGreater(depth.max().item(), 0)
        self.assertGreater(alpha.max().item(), 0)
        torch.testing.assert_close(motion[0], .4 * alpha[0], rtol=1e-5, atol=1e-6)
        self.assertGreater(flow.abs().sum().item(), 0)
        self.assertGreater(grads["means2D"][:, 2].sum().item(), 0)
