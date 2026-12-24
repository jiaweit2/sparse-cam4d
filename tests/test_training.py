"""CPU checks for the video loader and the trainer's optional densification work."""
from argparse import ArgumentParser
from contextlib import nullcontext
from copy import copy
from functools import partial
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, current_thread, main_thread
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, PropertyMock, patch

import lpips
import numpy as np
from PIL import Image
import torch

from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams
from utils import data_utils
from utils.data_utils import DeviceImageCache, SharedCameraDataset, storage_bytes, training_batches
from utils.loss_utils import (PerceptualLoss, artifixer_losses, enhanced_texture_loss, generated_rgb_losses, l1_loss,
                              queue_second_target, ssim, wan_texture_loss)
from utils.video_options import appearance_path
from utils.video_training import (TrainingPhase, adjust_training_memory, pending_adam_bytes, restore_video_optimizer,
                                  retire_video_state, training_memory_plan, training_phase)


class TrainingTests(unittest.TestCase):
    def test_artifixer_pairs_every_supported_instant_even_for_one_pixel(self):
        times = np.repeat(np.arange(3), 7)
        ids = np.tile(np.arange(7), 3)
        pseudo = ids >= 4
        coverage = np.where(pseudo, 0., 1.)
        coverage[[4, 12, 20]] = 1 / (512 * 288)

        def sampler():
            return data_utils.EpochAwareStratifiedSampler(
                times, pseudo, times, ids, coverage=coverage, all_supported=True)

        paired = sampler()
        for epoch in (0, 5):
            paired.set_epoch(epoch)
            order = np.array(list(paired))
            self.assertTrue(pseudo[order[1]])
            np.testing.assert_array_equal(np.sort(order[::2]), np.flatnonzero(~pseudo))
            np.testing.assert_array_equal(np.sort(order[pseudo[order]]), [4, 12, 20])
            np.testing.assert_array_equal(times[order[::2]], times[order[1::2]])
            paired.set_epoch(epoch, 6)
            self.assertEqual(list(paired), order[6:].tolist())
        ids[4] = 0
        with self.assertRaisesRegex(ValueError, "distinct"):
            sampler()
        ids[4] = 4
        coverage[4] = 0
        with self.assertRaisesRegex(ValueError, "every camera gap"):
            sampler()
        coverage[pseudo] = 0
        with self.assertRaisesRegex(ValueError, "nonempty"):
            sampler()

    def test_sparse_artifixer_gradients_use_only_supported_rgb_and_opacity_weighted_z(self):
        mask = torch.zeros(1, 288, 512)
        mask[0, 8, 9] = 1
        z = 2 * mask[0]
        image = torch.zeros(3, *z.shape, requires_grad=True)
        target = torch.ones_like(image)
        alpha = torch.full_like(mask, .25)
        depth = torch.full_like(mask, .5, requires_grad=True)
        _, aligned = artifixer_losses(image, target, mask, depth, alpha, z)
        self.assertEqual(aligned.item(), 0.)  # Native depth is premultiplied by opacity.
        rgb, geometry = artifixer_losses(image, target, mask, depth, alpha, z * 2)
        (rgb + geometry).backward()
        for grad in (image.grad, depth.grad):
            torch.testing.assert_close(grad < 0, mask.bool().expand_as(grad))
            self.assertTrue((grad[~mask.bool().expand_as(grad)] == 0).all())

    def test_coverage_sampler_allocates_by_area_preserves_time_and_replays_offsets(self):
        with TemporaryDirectory() as tmp:
            cameras = []
            for t in range(12):
                for i, columns in enumerate((8, 8, 8, 8, 2, 0)):
                    path = Path(tmp) / f"{t}_{i}.png"
                    cameras.append(SimpleNamespace(image_path=path, meta_only=True, is_true_image=i < 3,
                                                   resolution=(8, 4), camera_id=i, timestamp=t))
                    if i >= 3:
                        rgba = np.full((4, 8, 4), 255, dtype=np.uint8)
                        rgba[:, columns:, 3] = 0
                        Image.fromarray(rgba).save(path)
            dataset = SharedCameraDataset(cameras, False, None, None, cache_activate=False, consensus=True)
            coverage = [data_utils.reliable_area(dataset, view) for view in cameras]
            self.assertEqual(coverage[:6], [1, 1, 1, 1, .25, 0])
            Image.new("RGBA", (8, 4), (55, 0, 0, 127)).save(path)
            with self.assertRaisesRegex(ValueError, "binary supervision"):
                data_utils.reliable_area(dataset, cameras[-1])

        def sampler(area):
            return data_utils.EpochAwareStratifiedSampler(
                dataset, [not c.is_true_image for c in cameras], [c.timestamp for c in cameras],
                [c.camera_id for c in cameras], coverage=area)

        weighted = sampler(coverage)
        counts = np.zeros(6, dtype=int)
        for epoch in range(60):
            weighted.set_epoch(epoch)
            order = list(weighted)
            self.assertEqual(len(order), 72)
            self.assertEqual(sum(i % 6 >= 3 for i in order), 15)
            self.assertEqual({cameras[i].timestamp for i in order if cameras[i].is_true_image}, set(range(12)))
            for a, b in zip(order[::2], order[1::2]):
                self.assertTrue(cameras[a].is_true_image)
                if not cameras[b].is_true_image:
                    self.assertEqual(cameras[a].timestamp, cameras[b].timestamp)
            counts += np.bincount(np.array(order) % 6, minlength=6)
            resumed = sampler(coverage)
            resumed.set_epoch(epoch, 26)
            self.assertEqual(list(resumed), order[26:])
        self.assertEqual(counts[5], 0)
        self.assertGreater(counts[3], 3 * counts[4])
        self.assertGreater(counts[4], 0)
        for area, expected in ((None, 36), ([1.] * 72, 36), ([1., 1., 1., 0., 0., 0.] * 12, 0)):
            draws = list(sampler(area))
            self.assertEqual(len(draws), 72)
            self.assertEqual(sum(i % 6 >= 3 for i in draws), expected)

    def test_dense_arc_keeps_one_simultaneous_real_anchor_and_replays_sparse_epochs(self):
        times = np.repeat(np.arange(114), 28)
        views = np.tile(np.arange(28), 114)
        pseudo = views >= 4
        for fraction in (1., .45, .0001, 0.):
            sampler = data_utils.EpochAwareStratifiedSampler(
                times, pseudo, times, views, coverage=np.where(pseudo, fraction, 1.))
            sampler.set_epoch(7)
            order = np.array(list(sampler))
            self.assertEqual(len(order), 3192)
            self.assertLess(abs(pseudo[order].sum() - 1596 * fraction), 1)
            self.assertFalse(pseudo[order[::2]].any())
            self.assertEqual(len(set(times[order[~pseudo[order]]])), 114)
            virtual = order[1::2][pseudo[order[1::2]]]
            anchors = order[::2][pseudo[order[1::2]]]
            np.testing.assert_array_equal(times[virtual], times[anchors])
            sampler.set_epoch(7, 148)
            np.testing.assert_array_equal(list(sampler), order[148:])

    def test_enhanced_confidence_never_counts_as_coverage_or_legacy_opacity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "diffusion/view.png"
            path.parent.mkdir()
            confidence = appearance_path(path)
            confidence.parent.mkdir()
            rgba = Image.new("RGBA", (4, 1), (71, 95, 122, 0))
            rgba.putpixel((0, 0), (45, 67, 89, 255))
            rgba.save(path)
            channels = Image.new("LA", rgba.size)
            channels.putpixel((1, 0), (186, 0))
            channels.putpixel((2, 0), (0, 105))
            channels.save(confidence)
            view = SimpleNamespace(image_path=path, meta_only=True, is_true_image=False, resolution=rgba.size)
            data = SharedCameraDataset([view], False, None, None, cache_activate=False, consensus=True,
                                       wan_appearance=True, wan_enhanced=True)
            self.assertEqual(data_utils.reliable_area(data, view), .25)
            cache = DeviceImageCache("cpu", [view], consensus=True, wan_appearance=True, wan_enhanced=True)
            cache.resize(cache.demand)
            for _, _, masks in (data[0], cache.sample(data, view), cache.sample(data, view)):
                torch.testing.assert_close(masks[:, 0], torch.diag(torch.tensor([255, 186, 105, 0]))[:3] / 255.)
            legacy = SharedCameraDataset([view], False, None, None, cache_activate=False, consensus=True,
                                         wan_appearance=True)
            with self.assertRaisesRegex(ValueError, "Invalid appearance mask"):
                legacy[0]
            for x, invalid in ((0, (0, 32)), (1, (55, 65))):
                bad = channels.copy()
                bad.putpixel((x, 0), invalid)
                bad.save(confidence)
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    data[0]
            Image.new("L", rgba.size).save(confidence)
            with self.assertRaisesRegex(ValueError, "Invalid appearance mask"):
                data[0]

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
            cache = data.device_cache = DeviceImageCache("cpu", cameras)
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
            self.assertEqual((cache.hits["RGB"], cache.misses["RGB"], cache.used), (3, 3, cache.limit))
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

    def test_prefetch_stages_only_next_misses_and_surfaces_errors_on_consumption(self):
        with TemporaryDirectory() as tmp:
            views = [SimpleNamespace(image_path=Path(tmp) / f"{i}.png", meta_only=True, is_true_image=i % 2 == 0,
                                     resolution=(16, 16), image_width=16, image_height=16) for i in range(5)]
            for i, v in enumerate(views[:-1]):
                Image.new("RGBA" if i == 3 else "RGB", v.resolution, (i, 1, 2, 127) if i == 3 else (i, 1, 2)).save(v.image_path)
            data = SharedCameraDataset(views, False, None, None, cache_activate=False, rgb_cache_mib=1)
            expected = [data[i] for i in range(4)]
            cache = data.device_cache = DeviceImageCache("cpu", views)
            cache.resize(3 * 16 * 16)
            loader = torch.utils.data.DataLoader(data, batch_size=2, collate_fn=list, sampler=[0, 1, 0, 3, 1, 2, 4, 4])
            started, release = Event(), Event()
            workers = []
            decode, upload = data.decode_image, cache._upload

            def read(view, compact):
                workers.append(current_thread())
                self.assertIsNot(current_thread(), main_thread())
                if view is views[3]:
                    started.set()
                    self.assertTrue(release.wait(5))
                return decode(view, compact)

            def transfer(image):
                self.assertIs(current_thread(), main_thread())
                return upload(image)

            with (patch.object(data, "decode_image", side_effect=read) as reads,
                  patch.object(cache, "_upload", side_effect=transfer),
                  training_batches(loader, None, 0, 0, 3, True) as batches):
                first = next(batches)
                self.assertTrue(started.wait(5))
                self.assertEqual(reads.call_count, 1)
                self.assertEqual(len(cache.entries), 1)
                release.set()
                samples = first + next(batches) + next(batches)
                self.assertEqual(reads.call_count, 1)  # No read beyond step 3.
                for (rgb, view, alpha), i in zip(samples, [0, 1, 0, 3, 1, 2], strict=True):
                    self.assertIs(view, views[i])
                    torch.testing.assert_close((rgb, alpha), (expected[i][0], expected[i][2]), rtol=0, atol=0)
            self.assertTrue(all(not worker.is_alive() for worker in workers))
            with training_batches(loader, None, 0, 0, 4, True) as batches:
                for _ in range(3):
                    next(batches)
                with self.assertRaisesRegex(FileNotFoundError, "4.png"):
                    next(batches)

    def test_copy_stream_stages_before_consumption_and_waits_only_for_misses(self):
        stream, current = Mock(device=torch.device("cpu")), Mock()
        with (patch.object(torch.cuda, "Stream", return_value=stream),
              patch.object(torch.cuda, "current_stream", return_value=current),
              patch.object(torch.cuda, "stream", return_value=nullcontext()),
              patch.object(torch.Tensor, "pin_memory", lambda t: t.clone()),
              patch.object(torch.Tensor, "record_stream") as lifetime):
            self.check_uploads("cpu")
        self.assertEqual(stream.record_event.call_count, 2)
        self.assertEqual(current.wait_event.call_count, 2)
        self.assertEqual(lifetime.call_count, 3)  # Compact RGB, composited RGB, and alpha.
        stream.synchronize.assert_called_once()

    @unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA copy stream")
    def test_cuda_next_batch_uploads(self):
        self.check_uploads("cuda")

    def check_uploads(self, device):
        ready = Event()
        upload = data_utils._read_ahead

        def observe(*args):
            self.assertIsNot(current_thread(), main_thread())
            staged = upload(*args)
            self.assertIsNotNone(staged.ready)
            if device == "cuda":
                self.assertNotEqual(args[3], torch.cuda.default_stream())
                staged.ready.synchronize()  # Make the second submission deterministic even on a busy GPU.
            ready.set()
            return staged

        with TemporaryDirectory() as tmp:
            views = [SimpleNamespace(image_path=Path(tmp) / f"{i}.png", meta_only=True, is_true_image=i == 0,
                                     resolution=(64, 32), image_width=64, image_height=32) for i in range(3)]
            for i, view in enumerate(views):
                mode, color = ("RGBA", (12, 24, 48, 127)) if i == 2 else ("RGB", (30 * i, 42, 60))
                Image.new(mode, view.resolution, color).save(view.image_path)
            data = SharedCameraDataset(views, False, None, None, cache_activate=False, rgb_cache_mib=1)
            expected = [data[i] for i in range(3)]  # Start with host hits as well as an RGBA miss.
            cache = data.device_cache = DeviceImageCache(device, views, prefetch=True)
            cache.resize(1024**2)
            cache.transfer_budget = 1024**2
            loader = torch.utils.data.DataLoader(data, batch_size=2, collate_fn=list, sampler=[0, 0, 0, 1, 1, 2])
            with (patch.object(data_utils, "_read_ahead", observe),
                  training_batches(loader, None, 0, 0, 3, True) as batches,
                  patch.object(cache, "_upload", wraps=cache._upload) as immediate):
                first = next(batches)
                self.assertTrue(ready.wait(5), "Next-batch H2D was delayed until consumption")
                ready.clear()
                second = next(batches)
                self.assertEqual(len(cache.entries), 2)
                self.assertFalse(data.rgb_cache)
                self.assertTrue(ready.wait(5))
                # Evict a hit between scheduling and consumption. The staged miss must
                # still be delivered, but not admitted under the obsolete budget.
                cache.resize(0)
                third = next(batches)
                self.assertEqual(immediate.call_count, 2)
                self.assertEqual(cache.hits["staged"], 2)
                self.assertEqual(cache.used, 0)
                for item, i in zip(first + second + third, (0, 0, 0, 1, 1, 2), strict=True):
                    self.assertIs(item[1], views[i])
                    torch.testing.assert_close((item[0].cpu(), item[2].cpu()), (expected[i][0], expected[i][2]))

    def test_transfer_oom_keeps_decoded_result_and_disables_speculation(self):
        with TemporaryDirectory() as tmp:
            view = SimpleNamespace(image_path=Path(tmp) / "input.png", resolution=(8, 8), meta_only=True,
                                   is_true_image=True)
            Image.new("RGB", view.resolution, (0, 255, 0)).save(view.image_path)
            data = SharedCameraDataset([view], False, None, None, cache_activate=False)
            cache = data.device_cache = DeviceImageCache("cpu", [view])
            cache.transfer_budget = 1024
            loader = torch.utils.data.DataLoader(data, batch_size=1, collate_fn=list, sampler=[0, 0, 0])
            with (patch.object(torch.cuda, "Stream", return_value=Mock()),
                  patch.object(torch.cuda, "stream", return_value=nullcontext()),
                  patch.object(torch.Tensor, "pin_memory", side_effect=torch.cuda.OutOfMemoryError("busy")) as pin,
                  patch.object(data, "decode_image", wraps=data.decode_image) as decode,
                  training_batches(loader, None, 0, 0, 3, True) as batches):
                first, second, third = batches
                self.assertEqual(decode.call_count, 3)
                self.assertEqual(cache.transfer_budget, 0)
                pin.assert_called_once()
                torch.testing.assert_close(first[0][0], second[0][0])
                torch.testing.assert_close(second[0][0], third[0][0])

    def test_transfer_limits_and_unexpected_errors(self):
        cache = DeviceImageCache("cpu", [])
        stream = cache.copy_stream = Mock()
        cache.transfer_budget = 1024
        stream.query.return_value = False
        self.assertIsNone(cache.staging_stream())
        stream.query.return_value = True
        host = torch.zeros(3, 32, 32, dtype=torch.uint8)
        with (patch.object(torch.cuda, "stream", return_value=nullcontext()),
              patch.object(torch.Tensor, "pin_memory", side_effect=RuntimeError("bad transfer")) as pin):
            staged = data_utils._read_ahead(None, None, host, cache.staging_stream(), cache.transfer_budget)
            self.assertIs(staged.host[0], host)
            self.assertIsNone(staged.ready)
            pin.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "bad transfer"):
                data_utils._read_ahead(None, None, host, cache.staging_stream(), host.nbytes)

    def test_second_view_waits_once_and_reuses_uncached_or_resident_targets(self):
        stream, current = Mock(), Mock()
        with (patch.object(torch.cuda, "Stream", return_value=stream),
              patch.object(torch.cuda, "current_stream", return_value=current),
              patch.object(torch.cuda, "stream", return_value=nullcontext()),
              patch.object(torch.Tensor, "record_stream") as record):
            self.check_second_view("cpu")
        self.assertEqual(stream.wait_stream.call_count, 2)
        stream.wait_stream.assert_called_with(current)
        self.assertEqual(current.wait_event.call_count, 2)
        current.wait_event.assert_called_with(stream.record_event.return_value)
        self.assertEqual(record.call_count, 2 + 2 + 5)  # Two inputs and all SSIM/AlexNet outputs.

    @unittest.skipUnless(torch.cuda.is_available(), "requires real CUDA streams")
    def test_second_view_cuda(self):
        self.check_second_view("cuda")

    def test_second_view_skips_duplicates_and_reverts_to_serial_after_allocation_failure(self):
        views = [SimpleNamespace(image_path=i, meta_only=True, is_true_image=True, resolution=(19, 15))
                 for i in range(2)]
        cache = DeviceImageCache("cpu", views, ssim=True)
        cache.concurrent = cache.overlap = True
        batch = [(torch.rand(3, 15, 19), v, None) for v in views]
        with patch.object(torch.cuda, "Stream", side_effect=torch.cuda.OutOfMemoryError("pressure")) as stream:
            queue_second_target([batch[0], batch[0]], cache, None)
            with patch.object(views[1], "is_true_image", False):
                queue_second_target(batch, cache, None)  # Consensus has no perceptual model.
            stream.assert_not_called()
            queue_second_target(batch, cache, None)
            queue_second_target(batch, cache, None)
            stream.assert_called_once()
        self.assertFalse(cache.concurrent)
        self.assertIsNone(cache.pending)
        pred, target = batch[0][0], batch[1][0]
        torch.testing.assert_close(ssim(pred, target, cache=cache, view=views[1]), ssim(pred, target))

    def check_second_view(self, device):
        model = lpips.LPIPS(net="alex", spatial=True, pnet_rand=True, verbose=False)
        with patch.object(lpips, "LPIPS", return_value=model):
            loss = PerceptualLoss(device=device, spatial=True)
        views = [SimpleNamespace(image_path=i, meta_only=True, is_true_image=not i, resolution=(79, 64))
                 for i in range(2)]
        cache = DeviceImageCache(device, views, ssim=True, lpips=True)
        batch = [(torch.rand(3, 64, 79, device=device), v, None) for v in views]
        for real in (True, False):
            batch.reverse()
            target, view, _ = batch[1]
            pred = torch.rand_like(target, requires_grad=True)
            cache.resize(cache.demand if real else 0)
            cache.overlap = False
            queue_second_target(batch, cache, loss)
            self.assertIsNone(cache.pending)
            cache.overlap = True
            queue_second_target(batch, cache, loss)
            self.assertIsNotNone(cache.pending)
            self.assertFalse(any(t.requires_grad for t in cache.pending[1]))
            self.assertFalse(cache.targets)
            if real:
                reference = ssim(pred, target)
                with patch("utils.loss_utils._ssim_target", side_effect=AssertionError("duplicate target")):
                    actual = ssim(pred, target, cache=cache, view=view)
                queue_second_target(batch, cache, loss)
                self.assertEqual(len(cache.targets), 1)
            else:
                reference = loss(pred[None], target[None]).mean()
                with patch.object(loss, "_features", side_effect=AssertionError("duplicate target")):
                    actual = loss(pred[None], target[None], cache=cache, view=view).mean()
                self.assertEqual(cache.used, 0)
            self.assertIsNone(cache.pending)
            torch.testing.assert_close(actual, reference)
            torch.testing.assert_close(torch.autograd.grad(actual, pred), torch.autograd.grad(reference, pred))

    def test_compiled_lpips_head_matches_values_and_gradients_and_rejects_bad_backward(self):
        model = lpips.LPIPS(net="alex", spatial=True, pnet_rand=True, verbose=False)
        with patch.object(lpips, "LPIPS", return_value=model):
            loss = PerceptualLoss(device="cpu", spatial=True, compile_head=True)
        view = SimpleNamespace(image_path="generated", meta_only=True, is_true_image=False, resolution=(79, 64))
        cache = DeviceImageCache("cpu", [view], lpips=True)
        target, mask = torch.rand(1, 3, 64, 79), torch.rand(1, 64, 79)
        with patch.object(torch, "compile", side_effect=partial(torch.compile, backend="aot_eager")) as compile_fn:
            for limit in (0, cache.demand, cache.demand):
                cache.resize(limit)
                pred = torch.rand_like(target, requires_grad=True)
                expected = loss(pred, target, mask=mask)
                actual = loss(pred, target, mask=mask, cache=cache, view=view)
                self.assertIsNotNone(loss.compiled)
                params = [pred, *model.lins.parameters()]
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(torch.autograd.grad(actual.mean(), params),
                                           torch.autograd.grad(expected.mean(), params))
            compile_fn.assert_called_once()
        loss.compiled = None

        def wrong_backward(*args):
            value = loss._distance(*args)
            return value.detach() + value * 0

        with patch.object(torch, "compile", return_value=wrong_backward):
            actual = loss(pred, target, mask=mask, cache=cache, view=view)
            self.assertFalse(loss.compile_head)
            torch.testing.assert_close(actual, expected)
            self.assertGreater(torch.autograd.grad(actual.mean(), pred)[0].abs().max().item(), 0)

    def test_ssim_hits_skip_two_convolutions_and_evict_before_rgb(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.png"
            Image.fromarray(np.arange(23 * 19 * 3, dtype=np.uint8).reshape(19, 23, 3)).save(path)
            view = SimpleNamespace(image_path=path, meta_only=True, is_true_image=True, resolution=(23, 19))
            data = SharedCameraDataset([view], True, None, None, cache_activate=False, rgb_cache_mib=1)
            cache = data.device_cache = DeviceImageCache("cpu", [view, view], ssim=True)
            cache.resize(cache.demand)
            self.assertEqual(cache.used, 0)
            target, _, _ = data[0]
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
                data[0]
            with patch("utils.loss_utils._ssim_target", side_effect=AssertionError("target would not fit")):
                ssim(image, target, cache=cache, view=view)
            cache.resize(cache.demand)
            oversized = torch.empty(3, 20, 23)[:, :19]
            cache.target("SSIM", view, lambda: (oversized, torch.empty_like(target)))
            self.assertEqual(cache.target_used, 0)
            cache.resize(0)
            self.assertEqual(cache.used, 0)

    def test_generated_losses_skip_only_known_opaque_masks_and_keep_pixel_denominators(self):
        view = SimpleNamespace(image_path="generated", meta_only=True, is_true_image=False, resolution=(19, 17))
        cache = DeviceImageCache("cpu", [view])
        data = SharedCameraDataset([view], False, None, None, rgb_cache_mib=1)
        data.rgb_cache["generated", view.resolution] = torch.randint(0, 255, (17, 19, 3), dtype=torch.uint8).permute(2, 0, 1)
        target, _, opaque = cache.sample(data, view)
        image = torch.rand(3, 17, 19, requires_grad=True)

        def spatial(pred, gt, *, mask, **kwargs):
            distance = (pred - gt).square().mean(dim=1)
            return distance if mask is None else distance * mask

        for mask in (opaque, torch.rand_like(opaque), torch.tensor(0.75).expand_as(opaque)):
            perceptual = Mock(side_effect=spatial)
            expected = (l1_loss(image, target, mask=mask),
                        .2 * spatial(image[None], target[None], mask=mask).sum() / mask.sum())
            actual = generated_rgb_losses(image, target, mask, perceptual, .2, cache, view)
            self.assertIs(perceptual.call_args.kwargs["mask"], None if mask is opaque else mask)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(torch.autograd.grad(sum(actual), image),
                                       torch.autograd.grad(sum(expected), image), rtol=0, atol=0)

    def test_wan_texture_excludes_rejected_neighbors_before_alexnet(self):
        model = lpips.LPIPS(net="alex", spatial=True, pnet_rand=True, verbose=False)
        with patch.object(lpips, "LPIPS", return_value=model):
            perceptual = PerceptualLoss(device="cpu", spatial=True).requires_grad_(False)
        mask = torch.zeros(1, 64, 80)
        mask[:, 16:48, 20:60] = 1
        image = torch.rand(3, 64, 80, requires_grad=True)
        target = torch.rand_like(image)
        results = []
        for fill in (0., 1.):
            prediction = image.detach().clone()
            reference = target.clone()
            prediction[:, mask[0] == 0] = fill
            reference[:, mask[0] == 0] = 1 - fill
            prediction.requires_grad_()
            loss = wan_texture_loss(prediction, reference, mask, perceptual, .002)
            grad, = torch.autograd.grad(loss, prediction)
            self.assertFalse(grad[:, mask[0] == 0].any())
            self.assertTrue(grad[:, mask[0] == 1].any())
            results.append((loss, grad))
        torch.testing.assert_close(*results, atol=0, rtol=0)

    def test_enhanced_appearance_grades_both_kinds_of_texture_without_renormalizing(self):
        masks = torch.zeros(3, 1, 6)
        masks[0, :, 0] = 1.
        masks[1, :, 1:3] = torch.tensor([.25, 1.])
        masks[2, :, 3:5] = torch.tensor([.25, 1.])
        image = torch.full((3, 1, 6), .4, requires_grad=True)
        target = torch.full_like(image, .43)
        scores = []

        def perception(pred, ref, *, mask, normalize):
            self.assertTrue(normalize)
            for tensor in (pred, ref):
                self.assertTrue((tensor[..., [0, 5]] == .5).all())
            scores.append(mask)
            return mask * (pred - ref).abs().mean(1)

        def gradient(weight):
            loss = enhanced_texture_loss(image, target, masks, perception, weight, .8)
            return torch.autograd.grad(loss, image)[0]

        rgb = gradient(0.)
        expected = torch.tensor([.08 + .10 / 6, .0625, .10, .0275, .05, 0.])
        torch.testing.assert_close(-rgb[0, 0] * image.numel() / .8, expected)
        torch.testing.assert_close(scores[0].flatten(), expected * torch.tensor([0, 1, 1, 1, 1, 0]))
        full = gradient(.02)
        self.assertTrue((full[..., 1:5].abs() > rgb[..., 1:5].abs()).all())
        target[..., -1] = 1.
        torch.testing.assert_close(gradient(.02), full, rtol=0, atol=0)
        masks[1:] = 0.
        self.assertFalse(gradient(.02)[..., 1:].any())
        self.assertEqual(len(scores), 3)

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
        expected_grad, = torch.autograd.grad(uncached.mean(), pred)
        loss.requires_grad_(False)
        loss(pred, target, mask=mask).mean().backward()
        torch.testing.assert_close(pred.grad, expected_grad, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in loss.parameters()))
        self.assertEqual(cache.used, 0)
        cache.resize(cache.demand)
        model.net.requires_grad_(True)
        result = loss(pred, target, mask=mask, cache=cache, view=view)
        self.assertTrue(torch.isfinite(torch.autograd.grad(result.mean(), next(model.net.parameters()))[0]).all())
        self.assertFalse(cache.targets)

    def test_memory_plan_uses_scene_demand_reusable_blocks_and_observed_peaks(self):
        gib = 1024**3
        phase = TrainingPhase(True, True, True)
        views = [SimpleNamespace(image_path=i, resolution=(832, 480), meta_only=True, is_true_image=i % 9 < 5)
                 for i in range(9 * 114)]
        cache = DeviceImageCache("cpu", views, ssim=True, lpips=True)
        self.assertLess(cache.rgb_demand, 2304 * 1024**2)
        self.assertGreater(cache.demand, 10 * gib)
        fields = [SimpleNamespace(chunk_size=0) for _ in range(2)]
        model = SimpleNamespace(get_xyz=range(600_000), _distortion_list=fields, optimizer=SimpleNamespace(param_groups=[]))
        stats = {"active_bytes.all.current": 3 * gib, "allocated_bytes.all.current": 2 * gib,
                 "reserved_bytes.all.current": 5 * gib, "inactive_split_bytes.all.current": gib,
                 "active_bytes.all.peak": 7 * gib, "allocated_bytes.all.peak": 6 * gib}
        with (patch.object(torch.cuda, "mem_get_info", return_value=(18 * gib, 24 * gib)) as free,
              patch.object(torch.cuda, "memory_stats", return_value=stats) as memory,
              patch.object(torch.cuda, "reset_peak_memory_stats")):
            adjust_training_memory(model, cache, phase, warmup=True)
            self.assertEqual(cache.limit, cache.rgb_demand)
            adjust_training_memory(model, cache, phase)
            # Only 1 GiB of the 5 GiB reservation is idle and releasable.
            self.assertEqual(cache.limit, training_memory_plan(600_000, 19 * gib, cache.demand)[1])
            self.assertGreater(cache.limit, 6 * gib)
            self.assertTrue(all(f.chunk_size == 0 for f in fields))
            # Filling 4 GiB of the cache takes 4 GiB from the driver, not from training headroom.
            resident = copy(cache)
            resident.used, resident.resize = 4 * gib, Mock()
            free.return_value = (14 * gib, 24 * gib)
            memory.return_value = {k: v + 4 * gib if not k.startswith("inactive_split") else v
                                   for k, v in stats.items()}
            adjust_training_memory(model, resident, phase)
            resident.resize.assert_called_once_with(cache.limit)
            free.return_value = (18 * gib, 24 * gib)
            memory.return_value = stats
            cache.concurrent = True
            adjust_training_memory(model, cache, phase)
            self.assertTrue(cache.overlap)
            self.assertEqual(cache.limit, training_memory_plan(600_000, 18 * gib, cache.demand)[1])
            free.return_value = (10 * gib, 24 * gib)
            adjust_training_memory(model, cache, phase)
            self.assertFalse(cache.overlap)
            self.assertTrue(all(f.chunk_size == 0 for f in fields))
            free.return_value = (18 * gib, 24 * gib)
            cache.concurrent = False
            stats["active_bytes.all.peak"] = 14 * gib
            adjust_training_memory(model, cache, phase)
            spike_limit = cache.limit
            self.assertLess(spike_limit, 5 * gib)
            stats["active_bytes.all.peak"] = 7 * gib
            adjust_training_memory(model, cache, phase)
            self.assertGreater(cache.limit, spike_limit)
            self.assertLess(cache.limit, training_memory_plan(600_000, 19 * gib, cache.demand)[1])
            cache.prefetch = True
            for available, chunk in ((8, 262144), (4, 131072)):
                free.return_value = available * gib, 24 * gib
                adjust_training_memory(model, cache, phase)
                self.assertEqual(cache.limit, 0)
                self.assertEqual(cache.transfer_budget, 0)
                self.assertTrue(all(f.chunk_size == chunk for f in fields))
            free.return_value = (19 * gib, 24 * gib)
            stats["active_bytes.all.peak"] = stats["allocated_bytes.all.peak"] = 4 * gib
            model.get_xyz = range(100_000)
            for _ in range(5):
                adjust_training_memory(model, cache, TrainingPhase(False, False, False))
            self.assertGreater(cache.transfer_budget, 0)
            self.assertTrue(all(f.chunk_size == 0 for f in fields))
            self.assertEqual(cache.limit, cache.demand)
        chunk, limit = training_memory_plan(1_200_000, 13 * gib, cache.demand)
        self.assertGreater(chunk, 0)
        self.assertEqual(limit, 0)
        large = DeviceImageCache("cpu", [SimpleNamespace(image_path=i, meta_only=True, is_true_image=i % 9 < 5,
                                                         resolution=(1280, 720)) for i in range(9 * 210)],
                                 ssim=True, lpips=True)
        self.assertGreater(large.rgb_demand, 2304 * 1024**2)
        chunk, limit = training_memory_plan(600_000, 19 * gib, large.demand)
        self.assertEqual(chunk, 0)
        self.assertLess(large.rgb_demand, limit)
        self.assertLess(limit, large.demand)

    def test_training_phases_preserve_full_cloud_and_release_growth_reserve(self):
        opt = SimpleNamespace(lambda_pose=1, cam_optim_from_iter=1000, cam_optim_until_iter=7000,
                              densify_until_iter=15000, densify_until_num_points=600000)
        hyper = SimpleNamespace(distortion_optim_from_iter=1000, train_distortion=True)
        points, available, demand = 540_000, 19 * 1024**3, 64 * 1024**3

        def plan(step, count=points, **kwargs):
            phase = training_phase(step, count, opt, hyper)
            chunk, limit = training_memory_plan(count, available, demand, phase=phase, **kwargs)
            self.assertEqual(chunk, 0)
            return limit

        self.assertGreater(plan(1), plan(1001))
        self.assertEqual(plan(1001), plan(7000))
        self.assertGreater(plan(7001), plan(7000))
        self.assertLess(plan(7001, growth=300_000), plan(7001))
        self.assertGreater(plan(15000), plan(14999))
        self.assertEqual(plan(15000), plan(30000))
        self.assertEqual(plan(7001, 600_000), plan(7001, 599_999))
        self.assertLess(plan(7001, 635_781), plan(15000, 635_781))
        self.assertLess(plan(30000, peak_workspace=10 * 1024**3), plan(30000))
        # Small recoveries in free memory should not keep toggling recomputation.
        steady = training_phase(30000, points, opt, hyper)
        edge = points * 8192 + (768 + 64) * 1024**2
        self.assertEqual(training_memory_plan(points, edge, demand, phase=steady), (0, 0))
        self.assertGreater(training_memory_plan(points, edge, demand, phase=steady, chunked=True)[0], 0)

    def test_retire_only_permanently_frozen_groups_and_resume_without_promoting_them(self):
        self.check_retirement("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA optimizer")
    def test_retired_cuda_adam(self):
        self.check_retirement("cuda")

    def check_retirement(self, device):
        names = ("xyz", "cam_rotation", "cam_translation", "grid_0", "deformation_0")
        opt = SimpleNamespace(cam_optim_until_iter=7000, densify_until_iter=15000, densify_until_num_points=600000)
        params = [torch.nn.Parameter(torch.ones(4, device=device)) for _ in names]

        def optimizer():
            return torch.optim.Adam([{"params": [p], "name": n} for p, n in zip(params, names)], lr=0.01)

        adam = optimizer()
        self.assertEqual(pending_adam_bytes(adam, TrainingPhase(False, False, True)), 2 * params[0].nbytes)
        self.assertEqual(pending_adam_bytes(adam, TrainingPhase(True, True, True)), 2 * sum(p.nbytes for p in params))
        sum(p.sum() for p in params).backward()
        adam.step()
        self.assertEqual(pending_adam_bytes(adam, TrainingPhase(True, True, True)), 0)
        statistics = ("max_radii2D", "xyz_gradient_accum", "t_gradient_accum", "denom")
        original = {key: torch.arange(4, device=device) for key in statistics}
        opt.densify_until_num_points = len(params[0])
        model = SimpleNamespace(optimizer=adam, get_xyz=params[0], **original)
        initial = [adam.state[p]["exp_avg"] for p in params]
        for step, retired in ((100, ()), (7000, ()), (7001, (1, 2)), (15000, (1, 2, 3, 4))):
            if device == "cpu":
                with (patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True),
                      patch.object(torch.Tensor, "cpu", lambda t: t.detach().clone())):
                    retire_video_state(model, step, opt)
            else:
                retire_video_state(model, step, opt)
            for i, p in enumerate(params):
                state = adam.state[p]["exp_avg"]
                self.assertEqual(state is not initial[i], i in retired)
                self.assertEqual(p.grad is None, i in retired)
                self.assertEqual(p.device.type, device)
                self.assertEqual(state.device.type, "cpu" if i in retired else device)
                torch.testing.assert_close(state.cpu(), initial[i].cpu())
            for name in statistics:
                self.assertEqual(getattr(model, name) is not original[name], step >= 15000)
                torch.testing.assert_close(getattr(model, name).cpu(), original[name].cpu())
        saved = adam.state_dict()
        restored = optimizer()
        with patch.object(restored, "load_state_dict", wraps=restored.load_state_dict) as load:
            restore_video_optimizer(restored, saved, 15001, opt)
        self.assertEqual(list(load.call_args.args[0]["state"]), [0])
        torch.testing.assert_close(restored.state_dict()["state"], saved["state"])
        self.assertEqual(restored.state_dict()["param_groups"], saved["param_groups"])
        before = [p.detach().clone() for p in params]
        restored.step()
        self.assertFalse(torch.equal(before[0], params[0]))
        torch.testing.assert_close(before[1:], params[1:])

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
                        self.assertFalse(kwargs["rgb_only"])
                        self.assertTrue(kwargs["screen_grad"])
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
