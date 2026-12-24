"""Local ArtiFixer contracts; no downloads, CUDA, recording or production training required."""
from contextlib import nullcontext
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from weakref import WeakSet

from diffusers import AutoencoderKLWan, WanPipeline, WanTransformer3DModel
import numpy as np
from PIL import Image
import torch
from tokenizers import Tokenizer, models
from transformers import T5TokenizerFast, UMT5Config, UMT5EncoderModel

from download_models import ARTIFIXER_14B_CHECKPOINT, ARTIFIXER_NF4_IDENTITY, ARTIFIXER_SOURCE, WAN21_14B_REVISION
from preprocess import artifixer, artifixer_14b, artifixer_nf4, feedback, metric_scale, views
from scripts import artifixer as job
from utils import checkpoints
from utils.sh_utils import C0, RGB2SH, SH2RGB


ARCHIVE = Path(os.getenv("SPARSECAM4D_ARTIFIXER_TEST_ARCHIVE", ARTIFIXER_SOURCE.path))


def path(size=(64, 32)):
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[:, 0, 3] = [1, 1.25]
    k = np.tile([[64., 0, 30.5], [0, 60., 14.5], [0, 0, 1]], (2, 1, 1))
    return views.camera_path(poses, k, (64, 32), size, 23)


def static_rasterizer(raster_settings):
    """CPU reference for the fixture's parallel cameras, axis-aligned 4D splats and common Z."""
    def render(means3D, shs, opacities, ts, scales, scales_t, campos, projmatrix, tanfovx, tanfovy, **kwargs):
        w, h = raster_settings.image_width, raster_settings.image_height
        p = means3D - campos
        clip = torch.cat((means3D, torch.ones_like(ts)), 1) @ projmatrix
        center = ((clip[:, :2] / clip[:, 3:] + 1) * torch.tensor([w, h]) - 1) / 2
        focal = torch.tensor([w / (2 * tanfovx), h / (2 * tanfovy)])
        scale = focal / p[:, 2:]
        dz = p[:, :2] / p[:, 2:] * scales[:, 2:] * scale
        cov = torch.diag_embed((scale * scales[:, :2]).square() + .3) + dz[:, :, None] * dz[:, None, :]
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        delta = torch.stack((x, y), 2).reshape(-1, 2) - center[:, None]
        power = -.5 * ((delta @ cov.inverse()) * delta).sum(2)
        time = torch.exp(-.5 * ((ts - raster_settings.timestamp) / scales_t).square())
        a = (power.exp() * opacities * time).clamp_max(.99)
        a[(a < 1 / 255) | (time <= .05)] = 0
        a[(1 - a).cumprod(0) < .0001] = 0
        transmission = (1 - a).cumprod(0)
        weight = a * torch.cat((torch.ones_like(a[:1]), transmission[:-1]))
        rgb = (SH2RGB(shs[:, 0]).T @ weight).view(3, h, w)
        depth = (p[:, 2] @ weight).view(1, h, w)
        alpha = (1 - transmission[-1]).view(1, h, w)
        return rgb, torch.ones(len(p)), depth, alpha, None, None
    return render


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(12)
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()

    def test_relative_metric_cameras_center_convention_and_moment_first(self):
        controls = artifixer.conditioning(path(), 2.)
        rays = controls["camera_rays"][0]
        self.assertEqual(rays.shape, (7, 32, 64, 6))
        torch.testing.assert_close(rays[0, 14, 30], torch.tensor([0., 0, 0, 0, 0, 1]))
        np.testing.assert_allclose(controls["neighbor_w2cs"][0, :, 0, 3], [0, -.02])
        np.testing.assert_allclose(controls["Ks"][0, 0, :2, 2], [30.5 / 64 - .5, 14.5 / 32 - .5])
        # The first temporal group after the singleton averages poses 1 to 4.
        np.testing.assert_allclose(rays[1, 14, 30], [0, -.02 * 2.5 / 24, 0, 0, 0, 1])
        with self.assertRaisesRegex(ValueError, "baseline"):
            artifixer.conditioning(path(), 0.)
        with patch.object(torch.cuda, "is_available", return_value=False), self.assertRaisesRegex(RuntimeError, "two"):
            artifixer.ArtiFixer(path(), 2., "Test scene.")
        with (patch.object(artifixer.wan_t4, "devices", return_value=("a", "b")),
              patch.object(artifixer, "ARTIFIXER_14B_ASSETS", [ARTIFIXER_SOURCE._replace(path=self.root / "missing")]),
              self.assertRaisesRegex(FileNotFoundError, "--artifixer")):
            artifixer.ArtiFixer(path(), 2., "Test scene.")

    def test_only_14b_can_start_or_resume_feedback(self):
        (self.root / "capture.json").write_text("{}")
        argv = ["artifixer", str(self.root), "--frame", "1", "--left", "0", "--caption", "Test.", "--worker"]
        with (patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4"),
              patch.object(job.runtime, "preflight_cuda") as preflight, patch.object(job, "refine") as refine):
            for options in ([], ["--model", "14b"]):
                with patch.object(sys, "argv", argv + options):
                    job.main()
                self.assertEqual(refine.call_args.args[0].model, "14b")
            for options in ([], ["--resume", "--baseline-m", "2"]):
                with (patch.object(sys, "argv", argv + ["--model", "1.3b"] + options),
                      patch.object(sys, "stderr", io.StringIO()) as stderr, self.assertRaises(SystemExit) as error):
                    job.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("14b", stderr.getvalue())
            self.assertEqual(preflight.call_count, 2)
        with self.assertRaisesRegex(ValueError, "only 14b"):
            artifixer.ArtiFixer(path(), 2., "Test.", model="1.3b")

    def _save_text(self):
        tokenizer = T5TokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel({"<pad>": 0, "<unk>": 1, "</s>": 2}, unk_token="<unk>")),
            extra_ids=0,
        )
        text = UMT5EncoderModel(UMT5Config(vocab_size=8, d_model=32, d_kv=16, d_ff=32, num_layers=1,
                                           num_heads=2, tie_word_embeddings=False))
        pipe = WanPipeline(tokenizer=tokenizer, text_encoder=text, vae=None, scheduler=None, transformer=None)
        pipe.text_encoder.eval()
        pipe.tokenizer.save_pretrained(self.root / "tokenizer")
        pipe.text_encoder.save_pretrained(self.root / "text_encoder", max_shard_size="16KB")
        return pipe

    @torch.no_grad()
    def test_staged_sharded_text_matches_native_prompt(self):
        pipe = self._save_text()
        expected, _ = pipe.encode_prompt(prompt="A test scene.", do_classifier_free_guidance=False,
                                         device=torch.device("cpu"), dtype=torch.float32, max_sequence_length=512)
        actual = artifixer.encode_prompt(self.root, "A test scene.", torch.device("cpu"))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_prompt_cache_reuses_only_identical_verified_conditions(self):
        self._save_text()

        def read(caption="scene", asset=ARTIFIXER_SOURCE):
            return artifixer.cached_prompt(self.root, caption, torch.device("cpu"), [asset])

        with patch.object(artifixer, "encode_prompt", wraps=artifixer.encode_prompt) as encode:
            expected = read()
            file, = (self.root / "prompts").iterdir()
            torch.testing.assert_close(read(), expected, rtol=0, atol=0)
            with patch.dict(os.environ, SPARSECAM4D_PROMPT_CACHE=str(file.parent)):
                torch.testing.assert_close(read(), expected, rtol=0, atol=0)
                with self.assertRaisesRegex(FileNotFoundError, "No matching verified prompt"):
                    read("new caption")
            self.assertEqual(encode.call_count, 1)
            read(caption="other scene")
            read(asset=ARTIFIXER_14B_CHECKPOINT)
            self.assertEqual(encode.call_count, 3)
            contents = bytearray(file.read_bytes())
            contents[-4] ^= 1
            file.write_bytes(contents)
            with self.assertRaisesRegex(ValueError, "Changed ArtiFixer prompt"):
                read()
            self.assertEqual(encode.call_count, 3)

    def test_four_bit_loader_rejects_wrong_checkpoint_before_cuda(self):
        wrong = self.root / "wrong.pt"
        torch.save(torch.nn.Linear(3, 4).state_dict(), wrong)
        target = torch.nn.Linear(8, 4, device="meta")
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            artifixer_14b.pack_blocks([target], [torch.device("cuda:0")], wrong, set())

    def test_nf4_projections_packed_once_and_replicated_with_distinct_state(self):
        def net(device):
            model = torch.nn.Module()
            model.blocks = torch.nn.ModuleList(torch.nn.Linear(8, 8, device=device) for _ in range(2))
            return model

        checkpoint = self.root / "tiny.pt"
        source = net("cpu")
        torch.save(source.state_dict(), checkpoint)
        copies = [net("meta"), net("meta")]
        quantized = []
        barrier = Barrier(2, timeout=5)

        def pack(x, **options):
            quantized.append(x)
            barrier.wait()
            self.assertEqual(options, dict(blocksize=64, quant_type="nf4", compress_statistics=False))
            return torch.ones(32, 1, dtype=torch.uint8), SimpleNamespace(as_dict=lambda packed: {"packed": packed})

        def bind(data, stats, device, module):
            self.assertTrue(stats.pop("packed"))
            weight = torch.nn.Parameter(data.to(device, copy=True), requires_grad=False)
            weight.quant_state = module.quant_state = SimpleNamespace(
                blocksize=64, quant_type="nf4", shape=(8, 8), nested=False, absmax=torch.ones(1), code=torch.ones(16))
            return weight

        def linear(i, o, bias, device, **kw):
            return torch.nn.Linear(i, o, bias=bias, device=device)

        bnb = SimpleNamespace(functional=SimpleNamespace(quantize_4bit=pack),
                              nn=SimpleNamespace(Linear4bit=linear, Params4bit=SimpleNamespace(from_prequantized=bind)))
        with patch.dict(sys.modules, bitsandbytes=bnb), patch.object(torch.cuda, "device", return_value=nullcontext()):
            count = artifixer_14b.pack_blocks(copies, [torch.device("cpu")] * 2, checkpoint, set())
        self.assertEqual((len(quantized), count), (2, 2))
        for a, b, dense in zip(copies[0].blocks, copies[1].blocks, source.blocks, strict=True):
            self.assertIsNot(a.quant_state, b.quant_state)
            self.assertNotEqual(a.weight.data_ptr(), b.weight.data_ptr())
            torch.testing.assert_close(a.weight, b.weight)
            torch.testing.assert_close(a.bias, dense.bias.half())

    @unittest.skipUnless(ARCHIVE.is_file() and find_spec("bitsandbytes"),
                         "requires the pinned source archive and bitsandbytes for miniature CPU NF4")
    @torch.no_grad()
    def test_private_nf4_cold_export_and_warm_replicas_without_originals(self):
        import bitsandbytes as bnb

        cpu = torch.device("cpu")
        config = dict(num_attention_heads=1, attention_head_dim=32, in_channels=16,
                      out_channels=16, num_layers=40, ffn_dim=32, text_dim=32, freq_dim=16)
        self._save_text()
        vae = AutoencoderKLWan(base_dim=8, decoder_base_dim=8, num_res_blocks=1)
        vae.save_pretrained(self.root / "vae")
        pipeline, _ = artifixer.release(ARCHIVE)
        tiny = pipeline(vae, WanTransformer3DModel(**config), None, None, 7, 21, 7, False, 1, False)
        checkpoint = self.root / "tiny.pt"
        torch.save(tiny.transformer.state_dict(), checkpoint)
        source = ARTIFIXER_SOURCE._replace(path=ARCHIVE)
        weights = ARTIFIXER_14B_CHECKPOINT._replace(path=checkpoint, size=checkpoint.stat().st_size,
                                                   sha256=checkpoints.sha256(checkpoint))
        cache = self.root / "packed"
        with (patch.dict(os.environ, SPARSECAM4D_NF4_CACHE=str(cache)),
              patch.dict(ARTIFIXER_NF4_IDENTITY, weights_sha256=weights.sha256),
              patch.object(artifixer.wan_t4, "devices", return_value=(cpu, cpu)),
              patch.multiple(artifixer, WAN21_14B_DIR=self.root, ARTIFIXER_SOURCE=source,
                             ARTIFIXER_14B_CHECKPOINT=weights, ARTIFIXER_14B_ASSETS=(source, weights)),
              patch.object(torch.cuda, "device", return_value=nullcontext()),
              patch.object(WanTransformer3DModel, "load_config",
                           return_value=dict(num_layers=40, num_attention_heads=40, attention_head_dim=128)),
              patch.object(WanTransformer3DModel, "from_config", side_effect=lambda _: WanTransformer3DModel(**config))):
            cold = artifixer.ArtiFixer(path(), 2., "Test scene.")
            packed = cold.replicas[0].transformer
            manifest = cache / "manifest.json"
            digest = checkpoints.sha256(manifest)
            self.assertEqual(len(json.loads(manifest.read_text())["shards"]), 41)
            with self.assertRaises(FileExistsError):
                artifixer_nf4.save_packed(cache, packed, ARTIFIXER_NF4_IDENTITY)
            checkpoint.unlink()
            os.environ["SPARSECAM4D_NF4_SHA256"] = digest
            os.environ["SPARSECAM4D_PROMPT_CACHE"] = str(self.root / "prompts")
            with (patch.object(torch, "load", side_effect=AssertionError("read original checkpoint")),
                  patch.object(bnb.functional, "quantize_4bit", side_effect=AssertionError("re-quantized")),
                  patch.object(artifixer, "encode_prompt", side_effect=AssertionError("re-encoded prompt"))):
                warm = artifixer.ArtiFixer(path(), 2., "Test scene.")
                torch.testing.assert_close(warm.prompt, cold.prompt, rtol=0, atol=0)
                a, b = (p.transformer for p in warm.replicas)
                for replica in (a, b):
                    torch.testing.assert_close(replica.state_dict(), packed.state_dict(), rtol=0, atol=0)
                    torch.testing.assert_close(replica.rope.freqs_cos, packed.rope.freqs_cos, rtol=0, atol=0)
                first, second = a.blocks[0].attn1.to_q, b.blocks[0].attn1.to_q
                self.assertIsNot(first.quant_state, second.quant_state)
                for x, y in ((first.weight, second.weight), (first.quant_state.absmax, second.quant_state.absmax),
                             (first.quant_state.code, second.quant_state.code)):
                    self.assertNotEqual(x.data_ptr(), y.data_ptr())

                def sweep(model, rank):
                    pipe = model.replicas[rank]
                    rgb = np.full((25, 32, 64, 3), 125, np.uint8)
                    photos = rgb[[0, -1]]
                    photos[0], photos[1] = 61, 205
                    job = (model.controls, rgb, np.full(rgb.shape[:-1], .7, np.float32), photos, 43)
                    inputs = artifixer_14b.encode_sweep(pipe, job)
                    z = artifixer_14b.denoise_sweep(pipe, job, model.prompt, inputs, [])
                    return artifixer_14b.decode_sweep(pipe, job, z)

                expected = sweep(cold, 0)
                self.assertGreater(np.ptp(expected), 0)
                np.testing.assert_array_equal(sweep(warm, 1), expected)
                with (patch.object(artifixer_nf4, "BNB_VERSION", "different"),
                      self.assertRaisesRegex(ValueError, "bitsandbytes")):
                    artifixer.ArtiFixer(path(), 2., "Test scene.")
                shard = cache / "block-00.safetensors"
                changed = bytearray(shard.read_bytes())
                changed[-1] ^= 1
                shard.write_bytes(changed)
                with self.assertRaisesRegex(ValueError, "shard SHA-256 mismatch"):
                    artifixer.ArtiFixer(path(), 2., "Test scene.")
            self.assertEqual(checkpoints.sha256(manifest), digest)

    @unittest.skipUnless(ARCHIVE.is_file(), "set SPARSECAM4D_ARTIFIXER_TEST_ARCHIVE to the pinned source archive")
    @torch.no_grad()
    def test_released_14b_loader_kv_cache_and_wan21_vae_on_miniature_weights(self):
        vae = AutoencoderKLWan(base_dim=8, decoder_base_dim=8, num_res_blocks=1)
        config = dict(num_attention_heads=2, attention_head_dim=32, in_channels=16,
                      out_channels=16, num_layers=1, ffn_dim=64, text_dim=32, freq_dim=16)
        self._save_text()
        vae.save_pretrained(self.root / "vae")
        pipeline, _ = artifixer.release(ARCHIVE)
        tiny = pipeline(vae, WanTransformer3DModel(**config), None, None, 7, 21, 7, False, 1, False)
        # The upstream training initializer zeros this branch until it learns to use photos.
        cross = tiny.transformer.blocks[0].attn2
        cross.add_v_proj.weight.copy_(cross.to_v.weight)
        checkpoint = self.root / "tiny.pt"
        torch.save(tiny.transformer.state_dict(), checkpoint)
        source = ARTIFIXER_SOURCE._replace(path=ARCHIVE)
        weights = ARTIFIXER_14B_CHECKPOINT._replace(path=checkpoint, size=checkpoint.stat().st_size,
                                                   sha256=checkpoints.sha256(checkpoint))

        # Substitute tiny dense CPU projections for the production NF4 packer.
        def load_dense(nets, devices, file, keep_fp32):
            for net in nets:
                net.load_state_dict(torch.load(file, weights_only=True), strict=True, assign=True)
                for name, param in net.named_parameters():
                    if keep_fp32.isdisjoint(name.split(".")):
                        param.data = param.half()
            return 560

        cpu = torch.device("cpu")
        with (patch.object(artifixer.wan_t4, "devices", return_value=(cpu, cpu)),
              patch.multiple(artifixer, WAN21_14B_DIR=self.root, ARTIFIXER_SOURCE=source,
                             ARTIFIXER_14B_CHECKPOINT=weights, ARTIFIXER_14B_ASSETS=(source, weights)),
              patch.object(torch.cuda, "device", return_value=nullcontext()),
              patch.object(WanTransformer3DModel, "load_config",
                           return_value=dict(num_layers=40, num_attention_heads=40, attention_head_dim=128)),
              patch.object(WanTransformer3DModel, "from_config", side_effect=lambda _: WanTransformer3DModel(**config)),
              patch.object(artifixer_14b, "pack_blocks", side_effect=load_dense)):
            model = artifixer.ArtiFixer(path(), 2., "A test scene.")
        pipe, peer = model.replicas
        self.assertIsNot(pipe, peer)
        rgb = np.full((25, 32, 64, 3), 102, np.uint8)
        photos = rgb[[0, -1]]
        photos[0], photos[1] = 63, 197
        alpha = np.full(rgb.shape[:-1], .6, np.float32)
        sweep = (model.controls, rgb, alpha, photos, 42)
        inputs = artifixer_14b.encode_sweep(pipe, sweep)
        with patch.object(pipe.transformer, "forward", wraps=pipe.transformer.forward) as steps:
            z = artifixer_14b.denoise_sweep(pipe, sweep, model.prompt, inputs, [])
        decoded = artifixer_14b.decode_sweep(pipe, sweep, z)
        self.assertEqual((decoded.shape, decoded.dtype, steps.call_count), (rgb.shape, np.uint8, 4))
        self.assertGreater(np.ptp(decoded), 0)
        first = steps.call_args_list[0].kwargs
        self.assertFalse(first["ignore_neighbors"])
        expected = pipe.encode_neighbors(torch.from_numpy(photos).permute(0, 3, 1, 2)[None] / 255, 1)
        torch.testing.assert_close(first["neighbor_hidden_states"], expected.half())
        self.assertEqual(first["hidden_states"].dtype, torch.float16)
        self.assertEqual(first["w2cs"].dtype, torch.float32)
        self.assertEqual(first["opacity"].shape, (1, 25, 32, 64))
        for count in (1, 2):
            controls = {k: v[:, :count] if k.startswith("neighbor_") else v for k, v in model.controls.items()}
            other = (controls, rgb, alpha, photos[:count], 42)
            encoded = artifixer_14b.encode_sweep(peer, other)
            self.assertEqual(encoded[1].shape[2], count)
            z = artifixer_14b.denoise_sweep(peer, other, model.prompt, encoded, [])
            result = artifixer_14b.decode_sweep(peer, other, z)
            if count == 1:
                self.assertFalse(np.array_equal(result, decoded))
                with self.assertRaisesRegex(ValueError, "reference"):
                    artifixer_14b.encode_sweep(peer, (controls, rgb, alpha, photos, 42))
            else:
                np.testing.assert_array_equal(result, decoded)
        with (pipe.vae.decoder.conv_out.register_forward_hook(lambda module, args, result: result.fill_(torch.inf)),
              self.assertRaisesRegex(FloatingPointError, "unclipped VAE")):
            pipe.decode_latents_to_video(torch.zeros(1, 16, 7, 4, 8))
        model.prompt.fill_(1e6)
        with self.assertRaisesRegex(FloatingPointError, "encoder_hidden_states"):
            artifixer_14b.denoise_sweep(pipe, sweep, model.prompt, inputs, [])

    @unittest.skipUnless(os.getenv("SPARSECAM4D_ARTIFIXER_T4_SMOKE") == "1", "requires two T4s and released weights")
    def test_released_sweep_on_two_t4s(self):
        repair = artifixer.ArtiFixer(path(feedback.SIZE), .25, "A horizontal grayscale gradient.")
        for i, pipe in enumerate(repair.replicas):
            self.assertEqual(pipe.transformer.patch_embedding.weight.device, torch.device("cuda", i))
            self.assertEqual(pipe.vae.device, torch.device("cuda", i))
        width, height = feedback.SIZE
        rgb = np.empty((25, height, width, 3), np.uint8)
        rgb[:] = np.linspace(0, 255, width)[:, None]
        alpha = np.ones(rgb.shape[:-1], np.float32)
        alpha[1:-1, :, width // 3:width // 2] = 0
        rgb[alpha == 0] = 0
        outputs = repair.batch([(rgb, alpha, rgb[[0, -1]], seed) for seed in (42, 43)])
        for output in outputs:
            self.assertEqual((output.shape, output.dtype), (rgb.shape, np.uint8))
            self.assertGreater(np.ptp(output), 0)

    def test_compact_resume_bytes_and_original_pose_order(self):
        w, h = feedback.SIZE
        rgb = np.broadcast_to(np.arange(25, dtype=np.uint8)[:, None, None, None], (25, h, w, 3))
        alpha = np.ones(rgb.shape[:-1], np.float32)
        original = dict(rgb=rgb, alpha=alpha, depth=alpha, photos=rgb[[0, -1]], repaired=rgb)
        file = self.root / "sweep-0001.npz"
        job._archive(file, **original)
        marker = file.with_suffix(".sha256")
        marker.write_text(f"digest 1 {checkpoints.sha256(file)}\n")
        sweep = job._read_sweep(self.root, "digest", 1)
        self.assertEqual(sum(a.nbytes for a in vars(sweep).values()), 18_579_456)
        self.assertEqual(sweep.rgb[:, 0, 0, 0].tolist(), [0, 3, 6, 9, 12, 15, 18, 21, 24])
        self.assertEqual(sweep.repaired[:, 0, 0, 0].tolist(), [3, 6, 9, 12, 15, 18, 21])
        with self.assertRaisesRegex(ValueError, "Changed ArtiFixer"):
            job._read_sweep(self.root, "another", 1)
        self.assertEqual(marker.read_text(), f"digest 1 {checkpoints.sha256(file)}\n")
        job._archive(file, **vars(sweep))
        self.assertLess(file.stat().st_size, 18_582_000)
        marker.write_text(f"digest 1 {checkpoints.sha256(file)}\n")
        compact = job._read_sweep(self.root, "digest", 1)
        for name, expected in vars(sweep).items():
            np.testing.assert_array_equal(getattr(compact, name), expected)

    def test_preflight_allows_partial_motion_and_empty_supported_rays_but_requires_a_neighbor(self):
        cameras = path()

        def sweep(value):
            rgb = np.full((25, 32, 64, 3), value, np.uint8)
            alpha = np.ones(rgb.shape[:-1], np.float32)
            return feedback.Sweep(rgb, alpha, 2 * alpha, rgb[[0, -1]])

        s = sweep(100)
        self.assertFalse(feedback.has_support([s, s, s], cameras, "cpu", surfaces=False))
        s.alpha[1] = .1
        s.rgb[1] = 0
        moving = [sweep(80), s, sweep(120)]
        self.assertTrue(feedback.has_support(moving, cameras, "cpu", surfaces=False))
        self.assertFalse(feedback.has_support(moving, cameras, "cpu", surfaces=True))
        s.alpha[1] = s.depth[1] = 0
        self.assertFalse(feedback.has_support([s, s, s], cameras, "cpu", surfaces=False))
        self.assertTrue(feedback.has_support([s, s, s], cameras, "cpu", surfaces=True))
        s.depth[2] = 1
        self.assertFalse(feedback.has_support([s, s, s], cameras, "cpu", surfaces=True))

    def test_only_visible_improvements_with_pose_and_time_agreement_are_admitted(self):
        cameras = path()
        rgb = np.full((25, 32, 64, 3), 55, np.uint8)
        rgb[[0, -1]] = 100
        alpha = np.full(rgb.shape[:-1], .75, np.float32)
        alpha[[0, -1]] = 1
        alpha[1:-1, :, :8] = 0
        depth = np.full_like(alpha, 2)
        depth[1:-1, :, 8:16] = 1
        rgb[1:-1, :, 16:24] = 75  # Already correct when unpremultiplied.
        alpha[1:-1, :, 24:28] = 1 / 255
        rgb[1:-1, :, 24:28] = 0  # Correct once byte rounding is accounted for.
        s = feedback.Sweep(rgb, alpha, depth, rgb[[0, -1]], np.full_like(rgb, 105))
        weights, stats = feedback.screen([s, s, s], cameras, 1, "cpu")
        targets = list(s.targets(1, cameras, weights, surfaces=False))
        self.assertGreater(stats["accepted"], 0)
        self.assertEqual(stats["accepted"], stats["partial"])
        self.assertEqual(stats["accepted"] + stats["rejected"], stats["total"])
        self.assertFalse(any(t.confidence[:, :28].any() for t in targets))
        self.assertAlmostEqual(targets[1].rgb[15, 35, 0], 105 * .75 / 255)
        # A disagreeing adjacent prediction vetoes a good match on the other side.
        s.repaired[feedback.PROBES.index(9)] = 30
        weights, _ = feedback.screen([s, s, s], cameras, 1, "cpu")
        self.assertFalse(weights[1][15, 35])
        self.assertTrue(weights[4][15, 35])
        other = feedback.Sweep(rgb, alpha, depth, s.photos, np.full_like(rgb, 85))
        self.assertEqual(feedback.screen([s, s, other], cameras, 1, "cpu")[1]["accepted"], 0)
        # Unsupported pixels cannot qualify even when all generated frames agree.
        s.alpha[[0, -1]] = .5
        self.assertEqual(feedback.screen([s, s, s], cameras, 1, "cpu")[1]["supported"], 0)

    def test_real_gradient_veto_and_zero_weight_exclude_generated_updates(self):
        dc = torch.zeros((2, 1, 3), requires_grad=True)

        def render(camera, frame, *, rgb_only):
            return {"render": dc.permute(2, 1, 0) * C0 + .5}

        target = np.full((1, 2, 3), .49, np.float32)
        real = [feedback.Target(1, dict(is_true_image=1), target)]
        weight = np.array([[1, 0]], np.float32)
        repairs = [feedback.Target(1, dict(is_true_image=0), target + .1, weight)]
        batches = feedback.TargetBatch(1, lambda: real), feedback.TargetBatch(1, lambda: repairs)
        with self.assertRaisesRegex(RuntimeError, "nonzero generated"):
            feedback.fit(render, dc, *batches)
        self.assertFalse(dc.any())
        repairs[0].rgb = target
        result = feedback.fit(render, dc, *batches)
        self.assertEqual(result["generated_dc_entries"], 3)
        self.assertTrue((dc[0] < 0).all())
        self.assertFalse(dc[1].any())
        dc = torch.zeros_like(dc, requires_grad=True)
        real[0].rgb = np.full_like(target, .5)
        repairs[0].rgb = target + .03
        repairs[0].confidence *= .1
        with self.assertRaisesRegex(RuntimeError, "Rejected refinement"):
            feedback.fit(render, dc, *batches)

    def test_metric_fit_masks_holes_and_outliers_and_rejects_bad_support(self):
        z = np.broadcast_to(np.linspace(1, 1.4, 128, dtype=np.float32), (3, 64, 128))
        rgb = np.full((*z.shape, 3), 95, np.uint8)
        alpha = np.ones_like(z)
        alpha[:, :, :24] = .7
        rgb[:, :16] = 10
        trusted = feedback.trusted_depth(rgb, alpha, z, np.full_like(rgb, 100))
        mask = np.ones(z.shape[1:], bool)
        mask[:, -8:] = False
        metric = np.where(mask, z * 3, np.inf)
        metric[~trusted & mask] *= 4
        metric[:, -8:] *= 5
        predictions = [(d, mask) for d in metric]
        report = metric_scale.fit(z, trusted, predictions)
        self.assertAlmostEqual(report["meters_per_unit"], 3)
        self.assertEqual(report["views"][0]["inliers"], (64 - 16 - 8) * (128 - 24 - 8))
        for d, valid, error in (
            (metric[0] * 2, mask, "disagree"),
            (metric[0], np.zeros_like(mask), "Insufficient"),
            (np.full_like(metric[0], np.nan), mask, "Invalid"),
            (metric[0], mask[:, :-1], "Invalid"),
            (np.where(np.indices(mask.shape)[0] % 2, metric[0], metric[0] * 4), mask, "Inconsistent"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                metric_scale.fit(z, trusted, [(d, valid), *predictions[1:]])
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            metric_scale.fit(np.ones_like(z), trusted, [(np.ones_like(mask, float), mask)] * 3)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            metric_scale.fit(z[:1], trusted[:1], predictions[:1])

    def _real_scene(self, *, surfaces=False, third_rgb=None, frames=4, metric=False, name="real"):
        """Exercise the native model, pose transforms and renderer up to the CUDA boundary."""
        self.enterContext(patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4",
                                     SPARSECAM4D_VIRTUAL_SUPERVISION="real"))
        self.enterContext(patch.object(feedback, "SIZE", (64, 32)))
        calls = []

        def rasterizer(raster_settings):
            def render(shs, means3D, campos, **kwargs):
                self.assertFalse(means3D.requires_grad or campos.requires_grad)
                h, w = raster_settings.image_height, raster_settings.image_width
                real = abs(float(campos[0]) * 4 - round(float(campos[0]) * 4)) < .001
                a = torch.full((1, h, w), 1. if real else .75)
                z = 2
                if metric and w == 128 and not raster_settings.rgb_only:
                    a.fill_(.96)
                    z = 2 + torch.arange(w) / w
                image = (shs[0, 0, :, None, None] * C0 + (95 if real else 75) / 255) * a
                calls.append((raster_settings.timestamp, float(campos[0]), raster_settings.rgb_only))
                return image, torch.ones(1), a * z, a, None, None
            return render

        extensions = {"simple_knn._C": SimpleNamespace(distCUDA2=None),
                      "gaussian_renderer.diff_gaussian_rasterization": SimpleNamespace(
                          GaussianRasterizationSettings=SimpleNamespace,
                          GaussianRasterizer=static_rasterizer if surfaces else rasterizer)}
        # Both scene models bind distCUDA2 at import time. Don't leave the
        # restore-only stub in the trainer, or unload Torch's lazy operators.
        for module in [*extensions, "gaussian_renderer", "scene", "scene.gaussian_model", "scene.mix_gaussian_model",
                       "scene.dataset_readers"]:
            if module in sys.modules:
                self.addCleanup(sys.modules.__setitem__, module, sys.modules.pop(module))
            else:
                self.addCleanup(sys.modules.pop, module, None)
        sys.modules.update(extensions)
        scene = self.root / name
        (scene / "images").mkdir(parents=True)
        (scene / "model").mkdir()
        anchors = [dict(path()[0], id=i, width=128, height=96, fx=120., fy=120., cx=64., cy=47.) for i in range(3)]
        anchor = scene / views.ANCHOR_FILE
        anchor.parent.mkdir(parents=True)
        anchor.write_text(json.dumps(anchors))
        clip = {}
        for i in range(3):
            clip[i] = [scene / f"images/cam{i:02d}_{t:04d}.png" for t in range(frames)]
            for t, file in enumerate(clip[i]):
                rgb = third_rgb if i == 0 and third_rgb else (98 + t, 100, 100 + i)
                Image.new("RGB", (128, 96), rgb).save(file)
        views.finish_scene(scene, clip, frames)
        (scene / "vggt.ply").write_bytes(b"training data")
        (scene / "calibration.json").write_text("{}")
        capture = dict(video_format=1, frames=frames, videos=["a", "b", "c"], output=str(scene), views_per_gap=0,
                       gpu_profile="dual-t4", capture_size=[1280, 720], video_policy="matched-v2",
                       trajectory="linear", virtual_supervision="real")
        (scene / "capture.json").write_text(json.dumps(capture))
        checkpoints.finish_stage(scene, checkpoints.PREPARED)
        digest = (scene / checkpoints.PREPARED).read_text().strip()
        q = torch.tensor([[1., 0., 0., 0.]])
        poses = {i: (q[0], torch.tensor([-i * .25, 0., 0.])) for i in range(3)}
        if metric:
            poses[0][1][0] = .25  # Unequal fitted baselines despite identical initialization.
        state = {"sparsecam4d": {"scene": digest, "poses": poses}}
        x, t = torch.ones((1, 3)), torch.zeros((1, 1))
        params = (3, x, torch.zeros(1, 1, 3), torch.zeros(1, 47, 3), x, q, t, t, t, t, t,
                  state, 1., t, t, q, True, None, 2, [], {})
        if surfaces:
            poses[0][1][0] = -.31  # A third camera sees the gap but is not a generator input.
            # Long in Z: opaque from both real cameras, edge-on with empty and
            # partially covered rays at the midpoint. No hand-painted gap masks.
            n = 18
            x = torch.tensor([[.375, 0., 2.]]).repeat(n, 1)
            scale = torch.tensor([[.008, .25, 2.]]).expm1().log().repeat(n, 1)
            q, t = q.repeat(n, 1), t.repeat(n, 1)
            dc = RGB2SH(torch.full((n, 1, 3), 95 / 255))
            params = (3, x, dc, torch.zeros(n, 47, 3), scale, q, torch.logit(t + .9), t[:, 0], t, t, t,
                      state, 1., t, t + 10, q, True, None, 2, [], {})
        base = scene / "model/chkpnt30000.pth"
        checkpoints.save_checkpoint(base, params, 30000, digest)
        args = SimpleNamespace(source=scene, frame=1, count=1 if surfaces else 2, left=1, baseline_m=2.,
                               caption="A test scene.", round=1, resume=False, repair_surfaces=surfaces, model=None)
        return args, base, calls

    def test_native_camera_center_preserves_pose_gradients_without_a_solver(self):
        _, base, _ = self._real_scene()
        pose = path()[0]
        pose["transform_matrix"] = [[.6, -.8, 0., 1.25], [.8, .6, 0., -2.], [0., 0., 1., .75], [0., 0., 0., 1.]]
        render = feedback.NativeScene(job._load(base), 4, [pose], "cpu")
        camera = render.cameras[id(pose)]
        camera.requires_grad_(True)
        reference = torch.linalg.inv(camera.world_view_transform)[3, :3]
        torch.testing.assert_close(reference, torch.tensor([1.25, -2., .75]))
        direction = torch.tensor([.3, 1., -.5])
        gradients = torch.autograd.grad(reference, (camera.q, camera.T), direction)
        with (patch.object(torch.Tensor, "inverse", side_effect=AssertionError("solver in render")),
              patch.object(torch.linalg, "inv", side_effect=AssertionError("solver in pose")),
              patch("gaussian_renderer.GaussianRasterizer") as rasterizer):
            rasterizer.return_value.return_value = None, torch.ones(1), None, None, None, None
            for shift, scale in (([0., 0., 0.], 1.), ([.5, -.25, 1.], 1.5)):
                camera.trans, camera.scale = torch.tensor(shift), scale
                render(pose, 0, rgb_only=False)
                for center in (camera.camera_center, rasterizer.return_value.call_args.kwargs["campos"]):
                    torch.testing.assert_close(center, (reference + camera.trans) * scale)
                    actual = torch.autograd.grad(center, (camera.q, camera.T), direction)
                    torch.testing.assert_close(actual, tuple(g * scale for g in gradients))

    def test_auto_scale_does_not_relabel_renderer_or_model_faults_as_bad_evidence(self):
        args, _, _ = self._real_scene(metric=True)
        args.baseline_m = None
        for module, name, fault in ((feedback, "render_sweep", RuntimeError("lazy wrapper should be called at most once")),
                                    (metric_scale, "predict", ValueError("incompatible model"))):
            with self.subTest(stage=name), patch.object(module, name, side_effect=fault):
                with self.assertRaises(type(fault)) as raised:
                    job.refine(args, "cpu")
                self.assertIs(raised.exception, fault)
                self.assertFalse((args.source / "artifixer").exists())

    def test_auto_scale_uses_original_camera_z_once_and_binds_pair_and_resume(self):
        fixture, base, calls = self._real_scene(metric=True)
        argv = ["artifixer", str(fixture.source), "--frame", "1", "--left", "1", "--caption", "Scene.", "--worker"]
        with (patch.object(sys, "argv", argv), patch.object(job.runtime, "preflight_cuda"),
              patch.object(job, "refine") as launch):
            job.main()
        args = launch.call_args.args[0]
        self.assertIsNone(args.baseline_m)
        root = args.source / "artifixer"
        cache = root / "camera-scale.json"
        digest = checkpoints.sha256(base)

        def predict(cameras, photos, workers):
            self.assertEqual([c["id"] for c in cameras], [0, 1, 2])
            self.assertEqual(photos.shape, (3, 96, 128, 3))
            np.testing.assert_array_equal(photos[:, 0, 0], [[100, 100, 100 + i] for i in range(3)])
            self.assertEqual(calls, [(5., x, False) for x in (-.25, .25, .5)])
            z = np.broadcast_to(2 + np.arange(128) / 128, (96, 128))
            return [(z * 8, np.ones_like(z, bool)) for _ in cameras]

        with (patch.object(metric_scale, "predict", side_effect=predict) as infer,
              patch.object(artifixer, "ArtiFixer", autospec=True) as load):
            load.return_value.batch.side_effect = RuntimeError("interrupted")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                job.refine(args, "cpu")
            cameras, baseline, _ = load.call_args.args
            self.assertAlmostEqual(baseline, 2.)
            controls = artifixer.conditioning(cameras, baseline)
            np.testing.assert_allclose(controls["neighbor_w2cs"][0, :, 0, 3], [0, -.02])
            load.return_value.batch.side_effect = lambda jobs: [np.full_like(rgb, 102) for rgb, *_ in jobs]
            args.resume = True
            job.refine(args, "cpu")
            params, _ = job.load_round(root / "round-0001/scene.pth")
            report = params[11]["artifixer"]["metric_scale"]
            self.assertEqual(report["source"]["base_sha256"], digest)
            self.assertAlmostEqual(report["meters_per_unit"], 8.)
            with patch.object(args, "baseline_m", 2.), self.assertRaisesRegex(ValueError, "different"):
                job.refine(args, "cpu")
            with patch.object(metric_scale, "MOGE_REVISION", "changed"), self.assertRaisesRegex(ValueError, "model"):
                job.refine(args, "cpu")
            with (patch.multiple(args, round=2, left=0, resume=False),
                  patch.object(job, "_stage", side_effect=RuntimeError("before inference")),
                  self.assertRaisesRegex(RuntimeError, "before inference")):
                job.refine(args, "cpu")
            next_request = json.loads((root / "round-0002/request.json").read_text())
            self.assertAlmostEqual(next_request["baseline_m"], 4.)
            self.assertEqual(next_request["metric_scale"], report)
            saved = json.loads(cache.read_text())
            saved["meters_per_unit"] = 4.
            cache.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "Changed camera scale"):
                job.refine(args, "cpu")
            cache.unlink()
            with self.assertRaisesRegex(ValueError, "Missing or invalid camera scale"):
                job.refine(args, "cpu")
            infer.assert_called_once()
        self.assertEqual(checkpoints.sha256(base), digest)

    def test_unreliable_scale_stops_before_wan_and_manual_baseline_bypasses_moge(self):
        args, _, _ = self._real_scene(metric=True)
        args.baseline_m = None
        z = np.broadcast_to(2 + np.arange(128) / 128, (96, 128))
        estimates = [(z * scale, np.ones_like(z, bool)) for scale in (2, 2, 5)]
        with (patch.object(metric_scale, "predict", return_value=estimates) as infer,
              patch.object(artifixer, "ArtiFixer", autospec=True) as load):
            with self.assertRaisesRegex(ValueError, "disagree.*--baseline-m"):
                job.refine(args, "cpu")
            self.assertFalse((args.source / "artifixer").exists())
            load.assert_not_called()
            for value in (0., -1., float("inf"), float("nan")):
                with patch.object(args, "baseline_m", value), self.assertRaisesRegex(ValueError, "positive"):
                    job.refine(args, "cpu")
            args.baseline_m = 1.5
            load.return_value.batch.side_effect = lambda jobs: [np.full_like(rgb, 102) for rgb, *_ in jobs]
            job.refine(args, "cpu")
            self.assertEqual(load.call_args.args[1], 1.5)
            args.resume = True
            job.refine(args, "cpu")
            args.baseline_m = None
            with self.assertRaisesRegex(ValueError, "original --baseline-m"):
                job.refine(args, "cpu")
            infer.assert_called_once()
            load.assert_called_once()
        self.assertFalse((args.source / "artifixer/camera-scale.json").exists())

    def test_14b_pairs_only_pending_instants_and_binds_model_to_the_saved_round(self):
        args, _, _ = self._real_scene(surfaces=True)
        folder = args.source / "artifixer/round-0001"
        seen = []

        def paired(jobs):
            seen.append([seed for _, _, _, seed in jobs])
            if len(seen) == 2:
                raise RuntimeError("interrupted")
            for _, _, photos, seed in jobs:
                self.assertEqual(photos.shape, (2, 32, 64, 3))
                self.assertEqual(photos[0, 0, 0, 0], 98 + seed - 42)
            return [np.full_like(rgb, 104) for rgb, *_ in jobs]

        with patch.object(artifixer, "ArtiFixer", autospec=True) as load:
            load.return_value.batch.side_effect = paired
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                job.refine(args, "cpu")
            self.assertEqual(load.call_args.kwargs["model"], "14b")
            args.resume = True
            with patch.object(args, "model", "1.3b"), self.assertRaisesRegex(ValueError, "only 14b"):
                job.refine(args, "cpu")
            job.refine(args, "cpu")
            self.assertEqual(seen, [[42, 43], [44], [44]])
        saved, _ = job.load_round(folder / "scene.pth")
        request = saved[11]["artifixer"]
        self.assertEqual(request["weights_sha256"], ARTIFIXER_14B_CHECKPOINT.sha256)
        self.assertEqual(request["wan21"], WAN21_14B_REVISION)
        self.assertEqual(request["quantization"]["type"], "nf4")

    def test_next_shares_one_wan_pair_but_not_scene_inputs_or_receipts(self):
        a, base_a, _ = self._real_scene(name="first")
        b, base_b, _ = self._real_scene(name="second", frames=6)
        originals = [checkpoints.sha256(base) for base in (base_a, base_b)]
        native, replicas = WeakSet(), WeakSet()
        make_native, refine = feedback.NativeScene, job.refine
        cpu = torch.device("cpu")
        batches, prompts, loads = [], [], []

        def native_scene(*args):
            self.assertFalse(replicas)
            instance = make_native(*args)
            native.add(instance)
            return instance

        def prompt(folder, text, *args, **kwargs):
            self.assertFalse(native or replicas)
            prompts.append(text)
            return torch.tensor(len(prompts))

        def load(folder, checkpoint, devices, **kwargs):
            self.assertFalse(native)
            loads.append(devices)
            pair = [torch.nn.Module(), torch.nn.Module()]
            replicas.update(pair)
            return pair

        def generate(pair, embedding, jobs):
            self.assertFalse(native)
            self.assertEqual(set(pair), set(replicas))
            batches.append([seed for *_, seed in jobs])
            for controls, _, _, photos, seed in jobs:
                second = embedding.item() == 2
                self.assertAlmostEqual(float(controls["neighbor_w2cs"][0, 1, 0, 3]), -.015 if second else -.02)
                self.assertEqual(photos[:, 0, 0, 2].tolist(), [100, 101] if second else [101, 102])
                self.assertEqual(photos[0, 0, 0, 0], 98 + seed - 42)
            return [np.full_like(rgb, 102) for _, rgb, *_ in jobs], []

        def on_cpu(args, device, *, following):
            return refine(args, "cpu", following=following)

        one = [str(a.source), "--frame", "1", "--left", "1", "--caption", "First.", "--baseline-m", "2"]
        two = [str(b.source), "--frame", "2", "--count", "2", "--left", "0", "--caption", "Second.",
               "--baseline-m", "1.5", "--model", "14b"]
        with (patch.object(job.runtime, "preflight_cuda"), patch.object(job, "refine", on_cpu),
              patch.object(feedback, "NativeScene", native_scene),
              patch.object(artifixer.wan_t4, "devices", return_value=(cpu, cpu)),
              patch.object(artifixer.wan_t4, "memory", return_value="cpu"),
              patch.object(artifixer, "_verify_asset"), patch.object(artifixer, "cached_prompt", prompt),
              patch.object(artifixer, "release", return_value=(None, lambda *args, **kwargs: None)),
              patch.object(artifixer_14b, "load_14b", load), patch.object(artifixer_14b, "run_14b", generate)):
            with (patch.object(sys, "argv", ["artifixer", *one, "--next", *one, "--worker"]),
                  patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit)):
                job.main()
            for resume in ([], ["--resume"]):
                argv = ["artifixer", *one, *resume, "--next", *two, *resume, "--worker"]
                with patch.object(sys, "argv", argv):
                    job.main()
        self.assertFalse(native or replicas)
        self.assertEqual(loads, [(cpu, cpu)])
        self.assertEqual(prompts, ["First.", "Second."])
        self.assertEqual(batches, [[42, 43], [44], [43, 44], [45, 46]])
        for args, original, caption in zip((a, b), originals, prompts, strict=True):
            folder = args.source / "artifixer/round-0001"
            saved, receipt = job.load_round(folder / "scene.pth")
            request = saved[11]["artifixer"]
            self.assertEqual((request["base_sha256"], request["caption"]), (original, caption))
            self.assertEqual(checkpoints.sha256(folder / "request.json"), receipt["request_sha256"])
            self.assertFalse(list(folder.glob(".native-*")))

    def test_unsupported_windows_do_not_load_the_model(self):
        args, base, _ = self._real_scene()
        digest = checkpoints.sha256(base)
        folder = args.source / "artifixer/round-0001"
        rgb = np.zeros((25, 32, 64, 3), np.uint8)
        alpha = np.zeros(rgb.shape[:-1], np.float32)
        with (patch.object(feedback, "render_sweep", return_value=(rgb, alpha, alpha)),
              patch.object(artifixer, "ArtiFixer") as load, self.assertRaisesRegex(RuntimeError, "No verified")):
            job.refine(args, "cpu")
        load.assert_not_called()
        self.assertFalse(list(folder.glob("sweep-*")))
        self.assertFalse((folder / "scene.pth").exists())
        self.assertEqual(checkpoints.sha256(base), digest)
        self.assertTrue(all("skipped" in s for s in json.loads((folder / "support.json").read_text())))

    def test_long_round_streams_triplets_and_reuses_one_pair_across_unsupported_windows(self):
        args, _, _ = self._real_scene(frames=12)
        args.count = 10
        original = feedback.render_sweep
        batches = []

        def render(renders, cameras, frame):
            rgb, alpha, depth = original(renders, cameras, frame)
            if frame == 4:
                alpha[[0, -1]] = 0
            return rgb, alpha, depth

        def repair(jobs):
            batches.append([seed - 42 for *_, seed in jobs])
            for rgb, alpha, photos, seed in jobs:
                self.assertEqual((len(rgb), len(alpha)), (25, 25))
                self.assertEqual(photos[0, 0, 0, 0], 98 + seed - 42)
            return [np.full_like(rgb, 102) for rgb, *_ in jobs]

        workers = (torch.device("cpu:0"), torch.device("cpu:1"))
        with (patch.object(artifixer, "ArtiFixer", autospec=True) as load,
              patch.object(feedback, "devices", return_value=workers),
              patch.object(feedback, "render_sweep", side_effect=render)):
            load.return_value.batch.side_effect = repair
            job.refine(args, "cpu")
            load.assert_called_once()
        self.assertEqual(batches, [[0, 1], [2, 3], [5, 6], [7, 8], [9, 10], [11]])
        folder = args.source / "artifixer/round-0001"
        _, result = job.load_round(folder / "scene.pth")
        self.assertEqual([s["frame"] for s in result["support"] if "skipped" in s], [3, 4, 5])
        self.assertGreater(result["generated_dc_entries"], 0)
        self.assertFalse(list(folder.glob(".native-*")))
        with np.load(folder / "confidence.npz") as saved:
            self.assertEqual(saved["weights"].shape, (10, 7, 32, 64))
            self.assertFalse(saved["weights"][2:5].any())
        with np.load(folder / "sweep-0003.npz") as saved:
            self.assertEqual((len(saved["rgb"]), len(saved["repaired"])), (9, 7))

    def test_native_pair_runs_concurrently_in_pose_order_and_propagates_peer_failure(self):
        workers = (torch.device("cpu:0"), torch.device("cpu:1"))
        barrier = Barrier(2, timeout=5)
        poses = [[], []]

        def renderer(rank):
            def run(camera, t, *, rgb_only):
                self.assertTrue(rgb_only)
                i = camera["id"]
                poses[rank].append(i)
                if i < 2:
                    barrier.wait()
                if t and i == 3:
                    raise RuntimeError("peer failure")
                return {"render": torch.full((3, 32, 64), i / 255)}
            return run

        renders = {d: renderer(i) for i, d in enumerate(workers)}
        output = feedback.render_sweep(renders, path(), 0, rgb_only=True)
        self.assertEqual(poses, [list(range(0, 25, 2)), list(range(1, 25, 2))])
        self.assertEqual(output[:, 0, 0, 0].tolist(), list(range(25)))
        with self.assertRaisesRegex(RuntimeError, "peer failure"):
            feedback.render_sweep(renders, path(), 1, rgb_only=True)

    def test_surface_round_restores_empty_and_partial_rays_after_native_reload(self):
        args, base, _ = self._real_scene(surfaces=True)
        original = checkpoints.sha256(base)
        folder = args.source / "artifixer/round-0001"
        with patch.object(artifixer, "ArtiFixer") as load:
            load.return_value.batch.side_effect = lambda jobs: [np.full_like(rgb, 104) for rgb, *_ in jobs]
            job.refine(args, "cpu")
            args.resume = True
            job.refine(args, "cpu")
            self.assertEqual(load.call_count, 1)
            with patch.object(args, "repair_surfaces", False), self.assertRaisesRegex(ValueError, "different"):
                job.refine(args, "cpu")

        self.assertEqual(checkpoints.sha256(base), original)
        source = job._load(base)
        params, result = job.load_round(folder / "scene.pth")
        n = len(source[1])
        added = result["added_gaussians"]
        self.assertTrue(0 < added <= feedback.MAX_ADDITIONS)
        self.assertLessEqual(result["rmse_after"]["real"], result["rmse_before"]["real"])
        self.assertLess(result["rmse_after"]["repair"], result["rmse_before"]["repair"])
        for i in (*range(1, 11), 13, 14, 15):
            self.assertEqual(len(params[i]), n + added)
            torch.testing.assert_close(params[i][:n], source[i], rtol=0, atol=0)
        # Every real photo has green=100. The generated 104 must affect saved appearance.
        green = SH2RGB(params[2][n:, 0, 1]) * 255
        self.assertTrue(((green > 100) & (green < 104)).all())
        cameras = params[11]["artifixer"]["cameras"]
        with np.load(folder / "confidence.npz") as archive:
            selected = archive["weights"][0] > 0
        with patch.dict(sys.modules, {"preprocess.artifixer": None}):
            before, after = [feedback.native_scenes(p, 4, cameras, "cpu") for p in (source, params)]
            probes = [cameras[i] for i in feedback.PROBES]
            old = feedback.render_sweep(before, probes, 1)[1][selected]
            _, alpha, depth = feedback.render_sweep(after, probes, 1)
            new = alpha[selected]
            self.assertTrue((old == 0).any() and ((old > 0) & (old < .75)).any())
            self.assertTrue((new > old + .01).all())
            self.assertAlmostEqual(float(new.mean()), result["mean_alpha_after"])
            np.testing.assert_allclose(depth[selected], 2., atol=1e-5)
            for t in (0, 2):
                for a, b in zip(feedback.render_sweep(before, probes, t), feedback.render_sweep(after, probes, t),
                                strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-5)

    def test_surface_conflicts_and_missing_real_support_never_seed_geometry(self):
        args, base, _ = self._real_scene(surfaces=True)
        folder = args.source / "artifixer/round-0001"
        with patch.object(artifixer, "ArtiFixer") as load:
            load.return_value.batch.side_effect = lambda jobs: [
                np.full_like(rgb, 90 if seed == 44 else 104) for rgb, a, refs, seed in jobs]
            with self.assertRaisesRegex(RuntimeError, "No verified"):
                job.refine(args, "cpu")
        self.assertFalse((folder / "scene.pth").exists())
        self.assertFalse((folder / "result.json").exists())
        params = job._load(base)
        real, cameras = feedback.camera_rig(args.source, json.loads((args.source / "capture.json").read_text()),
                                           params[11]["sparsecam4d"]["poses"], args.left)
        anchors = [feedback.Target(1, c, feedback.photograph(args.source, c, 1).astype(np.float32) / 255) for c in real]
        render = feedback.native_scenes(params, 4, real, "cpu")
        sweeps = []
        for t in range(3):
            with np.load(folder / f"sweep-{t:04d}.npz") as data:
                sweeps.append(feedback.Sweep(**data))

        def screen():
            return feedback.screen_surfaces(sweeps, cameras, 1, "cpu", anchors, render)[2]

        sweeps[2].repaired.fill(104)
        self.assertTrue(screen())
        sweeps[1].repaired[feedback.PROBES.index(9)] = 90
        self.assertFalse(screen())
        sweeps[1].repaired[feedback.PROBES.index(9)] = 104
        # 104 agrees separately with 100 and 126, but the two photos disagree.
        with patch.object(anchors[0], "rgb", np.full_like(anchors[0].rgb, 126 / 255)):
            self.assertFalse(screen())
        sweeps[1].alpha[0] = 0
        self.assertFalse(screen())

    def test_surface_candidate_must_not_damage_another_real_camera_after_compositing(self):
        # Within the color tolerance for individual seeds, but extra opacity
        # over a darker real observation increases the composited image error.
        args, base, _ = self._real_scene(surfaces=True, third_rgb=(81, 81, 81))
        original = checkpoints.sha256(base)
        folder = args.source / "artifixer/round-0001"
        with patch.object(artifixer, "ArtiFixer") as load:
            load.return_value.batch.side_effect = lambda jobs: [np.full_like(rgb, 104) for rgb, *_ in jobs]
            with self.assertRaisesRegex(RuntimeError, "real-camera RGB error increased"):
                job.refine(args, "cpu")
        self.assertGreater(json.loads((folder / "support.json").read_text())[0]["seeds"], 0)
        self.assertFalse((folder / "scene.pth").exists())
        self.assertFalse((folder / "result.json").exists())
        self.assertEqual(checkpoints.sha256(base), original)

    def test_resume_refuses_unmarked_or_other_model_requests_without_rewriting_them(self):
        args, _, _ = self._real_scene()
        with (patch.object(job, "_stage", side_effect=RuntimeError("before inference")),
              self.assertRaisesRegex(RuntimeError, "before inference")):
            job.refine(args, "cpu")
        manifest = args.source / "artifixer/round-0001/request.json"
        old = json.loads(manifest.read_text())
        for field in ("model", "wan21_repo", "weights", "weights_sha256", "quantization"):
            del old[field]
        old["wan21"] = "0fad780a534b6463e45facd96134c9f345acfa5b"
        args.resume = True
        with patch.object(job, "_load") as load:
            for request in (old, dict(old, model="1.3b")):
                text = job._json(request)
                manifest.write_text(text)
                for model, baseline in ((None, None), ("14b", 2.)):
                    with (patch.multiple(args, model=model, baseline_m=baseline),
                          self.assertRaisesRegex(ValueError, "Incompatible ArtiFixer request.*14b")):
                        job.refine(args, "cpu")
                self.assertEqual(manifest.read_text(), text)
            load.assert_not_called()

    def test_round_resume_and_independent_render_preserve_real_checkpoint(self):
        args, base, calls = self._real_scene()
        original = checkpoints.sha256(base)
        folder = args.source / "artifixer/round-0001"
        self.enterContext(patch.object(artifixer, "ArtiFixer", autospec=True))
        model = artifixer.ArtiFixer.return_value
        seen = []

        def repair(rgb, alpha, references, seed):
            self.assertEqual(rgb.shape, (25, 32, 64, 3))
            self.assertEqual(float(alpha[12, 0, 0]), .75)
            np.testing.assert_array_equal(references[:, 0, 0, 2], [101, 102])
            self.assertEqual(references[0, 0, 0, 0], 98 + (seed - 42) % 4)
            seen.append(seed)
            if len(seen) == 2:
                raise RuntimeError("interrupted")
            return np.full_like(rgb, 102)

        model.batch.side_effect = lambda jobs: [repair(*j) for j in jobs]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            job.refine(args, "cpu")
        self.assertFalse((folder / "scene.pth").exists())
        args.resume = True
        args.model = "14b"
        with patch.object(args, "caption", "Changed"), self.assertRaisesRegex(ValueError, "different"):
            job.refine(args, "cpu")
        with patch.object(job, "BNB_VERSION", "changed"), self.assertRaisesRegex(ValueError, "different"):
            job.refine(args, "cpu")
        job.refine(args, "cpu")
        self.assertEqual(seen, [42, 43, 42, 43, 44, 45])
        self.assertEqual([ts for ts, _, _ in calls[:25]], [0.] * 25)
        np.testing.assert_allclose([x for _, x, _ in calls[:25]], np.linspace(.25, .5, 25), rtol=1e-6)
        self.assertEqual({ts for ts, _, _ in calls}, {0., 2.5, 5., 7.5})
        first = folder / "scene.pth"
        params, receipt = job.load_round(first)
        self.assertEqual(params[11]["artifixer"]["cameras"][0]["cy"], 15.5)
        self.assertGreater(receipt["generated_dc_entries"], 0)
        self.assertNotIn("sparsecam4d", params[11])
        source = job._load(base)
        for i in range(len(params)):
            if i not in (2, 11):
                torch.testing.assert_close(params[i], source[i], rtol=0, atol=0)
        self.assertTrue(params[2].ne(source[2]).any())
        self.assertEqual(checkpoints.sha256(base), original)
        with np.load(folder / "confidence.npz") as saved:
            self.assertEqual(saved["weights"].shape, (2, 7, 32, 64))
            self.assertTrue(saved["weights"].any())
        job.refine(args, "cpu")
        self.assertEqual(len(seen), 6)
        link = self.root / "linked.pth"
        link.hardlink_to(first)
        with self.assertRaisesRegex(ValueError, "unsafe ArtiFixer"):
            job.load_round(first)
        with self.assertRaisesRegex(ValueError, "Refusing linked"):
            job.refine(args, "cpu")
        link.unlink()
        args.resume = False
        args.model = None
        with self.assertRaisesRegex(ValueError, "exists"):
            job.refine(args, "cpu")
        args.round = 2
        job.refine(args, "cpu")
        second = args.source / "artifixer/round-0002/scene.pth"
        updated, _ = job.load_round(second)
        self.assertEqual(updated[11]["artifixer"]["parent_sha256"], checkpoints.sha256(first))
        self.assertTrue(updated[2].ne(params[2]).any())
        self.assertEqual(checkpoints.sha256(base), original)
        render = SimpleNamespace(source=second, frame=3, render_to=self.root / "render")
        with patch.dict(sys.modules, {"preprocess.artifixer": None}):
            job.render_only(render, "cpu")
        self.assertEqual(len(list(render.render_to.glob("*.png"))), 25)
        self.assertTrue(all(rgb_only for _, _, rgb_only in calls[-25:]))
        second.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Changed ArtiFixer"):
            job.load_round(second)

    def test_no_admissible_repair_never_publishes_a_checkpoint(self):
        args, base, _ = self._real_scene()
        other, _, _ = self._real_scene(name="supported")
        with patch.object(artifixer, "ArtiFixer") as load:
            model = load.return_value
            model.batch.side_effect = lambda jobs: [np.full_like(rgb, 102 if model.set_scene.called else 248)
                                                    for rgb, *_ in jobs]
            with self.assertRaisesRegex(RuntimeError, "No verified"):
                job.refine(args, "cpu", following=[other])
        job.load_round(other.source / "artifixer/round-0001/scene.pth")
        folder = args.source / "artifixer/round-0001"
        self.assertTrue((folder / "support.json").is_file())
        self.assertFalse((folder / "scene.pth").exists())
        self.assertFalse((folder / "result.json").exists())
        args.resume = True
        (folder / "sweep-0000.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed ArtiFixer sweep"):
            job.refine(args, "cpu")
        base.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "No valid recovery"):
            job.refine(args, "cpu")
