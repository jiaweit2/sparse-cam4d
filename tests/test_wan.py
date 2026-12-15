"""Run the pinned Wan and adapter APIs on CPU with miniature, locally initialized components."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
import numpy as np
from safetensors.torch import save_file
from tokenizers import Tokenizer, models
import torch
from transformers import T5TokenizerFast, UMT5Config, UMT5EncoderModel

from preprocess import wan


def tiny_pipeline():
    tokenizer = T5TokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"<pad>": 0, "<unk>": 1, "</s>": 2}, unk_token="<unk>")),
        extra_ids=0,
    )
    text = UMT5EncoderModel(UMT5Config(
        vocab_size=8, d_model=32, d_kv=16, d_ff=32, num_layers=1, num_heads=2, tie_word_embeddings=False,
    ))
    vae = AutoencoderKLWan(
        base_dim=8, decoder_base_dim=8, z_dim=48, num_res_blocks=1, is_residual=True,
        in_channels=12, out_channels=12, patch_size=2, scale_factor_spatial=16,
        latents_mean=[0.25] * 48, latents_std=[0.5] * 48,
    )
    transformer = WanTransformer3DModel(
        num_attention_heads=2, attention_head_dim=16, in_channels=48, out_channels=48,
        ffn_dim=48, num_layers=30, text_dim=32, freq_dim=16,
    )
    scheduler = UniPCMultistepScheduler(use_flow_sigmas=True, flow_shift=5.0, prediction_type="flow_prediction")
    return WanPipeline(tokenizer=tokenizer, text_encoder=text, vae=vae, scheduler=scheduler,
                       transformer=transformer, expand_timesteps=True)


def tiny_adapter(folder):
    names, tensors = [], {}
    for i in range(30):
        for j, suffix in enumerate(["self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                                    "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o",
                                    "ffn.0", "ffn.2"]):
            name = f"blocks.{i}.{suffix}"
            names.append(name)
            a = torch.zeros(64, 48 if suffix == "ffn.2" else 32)
            b = torch.zeros(48 if suffix == "ffn.0" else 32, 64)
            a[0, 1], b[2, 0] = (i + 1) / 32, (j + 1) / 16
            tensors[f"base_model.model.{name}.lora_A.weight"] = a
            tensors[f"base_model.model.{name}.lora_B.weight"] = b
    (folder / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": "Wan-AI/Wan2.2-TI2V-5B", "peft_type": "LORA",
        "r": 64, "lora_alpha": 64, "bias": "none", "use_dora": False, "use_rslora": False,
        "fan_in_fan_out": False, "rank_pattern": {}, "alpha_pattern": {}, "target_modules": names,
    }))
    (folder / "inference_overrides.yaml").write_text(
        "algorithm: {generator_is_causal: false}\nmodel_kwargs: {local_attn_size: -1, timestep_shift: 5.0}\n"
        "inference: {sampling_steps: 4}\n"
    )
    save_file(tensors, folder / "adapter_model.safetensors")
    return tensors


class WanTests(unittest.TestCase):
    @torch.inference_mode()
    def test_selective_ffn_replays_failed_window_in_fp32_with_identical_conditioning_and_noise(self):
        pipe = tiny_pipeline()
        refine = wan.WanRefiner.__new__(wan.WanRefiner)
        refine.device = torch.device("cpu")
        refine.vae = pipe.vae.eval()
        refine.transformer = deepcopy(pipe.transformer.eval().half())
        refine.mean, refine.std = 0., 1.
        refine.scheduler = pipe.scheduler
        refine.prompt = torch.rand(1, 8, 32)
        refine.generator = torch.Generator().manual_seed(12)
        wan.compact_weights(refine.transformer)
        video = np.full((5, 32, 64, 3), 124, dtype=np.uint8)
        mask = np.ones(video.shape[:-1], bool)
        mask[1:, :, 32:] = False
        reference = refine(video, mask)
        expected_state = refine.generator.get_state()
        refine.generator.manual_seed(12)
        refine.transformer = pipe.transformer
        refine.ffn_linears = wan.compact_weights(refine.transformer, fp16_ffn=True)
        allowed = {layer.weight for layer in refine.ffn_linears}
        block = refine.transformer.blocks[0]
        calls = []

        class Observe(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is wan.F.linear:
                    if args[1].dtype == torch.float16:
                        assert args[1] in allowed
                    calls.append((args[0].dtype, args[1].dtype))
                if func is wan.F.scaled_dot_product_attention:
                    assert all(t.dtype == torch.float32 for t in args[:3])
                return func(*args, **(kwargs or {}))

        passes = []

        def overflow(module, inputs, output):
            passes.append(output.dtype)
            if len(passes) == 3:
                return torch.full_like(output, float("inf"))

        with (Observe(), block.ffn.register_forward_hook(overflow),
              patch.object(refine.scheduler, "add_noise", wraps=refine.scheduler.add_noise) as noisy,
              patch("builtins.print") as log):
            actual = refine(video, mask)
        self.assertEqual(calls.count((torch.float16, torch.float16)), 3 * 30 * 2)
        self.assertEqual(passes, [torch.float32] * 7)
        self.assertIn("same noise", log.call_args.args[0])
        self.assertIs(noisy.call_args_list[0].args[1], noisy.call_args_list[1].args[1])
        torch.testing.assert_close(refine.generator.get_state(), expected_state)
        np.testing.assert_array_equal(actual, reference)
        with (block.ffn.register_forward_hook(lambda m, args, out: torch.full_like(out, torch.nan)),
              self.assertRaisesRegex(FloatingPointError, "Non-finite")):
            refine(video, mask)

    def test_per_device_tile_selection_and_oom_retry(self):
        device = torch.device("cuda:1")
        with patch.object(torch.cuda, "mem_get_info") as memory:
            self.assertEqual(wan.vae_tile_size(device, "256"), 256)
            memory.assert_not_called()
            for free, tile in ((2, 256), (3, 320), (5, 384)):
                memory.return_value = (free * 1024**3, 15 * 1024**3)
                self.assertEqual(wan.vae_tile_size(device, "auto"), tile)
                memory.assert_called_with(device)
        refiner = wan.WanRefiner.__new__(wan.WanRefiner)
        refiner.device, refiner.tile_size, refiner.vae = device, 384, Mock()
        video = torch.rand(1, 3, 5, 320, 640)
        sizes = []

        def encode(tile):
            sizes.append(tile.shape[-1])
            if len(sizes) == 2:
                raise torch.cuda.OutOfMemoryError("tile")
            return tile[:, :, ::4, ::16, ::16]

        with patch.object(torch.cuda, "empty_cache") as release:
            latent = refiner._tiled(video, encode)
            refiner.vae.clear_cache.assert_called_once()
            release.assert_called_once()
            self.assertEqual(refiner.tile_size, 256)
            self.assertEqual(sizes[0], 384)
            self.assertLessEqual(max(sizes[2:]), 256)
            torch.testing.assert_close(latent, video[:, :, ::4, ::16, ::16])
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                refiner._tiled(video, Mock(side_effect=torch.cuda.OutOfMemoryError))
            release.assert_called_once()

    def test_local_pipeline_conditions_on_the_entire_clip_and_freezes_observations(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with (TemporaryDirectory() as directory, patch.object(wan, "WAN_DIR", Path(directory)),
              patch.object(wan, "LORA_DIR", Path(directory))):
            pipe = tiny_pipeline()
            with torch.no_grad():
                pipe.text_encoder.bfloat16()
                pipe.text_encoder.shared.weight[:, 0] = 100_000  # outside FP16 range
            pipe.save_pretrained(directory, max_shard_size="512KB")
            (Path(directory) / "text_encoder/model.safetensors").unlink()
            pipe.text_encoder.save_pretrained(Path(directory) / "text_encoder", max_shard_size="16KB")
            tiny_adapter(Path(directory))
            loaded = {}
            text_stages = []
            load = wan.load_component

            def check_stage(module, inputs, output):
                if text_stages:
                    self.assertTrue(all(p.is_meta for p in text_stages[-1].parameters()))
                if isinstance(module, torch.nn.Embedding):
                    self.assertEqual(module.weight.device.type, "cpu")
                    self.assertEqual(module.weight.dtype, torch.bfloat16)
                else:
                    self.assertTrue(all(p.dtype == torch.float32 and not p.is_meta for p in module.parameters()))
                    self.assertEqual(inputs[0].dtype, torch.float32)
                text_stages.append(module)

            def track(cls, folder, device, dtype):
                if folder != "text_encoder":
                    self.assertIsNone(loaded["text_encoder"]())
                model = load(cls, folder, device, dtype)
                self.assertEqual(model.hf_device_map, {"": device})
                loaded[folder] = weakref.ref(model)
                if folder == "text_encoder":
                    for layer in (model.shared, *model.encoder.block, model.encoder.final_layer_norm):
                        layer.register_forward_hook(check_stage)
                return model

            with (patch.object(wan, "load_component", track),
                  patch.object(wan, "encode_prompt", wraps=wan.encode_prompt) as encode):
                refine = wan.WanRefiner(device="cpu")
            encode.assert_called_once()
            self.assertEqual(len(text_stages), 3)
            self.assertTrue(all(p.is_meta for p in text_stages[-1].parameters()))
            self.assertIs(loaded["transformer"](), refine.transformer)
            self.assertIs(loaded["vae"](), refine.vae)
            self.assertEqual(refine.transformer.blocks[0].attn1.to_q.weight.dtype, torch.float16)
            self.assertEqual(refine.vae.encoder.conv_in.weight.dtype, torch.float16)
            with torch.inference_mode():
                pipe.text_encoder.eval().float()
                expected, _ = pipe.encode_prompt(
                    prompt="Continuous real footage from a fixed camera, natural detail and consistent motion.",
                    do_classifier_free_guidance=False, max_sequence_length=512,
                    device=torch.device("cpu"), dtype=torch.float32,
                )
                torch.testing.assert_close(refine.prompt, expected, rtol=0, atol=0)
            base = pipe.transformer.blocks[29].attn2.to_out[0].weight.detach().half().float()
            base[2, 1] += 30 / 32 * 8 / 16
            torch.testing.assert_close(refine.transformer.blocks[29].attn2.to_out[0].weight, base.half())
        video = np.zeros((5, 32, 64, 3), dtype=np.uint8)
        video[1:] = 155
        observed = np.ones(video.shape[:3], dtype=bool)
        observed[4, :, 32:] = False
        with torch.inference_mode():
            pixels = torch.from_numpy(video).float().permute(3, 0, 1, 2)[None] / 127.5 - 1
            reference = (refine.vae.encode(pixels).latent_dist.mode() - 0.25) / 0.5
        move = torch.nn.Module.to

        def cast_only(module, *args, **kwargs):
            self.assertFalse(args or "device" in kwargs, "module moved between windows")
            return move(module, *args, **kwargs)

        with (patch.object(refine.transformer, "forward", wraps=refine.transformer.forward) as forward,
              patch.object(wan, "_wan_attention", wraps=wan._wan_attention) as attention,
              patch.object(torch.nn.Module, "to", cast_only),
              patch.object(wan, "load_component", side_effect=AssertionError("reloaded a checkpoint")),
              patch.object(torch.cuda, "empty_cache", side_effect=AssertionError("allocator cache flushed"))):
            output = refine(video, observed)
            self.assertEqual(attention.call_count, 4 * 30 * 2)  # Self and cross attention in every block.
            longer = np.repeat(video[:1], 17, axis=0)
            self.assertEqual(refine(longer, np.repeat(observed[-1:], 17, axis=0)).shape, longer.shape)
        self.assertEqual(output.shape, video.shape)
        self.assertEqual(output.dtype, np.uint8)
        self.assertEqual([call.kwargs["timestep"][0, 3].item() for call in forward.call_args_list],
                         [999, 937, 833, 624] * 2)
        self.assertTrue(all(c.kwargs["encoder_hidden_states"] is refine.prompt for c in forward.call_args_list))
        for call in forward.call_args_list[:4]:
            values, ts = call.kwargs["hidden_states"], call.kwargs["timestep"]
            self.assertEqual(values.shape, (1, 48, 2, 2, 4))
            self.assertEqual(ts.shape, (1, 4))
            self.assertTrue((ts[0, :3] == 0).all())
            torch.testing.assert_close(values[:, :, 0], reference[:, :, 0])
            torch.testing.assert_close(values[:, :, 1, :, :2], reference[:, :, 1, :, :2])
            self.assertFalse(torch.equal(values[:, :, 1, :, 2:], reference[:, :, 1, :, 2:]))
        with self.assertRaisesRegex(ValueError, "4k"):
            refine(video[:-1], observed[:-1])
        with self.assertRaisesRegex(ValueError, "multiples of 32"):
            refine(video[:, :, :-1], observed[:, :, :-1])

    def test_math_attention_slices_queries_but_keeps_all_keys_and_values(self):
        q, k, v = torch.randn(3, 1, 2, 19, 16)
        with wan.turing_attention():
            expected = wan.F.scaled_dot_product_attention(q, k, v, scale=0.3)
            with (patch.object(wan, "MAX_SCORE_BYTES", 2 * 19 * 4 * 7),
                  patch.object(wan.F, "scaled_dot_product_attention", wraps=wan.F.scaled_dot_product_attention) as sdpa):
                actual = wan._wan_attention(q, k, v, scale=0.3)
            self.assertEqual([call.args[0].shape[-2] for call in sdpa.call_args_list], [7, 7, 5])
            self.assertTrue(all(call.args[1] is k and call.args[2] is v for call in sdpa.call_args_list))
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        # Check the full token count without allocating a dense 2 GB score tensor.
        full = torch.empty(1, 24, 4600, 128, device="meta")
        with patch.object(wan.F, "scaled_dot_product_attention", side_effect=lambda q, k, v: q) as sdpa:
            self.assertEqual(wan._wan_attention(full, full, full).shape, full.shape)
        for call in sdpa.call_args_list:
            self.assertLessEqual(call.args[0].size(-2) * 24 * 4600 * 4, 128 * 1024**2)

    def test_full_720p_window_uses_bounded_tiles_and_four_full_clip_steps(self):
        refine = wan.WanRefiner.__new__(wan.WanRefiner)
        refine.device = torch.device("cpu")
        refine.generator = torch.Generator().manual_seed(42)
        refine.prompt = torch.zeros(1, 512, 32)
        refine.mean, refine.std = 0., 1.
        refine.scheduler = UniPCMultistepScheduler(use_flow_sigmas=True, flow_shift=5., prediction_type="flow_prediction")
        video = np.empty((17, 736, 1280, 3), dtype=np.uint8)
        video[:] = np.arange(17, dtype=np.uint8)[:, None, None, None]
        video[:, -16:, -16:] = 245
        observed = np.ones(video.shape[:-1], dtype=bool)
        observed[1:, :32, :32] = False
        timesteps = []

        def encode(tile):
            self.assertEqual(tile.size(2), 17)
            self.assertLessEqual(max(tile.shape[-2:]), 256)
            latent = tile[:, :1, ::4, ::16, ::16].expand(-1, 48, -1, -1, -1)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

        def denoise(hidden_states, timestep, **kwargs):
            self.assertEqual(hidden_states.shape, (1, 48, 5, 46, 80))
            self.assertEqual(timestep.shape, (1, 4600))
            self.assertEqual(timestep.count_nonzero(), 4)
            timesteps.append(timestep.max().item())
            return (torch.zeros_like(hidden_states),)

        def decode(tile):
            self.assertEqual(tile.size(2), 5)
            self.assertLessEqual(max(tile.shape[-2:]), 16)
            frames = tile[:, :3].repeat_interleave(4, 2)[:, :, 3:]
            return SimpleNamespace(sample=frames.repeat_interleave(16, -1).repeat_interleave(16, -2))

        refine.vae = SimpleNamespace(encode=encode, decode=decode)
        refine.transformer = denoise
        result = refine(video, observed)
        self.assertEqual(timesteps, [999, 937, 833, 624])
        self.assertEqual(result.shape, video.shape)
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result[::4, 32:], video[::4, 32:])

    def test_tiles_bound_spatial_work_and_keep_all_frames_and_edge_pixels(self):
        video = torch.arange(17 * 736 * 1280, dtype=torch.float32).view(1, 1, 17, 736, 1280)

        def encode(tile):
            self.assertEqual(tile.size(2), 17)
            self.assertLessEqual(max(tile.shape[-2:]), tile_size)
            return tile[:, :, ::4, ::16, ::16]

        def decode(tile):
            self.assertEqual(tile.size(2), 5)
            self.assertLessEqual(max(tile.shape[-2:]), tile_size // 16)
            return tile.repeat_interleave(16, -1).repeat_interleave(16, -2)

        for tile_size in (256, 320, 384):
            encoded = wan.tiled_vae(video, encode, tile_size=tile_size)
            torch.testing.assert_close(encoded, video[:, :, ::4, ::16, ::16])
            decoded = wan.tiled_vae(encoded, decode, decode=True, tile_size=tile_size)
            torch.testing.assert_close(decoded, encoded.repeat_interleave(16, -1).repeat_interleave(16, -2))

    @torch.inference_mode()
    def test_tiled_residual_vae_handles_first_frame_and_partial_tiles(self):
        vae = tiny_pipeline().vae.eval()
        wan.compact_weights(vae)
        video = torch.zeros(1, 3, 5, 32, 288)
        latent = wan.tiled_vae(video, lambda tile: vae.encode(tile).latent_dist.mode())
        self.assertEqual(latent.shape, (1, 48, 2, 2, 18))
        output = wan.tiled_vae(latent, lambda tile: vae.decode(tile).sample, decode=True)
        self.assertEqual(output.shape, video.shape)
        self.assertTrue(torch.isfinite(output).all())

    def test_reject_overflowed_compact_weights(self):
        vae = tiny_pipeline().vae.eval()
        with torch.no_grad():
            vae.encoder.conv_in.weight.fill_(1e5)
        with self.assertRaisesRegex(RuntimeError, "Non-finite.*encoder.conv_in"):
            wan.compact_weights(vae)

    def test_reject_incompatible_checkpoint_instead_of_generating_unconditioned_video(self):
        with TemporaryDirectory() as directory, patch.object(wan, "WAN_DIR", Path(directory)):
            pipe = tiny_pipeline()
            pipe.register_to_config(expand_timesteps=False)
            pipe.save_pretrained(directory)
            with self.assertRaisesRegex(RuntimeError, "Incompatible Wan2.2"):
                wan.WanRefiner(device="cpu")

    def test_native_attention_and_ffn_pairs_fuse_once_without_overwriting_base_files(self):
        transformer = tiny_pipeline().transformer
        with TemporaryDirectory() as directory, patch.object(wan, "LORA_DIR", Path(directory)):
            tiny_adapter(Path(directory))
            block = transformer.blocks[0]
            layers = [block.attn1.to_q, block.attn1.to_k, block.attn1.to_v, block.attn1.to_out[0],
                      block.attn2.to_q, block.attn2.to_k, block.attn2.to_v, block.attn2.to_out[0],
                      block.ffn.net[0].proj, block.ffn.net[2]]
            originals = [layer.weight.detach().clone() for layer in layers]
            path = Path(directory) / "adapter_model.safetensors"
            original_file = path.read_bytes()
            wan.merge_lora(transformer)
            self.assertEqual(path.read_bytes(), original_file)
            for i, (layer, expected) in enumerate(zip(layers, originals)):
                expected[2, 1] += (i + 1) / 512
                torch.testing.assert_close(layer.weight, expected)

    def test_malformed_adapter_cannot_silently_leave_a_partial_merge(self):
        transformer = tiny_pipeline().transformer
        first = transformer.blocks[0].attn1.to_q.weight.detach().clone()
        with TemporaryDirectory() as directory, patch.object(wan, "LORA_DIR", Path(directory)):
            tensors = tiny_adapter(Path(directory))
            last = "base_model.model.blocks.29.ffn.2.lora_B.weight"
            path = Path(directory) / "adapter_model.safetensors"
            for bad in (torch.full((32, 64), torch.nan), torch.zeros(32, 1), None):
                if bad is None:
                    tensors.pop(last)
                else:
                    tensors[last] = bad
                save_file(tensors, path)
                with self.assertRaisesRegex(ValueError, "LoRA"):
                    wan.merge_lora(transformer)
                torch.testing.assert_close(transformer.blocks[0].attn1.to_q.weight, first)


if __name__ == "__main__":
    unittest.main()
