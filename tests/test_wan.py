"""Run the pinned Wan and adapter APIs on CPU with miniature, locally initialized components."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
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
    def test_full_resolution_strips_match_native_causal_decode_including_seams(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)
        vae = AutoencoderKLWan(
            base_dim=8, decoder_base_dim=4, z_dim=48, num_res_blocks=2, is_residual=True,
            in_channels=12, out_channels=12, patch_size=2, scale_factor_spatial=16,
        ).eval()
        for height, width, frames in ((736, 1280, 17), (352, 1184, 9)):
            with self.subTest(size=(width, height), frames=frames):
                z = torch.randn(1, 48, 1 + frames // 4, height // 16, width // 16)
                expected = vae.decode(z).sample
                with patch.object(vae, "decode", side_effect=AssertionError("unbounded full-frame decode")):
                    actual = wan.decode_video(vae, z)
                self.assertEqual(actual.shape, (1, 3, frames, height, width))
                for frame in range(frames):
                    torch.testing.assert_close(actual[:, :, frame], expected[:, :, frame], rtol=1e-5, atol=1e-5)

    def test_local_pipeline_conditions_on_the_entire_clip_and_freezes_observations(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with (TemporaryDirectory() as directory, patch.object(wan, "WAN_DIR", Path(directory)),
              patch.object(wan, "LORA_DIR", Path(directory))):
            pipe = tiny_pipeline()
            pipe.save_pretrained(directory, max_shard_size="512KB")
            (Path(directory) / "text_encoder/model.safetensors").unlink()
            pipe.text_encoder.save_pretrained(Path(directory) / "text_encoder", max_shard_size="16KB")
            tiny_adapter(Path(directory))
            loaded = {}
            load = wan.load_component

            def track(cls, folder, device, dtype):
                if folder != "text_encoder":
                    self.assertIsNone(loaded["text_encoder"]())
                model = load(cls, folder, device, dtype)
                self.assertEqual(model.hf_device_map, {"": device})
                loaded[folder] = weakref.ref(model)
                return model

            with (patch.object(wan, "load_component", track),
                  patch.object(wan, "encode_prompt", wraps=wan.encode_prompt) as encode):
                refine = wan.WanRefiner(device="cpu")
            encode.assert_called_once()
            self.assertIs(loaded["transformer"](), refine.transformer)
            self.assertIs(loaded["vae"](), refine.vae)
            self.assertEqual(refine.transformer.dtype, torch.bfloat16)
            self.assertEqual(refine.vae.dtype, torch.float32)
            with torch.inference_mode():
                pipe.text_encoder.eval().bfloat16()
                expected, _ = pipe.encode_prompt(
                    prompt="Continuous real footage from a fixed camera, natural detail and consistent motion.",
                    do_classifier_free_guidance=False, max_sequence_length=512,
                    device=torch.device("cpu"), dtype=torch.bfloat16,
                )
                torch.testing.assert_close(refine.prompt, expected, rtol=0, atol=0)
            base = pipe.transformer.blocks[29].attn2.to_out[0].weight.detach().bfloat16().float()
            base[2, 1] += 30 / 32 * 8 / 16
            torch.testing.assert_close(refine.transformer.blocks[29].attn2.to_out[0].weight, base.bfloat16())
        video = np.zeros((5, 32, 64, 3), dtype=np.uint8)
        video[1:] = 155
        observed = np.ones(video.shape[:3], dtype=bool)
        observed[4, :, 32:] = False
        with torch.inference_mode():
            pixels = torch.from_numpy(video).float().permute(3, 0, 1, 2)[None] / 127.5 - 1
            reference = ((refine.vae.encode(pixels).latent_dist.mode() - 0.25) / 0.5).bfloat16()
        with (patch.object(refine.transformer, "forward", wraps=refine.transformer.forward) as forward,
              patch.object(torch.nn.Module, "to", side_effect=AssertionError("module moved between windows")),
              patch.object(torch.cuda, "empty_cache", side_effect=AssertionError("allocator cache flushed"))):
            output = refine(video, observed)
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
        # Hold the noise and input fixed. A hint pulls toward, but never locks, the clean latent.
        refine.generator.manual_seed(42)
        with patch.object(refine.transformer, "forward", wraps=refine.transformer.forward) as guided:
            refine(video, observed, hints=~observed)
        baseline = forward.call_args_list[0].kwargs["hidden_states"].float()
        guided_input = guided.call_args_list[0].kwargs["hidden_states"].float()
        ratio = (guided_input - reference).norm() / (baseline - reference).norm()
        self.assertAlmostEqual(ratio.item(), .75, delta=.02)
        self.assertEqual(guided.call_args_list[0].kwargs["timestep"][0, 3].item(), 999)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            refine(video, observed, hints=observed)
        with self.assertRaisesRegex(ValueError, "4k"):
            refine(video[:-1], observed[:-1])
        with self.assertRaisesRegex(ValueError, "multiples of 32"):
            refine(video[:, :, :-1], observed[:, :, :-1])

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
