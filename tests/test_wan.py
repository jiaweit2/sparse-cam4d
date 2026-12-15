"""Run the pinned Wan APIs on CPU with miniature, locally initialized components."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
import numpy as np
from tokenizers import Tokenizer, models
import torch
from transformers import T5TokenizerFast, UMT5Config, UMT5EncoderModel

from preprocess import runtime, wan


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
        ffn_dim=32, num_layers=1, text_dim=32, freq_dim=16,
    )
    scheduler = UniPCMultistepScheduler(use_flow_sigmas=True, flow_shift=5.0, prediction_type="flow_prediction")
    return WanPipeline(tokenizer=tokenizer, text_encoder=text, vae=vae, scheduler=scheduler,
                       transformer=transformer, expand_timesteps=True)


class WanTests(unittest.TestCase):
    def test_local_pipeline_conditions_on_the_entire_clip_and_freezes_observations(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory, patch.object(wan, "WAN_DIR", Path(directory)):
            tiny_pipeline().save_pretrained(directory, max_shard_size="32KB")
            refine = wan.WanRefiner(device="cpu")
        video = np.zeros((5, 32, 64, 3), dtype=np.uint8)
        video[1:] = 155
        observed = np.ones(video.shape[:3], dtype=bool)
        observed[4, :, 32:] = False
        with torch.inference_mode():
            pixels = torch.from_numpy(video).float().permute(3, 0, 1, 2)[None] / 127.5 - 1
            reference = ((refine.vae.encode(pixels).latent_dist.mode() - 0.25) / 0.5).bfloat16()
        with patch.object(refine.transformer, "forward", wraps=refine.transformer.forward) as forward:
            output = refine(video, observed)
        self.assertEqual(output.shape, video.shape)
        self.assertEqual(output.dtype, np.uint8)
        self.assertEqual(forward.call_count, 10)
        for call in forward.call_args_list:
            values, ts = call.kwargs["hidden_states"], call.kwargs["timestep"]
            self.assertEqual(values.shape, (1, 48, 2, 2, 4))
            self.assertEqual(ts.shape, (1, 4))
            self.assertTrue((ts[0, :3] == 0).all())
            self.assertTrue(0 < ts[0, 3] < 600)
            torch.testing.assert_close(values[:, :, 0], reference[:, :, 0])
            torch.testing.assert_close(values[:, :, 1, :, :2], reference[:, :, 1, :, :2])
            self.assertFalse(torch.equal(values[:, :, 1, :, 2:], reference[:, :, 1, :, 2:]))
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

    def test_download_only_pinned_vggt_and_complete_5b_snapshot(self):
        with (patch("huggingface_hub.hf_hub_download") as download,
              patch.object(runtime.shutil, "disk_usage") as disk):
            disk.return_value.free = 0
            with self.assertRaisesRegex(RuntimeError, "Insufficient disk"):
                runtime.download_weights()
            download.assert_not_called()
            disk.return_value.free = 50_000_000_000
            runtime.download_weights()
        self.assertEqual({c.args[0] for c in download.call_args_list}, {"facebook/VGGT-1B", runtime.WAN_REPO})
        files = set()
        for call in download.call_args_list:
            if call.args[0] == runtime.WAN_REPO:
                self.assertEqual(call.kwargs["revision"], runtime.WAN_REVISION)
                self.assertEqual(call.kwargs["local_dir"], runtime.WEIGHTS / runtime.WAN_REPO / runtime.WAN_REVISION)
                files.add(call.args[1])
        self.assertIn("vae/diffusion_pytorch_model.safetensors", files)
        self.assertIn("tokenizer/spiece.model", files)
        self.assertIn("scheduler/scheduler_config.json", files)
        self.assertEqual(len([f for f in files if f.endswith(".safetensors")]), 9)


if __name__ == "__main__":
    unittest.main()
