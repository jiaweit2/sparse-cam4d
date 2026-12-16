"""Offline dual-T4 contract tests; opt in to the full CUDA smoke with SPARSECAM4D_WAN_T4_SMOKE=1."""
from contextlib import nullcontext
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import torch

from preprocess import wan, wan_t4
from tests.test_wan import tiny_adapter, tiny_pipeline


class DualT4Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4"))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)

    def test_preflight_checks_each_t4_and_exercises_efficient_attention_before_loading(self):
        first, second = torch.device("cuda:0"), torch.device("cuda:1")
        t4 = SimpleNamespace(name="Tesla T4", major=7, minor=5)
        idle = (14806 * 2**20, 14911 * 2**20)
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "device_count", return_value=1) as count,
              patch.object(torch.cuda, "get_device_properties", return_value=t4) as gpu,
              patch.object(torch.cuda, "mem_get_info", return_value=idle) as memory,
              patch.object(wan, "load_component", side_effect=AssertionError("premature weight loading"))):
            with self.assertRaisesRegex(RuntimeError, "two visible"):
                wan.WanRefiner()
            count.return_value = 2
            gpu.side_effect = [t4, SimpleNamespace(name="P100", major=6, minor=0)]
            with self.assertRaisesRegex(RuntimeError, "SM 7.5.*cuda:1"):
                wan.WanRefiner()
            gpu.side_effect = None
            memory.side_effect = [idle, (12 * 2**30, idle[1])]
            with self.assertRaisesRegex(RuntimeError, "free per GPU.*cuda:1"):
                wan.WanRefiner()
            memory.side_effect = None
            with (patch.object(torch, "zeros", side_effect=lambda *shape, **kw: torch.empty(*shape, device="meta")),
                  patch.object(wan.F, "scaled_dot_product_attention", return_value=torch.tensor(0.)) as sdpa):
                self.assertEqual(wan_t4.devices(torch.device("cuda")), (first, second))
                self.assertEqual(sdpa.call_args.args[0].shape, (1, 24, 4600, 128))
                sdpa.side_effect = RuntimeError("no available kernel")
                with self.assertRaisesRegex(RuntimeError, "memory-efficient.*cuda:1"):
                    wan_t4.devices(second)

    def test_oom_names_the_stage_and_both_independent_memory_budgets(self):
        with (patch.object(torch.cuda, "mem_get_info", side_effect=[(4 * 2**30, 15 * 2**30), (0, 15 * 2**30)]),
              patch.object(torch.cuda, "max_memory_allocated", return_value=12 * 2**30),
              self.assertRaisesRegex(RuntimeError, "VAE decode.*cuda:0: 4.00.*cuda:1: 0.00.*allocation failed"),
              wan_t4.stage("VAE decode", torch.device("cuda:0"), torch.device("cuda:1"))):
            raise torch.cuda.OutOfMemoryError("allocation failed")

    def local_model(self, *, enhanced):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(wan, "WAN_DIR", directory))
        self.enterContext(patch.object(wan, "LORA_DIR", directory))
        pipe = tiny_pipeline()
        with torch.no_grad():
            pipe.text_encoder.bfloat16()
            pipe.text_encoder.shared.weight[:, 0] = 100_000  # Finite in UMT5, not FP16.
        pipe.save_pretrained(directory)
        tiny_adapter(directory)

        # Indexed CPU destinations let us distinguish both cards at each transfer.
        dit, vae = torch.device("cpu:0"), torch.device("cpu:1")
        self.enterContext(patch.object(wan_t4, "devices", return_value=(dit, vae)))
        self.enterContext(patch.object(wan_t4, "memory", side_effect=str))
        load = wan.load_component
        loaded = {}

        def check_block(layer, inputs, output):
            self.assertTrue(loaded["text_encoder"]().shared.weight.is_meta)
            self.assertEqual(inputs[0].dtype, torch.float32)
            self.assertTrue(all(p.dtype == torch.float32 for p in layer.parameters()))

        def track(cls, folder, device, dtype):
            if folder != "text_encoder":
                self.assertIsNone(loaded["text_encoder"]())
            self.assertEqual(device, {"text_encoder": torch.device("cpu"), "transformer": dit, "vae": vae}[folder])
            model = load(cls, folder, torch.device("cpu"), dtype)
            loaded[folder] = weakref.ref(model)
            if folder == "text_encoder":
                model.encoder.block[0].register_forward_hook(check_block)
            return model

        pipe.text_encoder.float().eval()
        encode = wan.WanPipeline.encode_prompt

        def check_prompt(pipeline, **kwargs):
            prompt, negative = encode(pipeline, **kwargs)
            reference, _ = encode(pipe, **kwargs)
            torch.testing.assert_close(prompt, reference, rtol=0, atol=0)
            return prompt, negative

        with patch.object(wan, "load_component", track), patch.object(wan.WanPipeline, "encode_prompt", check_prompt):
            refine = wan.WanRefiner(enhanced=enhanced)
        return refine, pipe

    @torch.inference_mode()
    def test_fp32_text_matches_reference_and_uses_resident_models_for_both_passes(self):
        refine, pipe = self.local_model(enhanced=True)
        self.assertEqual(refine.prompt.dtype, torch.float16)
        self.assertEqual(refine.vae.dtype, torch.float32)
        self.assertEqual(refine.transformer.dtype, torch.float16)
        self.assertEqual(refine.transformer.scale_shift_table.dtype, torch.float32)
        base = pipe.transformer.blocks[29].attn2.to_out[0].weight.half().float()
        base[2, 1] += 30 / 32 * 8 / 16
        torch.testing.assert_close(refine.transformer.blocks[29].attn2.to_out[0].weight, base.half())

        video = np.zeros((17, 32, 64, 3), dtype=np.uint8)
        observed = np.ones(video.shape[:3], dtype=bool)
        observed[1:, :, 32:] = False
        original_to = torch.Tensor.to
        copies = []

        def record(tensor, *args, **kwargs):
            if args and isinstance(args[0], torch.device) and args[0].index is not None:
                copies.append((tuple(tensor.shape), args[0]))
            return original_to(tensor, *args, **kwargs)

        with (patch.object(torch.Tensor, "to", record),
              patch.object(torch.nn.attention, "sdpa_kernel", return_value=nullcontext()) as sdpa,
              patch.object(refine.transformer, "forward", wraps=refine.transformer.forward) as forward,
              patch.object(torch.nn.Module, "to", side_effect=AssertionError("moved a resident model"))):
            output = refine(video, observed)
            refine.generator.manual_seed(43)
            state = refine.generator.get_state()
            spatial = refine(video, observed, hints=~observed, spatial=True)
            refine.generator.set_state(state)
            np.testing.assert_array_equal(refine(video, observed, hints=~observed, spatial=True), spatial)

        self.assertEqual((output.shape, output.dtype), (video.shape, np.uint8))
        self.assertEqual([dest for shape, dest in copies if shape == video.shape], [refine.vae_device] * 3)
        self.assertEqual([dest for shape, dest in copies if shape == (1, 48, 5, 2, 4)],
                         [refine.device, refine.vae_device] * 3)
        self.assertEqual(sdpa.call_count, 3 * 4 * 30 * 2)
        self.assertTrue(all(c.args == (torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,)
                            for c in sdpa.call_args_list))
        for i, call in enumerate(forward.call_args_list):
            args = call.kwargs
            self.assertIs(args["encoder_hidden_states"], refine.prompt if i < 4 else refine.spatial_prompt)
            self.assertEqual(args["hidden_states"].dtype, torch.float16)
            t = [999, 937, 833, 624][i % 4]
            self.assertEqual(args["timestep"].tolist(), [[0, 0, 0, t, 0, t, 0, t, 0, t]])

    @torch.inference_mode()
    def test_narrow_strips_preserve_causal_decode_and_global_attention(self):
        vae = tiny_pipeline().vae.eval()
        z = torch.randn(1, 48, 5, 4, 80)
        native = vae.decode(z).sample
        attention = vae.decoder.mid_block.attentions[0]
        local = vae.decoder.up_blocks[1]
        with (patch.object(attention, "forward", wraps=attention.forward) as forward,
              patch.object(local, "forward", wraps=local.forward) as strips):
            actual = wan.decode_video(vae, z, dual_t4=True)
        self.assertEqual([c.args[0].shape[-1] for c in forward.call_args_list], [80] * 5)
        self.assertLessEqual(max(c.args[0].shape[-1] for c in strips.call_args_list), 56)
        torch.testing.assert_close(actual.clamp(-1, 1), native, rtol=1e-5, atol=1e-5)

    @torch.inference_mode()
    def test_non_enhanced_path_rejects_overflow_at_its_source(self):
        refine, _ = self.local_model(enhanced=False)
        video = np.zeros((5, 32, 32, 3), dtype=np.uint8)
        observed = np.zeros(video.shape[:3], dtype=bool)
        with self.assertRaisesRegex(ValueError, "enhanced=True"):
            refine(video, observed, spatial=True)
        with (patch.object(wan.WanPipeline, "encode_prompt", return_value=(torch.tensor([1e6]), None)),
              self.assertRaisesRegex(FloatingPointError, "UMT5.*FP16")):
            wan.encode_prompt(torch.device("cpu"), refine.scheduler, dual_t4=True)
        bad = torch.full((1, 48, 2, 2, 2), torch.inf)
        with (patch.object(refine.scheduler, "add_noise", return_value=torch.full_like(bad, 1e6)),
              self.assertRaisesRegex(FloatingPointError, "transformer input at step 1")):
            refine(video, observed)
        with (patch.object(refine.transformer, "forward", return_value=(bad,)),
              self.assertRaisesRegex(FloatingPointError, "velocity at step 1")):
            refine(video, observed)
        with (patch.object(refine.transformer, "forward", return_value=(torch.zeros_like(bad),)),
              patch.object(refine.scheduler, "step", return_value=(bad,)),
              self.assertRaisesRegex(FloatingPointError, "UniPC output at step 1")):
            refine(video, observed)
        def overflow(layer, inputs, output):
            return output.fill_(torch.inf)

        with (patch.object(refine, "_denoise", return_value=torch.zeros_like(bad)),
              refine.vae.decoder.conv_out.register_forward_hook(overflow),
              self.assertRaisesRegex(RuntimeError, "Non-finite.*decoded video")):
            refine(video, observed)
        refine.transformer.patch_embedding.weight.fill_(torch.inf)
        with self.assertRaisesRegex(FloatingPointError, "patch_embedding.weight"):
            wan_t4.prepare_transformer(refine.transformer)


@unittest.skipUnless(os.environ.get("SPARSECAM4D_WAN_T4_SMOKE") == "1", "requires two T4s and local Wan weights")
class DualT4Smoke(unittest.TestCase):
    @patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4")
    def test_native_720p_temporal_and_spatial(self):
        refine = wan.WanRefiner(enhanced=True)
        self.assertEqual(refine.transformer.device, torch.device("cuda:0"))
        self.assertEqual(refine.vae.device, torch.device("cuda:1"))
        video = np.empty((17, 736, 1280, 3), dtype=np.uint8)
        video[:] = np.arange(1280, dtype=np.uint8)[None, :, None]
        observed = np.ones(video.shape[:3], dtype=bool)
        observed[1:-1, :, 448:832] = False
        hints = ~observed
        hints[:, :, 640:] = False
        for spatial in (False, True):
            refine.generator.manual_seed(43 if spatial else 42)
            output = refine(video, observed, hints=hints, spatial=spatial)
            self.assertEqual((output.shape, output.dtype), (video.shape, np.uint8))
            self.assertGreater(np.ptp(output), 0)
            for device in (refine.device, refine.vae_device):
                print(wan_t4.memory(device), flush=True)
