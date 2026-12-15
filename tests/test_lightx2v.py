"""CPU checks for the two-adapter path; no model downloads or CUDA."""
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch import nn

from preprocess import runtime
from preprocess.lightx2v import LightX2VScheduler, enable_lightx2v


class LightX2VTests(unittest.TestCase):
    def test_bootstrap_download_and_cached_integrity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / runtime.LIGHTX2V_REPO / runtime.LIGHTX2V_FILE
            adapter.parent.mkdir(parents=True)
            adapter.write_bytes(b"fixture")
            with (patch.multiple(runtime, ENV=root, WEIGHTS=root, RUNTIME=root),
                  patch.object(runtime, "command"), patch.object(runtime, "cuda_toolkit"),
                  patch.dict(os.environ), patch("shutil.disk_usage", return_value=SimpleNamespace(free=10**12)),
                  patch("huggingface_hub.hf_hub_download", return_value=adapter) as download):
                runtime.prepare_runtime(lightx2v=False)
                self.assertNotIn(runtime.LIGHTX2V_REPO, [c.args[0] for c in download.call_args_list])
                with patch.object(runtime, "LIGHTX2V_SHA256", hashlib.sha256(b"fixture").hexdigest()):
                    runtime.prepare_runtime(lightx2v=True)
                download.assert_any_call(runtime.LIGHTX2V_REPO, runtime.LIGHTX2V_FILE,
                                         revision="9bedb7ceaf40d43b47d892382612ff157ca15c52",
                                         local_dir=root / runtime.LIGHTX2V_REPO)
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    runtime.prepare_runtime(lightx2v=True)

    def test_merge_preserves_camera_weights_wrappers_and_ray_channels(self):
        dit = nn.Module()
        dit.blocks = nn.ModuleList()
        state = {}
        for i in range(400):
            block = nn.Module()
            block.module = nn.Linear(2, 3)
            block.module.lora_A_weights = [torch.ones(32, 2)]
            block.module.lora_B_weights = [torch.ones(3, 32)]
            dit.blocks.append(block)
            prefix = f"diffusion_model.blocks.{i}."
            state[prefix + "lora_up.weight"] = torch.full((3, 64), 0.25)
            state[prefix + "lora_down.weight"] = torch.full((64, 2), 0.125)
            state[prefix + "diff_b"] = torch.ones(3)
        dit.patch_embedding = nn.Module()
        dit.patch_embedding.module = nn.Conv3d(420, 2, 1, bias=False)
        state["diffusion_model.patch_embedding.diff"] = torch.ones(2, 36, 1, 1, 1)
        dit.norm = nn.LayerNorm(3)
        state["diffusion_model.norm.diff"] = torch.ones(3)
        state["diffusion_model.norm.diff_b"] = torch.ones(3)
        dit.head = nn.Module()
        dit.head.head = nn.Linear(3, 2, bias=False)
        state["diffusion_model.head.head.diff"] = torch.ones(2, 3)
        pipe = SimpleNamespace(dit=dit, scheduler=None)
        linear = dit.blocks[0].module
        camera = linear.lora_A_weights[0]
        original = {k: v.clone() for k, v in dit.named_parameters()}

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.safetensors"
            for broken, error in [({"unexpected": torch.ones(1)}, "Unmatched"),
                                  ({"diffusion_model.head.head.diff": torch.ones(1)}, "head.head.diff")]:
                save_file({**state, **broken}, path)
                with self.assertRaisesRegex(ValueError, error):
                    enable_lightx2v(pipe, path)
            incomplete = dict(state)
            del incomplete["diffusion_model.blocks.399.lora_up.weight"]
            save_file(incomplete, path)
            with self.assertRaisesRegex(ValueError, "missing"):
                enable_lightx2v(pipe, path)
            self.assertIsNone(pipe.scheduler)
            save_file(state, path)
            enable_lightx2v(pipe, path)

        self.assertIsInstance(pipe.scheduler, LightX2VScheduler)
        self.assertIs(dit.blocks[0].module, linear)
        self.assertIs(linear.lora_A_weights[0], camera)
        torch.testing.assert_close(linear.weight, original["blocks.0.module.weight"] + 2)
        torch.testing.assert_close(linear.bias, original["blocks.0.module.bias"] + 1)
        torch.testing.assert_close(dit.norm.weight, original["norm.weight"] + 1)
        torch.testing.assert_close(dit.head.head.weight, original["head.head.weight"] + 1)
        expected = original["patch_embedding.module.weight"]
        expected[:, :36] += 1
        torch.testing.assert_close(dit.patch_embedding.module.weight, expected)

    def test_no_silent_run_without_camera_lora(self):
        pipe = SimpleNamespace(dit=nn.Linear(2, 2))
        with self.assertRaisesRegex(RuntimeError, "camera LoRA"):
            enable_lightx2v(pipe, "not-read.safetensors")

    def test_dmd2_schedule_and_fp32_updates_reset_for_each_target(self):
        scheduler = LightX2VScheduler()
        for args in [(5, 1, 5), (4, 0.5, 5), (4, 1, 3)]:
            with self.assertRaises(ValueError):
                scheduler.set_timesteps(*args)
        # Official WanStepDistillScheduler indexes the shifted 1,000-step grid.
        grid = torch.linspace(1, 0, 1001)[:-1]
        sigmas = (5 * grid / (1 + 4 * grid))[[0, 250, 500, 750]]
        for start in (1, -2):
            scheduler.set_timesteps(4, denoising_strength=1.0, shift=5.0)
            torch.testing.assert_close(scheduler.timesteps, sigmas * 1000, rtol=0, atol=0)
            sample = torch.linspace(start, start + 1, 100).bfloat16()
            reference = sample.float()
            for i, timestep in enumerate(scheduler.timesteps):
                flow = torch.linspace(-1, i + 1, 100).bfloat16()
                reference = reference - sigmas[i] * flow.float()
                if i < 3:
                    reference += sigmas[i + 1] * flow.float()
                sample = scheduler.step(flow, timestep, sample)
                torch.testing.assert_close(sample, reference.bfloat16(), rtol=0, atol=0)
