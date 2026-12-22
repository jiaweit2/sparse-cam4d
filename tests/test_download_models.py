"""Exercise the standalone Python download path without a GPU or large files."""
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import download_models as models
from preprocess import runtime


def response(data, content_range=None):
    stream = io.BytesIO(data)
    stream.status = 206 if content_range else 200
    stream.headers = {"Content-Range": content_range}
    return stream


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.asset = models.Asset(self.root / "model.bin", "https://example.org/model.bin", 6,
                                  hashlib.sha256(b"abcdef").hexdigest())
        self.partial = self.root / "model.bin.part"
        for target, value in (("WEIGHTS", self.root), ("ASSETS", [self.asset])):
            mock = patch.object(models, target, value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_one_file_no_site_packages_and_no_checkout(self):
        script = self.root / "download_models.py"
        shutil.copyfile(models.__file__, script)
        env = {"HOME": str(self.root)}
        for cache in (self.root / ".cache/sparsecam4d/models", self.root / "other path"):
            result = subprocess.run([sys.executable, "-S", script, "--list"], cwd=self.root,
                                    env=env, capture_output=True, text=True, check=True)
            self.assertIn(str(cache / models.LORA_REPO / models.LORA_REVISION / "adapter_model.safetensors"),
                          result.stdout)
            self.assertIn(str(cache / models.WAN_REPO / models.WAN_REVISION / "vae/config.json"), result.stdout)
            core = subprocess.run([sys.executable, "-S", script, "--list", "--vggt-only"], cwd=self.root,
                                  env=env, capture_output=True, text=True, check=True)
            self.assertIn(str(cache / models.VGGT_REPO / models.VGGT_REVISION / "model.pt"), core.stdout)
            self.assertEqual(len(core.stdout.splitlines()), 2)
            self.assertFalse(cache.exists())
            env["SPARSECAM4D_MODEL_DIR"] = str(self.root / "other path")

    def test_interrupted_file_resumes_then_valid_cache_needs_no_network(self):
        with patch.object(models, "urlopen", side_effect=[response(b"abc"), response(b"def", "bytes 3-5/6")]) as get:
            with self.assertRaisesRegex(RuntimeError, "Incomplete download"):
                models.download_weights()
            self.assertFalse(self.asset.path.exists())
            self.assertEqual(self.partial.read_bytes(), b"abc")
            models.download_weights()
            self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=3-")
            self.assertEqual(self.asset.path.read_bytes(), b"abcdef")
            self.assertFalse(self.partial.exists())
            models.download_weights()
            self.assertEqual(get.call_count, 2)
            self.asset.path.write_bytes(b"broken")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                models.download_weights()

    def test_training_reuses_standalone_cache_and_sets_torch_checkpoint_path(self):
        with patch.object(models, "urlopen", return_value=response(b"abcdef")) as get:
            models.download_weights()
            with (patch.dict(os.environ), patch.object(runtime, "ENV", self.root),
                  patch.object(runtime, "WEIGHTS", self.root), patch.object(runtime, "TORCH_HOME", self.root / "torch"),
                  patch.object(runtime, "command"), patch.object(runtime, "cuda_toolkit")):
                runtime.prepare_runtime()
                self.assertEqual(os.environ["TORCH_HOME"], str(self.root / "torch"))
                self.assertEqual(os.environ["SPARSECAM4D_MODEL_DIR"], str(self.root))
            get.assert_called_once()
            self.asset.path.write_bytes(b"broken")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                runtime.download_weights()

    def test_training_only_resume_fetches_just_the_loss_weights(self):
        loss = self.asset._replace(path=self.root / "torch" / "loss.pth")
        with (patch.object(models, "TORCH_HOME", self.root / "torch"),
              patch.object(models, "ASSETS", [self.asset, loss]),
              patch.object(models, "urlopen", return_value=response(b"abcdef")) as get):
            models.download_weights(training_only=True)
            get.assert_called_once()
            self.assertEqual(loss.path.read_bytes(), b"abcdef")
            self.assertFalse(self.asset.path.exists())

    def test_dual_build_uses_sm75_and_native_attention_before_importing_models(self):
        (self.root / "cuda-12.4.1").mkdir()
        library = self.root / "nvidia/cuda_runtime/lib"
        library.mkdir(parents=True)
        commands = []

        def log_command(*args):
            commands.append(args)
            if args[-1] == "import train" or "WanRefiner" in str(args[-1]):
                self.assertEqual(os.environ["TORCH_CUDA_ARCH_LIST"], "7.5")
                self.assertEqual(os.environ["TORCH_EXTENSIONS_DIR"], str(self.root / "extensions-t4"))
                self.assertEqual(os.environ["DIFFUSERS_ATTN_BACKEND"], "native")
                self.assertEqual(os.environ["HF_ENABLE_PARALLEL_LOADING"], "0")
                self.assertEqual(os.environ["LD_LIBRARY_PATH"], f"{library}:/host")

        with (patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4", LD_LIBRARY_PATH="/host"),
              patch.object(runtime, "ENV", self.root), patch.object(runtime, "RUNTIME", self.root),
              patch.object(runtime.sysconfig, "get_path", return_value=str(self.root)),
              patch.object(runtime, "command", log_command), patch.object(runtime, "download_weights") as download):
            runtime.prepare_runtime()
        self.assertEqual(commands[0][-1], "preprocess/submodules/VGGT")
        self.assertTrue(any("--no-build-isolation" in args for args in commands))
        self.assertIn((sys.executable, "-c", "import train"), commands)
        self.assertIn("WanRefiner", commands[-1][-1])
        download.assert_called_once_with(training_only=False, wan=True, lpips=True)

    def test_consensus_skips_wan_and_fetches_alexnet_only_for_mixed_legacy_training(self):
        geometry = self.asset._replace(path=self.root / "vggt" / "model.pt")
        loss = self.asset._replace(path=self.root / "torch" / "loss.pth")
        with (patch.object(models, "TORCH_HOME", self.root / "torch"),
              patch.object(models, "VGGT_DIR", self.root / "vggt"),
              patch.object(models, "ASSETS", [self.asset, geometry, loss]),
              patch.object(models, "urlopen", side_effect=lambda request, timeout: response(b"abcdef")) as get):
            models.download_weights(training_only=True, wan=False, lpips=False)
            get.assert_not_called()
            models.download_weights(wan=False, lpips=False)
            get.assert_called_once()
            self.assertEqual(geometry.path.read_bytes(), b"abcdef")
            self.assertFalse(loss.path.exists())
            models.download_weights(wan=False, lpips=True)
            self.assertEqual(loss.path.read_bytes(), b"abcdef")
            self.assertFalse(self.asset.path.exists())

    def test_geometry_runtime_uses_only_core_dependencies_with_the_same_pins(self):
        with (patch.object(runtime, "ENV", self.root), patch.object(runtime, "cuda_toolkit"),
              patch.object(runtime, "command") as commands, patch.object(runtime, "download_weights") as download,
              patch.dict(os.environ)):
            runtime.prepare_runtime(wan=False, lpips=False)
        core, constraint, lock = commands.call_args_list[1].args[-3:]
        self.assertEqual((constraint, lock.name), ("-c", "video.lock"))
        required = {line for line in core.read_text().splitlines() if line and not line.startswith("#")}
        self.assertLessEqual(required, set(lock.read_text().splitlines()))
        self.assertIn("VGGT", commands.call_args.args[-1])
        self.assertNotIn("WanRefiner", commands.call_args.args[-1])
        self.assertNotIn("diffusers", core.read_text())
        self.assertNotIn("transformers", core.read_text())
        download.assert_called_once_with(training_only=False, wan=False, lpips=False)

    def test_bad_range_or_checksum_never_commits_a_partial_file(self):
        self.partial.write_bytes(b"abc")
        with patch.object(models, "urlopen", side_effect=[response(b"ef", "bytes 4-5/6"), response(b"broken")]):
            with self.assertRaisesRegex(RuntimeError, "Invalid response range"):
                models.download_weights()
            self.assertEqual(self.partial.read_bytes(), b"abc")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                models.download_weights()
        self.assertFalse(self.asset.path.exists())

    def test_disk_preflight_counts_only_remaining_bytes_and_can_restart(self):
        self.partial.write_bytes(b"abc")
        with (patch.object(models.shutil, "disk_usage") as disk,
              patch.object(models, "urlopen", return_value=response(b"abcdef")) as get):
            disk.return_value.free = 2
            with self.assertRaisesRegex(RuntimeError, "need 3 bytes"):
                models.download_weights()
            get.assert_not_called()
            disk.return_value.free = 6
            models.download_weights()
        self.assertEqual(self.asset.path.read_bytes(), b"abcdef")
