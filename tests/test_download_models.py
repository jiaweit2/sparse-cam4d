"""Exercise the standalone Python download path without a GPU or large files."""
import hashlib
import io
import json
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
            core = subprocess.run([sys.executable, "-S", script, "--list", "--vggt-only"], cwd=self.root,
                                  env=env, capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout, core.stdout)
            self.assertIn(str(cache / models.VGGT_REPO / models.VGGT_REVISION / "model.pt"), core.stdout)
            self.assertEqual(len(core.stdout.splitlines()), 2)
            repair = subprocess.run([sys.executable, "-S", script, "--artifixer", "--list"], cwd=self.root,
                                    env=env, capture_output=True, text=True, check=True)
            explicit = subprocess.run([sys.executable, "-S", script, "--artifixer", "14b", "--list"], cwd=self.root,
                                      env=env, capture_output=True, text=True, check=True)
            self.assertEqual(repair.stdout, explicit.stdout)
            self.assertIn("artifixer-14b.pt", repair.stdout)
            self.assertIn(f"{models.WAN21_14B_REPO}/{models.WAN21_14B_REVISION}/transformer/config.json", repair.stdout)
            self.assertNotIn("1.3b", repair.stdout.lower())
            self.assertNotIn("transformer/diffusion_pytorch_model", repair.stdout)
            self.assertNotIn(models.VGGT_REPO, repair.stdout)
            legacy = subprocess.run([sys.executable, "-S", script, "--artifixer", "1.3b", "--list"], cwd=self.root,
                                    env=env, capture_output=True, text=True)
            self.assertEqual(legacy.returncode, 2)
            self.assertIn("14b", legacy.stderr)
            self.assertFalse(legacy.stdout)
            self.assertNotIn("ArtiFixer", result.stdout + core.stdout)
            calibration = subprocess.run([sys.executable, "-S", script, "--moge", "--list"], cwd=self.root,
                                         env=env, capture_output=True, text=True, check=True)
            self.assertIn(f"{models.MOGE_REPO}/{models.MOGE_REVISION}/model.pt", calibration.stdout)
            self.assertIn(models.MOGE_CODE, calibration.stdout)
            self.assertIn(models.UTILS3D_CODE, calibration.stdout)
            self.assertNotIn("ArtiFixer", calibration.stdout)
            self.assertNotIn(models.MOGE_REPO, result.stdout + repair.stdout)
            self.assertFalse(cache.exists())
            env["SPARSECAM4D_MODEL_DIR"] = str(self.root / "other path")

    def test_private_cache_pins_skip_originals_and_reject_incomplete_or_wrong_inputs(self):
        cache = self.root / "packed"
        manifest = cache / "manifest.json"
        prompts = self.root / "prompts"
        prompts.mkdir()
        with patch.dict(os.environ, SPARSECAM4D_NF4_CACHE=str(cache)):
            self.assertIn(models.ARTIFIXER_14B_CHECKPOINT, models.artifixer_assets())
            cache.mkdir()
            with self.assertRaisesRegex(ValueError, "trusted"):
                models.artifixer_assets()
            shards = {}
            for name in ["core", *(f"block-{i:02d}" for i in range(40))]:
                file = cache / f"{name}.safetensors"
                file.write_bytes(b"test")
                shards[file.name] = dict(size=4, sha256=hashlib.sha256(b"test").hexdigest())
            info = dict(format="artifixer-14b-nf4-v1", identity=models.ARTIFIXER_NF4_IDENTITY, shards=shards)
            manifest.write_text(json.dumps(info))
            os.environ["SPARSECAM4D_NF4_SHA256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "manifest SHA-256 mismatch"):
                models.artifixer_assets()
            os.environ["SPARSECAM4D_NF4_SHA256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
            self.assertNotIn(models.ARTIFIXER_14B_CHECKPOINT, models.artifixer_assets())
            self.assertTrue(set(models.ARTIFIXER_TEXT_ASSETS).issubset(models.artifixer_assets()))
            os.environ["SPARSECAM4D_PROMPT_CACHE"] = str(prompts)
            warm = subprocess.run([sys.executable, "-S", models.__file__, "--artifixer", "--list"],
                                  cwd=self.root, capture_output=True, text=True, check=True)
            self.assertIn("vae/diffusion_pytorch_model.safetensors", warm.stdout)
            self.assertIn("text_encoder/config.json", warm.stdout)
            self.assertNotIn("artifixer-14b.pt", warm.stdout)
            self.assertNotIn("text_encoder/model", warm.stdout)
            self.assertNotIn("tokenizer/", warm.stdout)
            with patch.dict(models.ARTIFIXER_NF4_IDENTITY, checkpoint="1" * 40):
                with self.assertRaisesRegex(ValueError, "Different ArtiFixer model"):
                    models.artifixer_assets()
            file.write_bytes(b"t")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                models.artifixer_assets()
            file.unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                models.artifixer_assets()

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

    def test_training_only_resume_needs_no_model_downloads(self):
        with (patch.object(runtime, "ENV", self.root), patch.object(runtime, "cuda_toolkit"),
              patch.object(runtime, "command") as commands, patch.object(runtime, "download_weights") as download,
              patch.dict(os.environ)):
            runtime.prepare_runtime(training_only=True)
        download.assert_not_called()
        self.assertNotIn("VGGT", str(commands.call_args_list))

    def test_dual_build_uses_sm75_and_native_attention_before_importing_models(self):
        (self.root / "cuda-12.4.1").mkdir()
        library = self.root / "nvidia/cuda_runtime/lib"
        library.mkdir(parents=True)
        commands = []

        def log_command(*args):
            commands.append(args)
            if args[-1] == "import train":
                self.assertEqual(os.environ["TORCH_CUDA_ARCH_LIST"], "7.5")
                self.assertEqual(os.environ["TORCH_EXTENSIONS_DIR"], str(self.root / "extensions-t4"))
                self.assertEqual(os.environ["DIFFUSERS_ATTN_BACKEND"], "native")
                self.assertEqual(os.environ["HF_ENABLE_PARALLEL_LOADING"], "0")
                self.assertEqual(os.environ["LD_LIBRARY_PATH"], f"{library}:/host")

        with (patch.dict(os.environ, SPARSECAM4D_GPU_PROFILE="dual-t4", LD_LIBRARY_PATH="/host"),
              patch.object(runtime, "ENV", self.root), patch.object(runtime, "RUNTIME", self.root),
              patch.object(runtime.sysconfig, "get_path", return_value=str(self.root)),
              patch.object(runtime, "command", log_command), patch.object(runtime, "download_weights") as download):
            runtime.prepare_runtime(training_only=True, artifixer=True)
        self.assertEqual(commands[0][-1].name, "video.lock")
        self.assertTrue(any("--no-build-isolation" in args for args in commands))
        self.assertIn((sys.executable, "-c", "import train"), commands)
        download.assert_not_called()

    def test_geometry_runtime_uses_only_core_dependencies_with_the_same_pins(self):
        with (patch.object(runtime, "ENV", self.root), patch.object(runtime, "cuda_toolkit"),
              patch.object(runtime, "command") as commands, patch.object(runtime, "download_weights") as download,
              patch.dict(os.environ)):
            runtime.prepare_runtime()
        core, constraint, lock = commands.call_args_list[1].args[-3:]
        self.assertEqual((constraint, lock.name), ("-c", "video.lock"))
        required = {line for line in core.read_text().splitlines() if line and not line.startswith("#")}
        self.assertLessEqual(required, set(lock.read_text().splitlines()))
        self.assertIn("VGGT", commands.call_args.args[-1])
        self.assertNotIn("WanRefiner", commands.call_args.args[-1])
        self.assertNotIn("diffusers", core.read_text())
        self.assertNotIn("transformers", core.read_text())
        self.assertNotIn("lpips", core.read_text())
        download.assert_called_once_with()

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
