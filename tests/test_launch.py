"""Exercise the standalone launcher with a local Git remote and no host changes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import kaggle_t4 as kaggle
import run


LAUNCH = Path(__file__).resolve().parents[1] / "launch.sh"
LEGACY = "jiaweit2-sparsecam4d-t4"
HOST = """
uname() { echo Linux x86_64; }
nvidia-smi() { echo 'GPU 0: test'; }
flock() { [[ -z ${BUSY:-} ]]; }
dpkg-query() { [[ $3 == "$MISSING" ]] || echo installed; }
sudo() { "$@"; }
apt-get() { echo "mock apt-get $*"; }
source "$@"
"""


class LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.videos = self.home / "raw videos"
        self.videos.mkdir()
        self.source = self.home / "fork"
        self.source.mkdir()
        self.launcher = self.home / "download"
        shutil.copyfile(LAUNCH, self.launcher)
        self.clone = self.home / ".sparsecam4d-launcher-t4"
        self.env = {
            "PATH": os.defpath, "HOME": str(self.home), "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ALLOW_PROTOCOL": "file", "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.{self.source.as_uri()}.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://github.com/jiaweit2/sparse-cam4d.git",
        }
        self.git("init", "-b", "main")
        self.git("commit", "--allow-empty", "-m", "unrelated main")
        self.git("switch", "-c", "dual-t4")
        (self.source / "preprocess").mkdir()
        (self.source / "preprocess/wan.py").touch()
        (self.source / "download_models.py").touch()
        (self.source / "run.py").write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n")
        self.git("add", "run.py", "preprocess/wan.py", "download_models.py")
        self.git("commit", "-m", "fixture")

    def git(self, *args):
        return subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
                              cwd=self.source, env=self.env, check=True, text=True, capture_output=True).stdout.strip()

    def launch(self, *args, missing="", check=True):
        return subprocess.run(["bash", "-c", HOST, "bash", self.launcher, self.videos, *args], cwd=self.home,
                              env=dict(self.env, MISSING=missing), check=check, text=True, capture_output=True)

    def test_checkout_launcher_uses_its_own_revision_and_results_parent(self):
        self.launcher = self.source / "launch.sh"
        shutil.copyfile(LAUNCH, self.launcher)
        results = str(self.home / "other output")
        result = self.launch(results)
        self.assertEqual(json.loads(result.stdout.splitlines()[-1]),
                         [str(self.videos), "--batch", "--output", results])
        resumed = self.launch(results, "--resume")
        self.assertEqual(json.loads(resumed.stdout.splitlines()[-1]),
                         [str(self.videos), "--batch", "--output", results, "--resume"])
        self.assertFalse(self.clone.exists())
        self.git("switch", "-c", "other")
        self.assertIn("dedicated dual-t4", self.launch(check=False).stderr)

    def old_managed_clone(self, repo):
        self.git("branch", LEGACY)
        self.git("clone", "--single-branch", "--branch", LEGACY, self.env["GIT_CONFIG_VALUE_0"], repo)
        self.git("-C", repo, "config", "--local", "sparsecam4d.managed", "true")
        self.git("branch", "-d", LEGACY)  # The old ref is gone before migration.

    def test_migrates_clean_single_branch_clone_and_tracks_subsequent_updates(self):
        self.old_managed_clone(self.clone)
        previous = self.git("-C", self.clone, "rev-parse", "HEAD")
        (self.source / "run.py").write_text("print('new branch')\n")
        self.git("commit", "-am", "Dual T4")
        self.assertEqual(self.launch("--resume").stdout.splitlines()[-1], "new branch")
        self.assertEqual(self.git("-C", self.clone, "branch", "--show-current"), "dual-t4")
        self.assertEqual(self.git("-C", self.clone, "rev-parse", "--abbrev-ref", "@{upstream}"), "origin/dual-t4")
        self.assertEqual(self.git("-C", self.clone, "config", "--get-all", "remote.origin.fetch"),
                         "+refs/heads/dual-t4:refs/remotes/origin/dual-t4")
        self.git("-C", self.clone, "merge-base", "--is-ancestor", previous, "HEAD")
        (self.source / "run.py").write_text("print('updated again')\n")
        self.git("commit", "-am", "next")
        self.assertEqual(self.launch("--resume").stdout.splitlines()[-1], "updated again")

    def test_refuses_to_migrate_busy_dirty_untrusted_or_diverged_clone(self):
        self.old_managed_clone(self.clone)
        original_fetch = self.git("-C", self.clone, "config", "remote.origin.fetch")
        with patch.dict(self.env, BUSY="1"):
            self.assertIn("Unable to lock", self.launch(check=False).stderr)
        self.git("-C", self.clone, "remote", "set-url", "origin", self.source.as_uri())
        self.assertIn("Not a launcher-managed clone", self.launch(check=False).stderr)
        self.git("-C", self.clone, "remote", "set-url", "origin", self.env["GIT_CONFIG_VALUE_0"])
        local = self.clone / "local.txt"
        local.write_text("keep this")
        self.assertIn("Local changes", self.launch(check=False).stderr)
        self.git("-C", self.clone, "add", "local.txt")
        self.git("-C", self.clone, "commit", "-m", "local work")
        head = self.git("-C", self.clone, "rev-parse", "HEAD")
        self.assertIn("Local commits", self.launch(check=False).stderr)
        self.assertEqual(self.git("-C", self.clone, "rev-parse", "HEAD"), head)
        self.assertEqual(self.git("-C", self.clone, "branch", "--show-current"), LEGACY)
        self.assertEqual(self.git("-C", self.clone, "config", "remote.origin.fetch"), original_fetch)
        self.assertEqual(local.read_text(), "keep this")

    def test_migration_does_not_replace_existing_local_branch_or_extra_fetch_rules(self):
        self.old_managed_clone(self.clone)
        self.git("-C", self.clone, "branch", "dual-t4", "HEAD^")
        other = self.git("-C", self.clone, "rev-parse", "dual-t4")
        self.assertNotEqual(self.launch(check=False).returncode, 0)
        self.assertEqual(self.git("-C", self.clone, "rev-parse", "dual-t4"), other)
        self.assertEqual(self.git("-C", self.clone, "branch", "--show-current"), LEGACY)
        self.git("-C", self.clone, "config", "--add", "remote.origin.fetch", "+refs/heads/main:refs/remotes/origin/main")
        rules = self.git("-C", self.clone, "config", "--get-all", "remote.origin.fetch")
        self.assertIn("Unexpected origin fetch", self.launch(check=False).stderr)
        self.assertEqual(self.git("-C", self.clone, "config", "--get-all", "remote.origin.fetch"), rules)

    def test_reject_obsolete_controls_and_incompatible_remote(self):
        for options in (["--preset", "turbo"], ["--steps", "4"], ["--preset"]):
            self.assertNotEqual(self.launch(*options, check=False).returncode, 0)
        self.assertFalse(self.clone.exists())
        self.git("rm", "download_models.py")
        self.git("commit", "-m", "incompatible fork")
        result = self.launch(check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not contain the Wan2.2", result.stderr)

    def test_install_only_missing_packages_and_fast_forward_on_reuse(self):
        other = self.home / ".sparsecam4d-launcher-wan22-5b"
        other.mkdir()
        (other / "run.py").write_text("do not touch")
        result = self.launch(missing="python3-venv")
        self.assertIn("mock apt-get update\nmock apt-get install -y --no-install-recommends --no-remove python3-venv\n",
                      result.stdout)
        self.assertEqual(json.loads(result.stdout.splitlines()[-1]),
                         [str(self.videos), "--batch", "--output", str(self.home / "4DGS-results-t4")])
        self.assertEqual(json.loads(self.launch("--resume").stdout.splitlines()[-1]),
                         [str(self.videos), "--batch", "--output", str(self.home / "4DGS-results-t4"), "--resume"])
        (self.source / "run.py").write_text("print('updated')\n")
        self.git("commit", "-am", "update")
        result = self.launch()
        self.assertNotIn("apt-get", result.stdout)
        self.assertEqual(result.stdout.splitlines()[-1], "updated")
        self.assertEqual((other / "run.py").read_text(), "do not touch")
        (self.clone / "run.py").write_text("local edits")
        result = self.launch(check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Local changes", result.stderr)
        self.assertEqual((self.clone / "run.py").read_text(), "local edits")

    def test_never_adopt_a_user_checkout_even_of_the_same_fork(self):
        self.git("clone", self.env["GIT_CONFIG_VALUE_0"], self.clone)
        result = self.launch(check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Not a launcher-managed clone", result.stderr)
        self.assertFalse((self.home / "4DGS-results-t4").exists())

    def test_refuse_local_commits_even_when_the_tree_is_clean(self):
        self.launch()
        self.git("-C", self.clone, "commit", "--allow-empty", "-m", "local work")
        result = self.launch(check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Local commits", result.stderr)

    def test_kaggle_uses_named_scratch_checkout_and_preserves_device_mask_on_rerun(self):
        self.launcher.write_text(LAUNCH.read_text().replace("/kaggle/", f"{self.home}/"))
        self.videos = "--kaggle"
        self.env["CUDA_VISIBLE_DEVICES"] = "2,0"
        (self.home / "working").mkdir()
        repo = self.home / "temp/sparsecam4d-t4"
        self.old_managed_clone(repo)
        (self.source / "kaggle_t4.py").write_text(
            'import json, os, sys\nprint(json.dumps([os.getcwd(), os.environ["SPARSECAM4D_MODEL_DIR"], '
            'os.environ["CUDA_VISIBLE_DEVICES"], sys.argv[1:]]))\n'
        )
        self.git("add", "kaggle_t4.py")
        self.git("commit", "-m", "Kaggle entry")
        for args in ([], ["--restore", "/kaggle/input/a previous run/cookie_03_toy"]):
            result = self.launch(*args, missing="python3-venv")
            self.assertEqual(self.git("-C", repo, "branch", "--show-current"), "dual-t4")
            self.assertNotIn("apt-get", result.stdout)
            self.assertEqual(json.loads(result.stdout.splitlines()[-1]), [
                str(repo), str(self.home / "temp/sparsecam4d-models"), "2,0", args,
            ])
        self.assertFalse(self.clone.exists())
        self.git("-C", repo, "switch", "--detach")
        self.assertIn("Not a launcher-managed clone", self.launch(check=False).stderr)


class KaggleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repo = self.root / "temp/sparsecam4d-t4"
        self.repo.mkdir(parents=True)
        self.working = self.root / "working"
        self.working.mkdir()
        self.scene = self.working / "cookie_03_toy"

    def test_only_cookie_toy_then_resume_a_complete_writable_copy_without_overwrite(self):
        original = self.root / "input/previous/cookie_03_toy"
        (original / "images").mkdir(parents=True)
        manifest = {"output": str(self.scene), "frames": 1, "videos": ["a.mp4"], "capture_size": [1280, 720]}
        (original / "capture.json").write_text(json.dumps(manifest))
        image = original / "images/cam00_0000.png"
        image.write_bytes(b"frame")
        image.chmod(0o444)
        run.finish_stage(original, run.EXTRACTED)
        args = ["kaggle_t4.py"]
        with (patch.object(sys, "argv", args), patch.object(kaggle, "KAGGLE", self.root),
              patch.object(kaggle, "ROOT", self.repo), patch.object(kaggle, "check_memory"),
              patch.object(kaggle, "command"), patch.object(shutil, "disk_usage") as disk,
              patch.object(os, "execv") as execute, patch.dict(os.environ)):
            os.environ.pop("SPARSECAM4D_TRAIN_GPUS", None)
            disk.return_value.free = 100 * kaggle.GB
            kaggle.main()
            self.assertEqual(os.environ["SPARSECAM4D_TRAIN_GPUS"], "auto")
            os.environ["SPARSECAM4D_TRAIN_GPUS"] = "1"
            fresh = [sys.executable, "-S", str(self.repo / "run.py"), str(self.repo / "4DGS/cookie_03_toy"),
                     "--output", str(self.scene)]
            execute.assert_called_once_with(sys.executable, fresh)
            args.extend(["--restore", str(original)])
            with patch.object(shutil, "copyfile", side_effect=OSError("interrupted")):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    kaggle.main()
            self.assertFalse(self.scene.exists())
            kaggle.main()
            execute.assert_called_with(sys.executable, [*fresh, "--resume"])
            self.assertEqual(run.resume_scene(self.scene, manifest), ("project", None))
            self.assertTrue((self.scene / "images" / image.name).stat().st_mode & 0o200)
            with self.assertRaisesRegex(ValueError, "Refusing to replace"):
                kaggle.main()
            del args[1:]
            kaggle.main()
            self.assertEqual(execute.call_count, 3)
            self.assertEqual(os.environ["SPARSECAM4D_TRAIN_GPUS"], "1")
            execute.assert_called_with(sys.executable, [*fresh, "--resume"])

    def test_kaggle_rejects_old_profiles_before_copy_or_automatic_resume(self):
        for restore in (True, False):
            source = self.root / "input/old/cookie_03_toy" if restore else self.scene
            source.mkdir(parents=True)
            (source / run.EXTRACTED).write_text("legacy")
            manifest = source / "capture.json"
            for profile in ({}, {"capture_size": [832, 480]}):
                original = json.dumps({"output": str(self.scene), **profile})
                manifest.write_text(original)
                with (patch.object(kaggle, "check_space") as space, patch.object(shutil, "copytree") as copy,
                      self.assertRaisesRegex(ValueError, "1280x720.*fresh session without --restore")):
                    kaggle.prepare_scene(self.repo.parent, self.working, source if restore else None)
                space.assert_not_called()
                copy.assert_not_called()
                self.assertEqual(manifest.read_text(), original)
                self.assertEqual(self.scene.exists(), not restore)
            manifest.write_text(json.dumps({"output": str(self.scene), "capture_size": [1280, 720]}))
            with (patch.dict(os.environ, SPARSECAM4D_VGGT_EDGE="672"), patch.object(shutil, "copytree") as copy,
                  self.assertRaisesRegex(ValueError, "saved vggt_edge=518")):
                kaggle.prepare_scene(self.repo.parent, self.working, source if restore else None)
            copy.assert_not_called()

    def test_disk_checks_include_shared_volume_and_existing_output_budget(self):
        with (patch.object(shutil, "disk_usage") as disk, patch.object(kaggle, "ENV", self.repo),
              patch.object(kaggle, "ASSETS", [kaggle.ASSETS[0]._replace(path=self.repo / "model", size=40 * kaggle.GB)])):
            disk.return_value.free = 60 * kaggle.GB
            with self.assertRaisesRegex(RuntimeError, "volume"):
                kaggle.prepare_scene(self.repo.parent, self.working, None)
            disk.return_value.free = 72 * kaggle.GB
            kaggle.prepare_scene(self.repo.parent, self.working, None)
            with patch.object(kaggle, "tree_size", side_effect=[0, 0, 5 * kaggle.GB]):
                with self.assertRaisesRegex(RuntimeError, "20 GB output budget"):
                    kaggle.prepare_scene(self.repo.parent, self.working, None)
            disk.return_value.free = 60 * kaggle.GB
            self.scene.mkdir()
            (self.scene / "capture.json").write_text(json.dumps({"output": str(self.scene), "capture_size": [1280, 720]}))
            (self.scene / run.PREPARED).touch()
            kaggle.prepare_scene(self.repo.parent, self.working, None)  # No Wan download on training resume.
            with patch.object(kaggle, "tree_size", side_effect=[0, 0, 5 * kaggle.GB]):
                with self.assertRaisesRegex(RuntimeError, "output budget"):
                    kaggle.prepare_scene(self.repo.parent, self.working, None)

    def test_legacy_rolling_files_consume_extra_space_on_restore_and_resume(self):
        # Scale the preflight units down while measuring real files and copies.
        with (patch.object(kaggle, "GB", 10_000), patch.object(kaggle, "CAPTURE_SIZE", (3, 3)),
              patch.object(kaggle, "ASSETS", []), patch.object(shutil, "disk_usage") as disk):
            disk.return_value.free = 1_000_000
            source = self.root / "input/previous/cookie_03_toy"
            (source / "model").mkdir(parents=True)
            (source / "capture.json").write_text(json.dumps({"output": str(self.scene), "capture_size": [1280, 720]}))
            (source / run.EXTRACTED).touch()
            for step in (8000, 9000):
                (source / f"model/recovery-{step}.pth").write_bytes(bytes(20_000))
            extra = self.working / "other-output"
            extra.write_bytes(bytes(12_000))
            with self.assertRaisesRegex(RuntimeError, "20 GB output budget"):
                kaggle.prepare_scene(self.repo.parent, self.working, source)
            self.assertFalse(self.scene.exists())
            extra.unlink()
            kaggle.prepare_scene(self.repo.parent, self.working, source)
            kaggle.prepare_scene(self.repo.parent, self.working, None)
            extra.write_bytes(bytes(12_000))
            with self.assertRaisesRegex(RuntimeError, "20 GB output budget"):
                kaggle.prepare_scene(self.repo.parent, self.working, None)
            self.assertEqual(len(list((self.scene / "model").glob("recovery-*.pth"))), 2)

    def test_limited_container_ram_stops_before_setup(self):
        with (patch.object(Path, "is_file", return_value=True),
              patch.object(Path, "read_text", side_effect=["MemAvailable: 30000000 kB", str(8 * 2**30)])):
            with self.assertRaisesRegex(RuntimeError, "host memory"):
                kaggle.check_memory()


if __name__ == "__main__":
    unittest.main()
