"""Exercise the standalone launcher with a local Git remote and no host changes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


LAUNCH = Path(__file__).resolve().parents[1] / "launch.sh"
HOST = """
uname() { echo Linux x86_64; }
nvidia-smi() { echo 'GPU 0: test'; }
flock() { :; }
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
        self.clone = self.home / ".sparsecam4d-launcher-real"
        self.env = {
            "PATH": os.defpath, "HOME": str(self.home), "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ALLOW_PROTOCOL": "file", "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.{self.source.as_uri()}.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://github.com/jiaweit2/sparse-cam4d.git",
        }
        self.git("init", "-b", "main")
        (self.source / "preprocess").mkdir()
        (self.source / "preprocess/novel_views.py").touch()
        (self.source / "preprocess/video-core.in").touch()
        (self.source / "download_models.py").touch()
        (self.source / "run.py").write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n")
        self.git("add", "run.py", "preprocess", "download_models.py")
        self.git("commit", "-m", "fixture")

    def git(self, *args):
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
                       cwd=self.source, env=self.env, check=True, capture_output=True)

    def launch(self, *args, missing="", check=True):
        return subprocess.run(["bash", "-c", HOST, "bash", self.launcher, self.videos, *args], cwd=self.home,
                              env=dict(self.env, MISSING=missing), check=check, text=True, capture_output=True)

    def test_checkout_launcher_uses_its_own_revision_and_results_parent(self):
        self.launcher = self.source / "launch.sh"
        shutil.copyfile(LAUNCH, self.launcher)
        self.git("switch", "-c", "feature")
        results = str(self.home / "other output")
        result = self.launch(results)
        self.assertEqual(json.loads(result.stdout.splitlines()[-1]),
                         [str(self.videos), "--batch", "--output", results])
        options = ["--caption", "A dog by a mat.", "--baseline-m", "1.2", "--resume"]
        resumed = self.launch(results, *options)
        self.assertEqual(json.loads(resumed.stdout.splitlines()[-1]),
                         [str(self.videos), "--batch", "--output", results, *options])
        self.assertFalse(self.clone.exists())

    def test_reject_obsolete_controls_and_incompatible_remote(self):
        for options in (["--preset", "turbo"], ["--steps", "4"], ["--preset"]):
            self.assertNotEqual(self.launch(*options, check=False).returncode, 0)
        self.assertFalse(self.clone.exists())
        self.git("rm", "preprocess/video-core.in")
        self.git("commit", "-m", "incompatible fork")
        result = self.launch(check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing the ArtiFixer-first video workflow", result.stderr)

    def test_install_only_missing_packages_and_fast_forward_on_reuse(self):
        result = self.launch(missing="python3-venv")
        self.assertIn("mock apt-get update\nmock apt-get install -y --no-install-recommends --no-remove python3-venv\n",
                      result.stdout)
        self.assertEqual(json.loads(result.stdout.splitlines()[-1]),
                         [str(self.videos), "--batch", "--output", str(self.home / "4DGS-results")])
        self.assertEqual(json.loads(self.launch("--resume").stdout.splitlines()[-1]),
                         [str(self.videos), "--batch", "--output", str(self.home / "4DGS-results"), "--resume"])
        (self.source / "run.py").write_text("print('updated')\n")
        self.git("commit", "-am", "update")
        result = self.launch()
        self.assertNotIn("apt-get", result.stdout)
        self.assertEqual(result.stdout.splitlines()[-1], "updated")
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
        self.assertFalse((self.home / "4DGS-results").exists())

    def test_refuse_local_commits_even_when_the_tree_is_clean(self):
        self.launch()
        self.git("-C", self.clone, "commit", "--allow-empty", "-m", "local work")
        result = self.launch(check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Local commits", result.stderr)


if __name__ == "__main__":
    unittest.main()
