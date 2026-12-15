"""Exercise the standalone launcher with a local Git remote and no host changes."""
import json
import os
from pathlib import Path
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
        self.clone = self.home / ".sparsecam4d-launcher"
        self.env = {
            "PATH": os.defpath, "HOME": str(self.home), "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ALLOW_PROTOCOL": "file", "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.{self.source.as_uri()}.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://github.com/jiaweit2/sparse-cam4d.git",
        }
        self.git("init", "-b", "main")
        (self.source / "run.py").write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n")
        self.git("add", "run.py")
        self.git("commit", "-m", "fixture")

    def git(self, *args):
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
                       cwd=self.source, env=self.env, check=True, capture_output=True)

    def launch(self, *args, missing="", check=True):
        return subprocess.run(["bash", "-c", HOST, "bash", LAUNCH, self.videos, *args], cwd=self.home,
                              env=dict(self.env, MISSING=missing), check=check, text=True, capture_output=True)

    def test_forward_sampling_choice_with_or_without_results_parent(self):
        result = self.launch("--preset", "quality", "--steps", "4", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.clone.exists())
        result = self.launch("--preset", "balanced")
        self.assertEqual(json.loads(result.stdout.splitlines()[-1]),
                         [str(self.videos), "--batch", "--output", str(self.home / "4DGS-results"),
                          "--preset", "balanced"])
        results = str(self.home / "other output")
        for options in ([], ["--steps", "4"], ["--preset", "turbo"]):
            result = self.launch(results, *options)
            self.assertEqual(json.loads(result.stdout.splitlines()[-1]),
                             [str(self.videos), "--batch", "--output", results, *options])

    def test_install_only_missing_packages_and_fast_forward_on_reuse(self):
        result = self.launch(missing="python3-venv")
        self.assertIn("mock apt-get update\nmock apt-get install -y --no-install-recommends --no-remove python3-venv\n",
                      result.stdout)
        self.assertEqual(json.loads(result.stdout.splitlines()[-1]),
                         [str(self.videos), "--batch", "--output", str(self.home / "4DGS-results")])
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
