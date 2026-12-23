"""Offline fixed-rig calibration checks with known observations and no neural models."""
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from preprocess import calibration as rig


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.size = (384, 240)
        self.rng = np.random.default_rng(10)
        self.poses = np.tile(np.eye(4), (3, 1, 1))
        self.poses[:, 0, 3] = np.arange(3) * .3
        self.k = np.tile([[320., 0, 192], [0, 320., 120], [0, 0, 1]], (3, 1, 1))

    def test_real_feature_pipeline_recovers_noisy_calibration_without_reusing_tracks(self):
        width, height = self.size
        atlas = self.rng.integers(20, 240, (height, width + 70, 3), dtype=np.uint8)
        atlas = cv2.GaussianBlur(atlas, (3, 3), .7)
        files = {i: [] for i in range(3)}
        prior, k = self.poses.copy(), self.k.copy()
        prior[1:, 1, 3] = [.005, -.004]
        prior[1:, :3, :3] = Rotation.from_euler("z", [.25, -.18], degrees=True).as_matrix()
        k[1:, :2, :2] *= np.array([1.012, .99])[:, None, None]
        evaluate = rig._evaluate

        def inspect(p, matrices, train, valid, *args):
            for camera in range(3):
                fit, held = (np.concatenate([v.xy[:, pair.index(camera)] for pair, v in pairs.items()
                                            if camera in pair]) for pairs in (train, valid))
                self.assertGreater(cKDTree(held).query(fit)[0].min(), 6)
                for x, y in (fit.T, held.T):
                    self.assertFalse(((x > 145) & (x < 210) & (y > 105) & (y < 145)).any())
            return evaluate(p, matrices, train, valid, *args)

        with TemporaryDirectory() as tmp, patch.object(rig, "_evaluate", inspect):
            for i, paths in files.items():
                # Four textured planes at different depths and a moving occluder.
                image = np.concatenate([plane[:, i*d:i*d + width] for plane, d in
                                        zip(np.array_split(atlas, 4), [16, 32, 24, 19])])
                for t in range(15):
                    frame = image.copy()
                    frame[100:150, 140+t*3:175+t*3] = t * 16
                    paths.append(Path(tmp) / f"{i}_{t}.png")
                    Image.fromarray(frame).save(paths[-1])
            p, intrinsics, _, report = rig.refine_rig(files, prior, k, self.size)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["accepted"], report)
        self.assertFalse(set(report["fit_frames"]) & set(report["validation_frames"]))
        self.assertEqual(sorted(report["fit_frames"] + report["validation_frames"]), list(range(15)))
        self.assertLess(report["candidate_px"]["overall"][0], .1)
        self.assertGreater(report["before_px"]["overall"][0], .3)
        np.testing.assert_array_equal(p[0], prior[0])
        self.assertAlmostEqual(np.linalg.norm(p[1, :3, 3]), np.linalg.norm(prior[1, :3, 3]))
        self.assertLess(np.abs(intrinsics - self.k).max(), 1.)
        self.assertLess(np.abs(p[:, :3, 3] - self.poses[:, :3, 3]).max(), .003)
        self.assertLess(np.abs(p[:, :3, :3] - self.poses[:, :3, :3]).max(), .002)

    def tracks(self, poses, depth=(2., 4.)):
        result = {}
        for pair in combinations(range(len(poses)), 2):
            xyz = self.rng.uniform([-.7, -.6, depth[0]], [1.3, .6, depth[1]], (120, 3))
            xy = []
            for i in pair:
                uv = (xyz - poses[i, :3, 3]) @ poses[i, :3, :3] @ self.k[i].T
                xy.append(uv[:, :2] / uv[:, 2:])
            result[pair] = rig.Tracks(np.stack(xy, 1), np.full((120, 2, 3), 125, np.uint8))
        return result

    def test_reject_weak_pair_parallax_planar_scene_and_unimproved_fit(self):
        far = rig._screen(self.poses, self.k, self.tracks(self.poses, (50., 100.)), training=True)
        self.assertTrue(all(not len(track.xy) for track in far.values()))
        train, valid = self.tracks(self.poses), self.tracks(self.poses)
        for case in ("weak", "planar", "same", "unsafe"):
            with self.subTest(case=case):
                fit = train.copy()
                candidate = self.poses.copy()
                if case == "weak":
                    fit[1, 2] = fit[1, 2].take(slice(8))
                if case == "planar":
                    fit = self.tracks(self.poses, (3., 3.))
                if case == "unsafe":
                    candidate[1, 1, 3] += .05
                reason = {"weak": "insufficient distributed", "planar": "planar", "same": "insufficient held-out",
                          "unsafe": "exceeds limits"}[case]
                report = {}
                with patch.object(rig, "_bundle", return_value=(candidate, self.k)):
                    self.assertIsNone(rig._evaluate(self.poses, self.k, fit, valid, self.size, report, False))
                self.assertIn(reason, report["reason"])

    def test_one_regressed_pair_vetoes_better_overall_score(self):
        prior = self.poses.copy()
        prior[2, 1, 3] += .01
        candidate = self.poses.copy()
        candidate[1, 1, 3] += .003
        report = {}
        with patch.object(rig, "_bundle", return_value=(candidate, self.k)):
            self.assertIsNone(rig._evaluate(prior, self.k, self.tracks(self.poses), self.tracks(self.poses),
                                            self.size, report, False))
        self.assertLess(report["candidate_px"]["overall"][0], report["before_px"]["overall"][0])
        self.assertIn("regression: pair_0_1", report["reason"])

    def test_short_and_blank_recordings_keep_original_rig(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "blank.png"
            Image.new("RGB", self.size).save(path)
            for n in (2, 114):
                p, k, model, report = rig.refine_rig({i: [path]*n for i in range(3)}, self.poses, self.k, self.size)
                np.testing.assert_array_equal(p, self.poses)
                np.testing.assert_array_equal(k, self.k)
                self.assertFalse(report["accepted"])
                self.assertIsNone(model)
                self.assertNotIn("photometric", report)
                if n == 114:
                    self.assertEqual(len(report["fit_frames"]), 15)
                    self.assertEqual(len(report["validation_frames"]), 5)
                    self.assertEqual(report["fit_frames"][-1], 113)
