import json
import unittest
from itertools import combinations

import numpy as np

from preprocess.photometric import apply_photometric, fit_photometric


def matches(seed, edges, size=128, noisy=False):
    rng = np.random.default_rng(seed)
    gains = [(1, 1, 1), (1.06, .96, 1.02), (.95, 1.03, .96), (.99, .98, 1.04),
             (1.02, 1, .99), (1, 1.03, 1.02)]
    offsets = [(0, 0, 0), (10, 4, -5), (-10, -7, 6), (4, 3, 5), (-2, 6, 5), (0, -5, -8)]
    pairs = {}
    for i, j in edges:
        scene = rng.integers(35, 212, (size, 3))
        a, b = (np.rint(scene * gains[k] + offsets[k] + rng.normal(0, 1, scene.shape)).astype(np.uint8)
                for k in (i, j))
        if noisy:
            a[:size // 8, 0] = 255
            b[size // 8:size // 4] = rng.integers(6, 250, b[size // 8:size // 4].shape)
        pairs[i, j] = a, b
    return pairs


class PhotometricTests(unittest.TestCase):
    def setUp(self):
        self.train = matches(3, combinations(range(4), 2), noisy=True)
        self.valid = matches(5, combinations(range(4), 2))

    def rejected(self, train, valid, reason):
        model, report = fit_photometric(train, valid, 4)
        json.dumps(report, allow_nan=False)
        self.assertFalse(report["accepted"], report)
        self.assertEqual(report["reason"], reason)
        np.testing.assert_array_equal(model[:, 0], 1)
        np.testing.assert_array_equal(model[:, 1], 0)

    def test_robust_fixed_fit_recovers_consensus_and_preserves_a_real_camera(self):
        model, report = fit_photometric(self.train, self.valid, 4)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["accepted"], report)
        self.assertEqual(model.shape, (4, 2, 3))
        np.testing.assert_array_equal(model[report["reference"]], [[1, 1, 1], [0, 0, 0]])
        independent = matches(8, combinations(range(4), 2), size=256)
        other, evidence = fit_photometric(self.train, independent, 4)
        self.assertTrue(evidence["accepted"], evidence)
        np.testing.assert_array_equal(other, model)

        a, b = independent[1, 2]
        error = np.abs(a.astype(int) - b).max(axis=1)
        corrected = np.abs(apply_photometric(a, model[1]).astype(int) - apply_photometric(b, model[2])).max(axis=1)
        self.assertGreater((error > 24).mean(), .8)
        self.assertLess(np.percentile(corrected, 95), 6)

    def test_connected_chains_in_either_pair_order_for_three_to_six_cameras(self):
        for n in range(3, 7):
            with self.subTest(cameras=n):
                train = matches(16, [(i + 1, i) for i in range(n - 1)], size=256)
                train.update(matches(18, [(0, n - 1)], size=2))
                valid = matches(17, [(i, i + 1) for i in range(n - 1)])
                model, report = fit_photometric(train, valid, n)
                self.assertTrue(report["accepted"], report)
                a, b = matches(19, [(0, n - 1)])[0, n - 1]
                diff = apply_photometric(a, model[0]).astype(int) - apply_photometric(b, model[-1])
                self.assertLess(np.abs(diff).mean(), 2)

    def test_missing_sparse_clipped_and_narrow_bridges_cannot_anchor_a_component(self):
        disconnected = matches(1, [(0, 1), (2, 3)])
        a, b = self.valid[1, 2]
        for bridge in ({}, {(1, 2): (a[:4], b[:4])}, {(1, 2): (a, np.zeros_like(b))},
                       {(1, 2): (np.full_like(a, 128), np.full_like(b, (96, 125, 132)))}):
            self.rejected({**disconnected, **bridge}, self.valid, "insufficient_training_support")
            self.rejected(self.train, {**disconnected, **bridge}, "insufficient_holdout_support")

    def test_holdout_must_be_independent_and_show_a_meaningful_gain(self):
        copied = {pair: (a.copy(), b.copy()) for pair, (a, b) in self.train.items()}
        self.rejected(self.train, copied, "reused_holdout")
        train, valid = ({pair: (a, a + 1) for pair, (a, _) in samples.items()}
                        for samples in (matches(10, combinations(range(4), 2)), self.valid))
        self.rejected(train, valid, "insufficient_improvement")

    def test_one_regressing_pair_vetoes_a_good_global_fit(self):
        a, _ = self.valid[0, 3]
        self.valid[0, 3] = a, a.copy()
        self.rejected(self.train, self.valid, "pair_regression")

    def test_more_consensus_vetoes_even_when_mean_error_falls(self):
        a, b = self.valid[0, 1]
        b[:8] = a[:8] - 19
        self.rejected(self.train, self.valid, "pair_regression")

    def test_holdout_clipping_in_one_channel_even_outside_usable_midtones(self):
        a, _ = self.valid[0, 1]
        self.valid[0, 1][1][:16, 0] = 3
        a[:16, 0] = 0
        self.rejected(self.train, self.valid, "excess_clipping")

    def test_large_shifts_and_contrast_collapse_are_not_allowed(self):
        for transform in (lambda a: a + 40, lambda a: np.rint(.8 * a + 25).astype(np.uint8)):
            train = {(0, j): (a, transform(a)) for (i, j), (a, _) in self.valid.items() if i == 0}
            self.rejected(train, self.valid, "unsafe_correction")

    def test_apply_rounds_clamps_and_does_not_edit_source_images(self):
        rgb = np.array([[[8, 100, 240], [51, 101, 10]]], dtype=np.uint8)
        original = rgb.copy()
        corrected = apply_photometric(rgb, [[1, 1.1, 1], [-10, 1.2, 20]])
        self.assertEqual(corrected.dtype, np.uint8)
        np.testing.assert_array_equal(corrected, [[[0, 111, 255], [41, 112, 30]]])
        np.testing.assert_array_equal(rgb, original)
        with self.assertRaises(ValueError):
            apply_photometric(rgb, np.full((2, 3), np.nan))
        with self.assertRaises(ValueError):
            fit_photometric({(1, 2): (rgb[0], rgb[0, :1])}, self.valid, 4)
