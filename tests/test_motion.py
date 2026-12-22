"""CPU-only tests with known material points at one fixed camera."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from preprocess.motion import motion_confidence


class MotionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(32)
        self.background = rng.integers(15, 126, (120, 176, 3), dtype=np.uint8)
        texture = rng.integers(30, 221, (64, 80, 3), dtype=np.uint8)
        self.subject = cv2.GaussianBlur(texture, (0, 0), .6)
        y, x = np.indices(self.subject.shape[:2])
        # New diagonal weave in material coordinates, absent in every input.
        weave = np.where((2 * x + y) % 8 < 2, 24, -8)
        self.novel = (self.subject + weave[..., None]).astype(np.uint8)
        self.reference = self.clip(self.subject)
        self.generated = self.clip(self.novel)
        self.supported = np.ones(self.reference.shape[:3], bool)
        self.ids = np.full(self.supported.shape, 7, np.int16)
        self.target = np.zeros(self.background.shape[:2], bool)
        self.target[28:92, 48:128] = True

    def clip(self, subject, times=(-1, 0, 1)):
        frames = np.stack([self.background] * 3)
        for frame, t in zip(frames, times):
            frame[28 + 2 * t:92 + 2 * t, 48 + 5 * t:128 + 5 * t] = subject
        return frames

    def test_new_detail_follows_moving_texture_not_static_background(self):
        score = motion_confidence(self.reference, self.supported, self.generated, self.ids)
        self.assertEqual(score.shape, self.target.shape)
        self.assertEqual(score.dtype, np.float32)
        self.assertTrue(((0 <= score) & (score <= 1)).all())
        self.assertFalse(score[~self.target].any())
        moving = score[self.target]
        self.assertGreater((moving > 0).mean(), .45)
        self.assertGreater(moving[moving > 0].std(), .03)

    def test_direct_requires_independent_visible_and_synchronized_render_tracks(self):
        import torch
        from preprocess import direct

        hints = self.target
        pixels = np.flatnonzero(hints).astype(np.int32)
        depth = np.full(hints.shape, 2, np.float32)
        evidence = [direct.Evidence(frame, ~hints, hints, pixels, pixels, np.zeros(pixels.shape, bool), depth)
                    for frame in self.reference]

        def candidates(frames, *, occluded=False):
            def render(t, *, rgb_only):
                alpha = torch.full((1, *hints.shape), .94 if occluded and t == 2 else .98)
                return dict(render=torch.tensor(frames[t]).permute(2, 0, 1) / 255, alpha=alpha, depth=alpha * 2)

            with patch.object(direct, "_evidence", side_effect=lambda t, n: evidence[t]):
                return direct._candidates(range(3), 1, evidence[1], 3, render)

        good = candidates(self.generated)
        self.assertGreater(good.valid.mean(), .45)
        self.assertTrue(good.moving[good.valid].all())
        self.assertFalse(good.admitted.any())  # Still needs an independent adjacent pose.
        self.assertFalse(candidates(self.generated, occluded=True).valid.any())
        self.assertFalse(candidates(np.full_like(self.generated, 255)).valid.any())
        self.assertLess(candidates(self.clip(self.novel, (-2, -1, 0))).valid.mean(), .01)
        evidence[0].keys = pixels + hints.size
        self.assertFalse(candidates(self.generated).valid.any())

    def test_velocity_alone_is_not_synchronization(self):
        for times in ((-2, -1, 0), (0, 1, 2), (1, 0, -1), (0, 0, 0), (-1, 0, 2), (0, 0, 1)):
            with self.subTest(times=times):
                generated = self.clip(self.novel, times)
                score = motion_confidence(self.reference, self.supported, generated, self.ids)
                self.assertLess((score[self.target] > 0).mean(), .01)

    def test_generated_motion_cannot_authorize_static_evidence(self):
        static = self.clip(self.subject, (0, 0, 0))
        for generated in (self.generated, static):
            self.assertFalse(motion_confidence(static, self.supported, generated, self.ids).any())

    def test_correct_bulk_motion_with_frozen_or_flickering_detail(self):
        frozen = self.generated[1].astype(np.int16) - self.reference[1]
        flicker = np.random.default_rng(42).integers(-18, 19, size=self.reference.shape, dtype=np.int16)
        for detail in (frozen, flicker):
            generated = np.clip(self.reference + detail, 0, 255).astype(np.uint8)
            score = motion_confidence(self.reference, self.supported, generated, self.ids)
            self.assertLess((score[self.target] > 0).mean(), .01)

    def test_strong_neighbors_cannot_authorize_a_stale_hint_or_become_hints(self):
        y, x = np.indices(self.target.shape)
        hints = np.stack([((x - 5 * t) % 4 == 0) & ((y - 2 * t) % 4 == 0) for t in (-1, 0, 1)])
        self.ids[~hints] = -1
        for times, correct in (((-1, 0, 1), True), ((-2, -1, 0), False)):
            generated = np.where(hints[..., None], self.clip(self.novel, times), self.reference)
            score = motion_confidence(self.reference, self.supported, generated, self.ids)
            self.assertFalse(score[~hints[1]].any())
            acceptance = (score[self.target & hints[1]] > 0).mean()
            if correct:
                self.assertGreater(acceptance, .4)
            else:
                self.assertLess(acceptance, .02)

    def test_unsupported_occluded_and_switched_tracks(self):
        # Keep a correctly moving control region in the same frames. The
        # source switch is at the projected endpoint, not the original x.
        self.ids[0, 32:56, 53:57] = 3
        self.supported[2, 36:60, 75:93] = False
        self.supported[1, 64:84, 57:74] = False
        self.reference[2, 66:86, 85:104] = 120
        self.generated[2, 66:86, 85:104] = 120
        score = motion_confidence(self.reference, self.supported, self.generated, self.ids)
        self.assertFalse(score[36:56, 59:61].any())
        self.assertFalse(score[36:56, 71:87].any())
        self.assertFalse(score[64:84, 57:74].any())
        self.assertFalse(score[66:82, 82:97].any())
        self.assertGreater((score[36:84, 108:123] > 0).mean(), .25)

    def test_scattered_holes_do_not_supply_motion_or_erase_all_neighbors(self):
        supported = np.random.default_rng(53).random(self.supported.shape) > .05
        self.reference[~supported] = 128
        score = motion_confidence(self.reference, supported, self.generated, self.ids)
        self.assertFalse(score[~supported[1]].any())
        self.assertGreater((score[self.target] > 0).mean(), .15)
        self.reference[~supported] = 0
        np.testing.assert_allclose(motion_confidence(self.reference, supported, self.generated, self.ids),
                                   score, atol=1e-4)

    def test_generated_holes_cannot_influence_supported_tracks(self):
        supported = np.random.default_rng(53).random(self.supported.shape) > .05
        ids = np.where(supported, self.ids, -1)
        neutral = self.generated.copy()
        neutral[~supported] = 128
        expected = motion_confidence(self.reference, supported, neutral, ids)
        self.assertGreater((expected[self.target] > 0).mean(), .15)
        noise = np.random.default_rng(872).integers(0, 256, self.generated.shape, dtype=np.uint8)
        for t in (0, 1, 2):
            with self.subTest(frame=t):
                changed = neutral.copy()
                changed[t, ~supported[t]] = noise[t, ~supported[t]]
                changed.flags.writeable = False
                actual = motion_confidence(self.reference, supported, changed, ids)
                np.testing.assert_array_equal(actual > 0, expected > 0)
                np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)

    def test_tracks_leaving_the_image(self):
        score = motion_confidence(self.reference[:, :, :100], self.supported[:, :, :100],
                                  self.generated[:, :, :100], self.ids[:, :, :100])
        self.assertFalse(score[:, 95:].any())
        self.assertGreater((score[36:84, 58:85] > 0).mean(), .35)

    def test_no_texture_aperture_and_repeated_tiles(self):
        y, x = np.indices(self.target.shape)
        for pattern in (np.zeros_like(x), x // 4, x // 4 + y // 4, x // 12 + y // 12):
            image = ((pattern % 2) * 170 + 40).astype(np.uint8)
            frames = np.stack([np.roll(image, (t * 2, t * 5), (0, 1)) for t in (-1, 0, 1)])
            rgb = np.repeat(frames[..., None], 3, axis=-1)
            self.assertFalse(motion_confidence(rgb, self.supported, rgb, self.ids).any())

    def test_small_or_invalid_input(self):
        tiny = np.s_[:, :12, :14]
        score = motion_confidence(self.reference[tiny], self.supported[tiny], self.generated[tiny], self.ids[tiny])
        self.assertEqual(score.shape, (12, 14))
        self.assertFalse(score.any())
        with self.assertRaises(ValueError):
            motion_confidence(self.reference[:2], self.supported, self.generated, self.ids)
        with self.assertRaises(ValueError):
            motion_confidence(self.reference, self.supported, self.generated, self.ids.astype(float))
