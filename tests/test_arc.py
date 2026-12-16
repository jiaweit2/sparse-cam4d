import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from preprocess.arc import arc_path


FOCUS = np.array([0.5, -1.25, 2.0])


def rig(azimuth, elevation=0, radius=3, roll=0):
    yaw, pitch, twist = np.broadcast_arrays(azimuth, elevation, roll)
    poses = np.tile(np.eye(4), (len(yaw), 1, 1))
    angles = np.column_stack((yaw, -pitch, twist))
    poses[:, :3, :3] = Rotation.from_euler("YXZ", angles, degrees=True).as_matrix()
    poses[:, :3, 3] = FOCUS - np.asarray(radius)[..., None] * poses[:, :3, 2]
    k = np.tile([[960., 0, 640], [0, 950., 368], [0, 0, 1]], (len(yaw), 1, 1))
    return poses, k


class ArcTests(unittest.TestCase):
    def test_uniform_azimuth_per_gap_with_elevation_and_no_closing_segment(self):
        azimuth = [120, 155, 187, 270]
        elevation = [-6, 33, 0, 18]
        poses, k = rig(azimuth, elevation, radius=[4, 2, 3.5, 2.5])
        path, intrinsics, span = arc_path(poses, k, 8)
        self.assertEqual(path.shape, (28, 4, 4))
        self.assertEqual(intrinsics.shape, (28, 3, 3))
        np.testing.assert_array_equal(path[::9], poses)
        np.testing.assert_array_equal(intrinsics[::9], k)
        self.assertAlmostEqual(span, 150)
        delta = FOCUS - path[:, :3, 3]
        unit = delta / np.linalg.norm(delta, axis=1, keepdims=True)
        np.testing.assert_allclose(unit, path[:, :3, 2], atol=1e-12)
        yaw = np.degrees(np.unwrap(np.arctan2(delta[:, 0], delta[:, 2])))
        pitch = np.degrees(np.arcsin(unit[:, 1]))
        for actual, expected in ((yaw, azimuth), (pitch, elevation)):
            np.testing.assert_allclose(actual, np.interp(np.arange(28), [0, 9, 18, 27], expected), atol=1e-10)

    def test_off_axis_framing_roll_and_scale_in_both_directions(self):
        poses, k = rig([0, 35, 67, 145], radius=[4, 2, 3, 3], roll=[-7, 12, -6, 8])
        # Perpendicular offsets sum to zero, so FOCUS remains the least-squares
        # intersection, but no real camera centers it in the image.
        poses[:, 1, 3] += [.4, -.2, -.4, .2]
        k[:, 0, 0] = [880, 1150, 1050, 1650]
        k[:, 1, 1] = [875, 1140, 1060, 1640]
        k[:, 0, 2] += [50, -10, 5, -30]
        path, intrinsics, span = arc_path(poses, k, 8)
        reverse, reverse_k, reverse_span = arc_path(poses[::-1], k[::-1], 8)
        self.assertAlmostEqual(span, reverse_span)
        self.assertGreater(span, 0)
        np.testing.assert_allclose(reverse, path[::-1], atol=1e-12)
        np.testing.assert_allclose(reverse_k, intrinsics[::-1])
        np.testing.assert_array_equal(path[::9], poses)
        np.testing.assert_array_equal(intrinsics[::9], k)

        rotations = path[:, :3, :3]
        np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-12)
        np.testing.assert_allclose(rotations @ rotations.transpose(0, 2, 1) - np.eye(3), 0, atol=1e-12)
        steps = Rotation.from_matrix(rotations[:-1].transpose(0, 2, 1) @ rotations[1:])
        self.assertLess(np.degrees(steps.magnitude()).max(), 10)
        local = np.einsum("ni,nij->nj", FOCUS - path[:, :3, 3], rotations)
        pixels = (intrinsics @ local[:, :, None])[:, :2, 0] / local[:, 2:]
        scale = intrinsics[:, (0, 1), (0, 1)] / local[:, 2:]
        for left in (0, 9, 18):
            gap = slice(left, left + 10)
            np.testing.assert_allclose(intrinsics[gap], np.linspace(intrinsics[left], intrinsics[left + 9], 10))
            np.testing.assert_allclose(pixels[gap], np.linspace(pixels[left], pixels[left + 9], 10), atol=1e-8)
            expected = np.linspace(scale[left], scale[left + 9], 10)
            np.testing.assert_allclose(scale[gap], expected, rtol=.003)
            np.testing.assert_allclose(scale[gap].mean(axis=1), expected.mean(axis=1), atol=1e-8)

    def test_rotated_world_and_two_anchors_preserve_radius(self):
        poses, k = rig([-60, 60])
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("xyz", [100, -42, 27], degrees=True).as_matrix()
        transform[:3, 3] = [2, 5, -3]
        path, _, span = arc_path(transform @ poses, k, 1)
        expected, _ = rig([-60, 0, 60])
        np.testing.assert_allclose(path, transform @ expected, atol=1e-12)
        self.assertAlmostEqual(span, 120)

    def test_reject_over_limit_backtracking_and_ambiguous_steps(self):
        for angles, limit, reason in (([0, 50, 115, 151], 150, "exceeding"),
                                      ([115, 60, 0], 110, "exceeding"),
                                      ([0, 70, 35, 100], 150, "Backtracking"),
                                      ([0, 45, 45, 90], 150, "distinct"),
                                      ([0, 90, 180, 270, 360], 359.999999, "complete turn"),
                                      ([0, 180, 220], 250, "180 degrees")):
            with self.subTest(angles=angles), self.assertRaisesRegex(ValueError, reason):
                arc_path(*rig(angles), 8, max_degrees=limit)

    def test_reject_unobservable_focus_or_horizontal_plane_and_outward_views(self):
        for angles in ([0, 0, 0], [0, .001, .002]):
            with self.subTest(angles=angles), self.assertRaisesRegex(ValueError, "focus"):
                arc_path(*rig(angles), 8)
        with self.assertRaisesRegex(ValueError, "horizontal plane"):
            arc_path(*rig([0, 0, 0], elevation=[-30, 0, 30]), 8)
        poses, k = rig([0, 60, 120])
        poses[1, :3, :3] *= [-1, -1, 1]
        with self.assertRaisesRegex(ValueError, "inverted"):
            arc_path(poses, k, 8)
        poses[1, :3, :3] *= [1, -1, -1]
        with self.assertRaisesRegex(ValueError, "in front"):
            arc_path(poses, k, 8)

    def test_reject_invalid_inputs(self):
        poses, k = rig([0, 45, 90])
        for count in (0, -1, 1.5, True):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "views_per_gap"):
                arc_path(poses, k, count)
        for limit in (0, np.nan, np.inf, 360):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "max_degrees"):
                arc_path(poses, k, 8, limit)
        for p, intrinsics in ((poses[:1], k[:1]), (poses, k[1:]), (poses[:, :3], k)):
            with self.assertRaises(ValueError):
                arc_path(p, intrinsics, 8)
        for row, col, value in ((0, 3, np.nan), (0, 0, -1), (3, 3, 0)):
            with self.subTest(row=row, col=col), self.assertRaisesRegex(ValueError, "poses"):
                bad = poses.copy()
                bad[0, row, col] = value
                arc_path(bad, k, 8)
        for row, col, value in ((0, 0, 0), (1, 1, np.inf), (2, 0, .1)):
            with self.subTest(row=row, col=col), self.assertRaisesRegex(ValueError, "intrinsics"):
                bad = k.copy()
                bad[0, row, col] = value
                arc_path(poses, bad, 8)


if __name__ == "__main__":
    unittest.main()
