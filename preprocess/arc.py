"""Subject-centered paths for ordered, inward-looking OpenCV cameras."""
from numbers import Integral, Real

import numpy as np
from scipy.spatial.transform import Rotation


def _focus_and_down(centers, rotations):
    # Minimize squared perpendicular distances to the optical axes.
    forward = rotations[:, :, 2]
    forward = forward / np.linalg.norm(forward, axis=1, keepdims=True)
    projectors = np.eye(3) - forward[:, :, None] * forward[:, None, :]
    system = projectors.sum(axis=0)
    if np.linalg.cond(system) > 1e4:
        raise ValueError("Cannot triangulate arc focus; use cameras with more angular separation")
    origin = centers.mean(axis=0)
    offsets = projectors @ (centers - origin)[:, :, None]
    focus = origin + np.linalg.solve(system, offsets.sum(axis=0)[:, 0])

    # Pitch changes camera down but not right. Fit a horizontal plane to the
    # right axes, using the down axes only to resolve its normal's sign.
    right = rotations[:, :, 0]
    values, vectors = np.linalg.eigh(right.T @ right)
    # Require two independent horizontal directions, both above the roll noise.
    if values[1] <= max(1e-4 * values[2], 2 * values[0]):
        raise ValueError("Ambiguous arc horizontal plane; check camera separation and roll")
    down = vectors[:, 0]
    alignment = rotations[:, :, 1] @ down
    if alignment.mean() < 0:
        down = -down
        alignment = -alignment
    if np.any(alignment <= 1e-6):
        raise ValueError("Inconsistent camera down directions; check for inverted or vertical views")
    return focus, down


def _frame(direction, down):
    """Orthonormal right/down/forward frame looking along each direction."""
    forward = direction / np.linalg.norm(direction, axis=1, keepdims=True)
    right = np.cross(down, forward)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    return np.stack((right, np.cross(forward, right), forward), axis=2)


def arc_path(c2w, k, views_per_gap, max_degrees=150.0):
    """Interleave exact real poses and scaled intrinsics with virtual views.

    Assumes a shared subject and roughly upright cameras in either azimuth
    order. Return (poses, intrinsics, positive horizontal span in degrees).
    The limit rejects wide arcs; it never stretches or closes the path.
    """
    if isinstance(views_per_gap, bool) or not isinstance(views_per_gap, Integral) or views_per_gap < 1:
        raise ValueError("views_per_gap must be a positive integer")
    if isinstance(max_degrees, bool) or not isinstance(max_degrees, Real) or not 0 < max_degrees < 360:
        raise ValueError("max_degrees must be positive and less than 360")
    if np.iscomplexobj(c2w) or np.iscomplexobj(k):
        raise ValueError("Arc poses and intrinsics must be real-valued")
    c2w = np.asarray(c2w, dtype=float)
    k = np.asarray(k, dtype=float)
    if c2w.ndim != 3 or c2w.shape[1:] != (4, 4) or len(c2w) < 2 or k.shape != (len(c2w), 3, 3):
        raise ValueError("Arc needs at least two (N, 4, 4) poses with matching (N, 3, 3) intrinsics")
    rotations, centers = c2w[:, :3, :3], c2w[:, :3, 3]
    if (not np.isfinite(c2w).all() or not np.allclose(c2w[:, 3], [0, 0, 0, 1])
            or not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4)):
        raise ValueError("Invalid arc poses; use finite OpenCV camera-to-world rigid transforms")
    if (not np.isfinite(k).all() or np.any(k[:, 2] != [0, 0, 1])
            or np.any(k[:, 1, 0] != 0) or np.any(k[:, (0, 1), (0, 1)] <= 0)):
        raise ValueError("Invalid arc intrinsics; use finite upper triangular K with positive focal lengths")

    focus, down = _focus_and_down(centers, rotations)
    directions = focus - centers
    local = np.einsum("ni,nij->nj", directions, rotations)
    depth = local[:, 2]
    if np.any(depth <= 1e-6 * depth.max()) or np.any(np.linalg.norm(local[:, :2], axis=1) >= depth):
        raise ValueError("Arc focus must be in front of and within 45 degrees of every optical axis")

    vertical = directions @ down
    horizontal = directions - vertical[:, None] * down
    radii = np.linalg.norm(horizontal, axis=1)
    if np.any(radii <= 1e-6 * depth):
        raise ValueError("Undefined arc azimuth; avoid cameras directly above or below the subject")
    first = horizontal[0] / radii[0]
    tangent = np.cross(down, first)
    azimuth = np.unwrap(np.arctan2(horizontal @ tangent, horizontal @ first))
    steps = np.diff(azimuth)
    if np.any(np.abs(steps) < 1e-6) or np.any(np.abs(steps) >= np.pi - 1e-6):
        raise ValueError("Arc needs distinct adjacent azimuths separated by less than 180 degrees")
    if not (np.all(steps > 0) or np.all(steps < 0)):
        raise ValueError("Backtracking arc; supply cameras in physical azimuth order")
    span = float(np.degrees(abs(azimuth[-1] - azimuth[0])))
    # Allow float32 calibration roundoff at the limit, never a complete turn.
    if span >= 360 - 1e-5:
        raise ValueError("Arc makes a complete turn; select an open sequence of cameras")
    if span > max_degrees + 1e-5:
        raise ValueError(f"Arc spans {span:.2f} degrees, exceeding {max_degrees:g}; select a narrower rig")

    stride = int(views_per_gap) + 1
    index = np.arange((len(c2w) - 1) * stride + 1)
    left = np.minimum(index // stride, len(c2w) - 2)
    alpha = (index - left * stride) / stride

    def interpolate(values):
        weight = alpha.reshape((-1,) + (1,) * (values.ndim - 1))
        return (1 - weight) * values[left] + weight * values[left + 1]

    angle = interpolate(azimuth)[:, None]
    elevation = interpolate(np.arctan2(vertical, radii))[:, None]
    heading = np.cos(angle) * first + np.sin(angle) * tangent
    world = _frame(np.cos(elevation) * heading + np.sin(elevation) * down, down)

    # Interpolate where the subject appears, not just the camera orientation.
    # Align the corresponding local ray with the world direction, retaining
    # the real cameras' residual roll about that ray.
    all_k = interpolate(k)
    pixels = k @ (local / depth[:, None])[:, :, None]
    rays = np.linalg.solve(all_k, interpolate(pixels))[:, :, 0]
    camera = _frame(rays, [0, 1, 0])
    residual = world[::stride].transpose(0, 2, 1) @ rotations @ camera[::stride]
    roll = np.unwrap(np.arctan2(residual[:, 1, 0], residual[:, 0, 0]))
    twist = Rotation.from_euler("z", interpolate(roll)).as_matrix()
    orientation = world @ twist @ camera.transpose(0, 2, 1)

    # Solve for depth from the mean pixels per world unit at the focus.
    focal = k[:, (0, 1), (0, 1)].mean(axis=1)
    all_depth = interpolate(focal) / interpolate(focal / depth)
    poses = np.tile(np.eye(4), (len(index), 1, 1))
    poses[:, :3, :3] = orientation
    poses[:, :3, 3] = focus - all_depth[:, None] * (orientation @ rays[:, :, None])[:, :, 0]
    poses[::stride] = c2w
    all_k[::stride] = k
    return poses, all_k, span
