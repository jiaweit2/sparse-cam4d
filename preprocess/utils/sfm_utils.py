"""Point-cloud I/O for VGGT initialization and reconstruction controls."""
import numpy as np
from plyfile import PlyData, PlyElement


def store_ply_with_time(path: str, xyz: np.ndarray, rgb: np.ndarray, time: np.ndarray = None) -> None:
    """Save point cloud to PLY, optionally with per-point time attribute."""
    if time is None:
        dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"),
                 ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
                 ("red", "u1"), ("green", "u1"), ("blue", "u1")]
        normals = np.zeros_like(xyz)
        attributes = np.concatenate((xyz, normals, rgb), axis=1)
    else:
        dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"),
                 ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
                 ("red", "u1"), ("green", "u1"), ("blue", "u1"),
                 ("time", "f4")]
        normals = np.zeros_like(xyz)
        attributes = np.concatenate((xyz, normals, rgb, time.reshape(-1, 1)), axis=1)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    elements[:] = list(map(tuple, attributes))
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)


def load_ply(path: str):
    """Load PLY point cloud. Returns (positions, colors, normals, timestamps)."""
    plydata = PlyData.read(path)
    v = plydata["vertex"]
    positions = np.vstack([v["x"], v["y"], v["z"]]).T
    colors = np.vstack([v["red"], v["green"], v["blue"]]).T
    normals = np.vstack([v["nx"], v["ny"], v["nz"]]).T if "nx" in v else None
    timestamps = v["time"][:, None] if "time" in v else None
    return positions, colors, normals, timestamps
