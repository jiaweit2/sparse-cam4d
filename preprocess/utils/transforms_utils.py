"""Extend a fixed rig in camera-major order using native normalized time."""
import json


def extend_anchor_to_all_timestamps(anchor, output, files, *, generated=()):
    cameras = json.loads(anchor.read_text())
    count = len(next(iter(files.values())))
    if (not count or len(cameras) != len(files) or any(len(paths) != count for paths in files.values())
            or any(c["is_true_image"] != 1 or c["id"] != i for i, c in enumerate(cameras))):
        raise ValueError("Camera path does not match the synchronized real inputs")
    records = [dict(camera, file_path=f"images/{path.name}", time=t / count, time_pseudo=0.0)
               for camera, paths in zip(cameras, files.values(), strict=True) for t, path in enumerate(paths)]
    records.extend(generated)
    output.write_text(json.dumps(records, indent=4, allow_nan=False))
