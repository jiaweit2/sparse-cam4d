"""Video-only controls, also validated by the launcher before GPU setup."""
import os


def geometry_options(capture=None):
    edge = os.getenv("SPARSECAM4D_VGGT_EDGE")
    projection = os.getenv("SPARSECAM4D_PROJECTION")
    if edge is not None and edge not in ("518", "672"):
        raise ValueError("SPARSECAM4D_VGGT_EDGE must be 518 or 672")
    if projection is not None and projection not in ("auto", "cpu", "cuda"):
        raise ValueError("SPARSECAM4D_PROJECTION must be auto, cpu or cuda")
    if capture is None:
        return {"vggt_edge": int(edge or 518), "projection": projection or "auto"}

    # Earlier 720p captures always used 518 and NumPy. Never rewrite their hashed manifest.
    saved_edge = capture.get("vggt_edge", 518)
    saved_projection = capture.get("projection", "cpu")
    if (("vggt_edge" in capture) != ("projection" in capture)
            or type(saved_edge) is not int or saved_edge not in (518, 672)
            or saved_projection not in ("auto", "cpu", "cuda")
            or (edge is not None and int(edge) != saved_edge)
            or (projection is not None and projection != saved_projection)):
        raise ValueError("Incompatible VGGT edge or projection mode; unset the geometry overrides "
                         "to resume the recorded settings or use a fresh --output path")
    return {"vggt_edge": saved_edge, "projection": saved_projection}


def training_options():
    options = {}
    for name, default in (("prefetch", "1"), ("compile", "0"), ("concurrent_views", "0")):
        key = "SPARSECAM4D_" + name.upper()
        value = os.getenv(key, default)
        if value not in ("0", "1"):
            raise ValueError(f"{key} must be 0 or 1")
        options[name] = value == "1"
    return options
