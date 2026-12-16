"""Video-only controls, also validated by the launcher before GPU setup."""
import os


WAN_REFINEMENT = "consensus-v1"


def geometry_options(capture=None, *, preparing=False):
    supervision = os.getenv("SPARSECAM4D_VIRTUAL_SUPERVISION")
    if supervision is not None and supervision not in ("consensus", "wan"):
        raise ValueError("SPARSECAM4D_VIRTUAL_SUPERVISION must be consensus or wan")
    edge = os.getenv("SPARSECAM4D_VGGT_EDGE")
    projection = os.getenv("SPARSECAM4D_PROJECTION")
    if edge is not None and edge not in ("518", "672"):
        raise ValueError("SPARSECAM4D_VGGT_EDGE must be 518 or 672")
    if projection is not None and projection not in ("auto", "cpu", "cuda"):
        raise ValueError("SPARSECAM4D_PROJECTION must be auto, cpu or cuda")
    if capture is None:
        return {"virtual_supervision": supervision or "consensus",
                "vggt_edge": int(edge or 518), "projection": projection or "auto"}

    # Never rewrite an older scene's hashed manifest or change its training targets.
    saved_supervision = capture.get("virtual_supervision", "wan")
    if saved_supervision not in ("consensus", "wan"):
        raise ValueError(f"Invalid virtual_supervision in capture.json: {saved_supervision!r}")
    if supervision is not None and supervision != saved_supervision:
        raise ValueError(f"SPARSECAM4D_VIRTUAL_SUPERVISION conflicts with saved mode {saved_supervision}; "
                         "unset it to resume or use a fresh --output path")
    if "wan_refinement" in capture:
        if saved_supervision != "wan" or capture["wan_refinement"] != WAN_REFINEMENT:
            raise ValueError(f"Invalid wan_refinement in capture.json: {capture['wan_refinement']!r}")
    elif preparing and saved_supervision == "wan":
        raise ValueError("Legacy Wan preprocessing cannot certify multi-camera masks; keep the old scene "
                         "and start in a fresh results directory without --resume")
    saved_edge = capture.get("vggt_edge", 518)
    saved_projection = capture.get("projection", "cpu")
    if (("vggt_edge" in capture) != ("projection" in capture)
            or type(saved_edge) is not int or saved_edge not in (518, 672)
            or saved_projection not in ("auto", "cpu", "cuda")
            or (edge is not None and int(edge) != saved_edge)
            or (projection is not None and projection != saved_projection)):
        raise ValueError("Incompatible VGGT edge or projection mode; unset the geometry overrides "
                         "to resume the recorded settings or use a fresh --output path")
    return {"virtual_supervision": saved_supervision, "vggt_edge": saved_edge, "projection": saved_projection}


def training_options():
    options = {}
    for name, default in (("prefetch", "1"), ("compile", "0"), ("concurrent_views", "0")):
        key = "SPARSECAM4D_" + name.upper()
        value = os.getenv(key, default)
        if value not in ("0", "1"):
            raise ValueError(f"{key} must be 0 or 1")
        options[name] = value == "1"
    return options
