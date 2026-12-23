"""Video-only controls, also validated by the launcher before GPU setup."""
import os
from pathlib import Path


# Retained for the identity of existing captures and precomputed training data.
LEGACY_PINS = {
    "model": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "revision": "b8fff7315c768468a5333511427288870b2e9635",
    "lora": "Perflow-Shuai/Wan2.2-5B-NonAR-DMD-4Step-LoRA-r64-iter1600",
    "lora_revision": "3e23ff0e949cec32c3dce7213fc55e182c9f142c",
}
WAN_REFINEMENT = "appearance-v1"
ENHANCED = "wan-enhanced"
WAN_REFINEMENTS = {"wan": WAN_REFINEMENT, ENHANCED: "spatiotemporal-v1"}
VIDEO_POLICY = "matched-v2"
DIRECT = "direct"
SUPERVISION_MODES = ("real", "consensus", DIRECT, *WAN_REFINEMENTS)


def gpu_profile():
    profile = os.getenv("SPARSECAM4D_GPU_PROFILE", "single")
    if profile not in ("single", "dual-t4"):
        raise ValueError("SPARSECAM4D_GPU_PROFILE must be single or dual-t4")
    return profile


def appearance_path(image):
    image = Path(image)
    return image.parent.parent / "appearance" / image.name


def direct_path(image):
    image = Path(image)
    return image.parent.parent / "guidance" / image.with_suffix(".npz").name


def real_options(capture=None):
    """Production is real-only. A missing saved mode used to mean Wan, never real."""
    if capture is not None:
        if (capture.get("virtual_supervision") != "real" or capture.get("views_per_gap") != 0
                or "wan_refinement" in capture):
            raise ValueError("Cannot resume a virtual or unmarked capture as real. Use its original checkout "
                             "or start in a fresh --output directory without --resume.")
        if LEGACY_PINS.keys() & capture.keys() and not LEGACY_PINS.items() <= capture.items():
            raise ValueError("Changed or incomplete pinned Wan metadata in an older real capture")
    options = geometry_options(capture)
    if options["virtual_supervision"] != "real":
        raise ValueError("Production accepts only SPARSECAM4D_VIRTUAL_SUPERVISION=real. "
                         "Use scripts.artifixer after real-camera training for repair.")
    return options


def geometry_options(capture=None):
    trajectory = os.getenv("SPARSECAM4D_CAMERA_PATH")
    if trajectory is not None and trajectory not in ("linear", "arc150"):
        raise ValueError("SPARSECAM4D_CAMERA_PATH must be linear or arc150")
    supervision = os.getenv("SPARSECAM4D_VIRTUAL_SUPERVISION")
    if supervision is not None and supervision not in SUPERVISION_MODES:
        raise ValueError(f"SPARSECAM4D_VIRTUAL_SUPERVISION must be one of {', '.join(SUPERVISION_MODES)}")
    edge = os.getenv("SPARSECAM4D_VGGT_EDGE")
    projection = os.getenv("SPARSECAM4D_PROJECTION")
    if edge is not None and edge not in ("518", "672"):
        raise ValueError("SPARSECAM4D_VGGT_EDGE must be 518 or 672")
    if projection is not None and projection not in ("auto", "cpu", "cuda"):
        raise ValueError("SPARSECAM4D_PROJECTION must be auto, cpu or cuda")
    if capture is None:
        return {"virtual_supervision": supervision or "real", "trajectory": trajectory or "linear",
                "vggt_edge": int(edge or 518), "projection": projection or "auto"}

    # Never rewrite an older scene's hashed manifest or change its training targets.
    if capture.get("gpu_profile", "single") != gpu_profile():
        raise ValueError("SPARSECAM4D_GPU_PROFILE conflicts with the saved GPU profile; use a separate output")
    if gpu_profile() == "dual-t4" and capture.get("video_policy") != VIDEO_POLICY:
        raise ValueError("Dual T4 requires a fresh matched-v2 capture")
    saved_supervision = capture.get("virtual_supervision", "wan")
    saved_path = capture.get("trajectory", "linear")
    if (saved_path not in ("linear", "arc150") or (trajectory and trajectory != saved_path)
            or (saved_path == "arc150" and ("video_policy" not in capture or len(capture["videos"]) != 4))):
        raise ValueError("SPARSECAM4D_CAMERA_PATH conflicts with the saved trajectory or camera count")
    if saved_supervision not in SUPERVISION_MODES:
        raise ValueError(f"Invalid virtual_supervision in capture.json: {saved_supervision!r}")
    if saved_supervision == DIRECT and capture.get("video_policy") != VIDEO_POLICY:
        raise ValueError("Direct texture requires a fresh matched-v2 capture")
    if (("video_policy" in capture or saved_supervision in ("real", ENHANCED))
            and capture.get("video_policy") not in ("matched-v1", VIDEO_POLICY)):
        raise ValueError(f"Invalid video_policy in capture.json: {capture.get('video_policy')!r}")
    if supervision is not None and supervision != saved_supervision:
        raise ValueError(f"SPARSECAM4D_VIRTUAL_SUPERVISION conflicts with saved mode {saved_supervision}; "
                         "unset it to resume or use a fresh --output path")
    if "wan_refinement" in capture or ("video_policy" in capture and saved_supervision in WAN_REFINEMENTS):
        expected = WAN_REFINEMENTS.get(saved_supervision) if "video_policy" in capture else "consensus-v1"
        if saved_supervision not in WAN_REFINEMENTS or capture.get("wan_refinement") != expected:
            raise ValueError(f"Invalid wan_refinement in capture.json: {capture.get('wan_refinement')!r}")
    saved_edge = capture.get("vggt_edge", 518)
    saved_projection = capture.get("projection", "cpu")
    if (("vggt_edge" in capture) != ("projection" in capture)
            or type(saved_edge) is not int or saved_edge not in (518, 672)
            or saved_projection not in ("auto", "cpu", "cuda")
            or (edge is not None and int(edge) != saved_edge)
            or (projection is not None and projection != saved_projection)):
        raise ValueError("Incompatible VGGT edge or projection mode; unset the geometry overrides "
                         "to resume the recorded settings or use a fresh --output path")
    return {"virtual_supervision": saved_supervision, "vggt_edge": saved_edge, "projection": saved_projection,
            "trajectory": saved_path}


def training_options():
    options = {}
    for name, default in (("prefetch", "1"), ("compile", "0"), ("concurrent_views", "0")):
        key = "SPARSECAM4D_" + name.upper()
        value = os.getenv(key, default)
        if value not in ("0", "1"):
            raise ValueError(f"{key} must be 0 or 1")
        options[name] = value == "1"
    return options
