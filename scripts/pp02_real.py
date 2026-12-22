"""Short dual-T4 PP02 reconstruction and camera-03 render comparison, not a production run."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from preprocess import runtime
from utils import checkpoints
from utils.video_options import VIDEO_POLICY, geometry_options, gpu_profile


EVALUATION = "pp02-real-v1"
# The native trainer does not step Adam on the final pair. Stop before densification or pose fitting.
STEPS = 401


def prepare(scene):
    from omegaconf import OmegaConf
    from preprocess import views
    from scripts import pp02_holdout as h

    runtime.preflight_cuda()
    videos = h.recordings()
    scene.mkdir()
    images = scene / "images"
    images.mkdir()
    with TemporaryDirectory(dir=scene) as tmp:
        work = Path(tmp)
        model = views.load_vggt("cuda:0")
        _, _, prior, poses, k, _, calibration = h.calibrate(work, videos, model)
        (scene / checkpoints.CALIBRATION).write_text(json.dumps(calibration, allow_nan=False))
        print(f"Early rig: {'refined' if calibration['accepted'] else 'kept VGGT'}: {calibration['reason']}", flush=True)
        decoded = h.extract(videos, work / "sources", h.SOURCES, h.TIMES.stop)
        clip = {c: [decoded[c][t].rename(images / decoded[c][t].name) for t in h.TIMES] for c in h.SOURCES}

    # Never initialize with the four-camera calibration cloud. Only the three
    # source depths at the action start enter the fixed, early rig's gauge.
    size = h.CAPTURE_SIZE
    paths = tuple(clip[c][0] for c in h.SOURCES)
    frame = views._rig_frame(model, paths, size, h.GRID, [prior[c] for c in h.SOURCES])[2]
    ids = [h.RIG.index(c) for c in h.SOURCES]
    cameras = views.camera_path(poses[ids], k[ids], size, size, 0)
    for cam, path in zip(cameras, paths, strict=True):
        cam["file_path"] = f"images/{path.name}"
    views._project_frames(scene, cameras, lambda t: frame, range(1), 1, size, views.projection_device("auto") or "cpu",
                          None, wan=False, matched_video=True)
    views.finish_scene(scene, clip, len(h.TIMES), len(cameras), real_only=True)
    config = scene / "train.yaml"
    cfg = OmegaConf.load(config)
    cfg.OptimizationParams.iterations = STEPS
    OmegaConf.save(cfg, config)
    capture = dict(evaluation=EVALUATION, gpu_profile="dual-t4", video_policy=VIDEO_POLICY, **geometry_options(),
                   frames=len(h.TIMES), times=list(h.TIMES), sources=h.SOURCES, capture_size=size, views_per_gap=0,
                   videos=[videos[c].name for c in h.SOURCES],
                   source_sha256={str(c): checkpoints.sha256(videos[c]) for c in h.SOURCES})
    (scene / "capture.json").write_text(json.dumps(capture))
    checkpoints.finish_stage(scene, checkpoints.PREPARED)


def check_fit(result):
    peaks = result.get("peak_bytes")
    points, changed = result.get("points"), result.get("changed_dc")
    if (result.get("real") != [STEPS, STEPS] or result.get("virtual") != [0, 0]
            or result.get("nonzero_pairs") != result["real"] or result.get("updates") != STEPS - 1
            or not isinstance(peaks, list) or len(peaks) != 2 or not all(type(n) is int and n > 0 for n in peaks)
            or type(points) is not int or type(changed) is not int or not 0 < changed <= 3 * points):
        raise ValueError("Incomplete dual-T4 real-only evaluation")


class RealEvaluation:
    """Observe the native trainer without adding a loss or changing the sampled views."""

    def __init__(self, capture, dataset, opt, hyper, checkpoint):
        from scripts import pp02_holdout as h

        self.scene = Path(dataset.source_path)
        self.output = self.scene / "model"
        if (capture["evaluation"] != EVALUATION or checkpoint is not None or capture.get("smoke")
                or gpu_profile() != "dual-t4" or capture["virtual_supervision"] != "real"
                or capture["sources"] != list(h.SOURCES) or capture["times"] != list(h.TIMES)
                or capture["frames"] != dataset.Ntime or dataset.Ntime != len(h.TIMES)
                or Path(dataset.model_path) != self.output or dataset.scene_scale_ratio != 1
                or (self.output / "control.json").exists() or (self.output / "predictions.npz").exists()
                or any(self.output.glob("*.pth"))
                or dataset.wan_appearance or hyper.train_distortion or opt.iterations != STEPS
                or opt.densify_from_iter < STEPS or opt.cam_optim_from_iter < STEPS):
            raise ValueError("PP02 evaluation requires a fresh, bounded dual-T4 real-only scene")
        self.digest = checkpoints.stage_digest(self.scene, checkpoints.PREPARED)
        if self.digest != (self.scene / checkpoints.PREPARED).read_text().strip():
            raise ValueError("Changed PP02 evaluation scene")
        self.ply_sha256 = checkpoints.sha256(self.scene / dataset.ply_file)
        self.capture = capture
        self.timestamps = [(i / len(h.TIMES)) / dataset.frame_ratio for i in range(len(h.TIMES))]
        self.nonzero = [0, 0]

    def _observe(self, rank, gradient):
        import torch

        if not torch.isfinite(gradient).all() or not gradient.any():
            raise FloatingPointError(f"Missing or non-finite real DC contribution on device {rank}")
        self.nonzero[rank] += 1

    def start(self, dual, views, pipe, renderer):
        import numpy as np
        from scene.differentiable_cameras import DifferentiableCamera
        from scripts import pp02_holdout as h

        expected = [(j, ts, f"images/cam{j:02d}_{t:04d}.png", True, h.CAPTURE_SIZE)
                    for j in range(len(h.SOURCES)) for t, ts in zip(h.TIMES, self.timestamps, strict=True)]
        if sorted((v.camera_id, v.timestamp, v.file_path, v.is_true_image, v.resolution) for v in views) != expected:
            raise ValueError("Expected only the synchronized PP02 02/04/05 action frames")
        self.calibration = json.loads((self.scene / checkpoints.CALIBRATION).read_text())
        i = h.RIG.index(3)
        w2c = np.linalg.inv(self.calibration["poses"][i])
        k = np.asarray(self.calibration["intrinsics"][i])
        model, _, background = dual.primary
        self.camera = DifferentiableCamera(3, w2c[:3, :3].T, w2c[:3, 3], *h.CAPTURE_SIZE,
                                           k[0, 2], k[1, 2], k[0, 0], k[1, 1], data_device=background.device)
        self.pipe, self.renderer = pipe, renderer
        self.before = model._features_dc.detach().clone()
        self.initial, self.initial_opaque = self._render(dual)
        # Observe each leaf before peer reduction; a nonzero combined gradient
        # alone would not prove the second device contributed.
        for rank, replica in enumerate((model, dual.peer)):
            replica._features_dc.register_hook(partial(self._observe, rank))

    def _render(self, dual):
        import numpy as np
        import torch

        model, _, background = dual.primary
        w, h = self.camera.width, self.camera.height
        frames, opaque = [], []
        with torch.no_grad():
            for ts in self.timestamps:
                view = SimpleNamespace(timestamp=ts, image_width=w, image_height=h, is_true_image=True)
                result = self.renderer(view, self.camera, model, self.pipe, background,
                                       apply_distortion=False, screen_grad=False, rgb_only=False)
                rgb, alpha = result["render"], result["alpha"]
                if (rgb.shape != (3, h, w) or alpha.shape != (1, h, w)
                        or not torch.isfinite(rgb).all() or not torch.isfinite(alpha).all()):
                    raise ValueError("Invalid PP02 held-out render")
                frames.append(rgb.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy())
                opaque.append(int((alpha >= .95).sum()))
        return np.stack(frames), opaque

    def finish(self, dual):
        import numpy as np
        import torch

        dual.synchronize()
        model = dual.primary[0]
        dc = model._features_dc.detach()
        if not torch.isfinite(dc).all():
            raise FloatingPointError("Non-finite PP02 Gaussian colors")
        fit = dict(real=dual.real, virtual=dual.virtual, nonzero_pairs=self.nonzero,
                   updates=int(model.optimizer.state[model._features_dc]["step"].item()),
                   changed_dc=int((self.before != dc).sum()), points=len(dc),
                   peak_bytes=dual.peak_bytes, reserved_bytes=dual.reserved)
        check_fit(fit)
        trained, opaque = self._render(dual)
        dual.record_peaks()
        predictions = self.output / "predictions.npz"
        with checkpoints.atomic_output(predictions) as tmp, tmp.open("wb") as f:
            np.savez_compressed(f, initial=self.initial, trained=trained)
        report = dict(stage="complete", evaluation=EVALUATION, digest=self.digest, ply_sha256=self.ply_sha256, **fit,
                      sources=self.capture["sources"], times=self.capture["times"],
                      source_sha256=self.capture["source_sha256"], calibration=self.calibration,
                      torch=torch.__version__, cuda=torch.version.cuda, gpu=[torch.cuda.get_device_name(i) for i in range(2)],
                      opaque_pixels_by_frame=dict(initial=self.initial_opaque, trained=opaque),
                      predictions_sha256=checkpoints.sha256(predictions))
        with checkpoints.atomic_output(self.output / "control.json") as tmp:
            tmp.write_text(json.dumps(report, allow_nan=False, indent=2))


def score(output):
    """Decode held-out RGB only after both prediction clips have been frozen."""
    import numpy as np
    from scripts import pp02_holdout as h, pp02_metrics as metrics

    control = json.loads((output / "control.json").read_text())
    predictions = output / "predictions.npz"
    videos = h.recordings()
    check_fit(control)
    rig = control["calibration"]
    early = rig["fit_frames"] + rig["validation_frames"]
    # Standalone native controls identify the revision and report nvidia-smi rows instead of Torch names.
    if control.get("evaluation") == EVALUATION:
        devices = control.get("gpu")
    elif "evaluation" not in control and control.get("revision") and control.get("wan") is False:
        devices = control.get("devices_mib")
    else:
        raise ValueError("Not a PP02 real-only control")
    if (control["stage"] != "complete" or control["sources"] != list(h.SOURCES) or control["times"] != list(h.TIMES)
            or not isinstance(devices, list) or len(devices) != 2
            or any(not isinstance(row, str) or "T4" not in row.partition(",")[0].split() for row in devices)
            or not rig["fit_frames"] or not rig["validation_frames"] or len(early) != len(set(early))
            or any(type(t) is not int or t not in range(h.CALIBRATION_FRAMES) for t in early)
            or control["source_sha256"] != {str(c): checkpoints.sha256(videos[c]) for c in h.SOURCES}
            or control["predictions_sha256"] != checkpoints.sha256(predictions)):
        raise ValueError("Incomplete or mismatched PP02 control")
    with np.load(predictions, allow_pickle=False) as data:
        initial, trained = data["initial"], data["trained"]
    shape = (len(h.TIMES), *h.CAPTURE_SIZE[::-1], 3)
    if any(x.shape != shape or x.dtype != np.uint8 for x in (initial, trained)):
        raise ValueError("Expected two aligned 720p camera-03 RGB clips")
    if not rig["accepted"]:
        print(f"Using unrefined VGGT poses: {rig['reason']}")
    with TemporaryDirectory() as tmp:
        paths = h.extract(videos, Path(tmp) / "truth", (3,), h.TIMES.stop, scoring=True)[3]
        truth = np.stack([h._image(paths[t], "RGB") for t in h.TIMES])
    scores = {}
    for name, region in {"all": np.ones(shape[:3], bool), **metrics.regions(truth)}.items():
        group = metrics.compare(truth, initial, trained, region)
        group["initial"] = group.pop("evidence")
        group["trained"] = group.pop("proposal")
        scores[name] = group
        errors = ", ".join(f"{label} {group['initial'][key]} -> {group['trained'][key]}"
                           for key, label in (("rgb", "RGB MAE"), ("edge", "edge"), ("drift", "drift")))
        print(f"{name}: {group['pixels']} pixels, {errors}")
    print("Trained subject motion RGB MAE vs. camera 03 at t-1, t, t+1:",
          scores["subject_motion"]["trained"]["lag_rgb"])
    x0, y0, x1, y1 = metrics.SUBJECT
    rows = [(f"t={t}", *(clip[i, y0:y1, x0:x1] for clip in (truth, initial, trained))) for i, t in enumerate(h.TIMES)]
    metrics.sheet(output / "subject.png", ("03 truth", "initial", "trained"), rows, 256)
    report = dict(times=control["times"], control_sha256=checkpoints.sha256(output / "control.json"),
                  predictions_sha256=control["predictions_sha256"],
                  truth_sha256=checkpoints.sha256(videos[3]), subject_xyxy=metrics.SUBJECT, scores=scores)
    if "revision" in control:
        report["revision"] = control["revision"]
    with checkpoints.atomic_output(output / "report.json") as tmp:
        tmp.write_text(json.dumps(report, allow_nan=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the paired training receipt, renders and scores")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--score-only", action="store_true",
                      help="Score a completed control.json and predictions.npz locally without GPU setup or training")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.score_only:
        if any((output / name).exists() or (output / name).is_symlink() for name in ("report.json", "subject.png")):
            parser.error("Copy the control and predictions to a new directory before rescoring")
        score(output)
        return
    if gpu_profile() != "dual-t4" or geometry_options() != dict(
            virtual_supervision="real", trajectory="linear", vggt_edge=518, projection="auto"):
        parser.error("Use SPARSECAM4D_GPU_PROFILE=dual-t4 with default real-only geometry settings")
    if (output.exists() or args.output.is_symlink() or "${" in str(output)
            or any(p == output or p in output.parents for p in (runtime.ROOT / "4DGS", runtime.RUNTIME, runtime.WEIGHTS))):
        parser.error("Use a fresh directory outside the recordings, runtime and model cache")
    if args.prepare:
        prepare(output)
        return
    runtime.ensure_python(False, module="scripts.pp02_real")
    runtime.prepare_runtime(wan=False, lpips=False)
    output.mkdir(parents=True)
    with TemporaryDirectory(dir=output) as tmp:
        scene = Path(tmp) / "scene"
        # Release VGGT and its CUDA context before the trainer checks both devices.
        runtime.command(sys.executable, "-m", "scripts.pp02_real", scene, "--prepare")
        runtime.command(sys.executable, "train.py", "--config", scene / "train.yaml")
        model = scene / "model"
        receipt = json.loads((model / "control.json").read_text())
        if receipt["digest"] != checkpoints.stage_digest(scene, checkpoints.PREPARED) or list(model.glob("*.pth")):
            raise RuntimeError("Unexpected checkpoint or changed PP02 evaluation scene")
        for name in ("control.json", "predictions.npz"):
            (model / name).rename(output / name)
    score(output)


if __name__ == "__main__":
    main()
