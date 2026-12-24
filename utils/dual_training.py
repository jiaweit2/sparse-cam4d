"""One matched batch, one optimizer, two simultaneous native renders."""
from collections import Counter
from contextlib import nullcontext
from copy import copy, deepcopy
from functools import partial
import json
from pathlib import Path
from typing import NamedTuple

import torch
from loguru import logger
from PIL import Image

from utils import checkpoints
from utils.video_options import appearance_path


POINTS = ("_xyz", "_opacity", "_scaling", "_rotation", "_t", "_scaling_t", "_rotation_r")


def require_dual_t4():
    from preprocess.runtime import preflight_cuda

    preflight_cuda()
    torch.cuda.set_device(0)
    return torch.device("cuda:1")


class ViewResult(NamedTuple):
    loss: torch.Tensor
    losses: dict
    image: torch.Tensor
    gt: torch.Tensor
    visible: torch.Tensor | None
    radii: torch.Tensor
    points: torch.Tensor
    point_grad: torch.Tensor | None
    time_grad: torch.Tensor | None


class ArtiFixerStats:
    """Count actual peer contributions before reduction, across checkpoint resumes."""
    def __init__(self, device, continuation):
        self.names = ("virtual_steps", "nonzero_dc", "nonzero_xyz", "nonzero_depth_loss")
        previous = continuation["artifixer"] if continuation is not None else dict.fromkeys(self.names, 0)
        self.counts = torch.tensor([previous[name] for name in self.names], device=device, dtype=torch.int64)

    @torch.no_grad()
    def observe(self, model, loss, depth_loss):
        dc, xyz = model._features_dc.grad, model._xyz.grad
        if dc is None or xyz is None:
            raise RuntimeError("Missing ArtiFixer color or position gradient")
        values = torch.stack((loss, dc.abs().amax(), xyz.abs().amax(), depth_loss))
        if not torch.isfinite(values).all():
            raise FloatingPointError("Non-finite ArtiFixer loss or gradient")
        self.counts[0] += 1
        self.counts[1:] += values[1:] > 0

    def report(self):
        counts = dict(zip(self.names, self.counts.tolist(), strict=True))
        logger.info(f"ArtiFixer peer contributions: {counts}")
        if not counts["nonzero_dc"] or not counts["nonzero_xyz"]:
            raise RuntimeError("No effective ArtiFixer color or position gradients; refusing a real-only checkpoint")
        return counts


@torch.no_grad()
def real_view_stats(results, device):
    real = [r for r in results if r.point_grad is not None]
    if not real:
        return None
    count = torch.stack([r.visible.to(device, non_blocking=True) for r in real], 1).sum(1)
    radii = torch.stack([r.radii.to(device, non_blocking=True) for r in real], 1).amax(1)

    def normalized(gradients):
        total = torch.stack([g.to(device, non_blocking=True) for g in gradients], 1).sum(1)
        return (total * len(results) / count.clamp_min(1)).unsqueeze(1)

    point_grad = normalized([r.point_grad for r in real])
    time_grad = normalized([r.time_grad for r in real]) if real[0].time_grad is not None else None
    return count > 0, radii, point_grad, time_grad, len(real)


def _camera_copy(camera, device):
    # Camera poses are ordinary leaves, not registered module parameters.
    replica = copy(camera)
    replica.data_device = device
    for name, value in vars(camera).items():
        if torch.is_tensor(value):
            setattr(replica, name, value.detach().to(device, copy=True).requires_grad_(value.requires_grad))
    return replica


@torch.no_grad()
def _refresh_field(pairs, dirty, module, inputs):
    # TV can update a grid even when this field was never rendered while trainable.
    for source, target in pairs:
        if target in dirty:
            target.copy_(source, non_blocking=True)
            dirty.remove(target)
        target.requires_grad_(source.requires_grad)


@torch.no_grad()
def _reduce(source, target, radii=None):
    grad = target.grad
    if grad is None:
        return
    if source.grad is None:
        source.grad = grad.to(source.device, non_blocking=True)
    elif radii is None:
        source.grad.add_(grad.to(source.device, non_blocking=True))
    else:
        # Native SH backward writes only positive-radius rows. Send all bands
        # for those rows, in bounded tiles; keep dense Adam moments on the owner.
        for rows in (radii > 0).nonzero().flatten().split(32768):
            indices = rows.to(source.device, non_blocking=True)
            delta = grad.index_select(0, rows).to(source.device, non_blocking=True)
            source.grad.index_copy_(0, indices, source.grad.index_select(0, indices).add_(delta))
    target.grad = None


class DualTraining:
    """GPU 0 always renders a real anchor. GPU 1 renders its real or virtual partner."""

    def __init__(self, model, cameras, background, device):
        self.primary = model, cameras, background
        self.device = device
        self.background = background.to(device, copy=True)
        self.cameras = copy(cameras)
        self.cameras.cameras = {cid: _camera_copy(cam, device) for cid, cam in cameras.cameras.items()}
        self.peer = copy(model)
        self.peer.optimizer = None
        for name in (*POINTS, "_sh", "_features_dc", "_features_rest", "max_radii2D",
                     "xyz_gradient_accum", "t_gradient_accum", "denom"):
            setattr(self.peer, name, None)
        fields = model._distortion_list
        # Copy directly to the peer, without a transient second set of grids on GPU 0.
        memo = {id(p): torch.nn.Parameter(p.detach().to(device, copy=True), requires_grad=p.requires_grad)
                for p in fields.parameters()}
        self.peer._distortion_list = deepcopy(fields, memo).to(device)
        self.field_pairs = []
        self.dirty = set()
        for field, replica in zip(fields, self.peer._distortion_list, strict=True):
            pairs = list(zip(field.parameters(), replica.parameters(), strict=True))
            replica.register_forward_pre_hook(partial(_refresh_field, pairs, self.dirty))
            self.field_pairs.extend(pairs)
        self.send = torch.cuda.Stream(device=background.device) if device.type == "cuda" else None
        self.render_stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        self.real = [0, 0]
        self.virtual = [0, 0]
        self.peak_bytes = [0, 0]
        self.reserved = [0, 0]
        self._refresh_points()

    def after_step(self):
        self.dirty.update(target for source, target in self.field_pairs if source.grad is not None)
        self._refresh_points()

    @torch.no_grad()
    def _refresh_points(self):
        owner, _, background = self.primary
        # Torch orders a cross-GPU copy on both current streams. Keep the
        # owner's next forward independent of the transfer to the peer.
        if self.send is not None:
            self.send.wait_stream(torch.cuda.current_stream(background.device))
        with torch.cuda.stream(self.send) if self.send is not None else nullcontext():
            if self.peer._sh is None or owner._sh.shape != self.peer._sh.shape:
                self.peer._set_features(owner._sh.to(self.device, non_blocking=True, copy=True))
            else:
                self.peer._sh.copy_(owner._sh, non_blocking=True)
            for name in POINTS:
                source, target = getattr(owner, name), getattr(self.peer, name)
                if target is None or target.shape != source.shape:
                    target = source.detach().to(self.device, non_blocking=True, copy=True)
                    setattr(self.peer, name, target)
                else:
                    target.copy_(source, non_blocking=True)
                target.requires_grad_(source.requires_grad)

    def _second(self, view, sample):
        if self.send is None:
            return view(1, sample, self.peer, self.cameras, self.background)
        # CUDA stream selection is thread-local. Use the stream that received
        # the targets and select the owner's transfer stream for lazy field copies.
        with torch.cuda.stream(self.send), torch.cuda.stream(self.render_stream):
            return view(1, sample, self.peer, self.cameras, self.background)

    def backward(self, pool, view, batch, *, smoke_step=None):
        if len(batch) != 2 or not batch[0][1].is_true_image:
            raise ValueError("dual-t4 requires a matched pair with a real first view")
        partner = batch[1][1]
        if not partner.is_true_image and batch[0][1].timestamp != partner.timestamp:
            raise ValueError("Virtual partner and real anchor must have the same timestamp")
        owner, cameras, background = self.primary
        self.peer.active_sh_degree = owner.active_sh_degree
        self.peer.active_sh_degree_t = owner.active_sh_degree_t
        cam = cameras.get_camera(partner.camera_id)
        other = self.cameras.get_camera(partner.camera_id)
        poses = ((cam.q, other.q), (cam.T, other.T))
        with torch.no_grad(), torch.cuda.stream(self.send) if self.send is not None else nullcontext():
            for source, target in poses:
                target.copy_(source, non_blocking=True)
                target.requires_grad_(source.requires_grad)
        future = pool.submit(self._second, view, batch[1])
        try:
            first = view(0, batch[0], *self.primary)
        finally:
            second = future.result()
        for rank, (result, model, device) in enumerate(((first, owner, background.device),
                                                       (second, self.peer, self.device))):
            if result.loss.device != device or model._features_dc.grad is None or model._features_dc.grad.device != device:
                raise RuntimeError(f"Missing render or DC gradient on {device}")
            if smoke_step:
                _check_finite([result.loss], f"view {rank} loss")
                if smoke_step == 2 and not model._features_dc.grad.any():
                    raise RuntimeError(f"Smoke training: no color contribution from {device} on the mixed pair")
            counts = self.real if batch[rank][1].is_true_image else self.virtual
            counts[rank] += 1

        # Re-read the owner leaves: pruning and opacity resets can replace
        # Parameters without changing their shape. Each loss is already / 2.
        pairs = [(getattr(owner, name), getattr(self.peer, name))
                 for name in (*POINTS, "_features_dc", "_features_rest")]
        pairs.extend(poses)
        pairs.extend(self.field_pairs)
        if smoke_step:
            _check_finite([p.grad for _, p in pairs if p.grad is not None], "peer gradients")
            if smoke_step == 2 and not any(target.grad is not None for _, target in self.field_pairs):
                raise RuntimeError("Smoke training: no gradient from the virtual distortion field")
        for source, target in pairs:
            _reduce(source, target, second.radii if target is self.peer._features_rest else None)
        return first, second

    def record_peaks(self):
        for rank in range(2):
            self.peak_bytes[rank] = max(self.peak_bytes[rank], torch.cuda.max_memory_allocated(rank))
            self.reserved[rank] = max(self.reserved[rank], torch.cuda.max_memory_reserved(rank))

    def synchronize(self):
        for rank in range(2):
            torch.cuda.synchronize(rank)

    def report(self, step, caches):
        self.synchronize()
        self.record_peaks()
        for rank, cache in enumerate(caches):
            logger.info(f"[ITER {step}] cuda:{rank} {self.real[rank]} real, {self.virtual[rank]} virtual views, "
                        f"peak {self.peak_bytes[rank] / 1024**3:.2f} GiB allocated, "
                        f"{self.reserved[rank] / 1024**3:.2f} GiB reserved, "
                        f"{cache.report(Counter(), Counter())}")


def _check_finite(values, what):
    if not values or not torch.stack([torch.isfinite(value).all() for value in values]).all():
        raise FloatingPointError(f"Smoke training: missing or non-finite {what}")


def smoke_pair(sampler, dataset, caches):
    if not sampler.pseudo_idxs:
        raise ValueError("Smoke training requires a virtual view with measured coverage")

    def support(i):
        # The matched sampler already excluded unmeasured views and validated
        # the disjoint LA masks. Scan only those masks, not all the RGB targets.
        with Image.open(appearance_path(dataset.viewpoint_stack[i].image_path)) as mask:
            static, moving = mask.split()
            return sum(moving.histogram()[1:]), sum(static.histogram()[1:]), sampler.coverage[i], i

    moving, static, _, partner = max(map(support, sampler.pseudo_idxs))
    if not moving and not static:
        raise ValueError("Smoke training: no admitted Wan appearance pixels on any measured virtual view")
    anchor = sampler.real_by_time[sampler.times[partner]][0]
    return [cache.sample(dataset, dataset.viewpoint_stack[i])
            for cache, i in zip(caches, (anchor, partner), strict=True)]


def check_smoke_texture(texture, image, masks, dc):
    measured, static, moving = (masks > 0).sum(dim=(1, 2)).tolist()
    if not measured or not (static or moving):
        raise RuntimeError("Smoke training requires both measured and admitted Wan pixels on the virtual view")
    # Enhanced also boosts measured pixels. Pass only the generated part of the
    # actual texture derivative through the renderer, without reading or writing .grad.
    image_grad, = torch.autograd.grad(texture, image, retain_graph=True)
    admitted = (masks[1:] > 0).any(dim=0)
    generated = image_grad.masked_fill(~admitted, 0)
    dc_grad, = torch.autograd.grad(image, dc, grad_outputs=generated, retain_graph=True)
    _check_finite([texture, generated, dc_grad], "generated Wan texture loss or gradients")
    nonzero = dc_grad.count_nonzero().item()
    if not nonzero:
        raise RuntimeError("Smoke training: admitted Wan pixels produced no DC gradient")
    return {"measured_pixels": measured, "static_pixels": static, "moving_pixels": moving,
            "generated_dc_nonzero": nonzero}


@torch.no_grad()
def check_smoke_gradients(model):
    _check_finite([p.grad for group in model.optimizer.param_groups for p in group["params"] if p.grad is not None],
                  "reduced gradients")
    return model._features_dc.detach().clone()


@torch.no_grad()
def check_smoke_update(model, previous):
    if torch.equal(previous, model._features_dc):
        raise RuntimeError("Smoke training: Adam did not update the DC colors")
    active = [p for group in model.optimizer.param_groups for p in group["params"] if p.grad is not None]
    _check_finite(active, "updated parameters")
    _check_finite([model.optimizer.state[p][key] for p in active for key in ("exp_avg", "exp_avg_sq")],
                  "Adam moments")


def write_smoke_receipt(path, scene_id, dual, updates, wan):
    from preprocess.runtime import SMOKE_STEPS

    if (updates != SMOKE_STEPS - 1 or not dual.virtual[1]
            or any(a + b != SMOKE_STEPS for a, b in zip(dual.real, dual.virtual, strict=True))
            or not all(peak > 0 for peak in dual.peak_bytes)):
        raise RuntimeError("Smoke training did not finish four paired renders and three optimizer updates")
    if wan is None:
        raise RuntimeError("Smoke training did not verify a generated Wan DC contribution")
    with checkpoints.atomic_output(Path(path) / "smoke.json") as tmp:
        tmp.write_text(json.dumps({"steps": SMOKE_STEPS, "scene": scene_id, "peak_bytes": dual.peak_bytes,
                                   "finite": True, "wan": wan}))
