"""Two simultaneous views of one video scene. Only the primary owns topology and saves."""
from contextlib import nullcontext
from copy import copy, deepcopy
from functools import partial

import torch


POINT_PARAMETERS = ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling",
                    "_rotation", "_t", "_scaling_t", "_rotation_r")


def _camera_copy(camera, device):
    # Pose tensors are plain leaves, not registered parameters of DifferentiableCameras.
    result = copy(camera)
    result.data_device = device
    for name, value in vars(camera).items():
        if isinstance(value, torch.Tensor):
            setattr(result, name, value.detach().to(device, copy=True).requires_grad_(value.requires_grad))
    return result


def _sh_packet(grad, visible, width, device):
    # The native backward writes only rows with positive radius and only active bands.
    rows = visible.nonzero().flatten()
    values = grad[:, :width].index_select(0, rows)
    return rows.to(device, non_blocking=True), values.to(device, non_blocking=True)


def _add_packet(grad, rows, values):
    # Rows from nonzero are unique. Avoid CUDA atomic adds, which can flush
    # subnormal gradients on just one replica. Bound the gather scratch space.
    for idx, delta in zip(rows.split(32768), values.split(32768), strict=True):
        grad.index_copy_(0, idx, grad.index_select(0, idx).add_(delta))


@torch.no_grad()
def _sum_sh_gradients(owner, peer, visible, other_visible):
    primary, secondary = owner._features_rest, peer._features_rest
    if primary.grad is None or secondary.grad is None:
        if secondary.grad is not None:
            primary.grad = secondary.grad.to(primary.device, copy=True)
        elif primary.grad is not None:
            secondary.grad = primary.grad.to(secondary.device, copy=True)
        return
    width = (owner.active_sh_degree + 1) ** 2 * (owner.active_sh_degree_t + 1) - 1
    if not width:
        return  # Keep the dense zero gradient for Adam's step and moment decay.
    to_peer = _sh_packet(primary.grad, visible, width, secondary.device)
    to_owner = _sh_packet(secondary.grad, other_visible, width, primary.device)
    _add_packet(primary.grad[:, :width], *to_owner)
    _add_packet(secondary.grad[:, :width], *to_peer)


@torch.no_grad()
def _refresh_field(pending, replica, inputs):
    # TV can update every field, but one generated view reads only one.
    # Coalesce successive updates and pull the current leaves before use.
    for target, source in pending.items():
        target.copy_(source, non_blocking=True)
    pending.clear()


class DualTraining:
    """Persistent render replica; exchange gradients before the single logical Adam step."""

    def __init__(self, pool, model, cameras, background, perceptual, device):
        self.pool = pool
        self.device = device
        self.owner = model
        self.primary = (model, cameras, background, perceptual)
        self.peer = copy(model)
        self.peer.optimizer = None
        self.peer._distortion_list = deepcopy(model._distortion_list).to(device)
        self.cameras = copy(cameras)
        self.cameras.cameras = {cid: _camera_copy(cam, device) for cid, cam in cameras.cameras.items()}
        self.background = background.to(device, copy=True)
        self.perceptual = deepcopy(perceptual).to(device)
        self.perceptual.device = device
        self.fields = []
        for field, replica in zip(model._distortion_list, self.peer._distortion_list, strict=True):
            pending = {}
            self.fields.append((list(zip(field.parameters(), replica.parameters(), strict=True)), pending))
            replica.register_forward_pre_hook(partial(_refresh_field, pending))
        self.pose_pairs = []
        for cid, camera in cameras.cameras.items():
            other = self.cameras.get_camera(cid)
            self.pose_pairs.extend(((camera.q, other.q), (camera.T, other.T)))
        self.fixed_pairs = self.pose_pairs + [pair for pairs, _ in self.fields for pair in pairs]
        self._refresh_points()

    @torch.no_grad()
    def _refresh_points(self):
        self.point_pairs = []
        for name in POINT_PARAMETERS:
            source = getattr(self.owner, name)
            target = torch.nn.Parameter(source.detach().to(self.device, copy=True), requires_grad=source.requires_grad)
            setattr(self.peer, name, target)
            if name != "_features_rest":
                self.point_pairs.append((source, target))

        # Mirror just the large SH group. Both devices apply the identical reduced
        # gradient, so we need not send ~338 MB of coefficients back every step.
        # Re-seed its moments only on startup/restore or a topology replacement.
        optimizer = self.owner.optimizer
        group = next(g for g in optimizer.param_groups if g["name"] == "f_rest")
        self.sh_source = self.owner._features_rest
        target = self.peer._features_rest
        self.sh_adam = torch.optim.Adam([{**group, "params": [target]}])
        if self.sh_source in optimizer.state:
            self.sh_adam.state[target] = {
                key: value.to(self.device if key != "step" else value.device, copy=True)
                for key, value in optimizer.state[self.sh_source].items()
            }

    def _second(self, backward, sample):
        with torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext():
            return backward(1, sample, self.peer, self.cameras, self.background, self.perceptual)

    def backward(self, backward, batch):
        self.peer.active_sh_degree = self.owner.active_sh_degree
        self.peer.active_sh_degree_t = self.owner.active_sh_degree_t
        for source, target in self.fixed_pairs:
            if target.requires_grad != source.requires_grad:
                target.requires_grad_(source.requires_grad)
        pending = self.pool.submit(self._second, backward, batch[1])
        first = backward(0, batch[0], *self.primary)
        second = pending.result()
        _sum_sh_gradients(self.owner, self.peer, first.visible, second.visible)
        for source, target in self.point_pairs + self.fixed_pairs:
            if target.grad is None:
                continue
            gradient = target.grad.to(source.device, non_blocking=True)
            if source.grad is None:
                source.grad = gradient
            else:
                source.grad.add_(gradient)
            target.grad = None
        return first, second

    @torch.no_grad()
    def after_step(self):
        # Pruning, splitting and opacity resets replace Parameters *before*
        # Adam. Never optimize a retired leaf, even if the point count is unchanged.
        if self.owner._features_rest is not self.sh_source:
            self._refresh_points()
        else:
            self.sh_adam.step()
            self.sh_adam.zero_grad(set_to_none=True)
            if self.peer._opacity.shape != self.owner._opacity.shape:
                raise RuntimeError("Gaussian topology changed without replacing SH coefficients")
            for idx, (source, target) in enumerate(self.point_pairs):
                if target is self.peer._opacity and source is not self.owner._opacity:
                    source = self.owner._opacity
                    self.point_pairs[idx] = source, target
                    target.copy_(source, non_blocking=True)
                elif source.grad is not None:
                    target.copy_(source, non_blocking=True)
        for source, target in self.pose_pairs:
            if source.grad is not None:
                target.copy_(source, non_blocking=True)
        for pairs, pending in self.fields:
            for source, target in pairs:
                if source.grad is not None:
                    pending[target] = source

    @torch.no_grad()
    def verify(self):
        # Flush asynchronous errors on both devices before publishing a recovery
        # point. Only SH has mirrored optimizer state; check it in bounded chunks.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.synchronize(self.sh_source.device)
        target = self.peer._features_rest
        primary = {"coefficients": self.sh_source, **self.owner.optimizer.state.get(self.sh_source, {})}
        secondary = {"coefficients": target, **self.sh_adam.state.get(target, {})}
        if primary.keys() != secondary.keys():
            raise RuntimeError("Replica SH Adam state differs; checkpoint not written")
        for key, source in primary.items():
            parts = source.flatten().split(4_194_304)
            mirrors = secondary[key].flatten().split(4_194_304)
            for part, mirror in zip(parts, mirrors, strict=True):
                if not torch.equal(part, mirror.to(source.device)):
                    raise RuntimeError(f"Replica SH mismatch: {key}; checkpoint not written")
