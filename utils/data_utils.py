from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from itertools import islice
import random

import torch
from torch.utils.data import Dataset, DataLoader
from utils.general_utils import PILtoTorch
from utils.video_options import appearance_path
from PIL import Image
import numpy as np
from loguru import logger


def alexnet_target_bytes(width, height):
    """FP32 outputs of the five frozen LPIPS AlexNet slices at this resolution."""
    width, height = (width - 7) // 4 + 1, (height - 7) // 4 + 1
    elements = 64 * width * height
    width, height = (width - 1) // 2, (height - 1) // 2
    elements += 192 * width * height
    width, height = (width - 1) // 2, (height - 1) // 2
    return 4 * (elements + (384 + 256 + 256) * width * height)


def storage_bytes(tensors):
    # A view can keep a larger allocation alive, or share one with its mask.
    return sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                for t in tensors if t is not None}.values())


@dataclass
class _ReadAhead:
    host: tuple
    uploaded: tuple | None = None
    ready: torch.cuda.Event | None = None
    failed: bool = False


def _pin(tensor):
    # Non-dense RGB/alpha slices can have a much larger storage span than nbytes.
    if tensor.dtype != torch.uint8:
        tensor = tensor.contiguous()
    try:
        return tensor.pin_memory()
    except RuntimeError as error:
        # cudaHostAlloc can report OOM as a plain CUDA runtime error.
        if isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower():
            raise torch.cuda.OutOfMemoryError(str(error)) from error
        raise


def _read_ahead(dataset, view, cached, stream, budget):
    # Workers own only their result. Cache admission/eviction stays on the trainer.
    host = (cached, None) if cached is not None else dataset.decode_image(view, True)
    if stream is None or sum(t.nbytes for t in host if t is not None) > budget:
        return _ReadAhead(host)
    try:
        with torch.cuda.stream(stream):
            # Torch's pinned allocator defers reuse until the asynchronous copy finishes.
            uploaded = tuple(_pin(t).to(stream.device, non_blocking=True) if t is not None else None
                             for t in host)
            return _ReadAhead(host, uploaded, stream.record_event())
    except torch.cuda.OutOfMemoryError as error:
        logger.warning(f"Next-batch transfer ran out of memory; reverting to on-demand uploads: {error}")
        return _ReadAhead(host, failed=True)


class DeviceImageCache:
    """One device's immutable RGB and loss targets, populated by normal training."""

    def __init__(self, device, views, *, ssim=False, lpips=False, consensus=False, wan_appearance=False,
                 wan_enhanced=False, concurrent=False, prefetch=False):
        unique = {(v.image_path, v.resolution): v.is_true_image for v in views if v.meta_only}
        self.rgb_demand = 0
        self.target_sizes = {}
        for (path, resolution), real in unique.items():
            w, h = resolution
            channels = 3 if real or not consensus else 4 + int(wan_appearance) + int(wan_enhanced)
            self.rgb_demand += channels * w * h
            if real and ssim:
                self.target_sizes["SSIM", path, resolution] = 2 * 3 * w * h * 4
            elif not real and lpips and not consensus:
                self.target_sizes["LPIPS", path, resolution] = alexnet_target_bytes(w, h)
        self.demand = self.rgb_demand + sum(self.target_sizes.values())
        self.entries = {}
        self.targets = {}
        self.hits, self.misses = Counter(), Counter()
        self.limit = self.used = self.target_used = 0
        self.opaque = torch.ones((), device=device)
        self.device = self.opaque.device
        self.phase = None
        self.points = self.workspace = 0
        self.prefetch = prefetch and self.device.type == "cuda"
        self.transfer_budget = 0
        self.transfer_failed = False
        self.copy_stream = None
        self.concurrent = concurrent and self.device.type == "cuda"
        self.overlap = False
        self.stream = self.pending = None
        # Use division rather than multiplying by a rounded FP32 reciprocal.
        self.divisor = torch.full((), 255., device=device)

    def resize(self, limit):
        self.limit = limit
        while self.targets and (self.used > limit or self.target_used > limit - self.rgb_demand):
            _, (_, size) = self.targets.popitem()
            self.target_used -= size
            self.used -= size
        while self.used > limit:
            _, (_, _, size) = self.entries.popitem()
            self.used -= size

    def queue_target(self, kind, view, image, compute):
        key = (kind, view.image_path, view.resolution)
        if not self.overlap or key not in self.target_sizes or key in self.targets:
            return
        try:
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=self.device)
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            image.record_stream(self.stream)
            with torch.cuda.stream(self.stream), torch.no_grad():
                values = compute()
                self.pending = key, values, self.stream.record_event()
        except torch.cuda.OutOfMemoryError as error:
            self.concurrent = self.overlap = False
            logger.warning(f"Disabling parallel target work after allocation failure: {error}")

    def target(self, kind, view, compute):
        """Keep only fixed targets, never predictions, graphs or extra copies on a miss."""
        key = (kind, view.image_path, view.resolution)
        if key in self.targets:
            self.hits[kind] += 1
            return self.targets[key][0]
        self.misses[kind] += 1
        # Reserve the complete RGB working set before admitting larger loss targets.
        room = self.limit - max(self.used, self.rgb_demand + self.target_used)
        required = self.target_sizes.get(key)
        if self.pending is not None and self.pending[0] == key:
            _, values, ready = self.pending
            self.pending = None
            current = torch.cuda.current_stream(self.device)
            current.wait_event(ready)
            for tensor in values:
                tensor.record_stream(current)
            if room < required:
                return values
        elif required is None or room < required:
            return None
        else:
            with torch.no_grad():
                values = compute()
        size = storage_bytes(values)
        if size <= room and all(t.device == self.device and t.dtype == torch.float32
                                and not t.requires_grad and not t.is_inference() for t in values):
            self.targets[key] = values, size
            self.used += size
            self.target_used += size
        return values

    def report(self, hits, misses):
        mib = 1024**2
        activity = ", ".join(f"{kind} {self.hits[kind] - hits[kind]} hits/{self.misses[kind] - misses[kind]} misses"
                             for kind in ("RGB", "SSIM", "LPIPS"))
        return (f"cache {self.used // mib}/{self.limit // mib} MiB (targets {self.target_used // mib} MiB, "
                f"demand {self.demand // mib} MiB), {activity}, {self.hits['staged'] - hits['staged']} staged uploads")

    def _upload(self, tensor):
        if self.device.type == "cuda" and not self.transfer_failed:
            try:
                tensor = _pin(tensor)
            except torch.cuda.OutOfMemoryError as error:
                self.transfer_failed = True
                self.transfer_budget = 0
                logger.warning(f"Cannot pin training images; using pageable uploads: {error}")
        return tensor.to(self.device, non_blocking=True)

    def staging_stream(self):
        if not self.transfer_budget or self.transfer_failed:
            return None
        if self.copy_stream is None:
            try:
                self.copy_stream = torch.cuda.Stream(device=self.device)
            except torch.cuda.OutOfMemoryError as error:
                self.transfer_failed = True
                self.transfer_budget = 0
                logger.warning(f"Cannot allocate transfer stream; using on-demand uploads: {error}")
                return None
        # Never build a backlog if the previous batch's DMA has not finished.
        return self.copy_stream if self.copy_stream.query() else None

    def sample(self, dataset, view, staged=None):
        key = (view.image_path, view.resolution)
        if staged is not None and staged.failed:
            self.transfer_failed = True
            self.transfer_budget = 0
        if key in self.entries:
            self.hits["RGB"] += 1
            image, mask, _ = self.entries[key]
        else:
            self.misses["RGB"] += 1
            image, mask = dataset.load_image(view, device_budget=self.limit - self.used,
                                             decoded=staged.host if staged is not None else None)
            if staged is not None and staged.uploaded is not None:
                self.hits["staged"] += 1
                current = torch.cuda.current_stream(self.device)
                current.wait_event(staged.ready)
                image, mask = staged.uploaded
                for tensor in staged.uploaded:
                    if tensor is not None:
                        tensor.record_stream(current)
            else:
                image = self._upload(image)
                if mask is not None:
                    mask = self._upload(mask)
            size = storage_bytes((image, mask))
            if self.used + size <= self.limit:
                self.entries[key] = image, mask, size
                self.used += size
        if mask is None:
            image = image / self.divisor
            if image.shape[0] > 3:
                return image[:3], view, image[3:]
            return image, view, self.opaque.expand(1, *image.shape[1:])
        return image, view, mask


class SharedCameraDataset(Dataset):
    def __init__(self, viewpoint_stack, white_background, shared_cache, cache_lock, target_time=[-1], cache_activate=True,
                 rgb_cache_mib=0, consensus=False, wan_appearance=False, wan_enhanced=False):
        self.consensus = consensus
        self.wan_appearance = wan_appearance
        self.wan_enhanced = wan_enhanced
        if wan_enhanced and not wan_appearance:
            raise ValueError("Enhanced Wan requires graded appearance masks")
        if wan_appearance and not consensus:
            raise ValueError("Wan appearance requires separate observed and generated masks")
        self.cache_activate = cache_activate and not rgb_cache_mib
        self.rgb_cache = {} if rgb_cache_mib else None
        self.rgb_cache_free = rgb_cache_mib * 1024**2
        self.device_cache = None
        if self.cache_activate:
            self.shared_cached_image = shared_cache
            self.cache_lock = cache_lock  # 多线程安全保护
        self.target_time = target_time
        self.viewpoint_stack_all = viewpoint_stack
        self.bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])
        self.set_target_viewpoint_stack(self.target_time)


    def set_target_viewpoint_stack(self, target_time):
        self.target_time = target_time
        try:
            if len(target_time) == 1 and target_time[0] < 0:
                logger.info(f"Load ALL Viewpoints.")
                self.viewpoint_stack = self.viewpoint_stack_all
            elif len(target_time) == 2:
                start_ts = target_time[0]
                end_ts = target_time[1]
                max_timestamp = max([v.timestamp for v in self.viewpoint_stack_all])
                logger.info(f"max timestamp = {max_timestamp}, target time duration: {target_time}")
                self.viewpoint_stack = [viewpoint for viewpoint in self.viewpoint_stack_all
                                        if (viewpoint.timestamp > start_ts or np.isclose(viewpoint.timestamp, start_ts)) and
                                            (viewpoint.timestamp < end_ts or np.isclose(viewpoint.timestamp, end_ts))
                                        ]
            else:
                max_timestamp = max([v.timestamp for v in self.viewpoint_stack_all])
                logger.info(f"max timestamp = {max_timestamp}, target time: {target_time}")
                self.viewpoint_stack = [viewpoint for viewpoint in self.viewpoint_stack_all if any(np.isclose(viewpoint.timestamp, tt) for tt in target_time)]
        except:
            logger.warning(f"Invalid target time {target_time}, load all viewpoint")
            self.viewpoint_stack = self.viewpoint_stack_all

        self.true_viewpoint_idx = [idx for idx, v in enumerate(self.viewpoint_stack) if v.is_true_image]

    def __getitem__(self, index):
        viewpoint_cam = self.viewpoint_stack[index]
        if viewpoint_cam.meta_only:
            if self.device_cache is not None:
                return self.device_cache.sample(self, viewpoint_cam)
            if self.cache_activate:
                # Read data: atomic operation
                cached = self.shared_cached_image.get(viewpoint_cam.image_path, None)
                if cached is not None:
                    return cached[0], viewpoint_cam, cached[1]

            viewpoint_image, gt_alpha_mask = self.load_image(viewpoint_cam)

            # 配合sampler，只有真实图像才缓存
            if self.cache_activate and viewpoint_cam.is_true_image:
                with self.cache_lock:
                    # double check to avoid re-write
                    if viewpoint_cam.image_path not in self.shared_cached_image:
                        self.shared_cached_image[viewpoint_cam.image_path] = (viewpoint_image, gt_alpha_mask)
            return viewpoint_image, viewpoint_cam, gt_alpha_mask
        else:
            viewpoint_image = viewpoint_cam.image
            gt_alpha_mask = viewpoint_cam.gt_alpha_mask
            return viewpoint_image, viewpoint_cam, gt_alpha_mask

    def __len__(self):
        return len(self.viewpoint_stack)

    def load_image(self, viewpoint_cam, *, device_budget=None, decoded=None):
        path = viewpoint_cam.image_path
        key = (path, viewpoint_cam.resolution)
        compact = device_budget is not None
        rgb = self.rgb_cache.get(key) if self.rgb_cache is not None else None
        if rgb is not None and compact and rgb.nbytes <= device_budget:
            del self.rgb_cache[key]
            self.rgb_cache_free += rgb.nbytes
        if rgb is None:
            rgb, mask = decoded if decoded is not None else self.decode_image(viewpoint_cam, compact)
            if mask is not None:
                return rgb, mask
            # Retain bytes in host RAM only when they won't be kept on the GPU.
            if (self.rgb_cache is not None and rgb.nbytes <= self.rgb_cache_free
                    and (not compact or rgb.nbytes > device_budget)):
                self.rgb_cache[key] = rgb
                self.rgb_cache_free -= rgb.nbytes
        if compact:
            return rgb, None
        if rgb.shape[0] > 3:
            rgba = rgb / 255.0
            return rgba[:3], rgba[3:]
        return rgb / 255.0, torch.ones((1, *rgb.shape[1:]))

    def decode_image(self, viewpoint_cam, compact):
        with Image.open(viewpoint_cam.image_path) as image_load:
            if self.consensus and not viewpoint_cam.is_true_image:
                # Alpha is a supervision mask, not transparency. Never composite or resample it.
                if image_load.mode != "RGBA" or image_load.size != viewpoint_cam.resolution:
                    raise ValueError(f"Expected a full-resolution RGBA projection: {viewpoint_cam.image_path}")
                rgba = np.array(image_load)
                if self.wan_appearance:
                    path = appearance_path(viewpoint_cam.image_path)
                    with Image.open(path) as image:
                        if image.mode != ("LA" if self.wan_enhanced else "L") or image.size != image_load.size:
                            raise ValueError(f"Invalid appearance mask: {path}")
                        texture = np.asarray(image)
                    if self.wan_enhanced:
                        static, moving = texture[..., 0], texture[..., 1]
                        if np.any((static > 0) & (moving > 0)) or np.any(((static | moving) > 0) & (rgba[..., 3] != 0)):
                            raise ValueError(f"Expected disjoint observed, static and moving confidence: {path}")
                    elif np.any((texture != 0) & ((texture != 255) | (rgba[..., 3] != 0))):
                        raise ValueError(f"Expected disjoint binary appearance mask: {path}")
                    rgba = np.dstack((rgba, texture))
                return torch.from_numpy(rgba).permute(2, 0, 1), None
            if (compact or self.rgb_cache is not None) and image_load.mode == "RGB" and "transparency" not in image_load.info:
                if image_load.size != viewpoint_cam.resolution:
                    image_load = image_load.resize(viewpoint_cam.resolution)
                return torch.from_numpy(np.array(image_load)).permute(2, 0, 1), None
            im_data = np.array(image_load.convert("RGBA"))

        norm_data = im_data / 255.0
        arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + self.bg * (1 - norm_data[:, :, 3:4])
        #! process alpha channel
        if norm_data[:, :, 3:4].min() < 1:
            arr = np.concatenate([arr, norm_data[:, :, 3:4]], axis=2)
            image_load = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGBA")
            resized_image = PILtoTorch(image_load, viewpoint_cam.resolution)
            # Keep RGB and alpha as views of one allocation until transfer.
            rgb = resized_image[:3, ...]
            viewpoint_image = rgb.clamp_(0.0, 1.0) if compact else rgb.clamp(0.0, 1.0)
            gt_alpha_mask = resized_image[3:4, ...]
        else:
            image_load = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")
            resized_image = PILtoTorch(image_load, viewpoint_cam.resolution)
            viewpoint_image = resized_image[:3, ...].clamp(0.0, 1.0)
            gt_alpha_mask = torch.ones((1, viewpoint_cam.image_height, viewpoint_cam.image_width))

        return viewpoint_image, gt_alpha_mask


def _prefetch(dataset, batches, pool, peer_cache=None):
    """Stage only the next batch's misses. Only the trainer touches either cache."""
    caches = (dataset.device_cache, peer_cache) if peer_cache is not None else (dataset.device_cache,)
    pending = {}
    indices = next(batches, None)
    while indices is not None:
        batch = []
        for slot, i in enumerate(indices):
            cache = caches[slot % len(caches)]
            future = pending.get((cache, i))
            view = dataset.viewpoint_stack[i]
            if view.meta_only:
                batch.append(cache.sample(dataset, view, future.result() if future is not None else None))
            else:
                batch.append(dataset[i])
        pending.clear()
        indices = next(batches, None)
        streams = {}
        for slot, i in enumerate(indices or ()):
            cache = caches[slot % len(caches)]
            view = dataset.viewpoint_stack[i]
            if pool is None or not view.meta_only or (cache, i) in pending:
                continue
            key = (view.image_path, view.resolution)
            if key in cache.entries:
                continue
            if cache not in streams:
                streams[cache] = cache.staging_stream()
            stream = streams[cache]
            cached = dataset.rgb_cache.get(key) if dataset.rgb_cache is not None else None
            if cached is None or stream is not None:
                budget = cache.transfer_budget if peer_cache is not None else cache.transfer_budget // len(indices)
                pending[cache, i] = pool.submit(_read_ahead, dataset, view, cached, stream, budget)
        yield batch
        del batch


@contextmanager
def training_batches(loader, sampler, epoch, offset, steps, prefetch, *, peer_cache=None):
    def epochs(pool):
        current, remaining = epoch, steps
        while remaining:
            if sampler is not None:
                sampler.set_epoch(current, offset if current == epoch else 0)
            # Keep read-ahead within this epoch's private sampler iterator and step limit.
            before = remaining
            batches = (_prefetch(loader.dataset, islice(loader.batch_sampler, remaining), pool, peer_cache)
                       if prefetch or peer_cache is not None else islice(loader, remaining))
            for batch in batches:
                remaining -= 1
                yield batch
                del batch
            if remaining == before:
                raise ValueError(f"No complete training batch in epoch {current}; check the scene and batch size")
            current += 1

    workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="video-decode") if prefetch else nullcontext()
    try:
        with workers as pool, closing(epochs(pool)) as iterator:
            yield iterator
    finally:
        if prefetch:
            for cache in (loader.dataset.device_cache, peer_cache):
                if cache is not None and cache.copy_stream is not None:
                    cache.copy_stream.synchronize()


def reliable_area(dataset, view, *, require_depth=False):
    if view.is_true_image:
        return 1.0
    rgba, _ = dataset.decode_image(view, compact=True)
    alpha = rgba[3].numpy()
    count = np.count_nonzero(alpha == 255)
    if count != np.count_nonzero(alpha):
        raise ValueError(f"Expected a binary supervision mask: {view.image_path}")
    if require_depth:
        if view.depth is None:
            raise ValueError(f"Missing ArtiFixer depth: {view.image_path}")
        z = view.depth.numpy()
        if (z.shape != alpha.shape or not np.isfinite(z).all() or (z < 0).any()
                or not np.array_equal(z > 0, alpha > 0)):
            raise ValueError(f"ArtiFixer depth and support disagree: {view.image_path}")
    return count / alpha.size


def generate_dataloader(dataset, scene, gaussians, batch_size, train_target_time, test_target_time):
    training_dataset = scene.getTrainCameras(target_time=train_target_time)
    testing_dataset = scene.getTestCameras(target_time=test_target_time)
    logger.info(f"Create Dataset with {len(training_dataset)} training data, {len(testing_dataset)} testing data")
    logger.info(f"==> Training target time = {training_dataset.target_time}")
    logger.info(f"==> Testing target time = {testing_dataset.target_time}")

    if dataset.weighted_sample:
        viewpoint_stack = training_dataset.viewpoint_stack
        coverage = None
        mixed = dataset.video_recovery and dataset.artifixer_views
        if dataset.video_recovery and dataset.matched_video:
            coverage = [reliable_area(training_dataset, view, require_depth=mixed) for view in viewpoint_stack]
        sampler = EpochAwareStratifiedSampler(
            data_source = training_dataset,
            pseudo_mask = torch.tensor([not cam.is_true_image for cam in viewpoint_stack], dtype=torch.bool),
            timestamps  = torch.tensor([cam.timestamp for cam in viewpoint_stack], dtype=torch.float),
            view_ids = torch.tensor([cam.camera_id for cam in viewpoint_stack], dtype=torch.int),
            time_bin_size = 15*gaussians.min_timestep,
            repeat_real = True,
            coverage=coverage,
            all_supported=mixed,
        )
        logger.info(f"Virtual sampling: {sampler.virtual_fraction:.1%} of {len(sampler)} draws per epoch "
                    f"({'all supported midpoints' if mixed else 'reliable area' if coverage is not None else 'legacy quota'})")

    else:
        sampler = None
        logger.info(f"No Sampler inited")
    workers = dataset.loader_workers if dataset.dataloader else 0
    # Recreating an iterator mid-epoch must not draw a worker seed from the training RNG.
    generator = torch.Generator() if dataset.video_recovery else None
    training_dataloader = DataLoader(training_dataset, batch_size=batch_size, collate_fn=lambda x: x, drop_last=True, sampler=sampler,
                                     num_workers=workers, pin_memory=not dataset.video_recovery,
                                     prefetch_factor=workers or None, generator=generator)
    logger.info(f"DataLoader create, len = {len(training_dataloader)}, batch size = {batch_size}")

    return training_dataset, testing_dataset, training_dataloader, sampler

class EpochAwareStratifiedSampler(torch.utils.data.Sampler):
    def __init__(self, data_source, pseudo_mask, timestamps, view_ids,
                 time_bin_size=15, repeat_real=True, seed=0, coverage=None, all_supported=False):
        self.data_source = data_source
        self.pseudo_mask = torch.as_tensor(pseudo_mask, dtype=torch.bool)
        self.real_mask = ~self.pseudo_mask
        self.timestamps = torch.as_tensor(timestamps)
        self.view_ids = torch.as_tensor(view_ids)
        self.time_bin_size = time_bin_size
        self.pseudo_per_epoch = len(data_source) // 2
        self.repeat_real = repeat_real
        self.seed = seed
        self.all_supported = all_supported

        self.real_idxs = torch.where(self.real_mask)[0].tolist()
        self.pseudo_idxs = torch.where(self.pseudo_mask)[0].tolist()
        self.coverage = None
        self.virtual_fraction = 0.5 if self.pseudo_idxs else 0.0
        if not self.real_idxs:
            raise ValueError("Stratified training requires real camera samples")
        if coverage is not None:
            self.coverage = np.asarray(coverage, dtype=np.float64)
            if (not repeat_real or self.coverage.shape != (len(data_source),)
                    or not np.all((self.coverage >= 0) & (self.coverage <= 1))
                    or not np.all(self.coverage[self.real_idxs] == 1)):
                raise ValueError("Expected full real coverage and one virtual mask fraction per sample")
            if self.pseudo_idxs:
                self.virtual_fraction = 0.5 * self.coverage[self.pseudo_idxs].mean()
                self.pseudo_idxs = [i for i in self.pseudo_idxs if self.coverage[i] > 0]
            self.times = self.timestamps.tolist()
            self.real_by_time = defaultdict(list)
            for i in self.real_idxs:
                self.real_by_time[self.times[i]].append(i)
            if any(self.times[i] not in self.real_by_time for i in self.pseudo_idxs):
                raise ValueError("Virtual training timestamp has no simultaneous real camera")
        if all_supported:
            if coverage is None or not self.pseudo_idxs:
                raise ValueError("ArtiFixer training requires nonempty virtual support")
            virtual_ids = set(self.view_ids[self.pseudo_mask].tolist())
            if virtual_ids.intersection(self.view_ids[self.real_mask].tolist()):
                raise ValueError("ArtiFixer camera IDs must be distinct from real camera IDs")
            if virtual_ids != set(self.view_ids[self.pseudo_idxs].tolist()):
                raise ValueError("ArtiFixer training requires nonempty support in every camera gap")
            self.virtual_by_time = defaultdict(list)
            for i in self.pseudo_idxs:
                self.virtual_by_time[self.times[i]].append(i)
            if any(len(real) < max(2, len(self.virtual_by_time[t])) for t, real in self.real_by_time.items()):
                raise ValueError("Not enough simultaneous real cameras for ArtiFixer pairs")
            self.pseudo_per_epoch = len(self.real_idxs)
            self.virtual_fraction = len(self.pseudo_idxs) / len(self)

        self.pseudo_bins = defaultdict(list)
        for idx in self.pseudo_idxs:
            t_bin = int(self.timestamps[idx] // self.time_bin_size)
            self.pseudo_bins[t_bin].append(idx)

        self.real_bins = defaultdict(list)
        for idx in self.real_idxs:
            t_bin = int(self.timestamps[idx] // self.time_bin_size)
            self.real_bins[t_bin].append(idx)

        self.epoch = 0
        self.offset = 0

    def set_epoch(self, epoch, offset=0):
        self.epoch = epoch
        self.offset = offset

    def __len__(self):
        return self.pseudo_per_epoch * 2 if self.repeat_real else self.pseudo_per_epoch + len(self.real_idxs)

    def _stratified_sample(self, bins, total, rng):
        if not total:
            return []
        bin_keys = sorted(bins.keys())
        per_bin = max(1, total // len(bin_keys))
        sampled = []
        for b in bin_keys:
            bin_indices = bins[b]
            if len(bin_indices) <= per_bin:
                sampled.extend(bin_indices)
            else:
                chosen = rng.sample(bin_indices, k=per_bin)
                sampled.extend(chosen)
        if len(sampled) < total:
            sampled.extend(rng.choices(sampled, k=total - len(sampled)))
        return sampled[:total]

    def _sample_by_area(self, indices, total, rng):
        if not total:
            return []
        # Systematic sampling spreads draws along time. Shuffle equal-time
        # cameras first so that a fixed stride never favors one camera.
        order = indices.copy()
        rng.shuffle(order)
        order.sort(key=self.times.__getitem__)
        cumulative = np.cumsum(self.coverage[order])
        positions = (np.arange(total) + rng.random()) * (cumulative[-1] / total)
        return [order[i] for i in np.searchsorted(cumulative, positions, side="right")]

    def _matched_pairs(self, rng):
        if self.all_supported:
            # Every real photograph anchors once. Coverage scales the loss, never rounds a view away.
            pairs = []
            for t, indices in self.real_by_time.items():
                real = rng.sample(indices, len(indices))
                partners = self.virtual_by_time[t].copy()
                rng.shuffle(partners)
                for i, anchor in enumerate(real):
                    partner = partners[i] if i < len(partners) else real[i - 1]
                    pairs.append((anchor, partner))
            rng.shuffle(pairs)
            first = next(i for i, (_, partner) in enumerate(pairs) if self.pseudo_mask[partner])
            pairs[0], pairs[first] = pairs[first], pairs[0]
            return [i for pair in pairs for i in pair]

        # Stochastic rounding gives even very sparse support a chance across epochs.
        virtual = int(len(self) * self.virtual_fraction + rng.random())
        draws = self._sample_by_area(self.pseudo_idxs, virtual, rng)
        if not draws:
            real = self._sample_by_area(self.real_idxs, len(self), rng)
            rng.shuffle(real)
            return real
        pairs = [(rng.choice(self.real_by_time[self.times[i]]), i) for i in draws]
        remaining = len(self) - 2 * virtual
        covered = {self.times[i] for i in draws}
        missing = [t for t in self.real_by_time if t not in covered]
        rng.shuffle(missing)
        real = [rng.choice(self.real_by_time[t]) for t in missing[:remaining]]
        real.extend(self._sample_by_area(self.real_idxs, remaining - len(real), rng))
        rng.shuffle(real)
        pairs.extend(zip(real[::2], real[1::2], strict=True))
        rng.shuffle(pairs)
        return [i for pair in pairs for i in pair]

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)

        if self.coverage is not None:
            return iter(self._matched_pairs(rng)[self.offset:])

        virtual = self.pseudo_per_epoch if self.pseudo_idxs else 0
        pseudo_sampled = self._stratified_sample(self.pseudo_bins, virtual, rng)
        real_sampled = (self._stratified_sample(self.real_bins, len(self) - virtual, rng)
                        if self.repeat_real else self.real_idxs)

        full_batch = pseudo_sampled + real_sampled
        rng.shuffle(full_batch)
        return iter(full_batch[self.offset:])