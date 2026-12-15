from collections import Counter, defaultdict

import torch
from torch.utils.data import Dataset, DataLoader
from utils.general_utils import PILtoTorch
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


class ImageTransfers:
    """One upload stream per device, fed by the single CPU read-ahead worker."""

    def __init__(self, device):
        self.stream = torch.cuda.Stream(device=device)

    def stage(self, host, decoded):
        image, mask = (host, None) if host is not None else decoded.result()
        try:
            with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream):
                pinned = tuple(x.pin_memory() if x is not None else None for x in (image, mask))
                tensors = tuple(x.to(self.stream.device, non_blocking=True) if x is not None else None for x in pinned)
                return self.stream.record_event(), tensors
        except torch.cuda.OutOfMemoryError:
            logger.warning(f"Image staging ran out of memory on {self.stream.device}; retrying without pinning or cache")
            return None

    def consume(self, pending):
        staged = pending.result()
        if staged is None:
            return None
        ready, tensors = staged
        consumer = torch.cuda.current_stream(self.stream.device)
        consumer.wait_event(ready)
        # PyTorch tracks pinned host allocations until the DMA completes.
        # Device allocations must also outlive work on the render stream.
        for tensor in tensors:
            if tensor is not None:
                tensor.record_stream(consumer)
        return tensors


class DeviceImageCache:
    """One device's immutable RGB and loss targets, populated by normal training."""

    def __init__(self, device, views, *, ssim=False, lpips=False, rank=0, workers=1):
        unique = {(v.image_path, v.resolution): v.is_true_image for v in views if v.meta_only}
        # Stable ownership, independent of the shuffled training order.
        self.owned = set()
        for real in (True, False):
            keys = sorted((k for k, kind in unique.items() if bool(kind) == real), key=lambda k: (str(k[0]), k[1]))
            self.owned.update(keys[rank::workers])
        self.rgb_demand = sum(3 * w * h for _, (w, h) in self.owned)
        self.target_sizes = {}
        for path, resolution in self.owned:
            real = unique[path, resolution]
            w, h = resolution
            if real and ssim:
                self.target_sizes["SSIM", path, resolution] = 2 * 3 * w * h * 4
            elif not real and lpips:
                self.target_sizes["LPIPS", path, resolution] = alexnet_target_bytes(w, h)
        self.demand = self.rgb_demand + sum(self.target_sizes.values())
        self.entries = {}
        self.targets = {}
        self.hits, self.misses = Counter(), Counter()
        self.limit = self.used = self.target_used = 0
        self.phase = self.last_points = None
        self.workspace = 0
        self.opaque = torch.ones((), device=device)
        self.device = self.opaque.device
        self.transfers = None
        self.staged = {}
        # Divide by a device tensor, not a rounded FP32 reciprocal of 255.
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
        if required is None or room < required:
            return None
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
                f"demand {self.demand // mib} MiB), {activity}")

    def _upload(self, tensor):
        if self.device.type == "cuda" and self.limit:
            return tensor.pin_memory().to(self.device, non_blocking=True)
        return tensor.to(self.device)

    def sample(self, dataset, index):
        view = dataset.viewpoint_stack[index]
        if not view.meta_only:
            return dataset[index]
        key = (view.image_path, view.resolution)
        if key in self.entries:
            self.hits["RGB"] += 1
            image, mask, _ = self.entries[key]
        else:
            self.misses["RGB"] += 1
            image, mask = dataset.load_image(view, compact=True)
            pending = self.staged.pop(key, None)
            staged = self.transfers.consume(pending) if pending is not None else None
            if staged is not None:
                image, mask = staged
            else:
                if pending is not None:
                    self.resize(0)
                image = self._upload(image)
                if mask is not None:
                    mask = self._upload(mask)
            size = storage_bytes((image, mask))
            if key in self.owned and self.used + size <= self.limit:
                self.entries[key] = image, mask, size
                self.used += size
        if mask is None:
            return image / self.divisor, view, self.opaque.expand(1, *image.shape[1:])
        return image, view, mask


class SharedCameraDataset(Dataset):
    def __init__(self, viewpoint_stack, white_background, shared_cache, cache_lock, target_time=[-1], cache_activate=True,
                 rgb_cache_mib=0):
        self.cache_activate = cache_activate and not rgb_cache_mib
        self.rgb_cache = {} if rgb_cache_mib else None
        self.rgb_cache_free = rgb_cache_mib * 1024**2
        self.device_caches = []
        self.prefetched = {}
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

    def swap_for_cache(self, first, second):
        if len(self.device_caches) != 2 or not (first.meta_only and second.meta_only):
            return False
        left, right = self.device_caches
        a, b = (first.image_path, first.resolution), (second.image_path, second.resolution)
        # Only the owner can hold a hit. Use ownership, not changing residency,
        # so staging, consumption and cold replay agree even after eviction.
        return (a in right.owned) + (b in left.owned) > (a in left.owned) + (b in right.owned)

    def _slots(self, indices):
        if len(indices) == 2 and self.swap_for_cache(self.viewpoint_stack[indices[0]], self.viewpoint_stack[indices[1]]):
            return zip((1, 0), indices)
        return enumerate(indices)

    def __getitems__(self, indices):
        # Keep the samples in logical order regardless of device placement.
        if self.device_caches:
            return [self.device_caches[i % len(self.device_caches)].sample(self, idx)
                    for i, idx in self._slots(indices)]
        return [self[idx] for idx in indices]

    def __getitem__(self, index):
        viewpoint_cam = self.viewpoint_stack[index]
        if viewpoint_cam.meta_only:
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

    def prefetch(self, indices, pool):
        # Inspect and mutate caches only on the training thread. A miss can
        # share a CPU decode but is staged separately for each requesting GPU.
        self.prefetched.clear()
        for slot, index in self._slots(indices):
            view = self.viewpoint_stack[index]
            if not view.meta_only:
                continue
            key = (view.image_path, view.resolution)
            cache = self.device_caches[slot % len(self.device_caches)] if self.device_caches else None
            if cache and (key in cache.entries or key in cache.staged):
                continue
            host = self.rgb_cache.get(key) if self.rgb_cache is not None else None
            if host is None and key not in self.prefetched:
                self.prefetched[key] = pool.submit(self._decode_image, view, bool(self.device_caches))
            if cache and cache.limit:
                if cache.transfers is None and cache.device.type == "cuda":
                    cache.transfers = ImageTransfers(cache.device)
                if cache.transfers is not None:
                    cache.staged[key] = pool.submit(cache.transfers.stage, host, self.prefetched.get(key))

    def load_image(self, viewpoint_cam, compact=False):
        key = (viewpoint_cam.image_path, viewpoint_cam.resolution)
        rgb = self.rgb_cache.get(key) if self.rgb_cache is not None else None
        if rgb is None:
            future = self.prefetched.get(key)
            rgb, mask = future.result() if future is not None else self._decode_image(viewpoint_cam, compact)
            if mask is not None:
                return rgb, mask
            if self.rgb_cache is not None and rgb.nbytes <= self.rgb_cache_free:
                self.rgb_cache[key] = rgb
                self.rgb_cache_free -= rgb.nbytes
        if compact:
            return rgb, None
        return rgb / 255.0, torch.ones((1, *rgb.shape[1:]))

    def _decode_image(self, viewpoint_cam, compact):
        with Image.open(viewpoint_cam.image_path) as image_load:
            # Video training uses opaque RGB PNGs. Keep alpha compositing for other inputs.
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

def generate_dataloader(dataset, scene, gaussians, batch_size, train_target_time, test_target_time):
    training_dataset = scene.getTrainCameras(target_time=train_target_time)
    testing_dataset = scene.getTestCameras(target_time=test_target_time)
    logger.info(f"Create Dataset with {len(training_dataset)} training data, {len(testing_dataset)} testing data")
    logger.info(f"==> Training target time = {training_dataset.target_time}")
    logger.info(f"==> Testing target time = {testing_dataset.target_time}")

    if dataset.weighted_sample:
        #* Real:Gen = 1:1 Random Sample Data Loading
        logger.info("Real:Gen = 1:1 Random Sample Data Loading")
        viewpoint_stack = training_dataset.viewpoint_stack
        sampler = EpochAwareStratifiedSampler(
            data_source = training_dataset,
            pseudo_mask = torch.tensor([not cam.is_true_image for cam in viewpoint_stack], dtype=torch.bool),
            timestamps  = torch.tensor([cam.timestamp for cam in viewpoint_stack], dtype=torch.float),
            view_ids = torch.tensor([cam.camera_id for cam in viewpoint_stack], dtype=torch.int),
            time_bin_size = 15*gaussians.min_timestep,
            repeat_real = True,
        )
        logger.info(f"Epoch Aware Stratified Sampler inited")

    else:
        sampler = None
        logger.info(f"No Sampler inited")
    workers = dataset.loader_workers if dataset.dataloader else 0
    # Recreating an iterator mid-epoch must not draw a worker seed from the training RNG.
    generator = torch.Generator() if dataset.video_recovery else None
    training_dataloader = DataLoader(training_dataset, batch_size=batch_size, collate_fn=lambda x: x, drop_last=True, sampler=sampler,
                                     num_workers=workers, pin_memory=True, prefetch_factor=workers or None, generator=generator)
    logger.info(f"DataLoader create, len = {len(training_dataloader)}, batch size = {batch_size}")

    return training_dataset, testing_dataset, training_dataloader, sampler

import random
class EpochAwareStratifiedSampler(torch.utils.data.Sampler):
    def __init__(self, data_source, pseudo_mask, timestamps, view_ids,
                 time_bin_size=15, repeat_real=True, seed=0):
        self.data_source = data_source
        self.pseudo_mask = torch.as_tensor(pseudo_mask, dtype=torch.bool)
        self.real_mask = ~self.pseudo_mask
        self.timestamps = torch.as_tensor(timestamps)
        self.view_ids = torch.as_tensor(view_ids)
        self.time_bin_size = time_bin_size
        self.pseudo_per_epoch = len(data_source) // 2
        self.repeat_real = repeat_real
        self.seed = seed

        self.real_idxs = torch.where(self.real_mask)[0].tolist()
        self.pseudo_idxs = torch.where(self.pseudo_mask)[0].tolist()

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
        self.order = ()

    def set_epoch(self, epoch, offset=0):
        self.epoch = epoch
        self.offset = offset

    def __len__(self):
        return self.pseudo_per_epoch * 2 if self.repeat_real else self.pseudo_per_epoch + len(self.real_idxs)

    def _stratified_sample(self, bins, total, rng):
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

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)

        pseudo_sampled = self._stratified_sample(self.pseudo_bins, self.pseudo_per_epoch, rng)

        if self.repeat_real:
            real_sampled = self._stratified_sample(self.real_bins, self.pseudo_per_epoch, rng)
        else:
            real_sampled = self.real_idxs

        full_batch = pseudo_sampled + real_sampled
        rng.shuffle(full_batch)
        self.order = full_batch[self.offset:]
        return iter(self.order)