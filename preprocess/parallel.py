"""Bounded, ordered work on independent devices, not a pooled GPU."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import islice

import torch

from utils.video_options import gpu_profile


def devices(primary):
    device = torch.device(primary)
    if device.type == "cuda" and gpu_profile() == "dual-t4":
        return torch.device("cuda:0"), torch.device("cuda:1")
    return (device,)


def device_map(workers, function, items):
    """Run at most one item per GPU; join each pair before advancing the input."""
    def run(device, item):
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            return function(device, item)

    workers = tuple(workers)
    if len(workers) == 1:
        for item in items:
            yield run(workers[0], item)
        return
    first, second = workers
    items = iter(items)
    with ThreadPoolExecutor(max_workers=1) as pool:
        while pair := list(islice(items, 2)):
            if len(pair) == 1:
                yield run(first, pair[0])
                break
            peer = pool.submit(run, second, pair[1])
            result = run(first, pair[0])
            yield from (result, peer.result())
