"""Offline dual-T4 checks for ArtiFixer."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

from preprocess import wan_t4


class DualT4Tests(unittest.TestCase):
    def test_preflight_checks_each_t4_and_exercises_efficient_attention_before_loading(self):
        first, second = torch.device("cuda:0"), torch.device("cuda:1")
        t4 = SimpleNamespace(name="Tesla T4", major=7, minor=5)
        idle = (14806 * 2**20, 14911 * 2**20)
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "device_count", return_value=1) as count,
              patch.object(torch.cuda, "get_device_properties", return_value=t4) as gpu,
              patch.object(torch.cuda, "mem_get_info", return_value=idle) as memory):
            with self.assertRaisesRegex(RuntimeError, "two visible"):
                wan_t4.devices(first)
            count.return_value = 2
            gpu.side_effect = [t4, SimpleNamespace(name="P100", major=6, minor=0)]
            with self.assertRaisesRegex(RuntimeError, "SM 7.5.*cuda:1"):
                wan_t4.devices(first)
            gpu.side_effect = None
            memory.side_effect = [idle, (12 * 2**30, idle[1])]
            with self.assertRaisesRegex(RuntimeError, "free per GPU.*cuda:1"):
                wan_t4.devices(first)
            memory.side_effect = None
            with (patch.object(torch, "zeros", side_effect=lambda *shape, **kw: torch.empty(*shape, device="meta")),
                  patch.object(torch.nn.functional, "scaled_dot_product_attention", return_value=torch.tensor(0.)) as sdpa):
                self.assertEqual(wan_t4.devices(torch.device("cuda")), (first, second))
                self.assertEqual(sdpa.call_args.args[0].shape, (1, 40, 4032, 128))
                self.assertEqual(sdpa.call_count, 2)
                sdpa.side_effect = RuntimeError("no available kernel")
                with self.assertRaisesRegex(RuntimeError, "memory-efficient.*cuda:1"):
                    wan_t4.devices(second)

    def test_oom_names_the_stage_and_both_independent_memory_budgets(self):
        with (patch.object(torch.cuda, "mem_get_info", side_effect=[(4 * 2**30, 15 * 2**30), (0, 15 * 2**30)]),
              patch.object(torch.cuda, "max_memory_allocated", return_value=12 * 2**30),
              self.assertRaisesRegex(RuntimeError, "VAE decode.*cuda:0: 4.00.*cuda:1: 0.00.*allocation failed"),
              wan_t4.stage("VAE decode", torch.device("cuda:0"), torch.device("cuda:1"))):
            raise torch.cuda.OutOfMemoryError("allocation failed")
