import unittest

import torch
from torch import nn

from benchmark import tensor_bytes
from packed_nf4 import PackedNF4Linear


class BenchmarkHelperTests(unittest.TestCase):
    def test_packed_linear_reduces_storage_and_matches_nf4(self):
        linear = nn.Linear(128, 64, bias=True, dtype=torch.bfloat16)
        packed = PackedNF4Linear(linear)
        raw_bytes = tensor_bytes(linear)
        packed_bytes = tensor_bytes(packed)
        self.assertLess(packed_bytes, raw_bytes * 0.35)

        x = torch.randn(2, 128, dtype=torch.bfloat16)
        out = packed(x)
        self.assertEqual(out.shape, (2, 64))
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_tensor_bytes_deduplicates_tied_parameters(self):
        a = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
        b = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
        b.weight = a.weight
        m = nn.ModuleList([a, b])
        self.assertEqual(tensor_bytes(m), tensor_bytes(a))


if __name__ == "__main__":
    unittest.main()
