# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires GPU")
class TestMhaE5M2(unittest.TestCase):
    def test_conversion_and_index_order(self):
        from hcu_adapter.kernels.mha_e5m2_cache_triton import encode_e5m2, gather_e5m2_kv

        raw = torch.arange(256, dtype=torch.uint8).view(torch.float8_e5m2)
        x = raw.to(torch.float32).nan_to_num(nan=0.0, posinf=1e9, neginf=-1e9)
        x = torch.cat([x, torch.tensor([1.125, 1.375, -1.125, -1.375])])
        x = x.reshape(5, 2, 26)
        ref = x.clamp(-57344, 57344).to(torch.float8_e5m2)
        k, v = encode_e5m2(x.cuda()), encode_e5m2(-x.cuda())
        self.assertTrue(torch.equal(k.view(torch.uint8).cpu(), ref.view(torch.uint8)))
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for slots in (torch.tensor([3, 2, 4, 1, 3, 0], device="cuda"),
                          torch.arange(5, device="cuda", dtype=torch.int32)[::2],
                          torch.empty(0, device="cuda", dtype=torch.long)):
                a, b = gather_e5m2_kv(k, v, slots, dtype)
                target = ref.to(dtype)[slots.cpu()]
                torch.testing.assert_close(a.cpu(), target, rtol=0, atol=0)
                torch.testing.assert_close(b.cpu(), -target, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            gather_e5m2_kv(k, v.view(torch.uint8), slots, torch.float32)


if __name__ == "__main__":
    unittest.main()
