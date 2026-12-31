# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Unit-scale IEEE E5M2 cache operations for token-major HCU MHA pools."""

import torch
import triton
import triton.language as tl


def encode_e5m2(x):
    limit = torch.finfo(torch.float8_e5m2).max
    return x.clamp(-limit, limit).to(torch.float8_e5m2)


@triton.jit
def _gather_kv(K, V, Slots, OutK, OutV, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    src = slot * D + col
    dst = row.to(tl.int64) * D + col
    k = tl.load(K + src, col < D, 0)
    v = tl.load(V + src, col < D, 0)
    tl.store(OutK + dst, k.to(tl.float8e5, bitcast=True).to(tl.float32), col < D)
    tl.store(OutV + dst, v.to(tl.float8e5, bitcast=True).to(tl.float32), col < D)


def gather_e5m2_kv(keys, values, slots, dtype):
    """Decode valid physical slots once, in request order, without an FP8 index op."""
    if (keys.dtype != torch.float8_e5m2 or values.dtype != keys.dtype
            or keys.ndim != 3 or keys.shape != values.shape
            or not keys.is_contiguous() or not values.is_contiguous()
            or not keys.is_cuda or keys.device != values.device or slots.device != keys.device
            or slots.ndim != 1 or slots.dtype not in (torch.int32, torch.int64)
            or dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("Expected paired contiguous HCU E5M2 [tokens, heads, dim] pools and slot vector")
    shape = (slots.numel(), *keys.shape[1:])
    k = torch.empty(shape, device=keys.device, dtype=dtype)
    v = torch.empty_like(k)
    if k.numel():
        width = keys.size(1) * keys.size(2)
        block = min(1024, triton.next_power_of_2(width))
        _gather_kv[(slots.numel(), triton.cdiv(width, block))](
            keys.view(torch.uint8), values.view(torch.uint8), slots.contiguous(),
            k, v, width, block,
        )
    return k, v
