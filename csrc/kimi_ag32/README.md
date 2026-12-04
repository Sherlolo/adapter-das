# Kimi 32-rank Fabric AllGather

The optional extension uses the qualified gfx938 BF16 staging and launch path
from the Kimi AG32 experiments. It uses the DTK 26.10 AITER custom collective
handle prefix and requires a matching AITER build. The original AITER
`custom_all_reduce.cuh` SHA-256 is
`a57a9626e918ae8e5d534496fda9ae544ec374b4d6aad8d35e719fa892347650`.
The synchronization and vector copy implementation derives from AITER
(Advanced Micro Devices and the vLLM team, Apache-2.0). The launch header
retains its Hygon MIT notice.

Build with the service image's HIP-enabled Torch and DTK AITER metadata:

```bash
cd csrc/kimi_ag32
HCU_ADAPTER_HOST=none PYTORCH_ROCM_ARCH=gfx938 python3 setup.py bdist_wheel
```

Install the resulting wheel into the service Python environment or its
shared package directory. The plugin performs the runtime handle and
shape checks before invoking the extension.
