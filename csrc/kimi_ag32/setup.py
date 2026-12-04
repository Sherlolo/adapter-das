from importlib.util import find_spec
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

aiter_meta = find_spec("aiter_meta")
if aiter_meta is None or not aiter_meta.submodule_search_locations:
    raise RuntimeError("Building AG32 requires the DTK aiter_meta package")

metadata = Path(next(iter(aiter_meta.submodule_search_locations)))
setup(
    name="aiter_ag32_private",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            "aiter_ag32_private",
            ["ag32.cu"],
            include_dirs=[
                str(metadata / "csrc/include"),
                str(metadata / "3rdparty/composable_kernel/include"),
            ],
            define_macros=[
                ("USE_ROCM", "1"), ("DTK_ENV", "1"),
                ("AITER_DTK_VERSION_MAJOR", "26"), ("AITER_DTK_VERSION_MINOR", "10"),
            ],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
    zip_safe=False,
)
