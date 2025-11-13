import os
import sys
from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CppExtension

ROOT = Path(__file__).resolve().parent
INCLUDE_DIR = ROOT / "include"

COMMON_COMPILE_ARGS = {
    "cxx": ["-O3", "-std=c++17"]
}


def build_extensions():
    sources = [
        str(ROOT / "src" / "binop.cpp"),
        str(ROOT / "src" / "bindings.cpp"),
    ]
    include_dirs = [str(INCLUDE_DIR)]
    define_macros = []

    if True: # torch.cuda.is_available():
        sources += [
            str(ROOT / "src" / "binop_cuda.cpp"),
            str(ROOT / "src" / "binop_cuda_kernel.cu"),
        ]
        define_macros.append(("WITH_CUDA", None))
        extra_compile_args = dict(COMMON_COMPILE_ARGS)
        extra_compile_args["nvcc"] = ["-O3", "-std=c++17"]
        extension = CUDAExtension(
            name="binop",
            sources=sources,
            include_dirs=include_dirs,
            define_macros=define_macros,
            extra_compile_args=extra_compile_args,
        )
    else:
        extension = CppExtension(
            name="binop",
            sources=sources,
            include_dirs=include_dirs,
            extra_compile_args=COMMON_COMPILE_ARGS,
        )
    return [extension]


if __name__ == "__main__":
    setup(
        name="binop",
        ext_modules=build_extensions(),
        cmdclass={"build_ext": BuildExtension.with_options(no_python_abi_suffix=True)},
    )
