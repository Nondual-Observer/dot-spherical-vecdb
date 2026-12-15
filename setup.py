#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PEP 517 native C++17 shared-library builder for DOT Spherical VecDB (`v2.3.0 / SVDB3`).
Compiles `src/c_api.cpp` into `libsph_vecdb_neon.{dylib,so,dll}` inside the wheel / editable install.

License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
No patent license is granted for commercial use.
"""
from __future__ import annotations

import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _lib_filename() -> str:
    if sys.platform == "darwin":
        return "libsph_vecdb_neon.dylib"
    if sys.platform == "win32":
        return "libsph_vecdb_neon.dll"
    return "libsph_vecdb_neon.so"


class _BuildNativeSharedLib(build_ext):
    """Compile `src/c_api.cpp` as a pure C99-ABI shared library (ARM64 NEON / x86_64 AVX2 / Portable C++17)."""

    def get_ext_filename(self, ext_name: str) -> str:
        return _lib_filename()

    def get_export_symbols(self, ext: Extension) -> list[str]:
        # Pure C99-ABI shared library (no Python C-API PyInit_* entrypoint on Windows MSVC)
        return []

    def build_extension(self, ext: Extension) -> None:
        out_path = Path(self.get_ext_fullpath(ext.name))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        root = Path(__file__).resolve().parent
        src = str(root / "src" / "c_api.cpp")
        inc = str(root / "include")

        if sys.platform == "win32":
            ext.extra_compile_args = ["/std:c++17", "/O2", "/EHsc", "/DDOT_SPH_BUILDING_DLL=1"]
            super().build_extension(ext)
            return

        cxx_cmd = shlex.split(os.environ.get("CXX", "c++"))
        shared_flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
        base = [
            *cxx_cmd,
            "-std=c++17",
            "-O3",
            "-fvisibility=hidden",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-DDOT_SPH_BUILDING_DLL=1",
            f"-I{inc}",
            "-pthread",
            *shared_flags,
        ]

        mach = platform.machine().lower()
        force_portable = os.environ.get("SPH_FORCE_PORTABLE", "0") == "1"
        if force_portable:
            arch_candidates = [["-DSPH_FORCE_PORTABLE=1"]]
        elif mach in ("arm64", "aarch64"):
            arch_candidates = [
                ["-march=armv8.2-a+dotprod+fp16"],
                ["-DSPH_FORCE_PORTABLE=1"],
            ]
        elif mach in ("x86_64", "amd64"):
            arch_candidates = [
                ["-mavx2", "-mfma", "-mf16c", "-mpopcnt"],
                ["-DSPH_FORCE_PORTABLE=1"],
            ]
        else:
            arch_candidates = [["-DSPH_FORCE_PORTABLE=1"]]

        last_err = None
        for arch_flags in arch_candidates:
            cmd = [*base, *arch_flags, src, "-o", str(out_path)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                return
            last_err = res.stderr
        raise RuntimeError(f"Failed to compile DOT Spherical VecDB C++17 engine:\n{last_err}")


setup(
    ext_modules=[
        Extension(
            name="libsph_vecdb_neon",
            sources=["src/c_api.cpp"],
            include_dirs=["include"],
            language="c++",
        )
    ],
    cmdclass={"build_ext": _BuildNativeSharedLib},
)
