#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PEP 517 native C++17 shared-library builder for DOT Spherical VecDB (`v2.4.0 / SVDB3`).
Compiles baseline-ISA main TUs (`src/c_api.cpp`, `src/simd_dispatch.cpp`) plus isolated
SIMD TUs (`src/simd_neon.cpp`, `src/simd_avx2.cpp`) with runtime CPUID/HWCAP dispatch
into `libsph_vecdb_neon.{dylib,so,dll}` with Python-version-independent `py3-none-<plat>` wheel tags.

License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
No patent license is granted for commercial use.
"""
from __future__ import annotations

import os
import platform
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _BaseBdistWheel
except ImportError:
    try:
        from wheel.bdist_wheel import bdist_wheel as _BaseBdistWheel  # type: ignore[no-redef]
    except ImportError:
        _BaseBdistWheel = None  # type: ignore[assignment,misc]


def _lib_filename() -> str:
    if sys.platform == "darwin":
        return "libsph_vecdb_neon.dylib"
    if sys.platform == "win32":
        return "libsph_vecdb_neon.dll"
    return "libsph_vecdb_neon.so"


class _BuildNativeSharedLib(build_ext):
    """Compile a pure C99-ABI shared library with runtime CPUID/HWCAP SIMD dispatch."""

    def get_ext_filename(self, ext_name: str) -> str:
        return _lib_filename()

    def get_export_symbols(self, ext: Extension) -> list[str]:
        # Pure C99-ABI shared library (no Python C-API PyInit_* entrypoint on Windows MSVC)
        return []

    def build_extension(self, ext: Extension) -> None:
        out_path = Path(self.get_ext_fullpath(ext.name))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        root = Path(__file__).resolve().parent
        inc = str(root / "include")
        mach = platform.machine().lower()
        force_portable = os.environ.get("SPH_FORCE_PORTABLE", "0") == "1"

        if sys.platform == "win32":
            if force_portable:
                ext.sources = ["src/c_api.cpp"]
                ext.extra_compile_args = [
                    "/std:c++17", "/O2", "/EHsc", "/D_CRT_SECURE_NO_WARNINGS=1",
                    "/DDOT_SPH_BUILDING_DLL=1", "/DSPH_FORCE_PORTABLE=1",
                ]
                super().build_extension(ext)
                return

            # Compile baseline TUs without /arch:AVX2 and isolate simd_avx2.cpp with /arch:AVX2.
            # Use relative paths from `root` to avoid distutils MSVCCompiler drive-letter path quirks.
            if hasattr(self.compiler, "initialized") and not self.compiler.initialized:
                self.compiler.initialize()
            old_cwd = os.getcwd()
            os.chdir(root)
            try:
                with tempfile.TemporaryDirectory(prefix="dot_sph_win_") as tmpd:
                    base_args = [
                        "/std:c++17", "/O2", "/EHsc", "/D_CRT_SECURE_NO_WARNINGS=1",
                        "/DDOT_SPH_BUILDING_DLL=1", "/DDOT_SPH_RUNTIME_DISPATCH=1",
                    ]
                    objs = self.compiler.compile(
                        ["src/c_api.cpp", "src/simd_dispatch.cpp", "src/simd_neon.cpp"],
                        output_dir=tmpd,
                        include_dirs=[inc],
                        extra_postargs=base_args,
                    )
                    avx2_args = [*base_args, "/arch:AVX2"] if mach in ("x86_64", "amd64") else base_args
                    try:
                        objs += self.compiler.compile(
                            ["src/simd_avx2.cpp"],
                            output_dir=tmpd,
                            include_dirs=[inc],
                            extra_postargs=avx2_args,
                        )
                    except Exception:
                        objs += self.compiler.compile(
                            ["src/simd_avx2.cpp"],
                            output_dir=tmpd,
                            include_dirs=[inc],
                            extra_postargs=base_args,
                        )
                    self.compiler.link_shared_object(
                        objs,
                        str(out_path),
                        target_lang="c++",
                    )
            finally:
                os.chdir(old_cwd)
            return

        cxx_cmd = shlex.split(os.environ.get("CXX", "c++"))
        shared_flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
        common_compile = [
            *cxx_cmd,
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-fvisibility=hidden",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-DDOT_SPH_BUILDING_DLL=1",
            f"-I{inc}",
            "-pthread",
        ]

        if force_portable:
            cmd = [
                *common_compile,
                "-DSPH_FORCE_PORTABLE=1",
                *shared_flags,
                str(root / "src" / "c_api.cpp"),
                "-o",
                str(out_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"Failed to compile portable DOT Spherical VecDB engine:\n{res.stderr}")
            return

        rt_compile = [*common_compile, "-DDOT_SPH_RUNTIME_DISPATCH=1"]

        def _compile_tu(src_path: Path, obj_path: Path, extra_candidates: list[list[str]]) -> None:
            last_err = ""
            for extra in extra_candidates:
                cmd = [*rt_compile, *extra, "-c", str(src_path), "-o", str(obj_path)]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode == 0:
                    return
                last_err = res.stderr
            raise RuntimeError(f"Failed to compile {src_path.name}:\n{last_err}")

        with tempfile.TemporaryDirectory(prefix="dot_sph_build_") as tmpd:
            td = Path(tmpd)
            obj_capi = td / "c_api.o"
            obj_disp = td / "simd_dispatch.o"
            obj_neon = td / "simd_neon.o"
            obj_avx2 = td / "simd_avx2.o"

            # Baseline ISA TUs: NEVER pass -mavx2 / -march=armv8.2-a+dotprod!
            _compile_tu(root / "src" / "c_api.cpp", obj_capi, [[]])
            _compile_tu(root / "src" / "simd_dispatch.cpp", obj_disp, [[]])

            if mach in ("arm64", "aarch64"):
                _compile_tu(root / "src" / "simd_neon.cpp", obj_neon, [["-march=armv8.2-a+dotprod+fp16"], []])
                _compile_tu(root / "src" / "simd_avx2.cpp", obj_avx2, [[]])
            elif mach in ("x86_64", "amd64"):
                _compile_tu(root / "src" / "simd_neon.cpp", obj_neon, [[]])
                _compile_tu(root / "src" / "simd_avx2.cpp", obj_avx2, [["-mavx2", "-mfma", "-mf16c", "-mpopcnt"], []])
            else:
                _compile_tu(root / "src" / "simd_neon.cpp", obj_neon, [[]])
                _compile_tu(root / "src" / "simd_avx2.cpp", obj_avx2, [[]])

            link_cmd = [
                *cxx_cmd,
                *shared_flags,
                "-pthread",
                str(obj_capi),
                str(obj_disp),
                str(obj_neon),
                str(obj_avx2),
                "-o",
                str(out_path),
            ]
            res = subprocess.run(link_cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"Failed to link DOT Spherical VecDB engine:\n{res.stderr}")


cmdclass: dict[str, type] = {"build_ext": _BuildNativeSharedLib}

if _BaseBdistWheel is not None:
    class _BdistWheelPy3None(_BaseBdistWheel):
        """Emit Python-version-independent `py3-none-<platform>` wheels (pure ctypes C99 ABI)."""

        def get_tag(self) -> tuple[str, str, str]:
            _py, _abi, plat = super().get_tag()
            return ("py3", "none", plat)

    cmdclass["bdist_wheel"] = _BdistWheelPy3None


setup(
    ext_modules=[
        Extension(
            name="libsph_vecdb_neon",
            sources=[
                "src/c_api.cpp",
                "src/simd_dispatch.cpp",
                "src/simd_neon.cpp",
                "src/simd_avx2.cpp",
            ],
            include_dirs=["include"],
            language="c++",
        )
    ],
    cmdclass=cmdclass,
)
