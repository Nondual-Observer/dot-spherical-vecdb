#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
spherical_index.py (v2.4.0: Clean Python SDK over Modular C++17 `SVDB3` C99 ABI)
================================================================================
Dataset-Free Non-Power-of-Two Paley Type-II 4-Bit Spherical Vector Database Engine:
  - SphericalIndex      : 4-bit Zero-Unpack Flat + 1b->4b Cascade + 2v x 4q Batch
  - SphericalIVFIndex   : Local-APL Spherical IVF + Auto-Train + List-Major 2v x 4q
  - SphericalHNSWIndex  : 0-FP32 4-bit HNSW + Prop. 2(b)(ii) Strong Connectivity

New in v2.4.0 (`SVDB3`):
  - Runtime CPUID/HWCAP SIMD dispatch (baseline-ISA main TUs + isolated NEON/AVX2 TUs;
    `DOT_SPH_FORCE_PORTABLE=1` runtime override).
  - Atomic `ReadLock` snapshot copy for mutable `packed4`/`alpha4` views (zero UAF/TOCTOU).
  - Transactional OOM rollback in Flat, IVF, and HNSW insertion paths.
  - Exact Python/C++ SplitMix64 sign parity, strict `int64` ID & `uint64` bitset validation,
    and atomic sidecar manifest/metadata persistence.

License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
No patent license is granted for commercial use.
Patent Pending: Russian Patent Application No. 2026138011 (priority 06.12.2026).
================================================================================
"""
from __future__ import annotations

import ctypes
import errno
import json
import os
import secrets
import sys as _sys
import threading
import uuid
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple

import numpy as np

from paley_core import (
    _apply_seam_butterfly_inplace,
    build_paley2_matrix,
    decompose_paley2,
    factorize_paley2,
    get_sign_flip,
)

__version__ = "2.4.0"

LIB_EXT = "dylib" if _sys.platform == "darwin" else ("dll" if _sys.platform == "win32" else "so")
LIB_PATH = Path(__file__).parent / f"libsph_vecdb_neon.{LIB_EXT}"
MAX_SUPPORTED_DIM = 65536

# C99 ABI constants (`include/dot_sph/c_api.h`)
DOT_SPH_OK = 0
DOT_SPH_ERR_INVALID_ARG = -1
DOT_SPH_ERR_CHECKSUM = -2
DOT_SPH_ERR_CORRUPT = -3
DOT_SPH_ERR_OUT_OF_MEM = -4
DOT_SPH_ERR_IO = -5
DOT_SPH_ERR_NOT_TRAINED = -6
DOT_SPH_ERR_READ_ONLY = -7
DOT_SPH_ERR_INTERNAL = -8

DOT_SPH_METRIC_COSINE = 0
DOT_SPH_METRIC_MIPS = 1

DOT_SPH_SIGN_NONE = 0
DOT_SPH_SIGN_SPLITMIX64 = 1
DOT_SPH_SIGN_CUSTOM = 2

DOT_SPH_FLAG_USE_APL = 1 << 0
DOT_SPH_FLAG_HAS_1BIT = 1 << 1
DOT_SPH_FLAG_HAS_E8 = 1 << 2
DOT_SPH_FLAG_HAS_FP16 = 1 << 3
DOT_SPH_FLAG_MIPS = 1 << 4
DOT_SPH_FLAG_LOCAL_APL = 1 << 5


def align_dim32(dim: int) -> int:
    d = int(dim)
    if d <= 0 or d > MAX_SUPPORTED_DIM:
        raise ValueError(f"dim must be in [1, {MAX_SUPPORTED_DIM}], got {dim}")
    return ((d + 31) // 32) * 32


def _resolve_lib_path() -> Path:
    env_lib = os.environ.get("DOT_SPH_LIB_PATH")
    if env_lib:
        p = Path(env_lib)
        if not p.is_file():
            raise FileNotFoundError(f"DOT_SPH_LIB_PATH does not exist: {p}")
        return p
    if LIB_PATH.exists():
        return LIB_PATH
    parent = Path(__file__).resolve().parent
    candidates = sorted(parent.glob(f"libsph_vecdb_neon*.{LIB_EXT}"))
    if not candidates and _sys.platform == "darwin":
        candidates = sorted(parent.glob("libsph_vecdb_neon*.so"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"Compiled native library not found at {LIB_PATH}. Run `make` or `pip install .` in the repository root first."
    )


def _load_neon_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_resolve_lib_path()))

    u8p = ctypes.POINTER(ctypes.c_uint8)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    i64p = ctypes.POINTER(ctypes.c_int64)
    vp = ctypes.c_void_p
    vpp = ctypes.POINTER(vp)
    c_i32 = ctypes.c_int32
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_sz = ctypes.c_size_t

    # --- Modern SVDB3 C99 Public ABI (`dot_sph_*`) ---
    lib.dot_sph_version.argtypes = []
    lib.dot_sph_version.restype = ctypes.c_char_p
    lib.dot_sph_backend_name.argtypes = []
    lib.dot_sph_backend_name.restype = ctypes.c_char_p
    lib.dot_sph_last_error.argtypes = []
    lib.dot_sph_last_error.restype = ctypes.c_char_p

    # PaleyPlan
    lib.dot_sph_paley_create.argtypes = [c_i32, c_u32, c_u32, vpp]
    lib.dot_sph_paley_create.restype = c_i32
    lib.dot_sph_paley_destroy.argtypes = [vp]
    lib.dot_sph_paley_destroy.restype = None
    lib.dot_sph_paley_eff_dim.argtypes = [vp]
    lib.dot_sph_paley_eff_dim.restype = c_i32
    lib.dot_sph_paley_set_custom_signs.argtypes = [vp, f32p, f32p]
    lib.dot_sph_paley_set_custom_signs.restype = c_i32
    lib.dot_sph_paley_transform_batch.argtypes = [vp, f32p, c_i32, f32p, c_i32]
    lib.dot_sph_paley_transform_batch.restype = c_i32
    lib.dot_sph_paley_inverse_one.argtypes = [vp, f32p, f32p]
    lib.dot_sph_paley_inverse_one.restype = c_i32

    # FlatIndex
    lib.dot_sph_flat_create.argtypes = [c_i32, c_u32, c_u32, c_u32, c_u32, vpp]
    lib.dot_sph_flat_create.restype = c_i32
    lib.dot_sph_flat_destroy.argtypes = [vp]
    lib.dot_sph_flat_destroy.restype = None
    lib.dot_sph_flat_set_custom_signs.argtypes = [vp, f32p, f32p]
    lib.dot_sph_flat_set_custom_signs.restype = c_i32
    lib.dot_sph_flat_add.argtypes = [vp, f32p, i64p, c_i32, c_i32]
    lib.dot_sph_flat_add.restype = c_i32
    lib.dot_sph_flat_remove_ids.argtypes = [vp, i64p, c_i32, i32p]
    lib.dot_sph_flat_remove_ids.restype = c_i32
    lib.dot_sph_flat_search.argtypes = [vp, f32p, c_i32, c_i32, c_i32, c_i32, u64p, c_sz, c_i32, i64p, f32p]
    lib.dot_sph_flat_search.restype = c_i32
    lib.dot_sph_flat_search_1bit.argtypes = [vp, f32p, c_i32, u64p, c_sz, c_i32, i64p, f32p]
    lib.dot_sph_flat_search_1bit.restype = c_i32
    lib.dot_sph_flat_save.argtypes = [vp, ctypes.c_char_p]
    lib.dot_sph_flat_save.restype = c_i32
    lib.dot_sph_flat_load.argtypes = [ctypes.c_char_p, vpp]
    lib.dot_sph_flat_load.restype = c_i32
    lib.dot_sph_flat_view_mmap.argtypes = [ctypes.c_char_p, c_i32, vpp]
    lib.dot_sph_flat_view_mmap.restype = c_i32
    lib.dot_sph_flat_ntotal.argtypes = [vp]
    lib.dot_sph_flat_ntotal.restype = c_i32
    lib.dot_sph_flat_raw_dim.argtypes = [vp]
    lib.dot_sph_flat_raw_dim.restype = c_i32
    lib.dot_sph_flat_eff_dim.argtypes = [vp]
    lib.dot_sph_flat_eff_dim.restype = c_i32
    lib.dot_sph_flat_flags.argtypes = [vp]
    lib.dot_sph_flat_flags.restype = c_u32
    lib.dot_sph_flat_seed.argtypes = [vp]
    lib.dot_sph_flat_seed.restype = c_u32
    lib.dot_sph_flat_sign_mode.argtypes = [vp]
    lib.dot_sph_flat_sign_mode.restype = c_u32
    lib.dot_sph_flat_ram_bytes.argtypes = [vp]
    lib.dot_sph_flat_ram_bytes.restype = c_u64
    lib.dot_sph_flat_is_readonly.argtypes = [vp]
    lib.dot_sph_flat_is_readonly.restype = c_i32
    lib.dot_sph_flat_has_ext_ids.argtypes = [vp]
    lib.dot_sph_flat_has_ext_ids.restype = c_i32
    lib.dot_sph_flat_raw_buffers.argtypes = [
        vp,
        ctypes.POINTER(u8p),
        ctypes.POINTER(u16p),
        ctypes.POINTER(u16p),
        ctypes.POINTER(u8p),
        ctypes.POINTER(u16p),
    ]
    lib.dot_sph_flat_raw_buffers.restype = c_i32
    lib.dot_sph_flat_copy_raw_buffers.argtypes = [
        vp,
        u8p,
        u16p,
        u16p,
        u8p,
        u16p,
        c_i32,
        i32p,
    ]
    lib.dot_sph_flat_copy_raw_buffers.restype = c_i32

    # IvfIndex
    lib.dot_sph_ivf_create.argtypes = [c_i32, c_i32, c_u32, c_u32, c_u32, c_u32, vpp]
    lib.dot_sph_ivf_create.restype = c_i32
    lib.dot_sph_ivf_destroy.argtypes = [vp]
    lib.dot_sph_ivf_destroy.restype = None
    lib.dot_sph_ivf_set_custom_signs.argtypes = [vp, f32p, f32p]
    lib.dot_sph_ivf_set_custom_signs.restype = c_i32
    lib.dot_sph_ivf_set_auto_train_threshold.argtypes = [vp, c_i32]
    lib.dot_sph_ivf_set_auto_train_threshold.restype = c_i32
    lib.dot_sph_ivf_train.argtypes = [vp, f32p, c_i32, c_i32, c_i32]
    lib.dot_sph_ivf_train.restype = c_i32
    lib.dot_sph_ivf_add.argtypes = [vp, f32p, i64p, c_i32, c_i32]
    lib.dot_sph_ivf_add.restype = c_i32
    lib.dot_sph_ivf_flush.argtypes = [vp, c_i32]
    lib.dot_sph_ivf_flush.restype = c_i32
    lib.dot_sph_ivf_remove_ids.argtypes = [vp, i64p, c_i32, i32p]
    lib.dot_sph_ivf_remove_ids.restype = c_i32
    lib.dot_sph_ivf_search.argtypes = [vp, f32p, c_i32, c_i32, c_i32, c_i32, c_i32, u64p, c_sz, c_i32, i64p, f32p]
    lib.dot_sph_ivf_search.restype = c_i32
    lib.dot_sph_ivf_save.argtypes = [vp, ctypes.c_char_p]
    lib.dot_sph_ivf_save.restype = c_i32
    lib.dot_sph_ivf_load.argtypes = [ctypes.c_char_p, vpp]
    lib.dot_sph_ivf_load.restype = c_i32
    lib.dot_sph_ivf_view_mmap.argtypes = [ctypes.c_char_p, c_i32, vpp]
    lib.dot_sph_ivf_view_mmap.restype = c_i32
    lib.dot_sph_ivf_ntotal.argtypes = [vp]
    lib.dot_sph_ivf_ntotal.restype = c_i32
    lib.dot_sph_ivf_nlist.argtypes = [vp]
    lib.dot_sph_ivf_nlist.restype = c_i32
    lib.dot_sph_ivf_is_trained.argtypes = [vp]
    lib.dot_sph_ivf_is_trained.restype = c_i32
    lib.dot_sph_ivf_raw_dim.argtypes = [vp]
    lib.dot_sph_ivf_raw_dim.restype = c_i32
    lib.dot_sph_ivf_eff_dim.argtypes = [vp]
    lib.dot_sph_ivf_eff_dim.restype = c_i32
    lib.dot_sph_ivf_flags.argtypes = [vp]
    lib.dot_sph_ivf_flags.restype = c_u32
    lib.dot_sph_ivf_seed.argtypes = [vp]
    lib.dot_sph_ivf_seed.restype = c_u32
    lib.dot_sph_ivf_sign_mode.argtypes = [vp]
    lib.dot_sph_ivf_sign_mode.restype = c_u32
    lib.dot_sph_ivf_ram_bytes.argtypes = [vp]
    lib.dot_sph_ivf_ram_bytes.restype = c_u64
    lib.dot_sph_ivf_is_readonly.argtypes = [vp]
    lib.dot_sph_ivf_is_readonly.restype = c_i32
    lib.dot_sph_ivf_has_ext_ids.argtypes = [vp]
    lib.dot_sph_ivf_has_ext_ids.restype = c_i32

    # HnswIndex
    lib.dot_sph_hnsw_create.argtypes = [c_i32, c_i32, c_i32, c_u32, c_u32, c_u32, c_u32, vpp]
    lib.dot_sph_hnsw_create.restype = c_i32
    lib.dot_sph_hnsw_destroy.argtypes = [vp]
    lib.dot_sph_hnsw_destroy.restype = None
    lib.dot_sph_hnsw_set_custom_signs.argtypes = [vp, f32p, f32p]
    lib.dot_sph_hnsw_set_custom_signs.restype = c_i32
    lib.dot_sph_hnsw_add.argtypes = [vp, f32p, i64p, c_i32, c_i32]
    lib.dot_sph_hnsw_add.restype = c_i32
    lib.dot_sph_hnsw_remove_ids.argtypes = [vp, i64p, c_i32, i32p]
    lib.dot_sph_hnsw_remove_ids.restype = c_i32
    lib.dot_sph_hnsw_search.argtypes = [vp, f32p, c_i32, c_i32, c_i32, c_i32, u64p, c_sz, c_i32, i64p, f32p]
    lib.dot_sph_hnsw_search.restype = c_i32
    lib.dot_sph_hnsw_save.argtypes = [vp, ctypes.c_char_p]
    lib.dot_sph_hnsw_save.restype = c_i32
    lib.dot_sph_hnsw_load.argtypes = [ctypes.c_char_p, vpp]
    lib.dot_sph_hnsw_load.restype = c_i32
    lib.dot_sph_hnsw_view_mmap.argtypes = [ctypes.c_char_p, c_i32, vpp]
    lib.dot_sph_hnsw_view_mmap.restype = c_i32
    lib.dot_sph_hnsw_ntotal.argtypes = [vp]
    lib.dot_sph_hnsw_ntotal.restype = c_i32
    lib.dot_sph_hnsw_raw_dim.argtypes = [vp]
    lib.dot_sph_hnsw_raw_dim.restype = c_i32
    lib.dot_sph_hnsw_eff_dim.argtypes = [vp]
    lib.dot_sph_hnsw_eff_dim.restype = c_i32
    lib.dot_sph_hnsw_m.argtypes = [vp]
    lib.dot_sph_hnsw_m.restype = c_i32
    lib.dot_sph_hnsw_ef_construction.argtypes = [vp]
    lib.dot_sph_hnsw_ef_construction.restype = c_i32
    lib.dot_sph_hnsw_flags.argtypes = [vp]
    lib.dot_sph_hnsw_flags.restype = c_u32
    lib.dot_sph_hnsw_seed.argtypes = [vp]
    lib.dot_sph_hnsw_seed.restype = c_u32
    lib.dot_sph_hnsw_sign_mode.argtypes = [vp]
    lib.dot_sph_hnsw_sign_mode.restype = c_u32
    lib.dot_sph_hnsw_ram_bytes.argtypes = [vp]
    lib.dot_sph_hnsw_ram_bytes.restype = c_u64
    lib.dot_sph_hnsw_is_readonly.argtypes = [vp]
    lib.dot_sph_hnsw_is_readonly.restype = c_i32
    lib.dot_sph_hnsw_has_ext_ids.argtypes = [vp]
    lib.dot_sph_hnsw_has_ext_ids.restype = c_i32
    lib.dot_sph_hnsw_reachable_layer0.argtypes = [vp]
    lib.dot_sph_hnsw_reachable_layer0.restype = c_i32

    # --- Legacy v2.1/v2.2/v2.3 compatibility bindings ---
    lib.sph_vecdb_backend_name.argtypes = []
    lib.sph_vecdb_backend_name.restype = ctypes.c_char_p
    lib.sph_fwht_batch_f32.argtypes = [f32p, c_i32, c_i32, c_i32]
    lib.sph_fwht_batch_f32.restype = None
    lib.fp32_search_neon.argtypes = [f32p, c_i32, c_i32, f32p, c_i32, c_i32, i32p, f32p]
    lib.fp32_search_neon.restype = None

    return lib


_LIB = _load_neon_lib()


def _check_status(rc: int, op: str = "dot_sph") -> None:
    if rc == DOT_SPH_OK:
        return
    raw_err = _LIB.dot_sph_last_error()
    detail = raw_err.decode("utf-8", errors="replace") if raw_err else f"status={rc}"
    if rc in (DOT_SPH_ERR_CHECKSUM, DOT_SPH_ERR_CORRUPT):
        raise ValueError(f"{op} failed ({rc}): {detail}")
    if rc == DOT_SPH_ERR_OUT_OF_MEM:
        raise MemoryError(f"{op} failed ({rc}): {detail}")
    if rc == DOT_SPH_ERR_IO:
        raise IOError(f"{op} failed ({rc}): {detail}")
    if rc == DOT_SPH_ERR_READ_ONLY:
        raise PermissionError(f"{op} failed ({rc}): {detail}")
    raise ValueError(f"{op} failed ({rc}): {detail}")


def _validate_matrix(vectors: np.ndarray, dim: int, allow_empty: bool = True) -> np.ndarray:
    X = np.ascontiguousarray(vectors, dtype=np.float32)
    if X.ndim == 1:
        X = X[None, :]
    if X.ndim != 2 or X.shape[1] != dim:
        raise ValueError(f"Expected 2D float32 array of shape (N, {dim}), got {X.shape}")
    if not allow_empty and X.shape[0] == 0:
        raise ValueError("Expected non-empty vector array")
    if X.shape[0] > 0 and not np.all(np.isfinite(X)):
        raise ValueError("Input vectors contain NaN or Inf")
    return X


def _validate_single_query(query: np.ndarray, dim: int) -> np.ndarray:
    q = np.ascontiguousarray(query, dtype=np.float32)
    if q.ndim == 2:
        if q.shape[0] != 1:
            raise ValueError(
                f"search() expects a single 1D query of shape ({dim},) or (1, {dim}), got {q.shape}; "
                "use search_batch() for multiple queries."
            )
        q = q[0]
    if q.ndim != 1 or q.shape[0] != dim:
        raise ValueError(f"Expected 1D query of shape ({dim},), got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("Query contains NaN or Inf")
    return q


_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def _fsync_parent_dir(path: Path) -> None:
    if os.name != "posix":
        return
    parent = str(path.parent) if str(path.parent) else "."
    dflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        dfd = os.open(parent, dflags)
    except OSError as exc:
        if exc.errno in (
            errno.EACCES,
            errno.ENOENT,
            errno.ENOTDIR,
            getattr(errno, "ENOSYS", -1),
            getattr(errno, "EOPNOTSUPP", -1),
        ):
            return
        raise
    try:
        os.fsync(dfd)
    except OSError as exc:
        if exc.errno not in (
            errno.EINVAL,
            errno.EROFS,
            errno.EBADF,
            getattr(errno, "EOPNOTSUPP", -1),
        ):
            raise
    finally:
        os.close(dfd)


def _write_text_atomic(path: Path, text: str) -> None:
    oflags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    tmp: Optional[Path] = None
    fd = -1
    for _ in range(32):
        cand = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(str(cand), oflags, 0o600)
            tmp = cand
            break
        except OSError as exc:
            if exc.errno in (errno.EEXIST, getattr(errno, "ELOOP", -1)):
                continue
            raise
    if tmp is None or fd < 0:
        raise OSError(f"Failed to create exclusive temporary file in {path.parent}")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = -1
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_parent_dir(path)
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _coerce_strict_int64_1d(
    ids: Iterable[int] | np.ndarray,
    expected_len: Optional[int] = None,
    name: str = "ids",
) -> np.ndarray:
    """Strictly validate 1D integer IDs BEFORE casting to int64 (rejects bool, float, complex, and int64 overflow)."""
    if isinstance(ids, np.ndarray):
        raw = ids
        if raw.ndim != 1:
            if expected_len is None and raw.size == 0:
                return np.empty(0, dtype=np.int64)
            raise ValueError(f"{name} must be a 1D integer array, got shape {raw.shape}")
        if raw.dtype == np.bool_:
            raise TypeError(f"{name} must be integer dtype, not bool")
        if np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.complexfloating):
            raise TypeError(f"{name} must be integer dtype, not {raw.dtype}")
        if raw.dtype == np.uint64:
            if raw.size > 0 and int(raw.max()) > _INT64_MAX:
                raise OverflowError(f"{name} contains uint64 value > int64 max ({_INT64_MAX})")
            arr = np.ascontiguousarray(raw.astype(np.int64))
        elif np.issubdtype(raw.dtype, np.integer):
            arr = np.ascontiguousarray(raw.astype(np.int64))
        else:
            return _coerce_strict_int64_1d(raw.tolist(), expected_len=expected_len, name=name)
    else:
        items = list(ids)
        out = np.empty(len(items), dtype=np.int64)
        for i, v in enumerate(items):
            if isinstance(v, (bool, np.bool_)):
                raise TypeError(f"{name}[{i}] must be int, not bool")
            if isinstance(v, (float, np.floating, complex, np.complexfloating)):
                raise TypeError(f"{name}[{i}] must be int, not {type(v).__name__}")
            if not isinstance(v, (int, np.integer)):
                raise TypeError(f"{name}[{i}] must be int, got {type(v).__name__}")
            iv = int(v)
            if iv < _INT64_MIN or iv > _INT64_MAX:
                raise OverflowError(f"{name}[{i}]={iv} is out of signed int64 range [{_INT64_MIN}, {_INT64_MAX}]")
            out[i] = iv
        arr = out

    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"{name} length {arr.shape} must match vector count ({expected_len},)")
    return arr


def _validate_ext_ids(ids: Optional[Iterable[int] | np.ndarray], n_vecs: int) -> Optional[np.ndarray]:
    if ids is None:
        return None
    return _coerce_strict_int64_1d(ids, expected_len=n_vecs, name="ids")


class _OwnedReadOnlyArray(np.ndarray):
    """Read-only zero-copy NumPy view that pins the owning C++ index handle against GC Use-After-Free."""

    _owner: Any

    def __array_finalize__(self, obj: Any) -> None:
        if obj is None:
            return
        self._owner = getattr(obj, "_owner", None)


def _wrap_raw_buffer_view(arr: Optional[np.ndarray], owner: Any, zero_copy: bool) -> Optional[np.ndarray]:
    if arr is None:
        return None
    if not zero_copy:
        snap = arr.copy()
        snap.setflags(write=False)
        return snap
    view = arr.view(_OwnedReadOnlyArray)
    view._owner = owner
    view.setflags(write=False)
    return view


def _pack_allow_bitset(allow_mask: Optional[np.ndarray | Iterable[int]], ntotal: int) -> Optional[np.ndarray]:
    """
    Convert an allow filter into a C++ little-endian `uint64` bitset:
      - `bool` 1D array of shape `(ntotal,)`: True entries mark allowed 0-based internal positions.
      - `uint64` 1D array of exact shape `(ceil(ntotal/64),)`: pre-packed 64-bit bitset words.
      - `int32` / `int64` / sequence of integers: list of allowed 0-based internal indices
        (pass `int64`, NOT `uint64`, when providing a list of indices).
    """
    if allow_mask is None or ntotal <= 0:
        return None
    arr = np.asarray(allow_mask)
    n_words = (ntotal + 63) // 64
    if arr.dtype == np.uint64:
        if arr.ndim != 1 or arr.shape[0] != n_words:
            raise ValueError(
                f"Packed uint64 allow_mask must have exact shape ({n_words},) for ntotal={ntotal}, got {arr.shape}"
            )
        return np.ascontiguousarray(arr, dtype=np.uint64)
    if arr.dtype == np.bool_:
        if arr.ndim != 1 or arr.shape[0] != ntotal:
            raise ValueError(f"Boolean allow_mask must have shape ({ntotal},), got {arr.shape}")
        pad_len = n_words * 64
        if pad_len > ntotal:
            padded = np.zeros(pad_len, dtype=np.uint8)
            padded[:ntotal] = arr
        else:
            padded = arr.view(np.uint8)
        packed_u8 = np.packbits(padded, bitorder="little")
        return np.ascontiguousarray(packed_u8.view("<u8").astype(np.uint64, copy=False))
    # Treat as list/array of allowed internal 0-based indices
    if arr.size > 0 and (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating)):
        raise TypeError(f"allow_mask indices must be integer or bool, got {arr.dtype}")
    idx = np.asarray(arr, dtype=np.int64).ravel()
    words = np.zeros(n_words, dtype=np.uint64)
    valid = idx[(idx >= 0) & (idx < ntotal)].astype(np.uint64)
    if valid.size > 0:
        np.bitwise_or.at(words, valid >> np.uint64(6), np.uint64(1) << (valid & np.uint64(63)))
    return words


def _format_output_ids(ids64: np.ndarray, has_custom_ids: bool) -> np.ndarray:
    if has_custom_ids:
        return ids64
    return ids64.astype(np.int32)


def paley2_transform_fast_cpp(
    X: np.ndarray,
    blocks: Optional[Tuple[Tuple[int, int], ...]] = None,
    use_sign_flip: bool = True,
    seed: int = 20261204,
    n_threads: int = 8,
) -> np.ndarray:
    """Fast C++17 Radix-4 FWHT + Paley-II H_m transform (kept compatible with paley_core NumPy signs)."""
    orig_shape = X.shape
    D = orig_shape[-1]
    if blocks is None:
        blocks = decompose_paley2(D)
    Y = np.array(X, dtype=np.float32, copy=True, order="C").reshape(-1, D)
    N = Y.shape[0]
    if N == 0:
        return Y.reshape(orig_shape)
    if use_sign_flip:
        Y *= get_sign_flip(D, seed=seed)

    f32p = ctypes.POINTER(ctypes.c_float)
    if len(blocks) == 1:
        m, p = blocks[0]
        _LIB.sph_fwht_batch_f32(Y.ctypes.data_as(f32p), N * m, p, int(n_threads))
        if m > 1:
            Hm = build_paley2_matrix(m)
            Y[:] = np.matmul(Hm, Y.reshape(N, m, p)).reshape(N, D)
    else:
        off = 0
        for m, p in blocks:
            blen = m * p
            sub = np.ascontiguousarray(Y[:, off : off + blen])
            _LIB.sph_fwht_batch_f32(sub.ctypes.data_as(f32p), N * m, p, int(n_threads))
            if m > 1:
                Hm = build_paley2_matrix(m)
                sub = np.matmul(Hm, sub.reshape(N, m, p)).reshape(N, blen)
            Y[:, off : off + blen] = sub
            off += blen
        len1 = blocks[0][0] * blocks[0][1]
        len2 = blocks[1][0] * blocks[1][1]
        _apply_seam_butterfly_inplace(Y, len1, len2, seed if use_sign_flip else None, inverse=False)
    return Y.reshape(orig_shape)


class _PreparedQueryBuffer:
    """
    Zero-allocation single-query buffer for VIBE / ann-benchmarks / low-latency runners.
    Stages raw `float32` query once and executes 100% of Paley-II rotation + SIMD search
    inside C++17 in a single C99 ABI call (`< 2.5 us` transform overhead!).
    """

    def __init__(self, raw_dim: int, top_k: int = 10) -> None:
        self.dim = int(raw_dim)
        self.q_raw = np.zeros(self.dim, dtype=np.float32)
        self.q_raw_ptr = self.q_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        self.k_cap = 0
        self.k_eff = 0
        self.has_custom_ids = False
        self.out_ids64 = np.empty(0, dtype=np.int64)
        self.out_idx = np.empty(0, dtype=np.int32)
        self.out_sc = np.empty(0, dtype=np.float32)
        self.out_ids64_ptr = self.out_ids64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        self.out_sc_ptr = self.out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.ensure_top_k(max(1, int(top_k)))

    def ids_view(self, k: Optional[int] = None) -> np.ndarray:
        kk = self.k_eff if k is None else int(k)
        return self.out_ids64[:kk] if self.has_custom_ids else self.out_idx[:kk]

    def ensure_top_k(self, k: int) -> None:
        kk = max(1, int(k))
        if kk > self.k_cap:
            self.k_cap = kk
            self.out_ids64 = np.empty(kk, dtype=np.int64)
            self.out_idx = np.empty(kk, dtype=np.int32)
            self.out_sc = np.empty(kk, dtype=np.float32)
            self.out_ids64_ptr = self.out_ids64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            self.out_sc_ptr = self.out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.k_eff = kk

    def stage_raw(self, vec: np.ndarray, raw_dim: Optional[int] = None) -> None:
        q = np.asarray(vec, dtype=np.float32)
        if q.ndim == 2 and q.shape[0] == 1:
            q = q[0]
        if q.ndim != 1:
            raise ValueError(f"Expected 1D query, got {q.shape}")
        rdim = self.dim if raw_dim is None else int(raw_dim)
        if q.shape[0] == self.dim:
            np.copyto(self.q_raw, q)
        elif rdim < self.dim and q.shape[0] == rdim:
            self.q_raw[:rdim] = q
            self.q_raw[rdim:] = 0.0
        elif q.shape[0] > self.dim and rdim == self.dim:
            # Caller pre-padded to eff_dim while index natively holds raw_dim
            self.q_raw[:] = q[: self.dim]
        else:
            raise ValueError(f"Expected 1D query of length {self.dim}, got {q.shape}")


class SphericalIndex:
    """
    Dataset-Free Spherical Paley-II 4-Bit Flat & 1b->4b->E8/FP16 Cascade Index (`SVDB3FLT`).
    Supports any positive dimension (`auto_align_32`), 64-bit IDs, `remove_ids`, `allow_mask`,
    `2v x 4q` batch Micro-GEMM, and zero-copy `mmap=True` loading.
    """

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        use_sign_flip: bool = True,
        seed: int = 20261204,
        build_1bit: bool = False,
        use_apl: bool = False,
        exact_int8_lsq: bool = True,
        build_e8_residual: bool = False,
        build_fp16_rerank: bool = False,
    ) -> None:
        self._handle: Optional[ctypes.c_void_p] = None
        self._destroy_fn = _LIB.dot_sph_flat_destroy
        if metric not in ("cosine", "mips"):
            raise ValueError(f"Unsupported metric={metric!r}; expected 'cosine' or 'mips'")
        self.dim = int(dim)
        if self.dim <= 0 or self.dim > MAX_SUPPORTED_DIM:
            raise ValueError(f"dim must be in [1, {MAX_SUPPORTED_DIM}], got {self.dim}")
        self.metric = metric
        self.use_sign_flip = bool(use_sign_flip)
        self.seed = int(seed)
        self.build_1bit = bool(build_1bit)
        self.use_apl = bool(use_apl)
        self.exact_int8_lsq = bool(exact_int8_lsq)
        self.build_e8_residual = bool(build_e8_residual)
        self.build_fp16_rerank = bool(build_fp16_rerank)
        self._has_custom_ids = False
        self._meta: list[Any] = []

        flags = (
            (DOT_SPH_FLAG_USE_APL if self.use_apl else 0)
            | (DOT_SPH_FLAG_HAS_1BIT if self.build_1bit else 0)
            | (DOT_SPH_FLAG_HAS_E8 if self.build_e8_residual else 0)
            | (DOT_SPH_FLAG_HAS_FP16 if self.build_fp16_rerank else 0)
            | (DOT_SPH_FLAG_MIPS if self.metric == "mips" else 0)
        )
        m_code = DOT_SPH_METRIC_MIPS if self.metric == "mips" else DOT_SPH_METRIC_COSINE
        s_code = DOT_SPH_SIGN_SPLITMIX64 if self.use_sign_flip else DOT_SPH_SIGN_NONE

        h = ctypes.c_void_p()
        rc = _LIB.dot_sph_flat_create(
            self.dim, m_code, flags, ctypes.c_uint32(self.seed & 0xFFFFFFFF), s_code, ctypes.byref(h)
        )
        _check_status(rc, "dot_sph_flat_create")
        self._handle = h
        self.eff_dim = int(_LIB.dot_sph_flat_eff_dim(h))
        self.blocks = decompose_paley2(self.eff_dim)
        self.m_core, self.p_pow2 = factorize_paley2(self.eff_dim)

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        destroy = getattr(self, "_destroy_fn", None)
        if h and destroy is not None:
            destroy(h)
            self._handle = None

    @property
    def ntotal(self) -> int:
        return int(_LIB.dot_sph_flat_ntotal(self._handle)) if self._handle else 0

    @property
    def is_readonly(self) -> bool:
        return bool(_LIB.dot_sph_flat_is_readonly(self._handle)) if self._handle else False

    @property
    def ram_bytes(self) -> int:
        """Logical size in bytes of active index payload buffers (excludes vector capacity slack & OS RSS overhead)."""
        return int(_LIB.dot_sph_flat_ram_bytes(self._handle)) if self._handle else 0

    @property
    def payload_bytes(self) -> int:
        """Alias for `ram_bytes` (logical payload size of active index buffers)."""
        return self.ram_bytes

    @property
    def ram_bytes_4bit(self) -> int:
        n = self.ntotal
        if n <= 0:
            return 0
        return n * (self.eff_dim // 2 + 2 + (2 if self.use_apl else 0))

    @property
    def ram_bytes_1bit(self) -> int:
        n = self.ntotal
        if n <= 0 or not self.build_1bit:
            return 0
        return n * (self.eff_dim // 8 + 2)

    def _raw_views(self):
        if not self._handle:
            return None, None, None, None, None
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u16p = ctypes.POINTER(ctypes.c_uint16)

        if self.is_readonly:
            # Immutable mmap view: addresses & ntotal cannot change; zero-copy read-only views pinned to self.
            n = self.ntotal
            if n <= 0:
                return None, None, None, None, None
            p4, a4, b4, p1, a1 = u8p(), u16p(), u16p(), u8p(), u16p()
            _check_status(
                _LIB.dot_sph_flat_raw_buffers(
                    self._handle, ctypes.byref(p4), ctypes.byref(a4), ctypes.byref(b4), ctypes.byref(p1), ctypes.byref(a1)
                ),
                "dot_sph_flat_raw_buffers",
            )
            v_p4 = _wrap_raw_buffer_view(np.ctypeslib.as_array(p4, shape=(n, self.eff_dim // 2)) if bool(p4) else None, self, True)
            v_a4 = _wrap_raw_buffer_view(np.ctypeslib.as_array(a4, shape=(n,)).view(np.float16) if bool(a4) else None, self, True)
            v_b4 = _wrap_raw_buffer_view(np.ctypeslib.as_array(b4, shape=(n,)).view(np.float16) if bool(b4) else None, self, True)
            v_p1 = _wrap_raw_buffer_view(np.ctypeslib.as_array(p1, shape=(n, self.eff_dim // 8)) if bool(p1) else None, self, True)
            v_a1 = _wrap_raw_buffer_view(np.ctypeslib.as_array(a1, shape=(n,)).view(np.float16) if bool(a1) else None, self, True)
            return v_p4, v_a4, v_b4, v_p1, v_a1

        # Mutable RAM index: copy atomically inside C++ ReadLock so concurrent add() can never cause UAF.
        half = self.eff_dim // 2
        nb1 = self.eff_dim // 8
        actual_n = ctypes.c_int32(0)
        cap = self.ntotal
        for _ in range(32):
            if cap <= 0:
                rc = _LIB.dot_sph_flat_copy_raw_buffers(
                    self._handle, u8p(), u16p(), u16p(), u8p(), u16p(), 0, ctypes.byref(actual_n)
                )
                if rc == DOT_SPH_OK and actual_n.value == 0:
                    return None, None, None, None, None
                cap = int(actual_n.value) + max(int(actual_n.value) // 4, 64)
                continue

            arr_p4 = np.empty((cap, half), dtype=np.uint8)
            arr_a4 = np.empty(cap, dtype=np.uint16)
            arr_b4 = np.empty(cap, dtype=np.uint16) if self.use_apl else None
            arr_p1 = np.empty((cap, nb1), dtype=np.uint8) if self.build_1bit else None
            arr_a1 = np.empty(cap, dtype=np.uint16) if self.build_1bit else None

            rc = _LIB.dot_sph_flat_copy_raw_buffers(
                self._handle,
                arr_p4.ctypes.data_as(u8p),
                arr_a4.ctypes.data_as(u16p),
                arr_b4.ctypes.data_as(u16p) if arr_b4 is not None else u16p(),
                arr_p1.ctypes.data_as(u8p) if arr_p1 is not None else u8p(),
                arr_a1.ctypes.data_as(u16p) if arr_a1 is not None else u16p(),
                cap,
                ctypes.byref(actual_n),
            )
            n = int(actual_n.value)
            if rc == DOT_SPH_OK:
                if n <= 0:
                    return None, None, None, None, None
                v_p4 = arr_p4[:n].copy() if n < cap else arr_p4
                v_a4 = (arr_a4[:n].copy() if n < cap else arr_a4).view(np.float16)
                v_b4 = (arr_b4[:n].copy() if n < cap else arr_b4).view(np.float16) if arr_b4 is not None else None
                v_p1 = (arr_p1[:n].copy() if n < cap else arr_p1) if arr_p1 is not None else None
                v_a1 = (arr_a1[:n].copy() if n < cap else arr_a1).view(np.float16) if arr_a1 is not None else None
                for v in (v_p4, v_a4, v_b4, v_p1, v_a1):
                    if v is not None:
                        v.setflags(write=False)
                return v_p4, v_a4, v_b4, v_p1, v_a1
            if n > cap:
                cap = n + max(n // 4, 64)
                continue
            _check_status(rc, "dot_sph_flat_copy_raw_buffers")
        raise RuntimeError("dot_sph_flat_copy_raw_buffers failed to stabilize under concurrent writes")

    @property
    def packed4(self) -> Optional[np.ndarray]:
        return self._raw_views()[0]

    @property
    def alpha4(self) -> Optional[np.ndarray]:
        return self._raw_views()[1]

    @property
    def beta_apl(self) -> Optional[np.ndarray]:
        return self._raw_views()[2]

    @property
    def packed1(self) -> Optional[np.ndarray]:
        return self._raw_views()[3]

    @property
    def alpha1(self) -> Optional[np.ndarray]:
        return self._raw_views()[4]

    def add(
        self,
        vectors: np.ndarray,
        metadata: Optional[List[Any]] = None,
        chunk_size: int = 32768,
        n_threads: int = 8,
        ids: Optional[Iterable[int] | np.ndarray] = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        X = _validate_matrix(vectors, self.dim, allow_empty=True)
        if X.shape[0] == 0:
            return
        if metadata is not None and len(metadata) != X.shape[0]:
            raise ValueError(f"metadata length {len(metadata)} != vectors count {X.shape[0]}")
        id_arr = _validate_ext_ids(ids, X.shape[0])

        f32p = ctypes.POINTER(ctypes.c_float)
        i64p = ctypes.POINTER(ctypes.c_int64)
        committed = 0
        for i0 in range(0, X.shape[0], chunk_size):
            Xc = np.ascontiguousarray(X[i0 : i0 + chunk_size], dtype=np.float32)
            ic = np.ascontiguousarray(id_arr[i0 : i0 + chunk_size]) if id_arr is not None else None
            rc = _LIB.dot_sph_flat_add(
                self._handle,
                Xc.ctypes.data_as(f32p),
                ic.ctypes.data_as(i64p) if ic is not None else i64p(),
                Xc.shape[0],
                int(n_threads),
            )
            try:
                _check_status(rc, "dot_sph_flat_add")
            except Exception as exc:
                exc.inserted_count = committed  # type: ignore[attr-defined]
                raise
            if id_arr is not None:
                self._has_custom_ids = True
            if metadata is not None:
                self._meta.extend(metadata[i0 : i0 + Xc.shape[0]])
            committed += Xc.shape[0]

    def remove_ids(self, ids: Iterable[int] | np.ndarray) -> int:
        arr = _coerce_strict_int64_1d(ids, expected_len=None, name="ids")
        if arr.size == 0:
            return 0
        removed = ctypes.c_int32(0)
        rc = _LIB.dot_sph_flat_remove_ids(
            self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), arr.size, ctypes.byref(removed)
        )
        _check_status(rc, "dot_sph_flat_remove_ids")
        return int(removed.value)

    def search(
        self,
        query: np.ndarray,
        top_k: int = 10,
        n_threads: int = 8,
        rerank_k: int = 0,
        allow_mask: Optional[np.ndarray | Iterable[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        q1 = _validate_single_query(query, self.dim)
        N = self.ntotal
        if N == 0:
            return _format_output_ids(np.empty(0, dtype=np.int64), self._has_custom_ids), np.empty(0, dtype=np.float32)
        k = min(int(top_k), N)
        bits = _pack_allow_bitset(allow_mask, N)
        out_ids = np.empty(k, dtype=np.int64)
        out_sc = np.empty(k, dtype=np.float32)
        rc = _LIB.dot_sph_flat_search(
            self._handle,
            q1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
            k,
            0,
            int(rerank_k),
            bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if bits is not None else ctypes.POINTER(ctypes.c_uint64)(),
            bits.size if bits is not None else 0,
            int(n_threads),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        _check_status(rc, "dot_sph_flat_search")
        valid = np.isfinite(out_sc)
        if not np.all(valid):
            out_ids = out_ids[valid]
            out_sc = out_sc[valid]
        return _format_output_ids(out_ids, self._has_custom_ids), out_sc

    def search_batch(
        self,
        queries: np.ndarray,
        top_k: int = 10,
        n_threads: int = 8,
        rerank_k: int = 0,
        allow_mask: Optional[np.ndarray | Iterable[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        Q = _validate_matrix(queries, self.dim, allow_empty=True)
        B = Q.shape[0]
        N = self.ntotal
        if N == 0 or B == 0:
            return _format_output_ids(np.empty((B, 0), dtype=np.int64), self._has_custom_ids), np.empty((B, 0), dtype=np.float32)
        k = min(int(top_k), N)
        bits = _pack_allow_bitset(allow_mask, N)
        out_ids = np.empty((B, k), dtype=np.int64)
        out_sc = np.empty((B, k), dtype=np.float32)
        rc = _LIB.dot_sph_flat_search(
            self._handle,
            Q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            B,
            k,
            0,
            int(rerank_k),
            bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if bits is not None else ctypes.POINTER(ctypes.c_uint64)(),
            bits.size if bits is not None else 0,
            int(n_threads),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        _check_status(rc, "dot_sph_flat_search_batch")
        return _format_output_ids(out_ids, self._has_custom_ids), out_sc

    def search_1bit(
        self,
        query: np.ndarray,
        top_k: int = 100,
        n_threads: int = 8,
        allow_mask: Optional[np.ndarray | Iterable[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        if not self.build_1bit:
            raise ValueError("Index was built with build_1bit=False")
        q1 = _validate_single_query(query, self.dim)
        N = self.ntotal
        if N == 0:
            return _format_output_ids(np.empty(0, dtype=np.int64), self._has_custom_ids), np.empty(0, dtype=np.float32)
        k = min(int(top_k), N)
        bits = _pack_allow_bitset(allow_mask, N)
        out_ids = np.empty(k, dtype=np.int64)
        out_sc = np.empty(k, dtype=np.float32)
        rc = _LIB.dot_sph_flat_search_1bit(
            self._handle,
            q1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k,
            bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if bits is not None else ctypes.POINTER(ctypes.c_uint64)(),
            bits.size if bits is not None else 0,
            int(n_threads),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        _check_status(rc, "dot_sph_flat_search_1bit")
        valid = np.isfinite(out_sc)
        if not np.all(valid):
            out_ids, out_sc = out_ids[valid], out_sc[valid]
        return _format_output_ids(out_ids, self._has_custom_ids), out_sc

    def search_cascade(
        self,
        query: np.ndarray,
        shortlist_m: int = 1000,
        top_k: int = 10,
        n_threads: int = 8,
        rerank_k: int = 0,
        allow_mask: Optional[np.ndarray | Iterable[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0 or shortlist_m <= 0:
            raise ValueError(f"top_k ({top_k}) and shortlist_m ({shortlist_m}) must be > 0")
        if not self.build_1bit:
            raise ValueError("Index was built with build_1bit=False")
        q1 = _validate_single_query(query, self.dim)
        N = self.ntotal
        if N == 0:
            return _format_output_ids(np.empty(0, dtype=np.int64), self._has_custom_ids), np.empty(0, dtype=np.float32)
        k = min(int(top_k), N)
        bits = _pack_allow_bitset(allow_mask, N)
        out_ids = np.empty(k, dtype=np.int64)
        out_sc = np.empty(k, dtype=np.float32)
        rc = _LIB.dot_sph_flat_search(
            self._handle,
            q1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
            k,
            int(shortlist_m),
            int(rerank_k),
            bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if bits is not None else ctypes.POINTER(ctypes.c_uint64)(),
            bits.size if bits is not None else 0,
            int(n_threads),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        _check_status(rc, "dot_sph_flat_search_cascade")
        valid = np.isfinite(out_sc)
        if not np.all(valid):
            out_ids, out_sc = out_ids[valid], out_sc[valid]
        return _format_output_ids(out_ids, self._has_custom_ids), out_sc

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        rc = _LIB.dot_sph_flat_save(self._handle, str(p / "flat_index.svdbflt").encode("utf-8"))
        _check_status(rc, "dot_sph_flat_save")
        gen_id = uuid.uuid4().hex
        meta = {
            "format": "DOT_SPHERICAL_FLAT_SVDB3",
            "schema_version": 3,
            "generation_id": gen_id,
            "version": __version__,
            "dim": self.dim,
            "eff_dim": self.eff_dim,
            "metric": self.metric,
            "use_sign_flip": self.use_sign_flip,
            "seed": self.seed,
            "ntotal": self.ntotal,
            "build_1bit": self.build_1bit,
            "use_apl": self.use_apl,
            "build_e8_residual": self.build_e8_residual,
            "build_fp16_rerank": self.build_fp16_rerank,
            "has_custom_ids": self._has_custom_ids,
        }
        if self._meta:
            _write_text_atomic(p / "metadata.json", json.dumps(self._meta, ensure_ascii=False))
        elif (p / "metadata.json").exists():
            (p / "metadata.json").unlink(missing_ok=True)
        _write_text_atomic(p / "manifest.json", json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | Path, mmap: bool = False, verify_crc: bool = True) -> "SphericalIndex":
        p = Path(path)
        bin_file = p / "flat_index.svdbflt"
        meta = json.loads((p / "manifest.json").read_text(encoding="utf-8")) if (p / "manifest.json").exists() else {}
        h = ctypes.c_void_p()
        if mmap:
            rc = _LIB.dot_sph_flat_view_mmap(str(bin_file).encode("utf-8"), 1 if verify_crc else 0, ctypes.byref(h))
        else:
            rc = _LIB.dot_sph_flat_load(str(bin_file).encode("utf-8"), ctypes.byref(h))
        _check_status(rc, "SphericalIndex.load")

        obj = cls.__new__(cls)
        obj._destroy_fn = _LIB.dot_sph_flat_destroy
        obj._handle = h
        obj.dim = int(_LIB.dot_sph_flat_raw_dim(h))
        obj.eff_dim = int(_LIB.dot_sph_flat_eff_dim(h))
        fl = int(_LIB.dot_sph_flat_flags(h))
        obj.metric = "mips" if (fl & DOT_SPH_FLAG_MIPS) else "cosine"
        obj.blocks = decompose_paley2(obj.eff_dim)
        obj.m_core, obj.p_pow2 = factorize_paley2(obj.eff_dim)
        obj.use_apl = bool(fl & DOT_SPH_FLAG_USE_APL)
        obj.build_1bit = bool(fl & DOT_SPH_FLAG_HAS_1BIT)
        obj.build_e8_residual = bool(fl & DOT_SPH_FLAG_HAS_E8)
        obj.build_fp16_rerank = bool(fl & DOT_SPH_FLAG_HAS_FP16)
        obj.use_sign_flip = int(_LIB.dot_sph_flat_sign_mode(h)) != DOT_SPH_SIGN_NONE
        obj.seed = int(_LIB.dot_sph_flat_seed(h))
        obj.exact_int8_lsq = True
        obj._has_custom_ids = bool(meta.get("has_custom_ids", False)) or bool(_LIB.dot_sph_flat_has_ext_ids(h))
        loaded_meta = json.loads((p / "metadata.json").read_text(encoding="utf-8")) if (p / "metadata.json").exists() else []
        if loaded_meta and len(loaded_meta) != obj.ntotal:
            raise ValueError(f"metadata.json length ({len(loaded_meta)}) != index ntotal ({obj.ntotal})")
        obj._meta = loaded_meta
        return obj


class SphericalIVFIndex:
    """
    Pure C++17 Multi-Probe Spherical IVF Index (`SVDB3IVF`):
      - Per-cluster `Local-APL` (`local_apl=True`, Theorem 3(a)(ii) Unbiased Scale + 0-byte E8 cancel)
      - Dual-Mode Search Planner: Query-Major `dot4x_64` for `1q` + `List-Major 2v x 4q Micro-GEMM` for `batch`
      - Streaming Auto-Train Buffer (`auto_train_threshold`), 64-bit IDs, tombstones, filters & `mmap=True`!
    """

    def __init__(
        self,
        dim: int,
        nlist: int = 512,
        metric: str = "cosine",
        use_apl: bool = True,
        local_apl: bool = True,
        build_1bit: bool = False,
        build_e8_residual: bool = False,
        build_fp16_rerank: bool = False,
        use_sign_flip: bool = True,
        seed: int = 20261204,
        auto_train_threshold: int = 0,
    ) -> None:
        self._handle: Optional[ctypes.c_void_p] = None
        self._destroy_fn = _LIB.dot_sph_ivf_destroy
        if metric not in ("cosine", "mips"):
            raise ValueError(f"Unsupported metric={metric!r}")
        self.dim = int(dim)
        if self.dim <= 0 or self.dim > MAX_SUPPORTED_DIM:
            raise ValueError(f"dim must be in [1, {MAX_SUPPORTED_DIM}], got {self.dim}")
        req_nlist = max(1, int(nlist))
        self.metric = metric
        self.use_apl = bool(use_apl)
        self.local_apl = bool(use_apl and local_apl)
        self.build_1bit = bool(build_1bit)
        self.build_e8_residual = bool(build_e8_residual)
        self.build_fp16_rerank = bool(build_fp16_rerank)
        self.use_sign_flip = bool(use_sign_flip)
        self.seed = int(seed)
        self.auto_train_threshold = int(auto_train_threshold)
        self._has_custom_ids = False

        flags = (
            (DOT_SPH_FLAG_USE_APL if self.use_apl else 0)
            | (DOT_SPH_FLAG_HAS_1BIT if self.build_1bit else 0)
            | (DOT_SPH_FLAG_HAS_E8 if self.build_e8_residual else 0)
            | (DOT_SPH_FLAG_HAS_FP16 if self.build_fp16_rerank else 0)
            | (DOT_SPH_FLAG_MIPS if self.metric == "mips" else 0)
            | (DOT_SPH_FLAG_LOCAL_APL if self.local_apl else 0)
        )
        m_code = DOT_SPH_METRIC_MIPS if self.metric == "mips" else DOT_SPH_METRIC_COSINE
        s_code = DOT_SPH_SIGN_SPLITMIX64 if self.use_sign_flip else DOT_SPH_SIGN_NONE

        h = ctypes.c_void_p()
        rc = _LIB.dot_sph_ivf_create(
            self.dim, req_nlist, m_code, flags, ctypes.c_uint32(self.seed & 0xFFFFFFFF), s_code, ctypes.byref(h)
        )
        _check_status(rc, "dot_sph_ivf_create")
        self._handle = h
        self.eff_dim = int(_LIB.dot_sph_ivf_eff_dim(h))
        self.blocks = decompose_paley2(self.eff_dim)
        if self.auto_train_threshold > 0:
            _check_status(
                _LIB.dot_sph_ivf_set_auto_train_threshold(self._handle, self.auto_train_threshold),
                "dot_sph_ivf_set_auto_train_threshold",
            )

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        destroy = getattr(self, "_destroy_fn", None)
        if h and destroy is not None:
            destroy(h)
            self._handle = None

    @property
    def ntotal(self) -> int:
        return int(_LIB.dot_sph_ivf_ntotal(self._handle)) if self._handle else 0

    @property
    def nlist(self) -> int:
        return int(_LIB.dot_sph_ivf_nlist(self._handle)) if self._handle else 0

    @property
    def is_trained(self) -> bool:
        return bool(_LIB.dot_sph_ivf_is_trained(self._handle)) if self._handle else False

    @property
    def is_readonly(self) -> bool:
        return bool(_LIB.dot_sph_ivf_is_readonly(self._handle)) if self._handle else False

    @property
    def ram_bytes(self) -> int:
        """Logical size in bytes of active index payload buffers (excludes vector capacity slack & OS RSS overhead)."""
        return int(_LIB.dot_sph_ivf_ram_bytes(self._handle)) if self._handle else 0

    @property
    def payload_bytes(self) -> int:
        """Alias for `ram_bytes` (logical payload size of active index buffers)."""
        return self.ram_bytes

    def train(self, vectors: np.ndarray, max_train: int = 65536, n_iters: int = 12, n_threads: int = 8) -> None:
        if max_train <= 0 or n_iters <= 0:
            raise ValueError(f"max_train ({max_train}) and n_iters ({n_iters}) must be > 0")
        X = _validate_matrix(vectors, self.dim, allow_empty=False)
        if X.shape[0] > max_train:
            rng = np.random.default_rng(self.seed)
            X = np.ascontiguousarray(X[rng.choice(X.shape[0], size=max_train, replace=False)], dtype=np.float32)
        rc = _LIB.dot_sph_ivf_train(
            self._handle,
            X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            X.shape[0],
            int(n_iters),
            int(n_threads),
        )
        _check_status(rc, "dot_sph_ivf_train")

    def flush(self, n_threads: int = 8) -> None:
        rc = _LIB.dot_sph_ivf_flush(self._handle, int(n_threads))
        _check_status(rc, "dot_sph_ivf_flush")

    def add(
        self,
        vectors: np.ndarray,
        chunk_size: int = 32768,
        n_threads: int = 8,
        ids: Optional[Iterable[int] | np.ndarray] = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        X = _validate_matrix(vectors, self.dim, allow_empty=True)
        if X.shape[0] == 0:
            return
        id_arr = _validate_ext_ids(ids, X.shape[0])

        if not self.is_trained and self.auto_train_threshold <= 0:
            self.train(X, n_threads=n_threads)

        f32p = ctypes.POINTER(ctypes.c_float)
        i64p = ctypes.POINTER(ctypes.c_int64)
        committed = 0
        for i0 in range(0, X.shape[0], chunk_size):
            Xc = np.ascontiguousarray(X[i0 : i0 + chunk_size], dtype=np.float32)
            ic = np.ascontiguousarray(id_arr[i0 : i0 + chunk_size]) if id_arr is not None else None
            rc = _LIB.dot_sph_ivf_add(
                self._handle,
                Xc.ctypes.data_as(f32p),
                ic.ctypes.data_as(i64p) if ic is not None else i64p(),
                Xc.shape[0],
                int(n_threads),
            )
            try:
                _check_status(rc, "dot_sph_ivf_add")
            except Exception as exc:
                exc.inserted_count = committed  # type: ignore[attr-defined]
                raise
            if id_arr is not None:
                self._has_custom_ids = True
            committed += Xc.shape[0]

    def remove_ids(self, ids: Iterable[int] | np.ndarray) -> int:
        arr = _coerce_strict_int64_1d(ids, expected_len=None, name="ids")
        if arr.size == 0:
            return 0
        removed = ctypes.c_int32(0)
        rc = _LIB.dot_sph_ivf_remove_ids(
            self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), arr.size, ctypes.byref(removed)
        )
        _check_status(rc, "dot_sph_ivf_remove_ids")
        return int(removed.value)

    def search(
        self,
        query: np.ndarray,
        top_k: int = 10,
        nprobe: int = 24,
        prefilter_1bit_m: int = 0,
        rerank_k: int = 0,
        n_threads: int = 8,
        allow_mask: Optional[np.ndarray | Iterable[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        q1 = _validate_single_query(query, self.dim)
        if not self.is_trained:
            self.flush(n_threads=n_threads)
        N = self.ntotal
        if N == 0:
            return _format_output_ids(np.empty(0, dtype=np.int64), self._has_custom_ids), np.empty(0, dtype=np.float32)
        k = min(int(top_k), N)
        bits = _pack_allow_bitset(allow_mask, N)
        out_ids = np.empty(k, dtype=np.int64)
        out_sc = np.empty(k, dtype=np.float32)
        rc = _LIB.dot_sph_ivf_search(
            self._handle,
            q1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
            k,
            int(nprobe),
            int(prefilter_1bit_m),
            int(rerank_k),
            bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if bits is not None else ctypes.POINTER(ctypes.c_uint64)(),
            bits.size if bits is not None else 0,
            int(n_threads),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        _check_status(rc, "dot_sph_ivf_search")
        valid = np.isfinite(out_sc)
        if not np.all(valid):
            out_ids, out_sc = out_ids[valid], out_sc[valid]
        return _format_output_ids(out_ids, self._has_custom_ids), out_sc

    def new_prepared_buffer(self, top_k: int = 10) -> _PreparedQueryBuffer:
        return _PreparedQueryBuffer(self.dim, top_k=top_k)

    def run_prepared_query(
        self,
        buf: _PreparedQueryBuffer,
        top_k: int = 10,
        nprobe: int = 24,
        prefilter_1bit_m: int = 0,
        rerank_k: int = 0,
        n_threads: int = 1,
    ) -> int:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        if not np.all(np.isfinite(buf.q_raw)):
            raise ValueError("Query contains NaN or Inf")
        if not self.is_trained:
            self.flush(n_threads=n_threads)
        N = self.ntotal
        if N == 0:
            return 0
        k = min(int(top_k), N)
        buf.ensure_top_k(k)
        rc = _LIB.dot_sph_ivf_search(
            self._handle,
            buf.q_raw_ptr,
            1,
            k,
            int(nprobe),
            int(prefilter_1bit_m),
            int(rerank_k),
            ctypes.POINTER(ctypes.c_uint64)(),
            0,
            int(n_threads),
            buf.out_ids64_ptr,
            buf.out_sc_ptr,
        )
        _check_status(rc, "dot_sph_ivf_search_prepared")
        k_valid = int(np.count_nonzero(np.isfinite(buf.out_sc[:k])))
        buf.k_eff = k_valid
        buf.has_custom_ids = self._has_custom_ids
        if not self._has_custom_ids:
            buf.out_idx[:k_valid] = buf.out_ids64[:k_valid]
        else:
            i32_min, i32_max = np.iinfo(np.int32).min, np.iinfo(np.int32).max
            sub = buf.out_ids64[:k_valid]
            if np.all((sub >= i32_min) & (sub <= i32_max)):
                buf.out_idx[:k_valid] = sub
            else:
                buf.out_idx[:k_valid] = -1
        return k_valid

    def search_batch(
        self,
        queries: np.ndarray,
        top_k: int = 10,
        nprobe: int = 24,
        prefilter_1bit_m: int = 0,
        rerank_k: int = 0,
        n_threads: int = 8,
        allow_mask: Optional[np.ndarray | Iterable[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        Q = _validate_matrix(queries, self.dim, allow_empty=True)
        B = Q.shape[0]
        if not self.is_trained:
            self.flush(n_threads=n_threads)
        N = self.ntotal
        if N == 0 or B == 0:
            return _format_output_ids(np.empty((B, 0), dtype=np.int64), self._has_custom_ids), np.empty((B, 0), dtype=np.float32)
        k = min(int(top_k), N)
        bits = _pack_allow_bitset(allow_mask, N)
        out_ids = np.empty((B, k), dtype=np.int64)
        out_sc = np.empty((B, k), dtype=np.float32)
        rc = _LIB.dot_sph_ivf_search(
            self._handle,
            Q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            B,
            k,
            int(nprobe),
            int(prefilter_1bit_m),
            int(rerank_k),
            bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if bits is not None else ctypes.POINTER(ctypes.c_uint64)(),
            bits.size if bits is not None else 0,
            int(n_threads),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        _check_status(rc, "dot_sph_ivf_search_batch")
        return _format_output_ids(out_ids, self._has_custom_ids), out_sc

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        bin_path = str(p / "ivf_index.svdbivf").encode("utf-8")
        rc = _LIB.dot_sph_ivf_save(self._handle, bin_path)
        _check_status(rc, "dot_sph_ivf_save")
        meta = {
            "format": "DOT_SPHERICAL_IVF_SVDB3",
            "schema_version": 3,
            "generation_id": uuid.uuid4().hex,
            "version": __version__,
            "dim": self.dim,
            "eff_dim": self.eff_dim,
            "nlist": self.nlist,
            "metric": self.metric,
            "use_apl": self.use_apl,
            "local_apl": self.local_apl,
            "build_1bit": self.build_1bit,
            "build_e8_residual": self.build_e8_residual,
            "build_fp16_rerank": self.build_fp16_rerank,
            "use_sign_flip": self.use_sign_flip,
            "seed": self.seed,
            "is_trained": self.is_trained,
            "ntotal": self.ntotal,
            "has_custom_ids": self._has_custom_ids,
        }
        _write_text_atomic(p / "manifest.json", json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | Path, mmap: bool = False, verify_crc: bool = True) -> "SphericalIVFIndex":
        p = Path(path)
        bin_file = p / "ivf_index.svdbivf"
        meta = json.loads((p / "manifest.json").read_text(encoding="utf-8")) if (p / "manifest.json").exists() else {}
        h = ctypes.c_void_p()
        if mmap:
            rc = _LIB.dot_sph_ivf_view_mmap(str(bin_file).encode("utf-8"), 1 if verify_crc else 0, ctypes.byref(h))
        else:
            rc = _LIB.dot_sph_ivf_load(str(bin_file).encode("utf-8"), ctypes.byref(h))
        _check_status(rc, "SphericalIVFIndex.load")

        obj = cls.__new__(cls)
        obj._destroy_fn = _LIB.dot_sph_ivf_destroy
        obj._handle = h
        obj.dim = int(_LIB.dot_sph_ivf_raw_dim(h))
        obj.eff_dim = int(_LIB.dot_sph_ivf_eff_dim(h))
        fl = int(_LIB.dot_sph_ivf_flags(h))
        obj.metric = "mips" if (fl & DOT_SPH_FLAG_MIPS) else "cosine"
        obj.blocks = decompose_paley2(obj.eff_dim)
        obj.use_apl = bool(fl & DOT_SPH_FLAG_USE_APL)
        obj.local_apl = bool(fl & DOT_SPH_FLAG_LOCAL_APL)
        obj.build_1bit = bool(fl & DOT_SPH_FLAG_HAS_1BIT)
        obj.build_e8_residual = bool(fl & DOT_SPH_FLAG_HAS_E8)
        obj.build_fp16_rerank = bool(fl & DOT_SPH_FLAG_HAS_FP16)
        obj.use_sign_flip = int(_LIB.dot_sph_ivf_sign_mode(h)) != DOT_SPH_SIGN_NONE
        obj.seed = int(_LIB.dot_sph_ivf_seed(h))
        obj.auto_train_threshold = 0
        obj._has_custom_ids = bool(meta.get("has_custom_ids", False)) or bool(_LIB.dot_sph_ivf_has_ext_ids(h))
        return obj


class SphericalHNSWIndex:
    """
    Pure C++17 Zero-Unpack 4-Bit HNSW Proximity Graph (`SVDB3HNS`):
      - 0 FP32 vectors in RAM during construction or search (Patent Claim 9)
      - Provable 100% Strong Directed Layer-0 Connectivity (`Proposition 2(b)(i)+(ii)`)
      - Bridge-Node Filter Traversal (`allow_mask`) + `<2%` Selectivity SIMD Fallback
      - Thread-safe (`std::shared_mutex`), 64-bit IDs, tombstones, and `mmap=True`!
    """

    def __init__(
        self,
        dim: int,
        M: int = 12,
        ef_construction: int = 96,
        metric: str = "cosine",
        use_apl: bool = True,
        build_e8_residual: bool = False,
        build_fp16_rerank: bool = False,
        use_sign_flip: bool = True,
        seed: int = 20261204,
    ) -> None:
        self._handle: Optional[ctypes.c_void_p] = None
        self._destroy_fn = _LIB.dot_sph_hnsw_destroy
        if metric not in ("cosine", "mips"):
            raise ValueError(f"Unsupported metric={metric!r}")
        self.dim = int(dim)
        if self.dim <= 0 or self.dim > MAX_SUPPORTED_DIM:
            raise ValueError(f"dim must be in [1, {MAX_SUPPORTED_DIM}], got {self.dim}")
        self.M = max(4, min(64, int(M)))
        self.ef_construction = max(16, int(ef_construction))
        self.metric = metric
        self.use_apl = bool(use_apl)
        self.build_e8_residual = bool(build_e8_residual)
        self.build_fp16_rerank = bool(build_fp16_rerank)
        self.use_sign_flip = bool(use_sign_flip)
        self.seed = int(seed)
        self._has_custom_ids = False

        flags = (
            (DOT_SPH_FLAG_USE_APL if self.use_apl else 0)
            | (DOT_SPH_FLAG_HAS_E8 if self.build_e8_residual else 0)
            | (DOT_SPH_FLAG_HAS_FP16 if self.build_fp16_rerank else 0)
            | (DOT_SPH_FLAG_MIPS if self.metric == "mips" else 0)
        )
        m_code = DOT_SPH_METRIC_MIPS if self.metric == "mips" else DOT_SPH_METRIC_COSINE
        s_code = DOT_SPH_SIGN_SPLITMIX64 if self.use_sign_flip else DOT_SPH_SIGN_NONE

        h = ctypes.c_void_p()
        rc = _LIB.dot_sph_hnsw_create(
            self.dim,
            self.M,
            self.ef_construction,
            m_code,
            flags,
            ctypes.c_uint32(self.seed & 0xFFFFFFFF),
            s_code,
            ctypes.byref(h),
        )
        _check_status(rc, "dot_sph_hnsw_create")
        self._handle = h
        self.eff_dim = int(_LIB.dot_sph_hnsw_eff_dim(h))
        self.blocks = decompose_paley2(self.eff_dim)

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        destroy = getattr(self, "_destroy_fn", None)
        if h and destroy is not None:
            destroy(h)
            self._handle = None

    @property
    def ntotal(self) -> int:
        return int(_LIB.dot_sph_hnsw_ntotal(self._handle)) if self._handle else 0

    @property
    def is_readonly(self) -> bool:
        return bool(_LIB.dot_sph_hnsw_is_readonly(self._handle)) if self._handle else False

    @property
    def ram_bytes(self) -> int:
        """Logical size in bytes of active index payload buffers (excludes vector capacity slack & OS RSS overhead)."""
        return int(_LIB.dot_sph_hnsw_ram_bytes(self._handle)) if self._handle else 0

    @property
    def payload_bytes(self) -> int:
        """Alias for `ram_bytes` (logical payload size of active index buffers)."""
        return self.ram_bytes

    @property
    def reachable_layer0(self) -> int:
        return int(_LIB.dot_sph_hnsw_reachable_layer0(self._handle)) if self._handle else 0

    def add(
        self,
        vectors: np.ndarray,
        chunk_size: int = 100000,
        n_threads: int = 8,
        ids: Optional[Iterable[int] | np.ndarray] = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        X = _validate_matrix(vectors, self.dim, allow_empty=True)
        if X.shape[0] == 0:
            return
        id_arr = _validate_ext_ids(ids, X.shape[0])

        f32p = ctypes.POINTER(ctypes.c_float)
        i64p = ctypes.POINTER(ctypes.c_int64)
        committed = 0
        for i0 in range(0, X.shape[0], chunk_size):
            Xc = np.ascontiguousarray(X[i0 : i0 + chunk_size], dtype=np.float32)
            ic = np.ascontiguousarray(id_arr[i0 : i0 + chunk_size]) if id_arr is not None else None
            rc = _LIB.dot_sph_hnsw_add(
                self._handle,
                Xc.ctypes.data_as(f32p),
                ic.ctypes.data_as(i64p) if ic is not None else i64p(),
                Xc.shape[0],
                int(n_threads),
            )
            try:
                _check_status(rc, "dot_sph_hnsw_add")
            except Exception as exc:
                exc.inserted_count = committed  # type: ignore[attr-defined]
                raise
            if id_arr is not None:
                self._has_custom_ids = True
            committed += Xc.shape[0]

    def remove_ids(self, ids: Iterable[int] | np.ndarray) -> int:
        arr = _coerce_strict_int64_1d(ids, expected_len=None, name="ids")
        if arr.size == 0:
            return 0
        removed = ctypes.c_int32(0)
        rc = _LIB.dot_sph_hnsw_remove_ids(
            self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), arr.size, ctypes.byref(removed)
        )
        _check_status(rc, "dot_sph_hnsw_remove_ids")
        return int(removed.value)

    def search(
        self,
        query: np.ndarray,
        top_k: int = 10,
        ef_search: int = 64,
        rerank_k: int = 0,
        allow_mask: Optional[np.ndarray | Iterable[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        q1 = _validate_single_query(query, self.dim)
        N = self.ntotal
        if N == 0:
            return _format_output_ids(np.empty(0, dtype=np.int64), self._has_custom_ids), np.empty(0, dtype=np.float32)
        k = min(int(top_k), N)
        bits = _pack_allow_bitset(allow_mask, N)
        out_ids = np.empty(k, dtype=np.int64)
        out_sc = np.empty(k, dtype=np.float32)
        rc = _LIB.dot_sph_hnsw_search(
            self._handle,
            q1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
            k,
            int(ef_search),
            int(rerank_k),
            bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if bits is not None else ctypes.POINTER(ctypes.c_uint64)(),
            bits.size if bits is not None else 0,
            1,
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        _check_status(rc, "dot_sph_hnsw_search")
        valid = np.isfinite(out_sc)
        if not np.all(valid):
            out_ids, out_sc = out_ids[valid], out_sc[valid]
        return _format_output_ids(out_ids, self._has_custom_ids), out_sc

    def new_prepared_buffer(self, top_k: int = 10) -> _PreparedQueryBuffer:
        return _PreparedQueryBuffer(self.dim, top_k=top_k)

    def run_prepared_query(
        self,
        buf: _PreparedQueryBuffer,
        top_k: int = 10,
        ef_search: int = 64,
        rerank_k: int = 0,
    ) -> int:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        if not np.all(np.isfinite(buf.q_raw)):
            raise ValueError("Query contains NaN or Inf")
        N = self.ntotal
        if N == 0:
            return 0
        k = min(int(top_k), N)
        buf.ensure_top_k(k)
        rc = _LIB.dot_sph_hnsw_search(
            self._handle,
            buf.q_raw_ptr,
            1,
            k,
            int(ef_search),
            int(rerank_k),
            ctypes.POINTER(ctypes.c_uint64)(),
            0,
            1,
            buf.out_ids64_ptr,
            buf.out_sc_ptr,
        )
        _check_status(rc, "dot_sph_hnsw_search_prepared")
        k_valid = int(np.count_nonzero(np.isfinite(buf.out_sc[:k])))
        buf.k_eff = k_valid
        buf.has_custom_ids = self._has_custom_ids
        if not self._has_custom_ids:
            buf.out_idx[:k_valid] = buf.out_ids64[:k_valid]
        else:
            i32_min, i32_max = np.iinfo(np.int32).min, np.iinfo(np.int32).max
            sub = buf.out_ids64[:k_valid]
            if np.all((sub >= i32_min) & (sub <= i32_max)):
                buf.out_idx[:k_valid] = sub
            else:
                buf.out_idx[:k_valid] = -1
        return k_valid

    def search_batch(
        self,
        queries: np.ndarray,
        top_k: int = 10,
        ef_search: int = 64,
        rerank_k: int = 0,
        n_threads: int = 8,
        allow_mask: Optional[np.ndarray | Iterable[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        Q = _validate_matrix(queries, self.dim, allow_empty=True)
        B = Q.shape[0]
        N = self.ntotal
        if N == 0 or B == 0:
            return _format_output_ids(np.empty((B, 0), dtype=np.int64), self._has_custom_ids), np.empty((B, 0), dtype=np.float32)
        k = min(int(top_k), N)
        bits = _pack_allow_bitset(allow_mask, N)
        out_ids = np.empty((B, k), dtype=np.int64)
        out_sc = np.empty((B, k), dtype=np.float32)
        rc = _LIB.dot_sph_hnsw_search(
            self._handle,
            Q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            B,
            k,
            int(ef_search),
            int(rerank_k),
            bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if bits is not None else ctypes.POINTER(ctypes.c_uint64)(),
            bits.size if bits is not None else 0,
            int(n_threads),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        _check_status(rc, "dot_sph_hnsw_search_batch")
        return _format_output_ids(out_ids, self._has_custom_ids), out_sc

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        bin_path = str(p / "hnsw_index.svdbhnsw").encode("utf-8")
        rc = _LIB.dot_sph_hnsw_save(self._handle, bin_path)
        _check_status(rc, "dot_sph_hnsw_save")
        meta = {
            "format": "DOT_SPHERICAL_HNSW_SVDB3",
            "schema_version": 3,
            "generation_id": uuid.uuid4().hex,
            "version": __version__,
            "dim": self.dim,
            "eff_dim": self.eff_dim,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "metric": self.metric,
            "use_apl": self.use_apl,
            "build_e8_residual": self.build_e8_residual,
            "build_fp16_rerank": self.build_fp16_rerank,
            "use_sign_flip": self.use_sign_flip,
            "seed": self.seed,
            "ntotal": self.ntotal,
            "has_custom_ids": self._has_custom_ids,
        }
        _write_text_atomic(p / "manifest.json", json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | Path, mmap: bool = False, verify_crc: bool = True) -> "SphericalHNSWIndex":
        p = Path(path)
        bin_file = p / "hnsw_index.svdbhnsw"
        meta = json.loads((p / "manifest.json").read_text(encoding="utf-8")) if (p / "manifest.json").exists() else {}
        h = ctypes.c_void_p()
        if mmap:
            rc = _LIB.dot_sph_hnsw_view_mmap(str(bin_file).encode("utf-8"), 1 if verify_crc else 0, ctypes.byref(h))
        else:
            rc = _LIB.dot_sph_hnsw_load(str(bin_file).encode("utf-8"), ctypes.byref(h))
        _check_status(rc, "SphericalHNSWIndex.load")

        obj = cls.__new__(cls)
        obj._destroy_fn = _LIB.dot_sph_hnsw_destroy
        obj._handle = h
        obj.dim = int(_LIB.dot_sph_hnsw_raw_dim(h))
        obj.eff_dim = int(_LIB.dot_sph_hnsw_eff_dim(h))
        obj.M = int(_LIB.dot_sph_hnsw_m(h))
        obj.ef_construction = int(_LIB.dot_sph_hnsw_ef_construction(h))
        fl = int(_LIB.dot_sph_hnsw_flags(h))
        obj.metric = "mips" if (fl & DOT_SPH_FLAG_MIPS) else "cosine"
        obj.blocks = decompose_paley2(obj.eff_dim)
        obj.use_apl = bool(fl & DOT_SPH_FLAG_USE_APL)
        obj.build_e8_residual = bool(fl & DOT_SPH_FLAG_HAS_E8)
        obj.build_fp16_rerank = bool(fl & DOT_SPH_FLAG_HAS_FP16)
        obj.use_sign_flip = int(_LIB.dot_sph_hnsw_sign_mode(h)) != DOT_SPH_SIGN_NONE
        obj.seed = int(_LIB.dot_sph_hnsw_seed(h))
        obj._has_custom_ids = bool(meta.get("has_custom_ids", False)) or bool(_LIB.dot_sph_hnsw_has_ext_ids(h))
        return obj


def fp32_search_neon(db: np.ndarray, q: np.ndarray, top_k: int = 10, n_threads: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")
    db_c = np.ascontiguousarray(db, dtype=np.float32)
    q_c = np.ascontiguousarray(q, dtype=np.float32)
    if db_c.ndim != 2 or q_c.ndim not in (1, 2) or q_c.size != db_c.shape[1]:
        raise ValueError(f"Incompatible shapes: db={db_c.shape}, q={q_c.shape}")
    if not np.all(np.isfinite(db_c)) or not np.all(np.isfinite(q_c)):
        raise ValueError("Input db or query contains NaN or Inf")
    N, D = db_c.shape
    if N == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    k = min(int(top_k), N)
    out_idx = np.empty(k, dtype=np.int32)
    out_sc = np.empty(k, dtype=np.float32)
    _LIB.fp32_search_neon(
        db_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        N,
        D,
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        k,
        int(n_threads),
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out_idx, out_sc
