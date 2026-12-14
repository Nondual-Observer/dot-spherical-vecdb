#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
spherical_index.py (v3.0: Flat, Cascade, IVF-Paley4 & HNSW-Paley4 C++17 Engines)
================================================================================
Zero-Training Non-Power-of-Two Paley Type-II Spherical Vector Database Engine:
  - SphericalIndex      : Brute-force 4-bit Zero-Unpack + 1-bit -> 4-bit Cascade + Zero-byte MIPS
  - SphericalIVFIndex   : Pure C++17 Multi-Probe IVF over 4-bit Paley-II + APL Cone +
                          1-bit intra-list prefilter + optional E8-240 / FP16 rerank
  - SphericalHNSWIndex  : Pure C++17 Zero-Unpack HNSW Graph built & searched directly
                          on packed 4-bit Paley-II codes (0 FP32 RAM!) + optional E8-240 / FP16 rerank

License: Non-Commercial Research License (see LICENSE).
No patent license is granted for commercial use.
================================================================================
"""
from __future__ import annotations

import ctypes
import json
import math
import sys as _sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

from paley_core import (
    LLOYD_4BIT_I8_F32,
    LLOYD_MAX_4BIT,
    _apply_seam_butterfly_inplace,
    build_paley2_matrix,
    decompose_paley2,
    factorize_paley2,
    get_sign_flip,
)

LIB_EXT = "dylib" if _sys.platform == "darwin" else ("dll" if _sys.platform == "win32" else "so")
LIB_PATH = Path(__file__).parent / f"libsph_vecdb_neon.{LIB_EXT}"


def _load_neon_lib() -> ctypes.CDLL:
    if not LIB_PATH.exists():
        raise FileNotFoundError(
            f"Compiled NEON library not found at {LIB_PATH}. Run `make` in the repository root first."
        )
    lib = ctypes.CDLL(str(LIB_PATH))

    u8p = ctypes.POINTER(ctypes.c_uint8)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    vp = ctypes.c_void_p

    lib.sph_fwht_batch_f32.argtypes = [f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.sph_fwht_batch_f32.restype = None

    lib.sph4_pack_codes.argtypes = [u8p, u8p, ctypes.c_int32, ctypes.c_int32]
    lib.sph4_pack_codes.restype = None

    lib.sph4_search_neon.argtypes = [
        u8p, u16p, ctypes.c_int32, ctypes.c_int32,
        f32p, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
    ]
    lib.sph4_search_neon.restype = None

    lib.sph4_search_apl_neon.argtypes = [
        u8p, u16p, u16p, ctypes.c_float, ctypes.c_float,
        ctypes.c_int32, ctypes.c_int32,
        f32p, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
    ]
    lib.sph4_search_apl_neon.restype = None

    lib.sph4_search_batch_neon.argtypes = [
        u8p, u16p, ctypes.c_int32, ctypes.c_int32,
        f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
    ]
    lib.sph4_search_batch_neon.restype = None

    lib.sph4_rerank_candidates_neon.argtypes = [
        u8p, u16p, ctypes.c_int32, f32p, i32p,
        ctypes.c_int32, ctypes.c_int32, i32p, f32p,
    ]
    lib.sph4_rerank_candidates_neon.restype = None

    lib.sph4_rerank_candidates_safe_neon.argtypes = [
        u8p, u16p, ctypes.c_int32, ctypes.c_int32, f32p, i32p,
        ctypes.c_int32, ctypes.c_int32, i32p, f32p,
    ]
    lib.sph4_rerank_candidates_safe_neon.restype = None

    if hasattr(lib, "sph4_rerank_candidates_apl_neon"):
        lib.sph4_rerank_candidates_apl_neon.argtypes = [
            u8p, u16p, u16p, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, f32p, i32p,
            ctypes.c_int32, ctypes.c_int32, i32p, f32p,
        ]
        lib.sph4_rerank_candidates_apl_neon.restype = None

    lib.sph1_shortlist_neon.argtypes = [
        u8p, u16p, ctypes.c_int32, ctypes.c_int32,
        u8p, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
    ]
    lib.sph1_shortlist_neon.restype = None

    if hasattr(lib, "sph1_shortlist_apl_neon"):
        lib.sph1_shortlist_apl_neon.argtypes = [
            u8p, u16p, u16p, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32,
            u8p, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
        ]
        lib.sph1_shortlist_apl_neon.restype = None

    lib.sph1_to_sph4_cascade_neon.argtypes = [
        u8p, u16p, u8p, u16p, ctypes.c_int32, ctypes.c_int32,
        u8p, f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
    ]
    lib.sph1_to_sph4_cascade_neon.restype = None

    if hasattr(lib, "sph1_to_sph4_cascade_apl_neon"):
        lib.sph1_to_sph4_cascade_apl_neon.argtypes = [
            u8p, u16p, u8p, u16p, u16p, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32,
            u8p, f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
        ]
        lib.sph1_to_sph4_cascade_apl_neon.restype = None

    lib.fp32_search_neon.argtypes = [
        f32p, ctypes.c_int32, ctypes.c_int32,
        f32p, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
    ]
    lib.fp32_search_neon.restype = None

    # Phase 2 C++17 Encoder + IVF + HNSW bindings
    if hasattr(lib, "sph_f32_to_fp16_batch"):
        lib.sph_f32_to_fp16_batch.argtypes = [f32p, u16p, ctypes.c_int64, ctypes.c_int32]
        lib.sph_f32_to_fp16_batch.restype = None

        lib.sph4_quantize_rotated_batch.argtypes = [
            f32p, f32p, f32p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, u8p, u16p, f32p, u8p, u16p,
        ]
        lib.sph4_quantize_rotated_batch.restype = None

        lib.sph_e8_encode_residuals.argtypes = [
            f32p, u8p, f32p, f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, u8p, u16p,
        ]
        lib.sph_e8_encode_residuals.restype = None

        lib.sph_ivf_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32]
        lib.sph_ivf_create.restype = vp
        lib.sph_ivf_destroy.argtypes = [vp]
        lib.sph_ivf_destroy.restype = None
        lib.sph_ivf_ntotal.argtypes = [vp]
        lib.sph_ivf_ntotal.restype = ctypes.c_int32
        if hasattr(lib, "sph_ivf_nlist"):
            lib.sph_ivf_nlist.argtypes = [vp]
            lib.sph_ivf_nlist.restype = ctypes.c_int32
        lib.sph_ivf_ram_bytes.argtypes = [vp]
        lib.sph_ivf_ram_bytes.restype = ctypes.c_uint64
        lib.sph_ivf_train.argtypes = [vp, f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32]
        lib.sph_ivf_train.restype = None
        lib.sph_ivf_add_batch.argtypes = [
            vp, f32p, u8p, u16p, u16p, u8p, u16p, u8p, u16p, u16p, ctypes.c_int32, ctypes.c_int32,
        ]
        lib.sph_ivf_add_batch.restype = None
        lib.sph_ivf_search.argtypes = [
            vp, f32p, u8p, f32p, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
        ]
        lib.sph_ivf_search.restype = None
        lib.sph_ivf_search_batch.argtypes = [
            vp, f32p, u8p, f32p, f32p, f32p, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
        ]
        lib.sph_ivf_search_batch.restype = None
        lib.sph_ivf_save.argtypes = [vp, ctypes.c_char_p]
        lib.sph_ivf_save.restype = ctypes.c_int32
        lib.sph_ivf_load.argtypes = [ctypes.c_char_p, i32p]
        lib.sph_ivf_load.restype = vp

        lib.sph_hnsw_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32]
        lib.sph_hnsw_create.restype = vp
        lib.sph_hnsw_destroy.argtypes = [vp]
        lib.sph_hnsw_destroy.restype = None
        lib.sph_hnsw_ntotal.argtypes = [vp]
        lib.sph_hnsw_ntotal.restype = ctypes.c_int32
        lib.sph_hnsw_ram_bytes.argtypes = [vp]
        lib.sph_hnsw_ram_bytes.restype = ctypes.c_uint64
        lib.sph_hnsw_add_batch.argtypes = [
            vp, u8p, u16p, u16p, u8p, u16p, u16p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32,
        ]
        lib.sph_hnsw_add_batch.restype = None
        lib.sph_hnsw_search.argtypes = [
            vp, f32p, f32p, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
        ]
        lib.sph_hnsw_search.restype = None
        lib.sph_hnsw_search_batch.argtypes = [
            vp, f32p, f32p, f32p, f32p, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
        ]
        lib.sph_hnsw_search_batch.restype = None
        lib.sph_hnsw_save.argtypes = [vp, ctypes.c_char_p]
        lib.sph_hnsw_save.restype = ctypes.c_int32
        lib.sph_hnsw_load.argtypes = [ctypes.c_char_p, i32p]
        lib.sph_hnsw_load.restype = vp

    return lib


_LIB = _load_neon_lib()


def paley2_transform_fast_cpp(
    X: np.ndarray,
    blocks: Tuple[Tuple[int, int], ...],
    use_sign_flip: bool = True,
    seed: int = 20261204,
    n_threads: int = 8,
) -> np.ndarray:
    """Fast native C++17 Radix-4 FWHT + Paley-II H_m transform (zero padding)."""
    orig_shape = X.shape
    D = orig_shape[-1]
    Y = np.array(X, dtype=np.float32, copy=True, order="C").reshape(-1, D)
    N = Y.shape[0]
    if N == 0:
        return Y.reshape(orig_shape)
    if use_sign_flip:
        Y *= get_sign_flip(D, seed=seed)

    if len(blocks) == 1:
        m, p = blocks[0]
        _LIB.sph_fwht_batch_f32(
            Y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            N * m,
            p,
            int(n_threads),
        )
        if m > 1:
            Hm = build_paley2_matrix(m)
            if N == 1:
                V = Y.reshape(m, p)
                Y[0] = (Hm @ V).ravel()
            else:
                V = Y.reshape(N, m, p)
                Y[:] = np.matmul(Hm, V).reshape(N, D)
    else:
        off = 0
        for m, p in blocks:
            blen = m * p
            sub = np.ascontiguousarray(Y[:, off : off + blen])
            _LIB.sph_fwht_batch_f32(
                sub.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                N * m,
                p,
                int(n_threads),
            )
            if m > 1:
                Hm = build_paley2_matrix(m)
                sub = np.matmul(Hm, sub.reshape(N, m, p)).reshape(N, blen)
            Y[:, off : off + blen] = sub
            off += blen
        len1 = blocks[0][0] * blocks[0][1]
        len2 = blocks[1][0] * blocks[1][1]
        _apply_seam_butterfly_inplace(Y, len1, len2, seed if use_sign_flip else 0, inverse=False)

    return Y.reshape(orig_shape)


def _compute_apl_pole(X: np.ndarray, dim: int) -> np.ndarray:
    sample = X[: min(len(X), 16384)]
    sn = sample / np.maximum(np.linalg.norm(sample, axis=1, keepdims=True), 1e-12)
    mu = sn.mean(axis=0, dtype=np.float64).astype(np.float32)
    mn = float(np.linalg.norm(mu))
    if mn > 1e-7:
        return np.ascontiguousarray(mu / mn, dtype=np.float32)
    pole = np.zeros(dim, dtype=np.float32)
    pole[0] = 1.0
    return pole


def _compute_mips_norm_scale(X: np.ndarray) -> float:
    """
    Compute 1 global FP32 scale (0 extra bytes/vector!) so MIPS norms sit cleanly
    inside IEEE-754 FP16 dynamic range [6e-5 .. 65504] even for extreme norm distributions.
    For typical embeddings (max_norm in [0.01, 512]), returns exact 1.0 (no-op).
    """
    sample = X[: min(len(X), 16384)]
    norms = np.linalg.norm(sample, axis=1)
    max_n = float(np.max(norms)) if norms.size > 0 else 0.0
    if max_n > 512.0 or (0.0 < max_n < 1e-2):
        return max_n / 64.0
    return 1.0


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


def _encode_chunk_cpp(
    Xc: np.ndarray,
    blocks: Tuple[Tuple[int, int], ...],
    metric: str,
    use_sign_flip: bool,
    seed: int,
    use_apl: bool,
    mu_pole: Optional[np.ndarray],
    lut4: np.ndarray,
    build_1bit: bool,
    build_e8: bool,
    build_fp16: bool,
    n_threads: int = 8,
    mips_norm_scale: float = 1.0,
):
    """Shared multi-threaded C++17 spherical encoder for Flat, IVF, and HNSW indices."""
    nc, D = Xc.shape
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    zero_mask = (norms.squeeze(1) < 1e-12)
    safe_norms = np.maximum(norms, 1e-12)
    Xn = Xc / safe_norms
    inv_ms = 1.0 / mips_norm_scale if (metric == "mips" and mips_norm_scale != 1.0) else 1.0
    scaled_norms = (norms.squeeze(1) * inv_ms).astype(np.float32)

    beta_u16: Optional[np.ndarray] = None
    if use_apl and mu_pole is not None:
        b_val = np.clip(Xn @ mu_pole, -1.0, 1.0)
        if metric == "mips":
            b_scaled = np.clip(b_val * scaled_norms, -65504.0, 65504.0)
            b_f16 = b_scaled.astype(np.float16)
            safe_sn = np.maximum(scaled_norms, 1e-12)
            bf = np.clip(b_f16.astype(np.float32) / safe_sn, -1.0, 1.0)
        else:
            b_f16 = b_val.astype(np.float16)
            bf = np.clip(b_f16.astype(np.float32), -1.0, 1.0)
        b_f16[zero_mask] = np.float16(0.0)
        U = Xn - bf[:, None] * mu_pole[None, :]
        u_norm = np.linalg.norm(U, axis=1, keepdims=True)
        r_perp = np.sqrt(np.maximum(0.0, 1.0 - bf * bf)).astype(np.float32)
        deg_mask = (u_norm.squeeze(1) < 1e-12) | zero_mask
        Xn = U / np.maximum(u_norm, 1e-12)
        Xn[deg_mask] = 0.0
        r_perp[deg_mask] = 0.0
        beta_u16 = np.ascontiguousarray(b_f16).view(np.uint16)
    else:
        r_perp = np.ones(nc, dtype=np.float32)
        r_perp[zero_mask] = 0.0

    r_eff = (r_perp * scaled_norms).astype(np.float32) if metric == "mips" else r_perp
    r_eff = np.ascontiguousarray(r_eff, dtype=np.float32)

    Y = paley2_transform_fast_cpp(Xn, blocks, use_sign_flip=use_sign_flip, seed=seed, n_threads=n_threads)
    packed4 = np.empty((nc, D // 2), dtype=np.uint8)
    alpha4_u16 = np.empty(nc, dtype=np.uint16)
    alpha_unit = np.empty(nc, dtype=np.float32) if build_e8 else None
    packed1 = np.empty((nc, D // 8), dtype=np.uint8) if build_1bit else None
    alpha1_u16 = np.empty(nc, dtype=np.uint16) if build_1bit else None

    u8p = ctypes.POINTER(ctypes.c_uint8)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    f32p = ctypes.POINTER(ctypes.c_float)

    _LIB.sph4_quantize_rotated_batch(
        Y.ctypes.data_as(f32p),
        r_eff.ctypes.data_as(f32p),
        lut4.ctypes.data_as(f32p),
        nc,
        D,
        1 if build_1bit else 0,
        int(n_threads),
        packed4.ctypes.data_as(u8p),
        alpha4_u16.ctypes.data_as(u16p),
        alpha_unit.ctypes.data_as(f32p) if alpha_unit is not None else f32p(),
        packed1.ctypes.data_as(u8p) if packed1 is not None else u8p(),
        alpha1_u16.ctypes.data_as(u16p) if alpha1_u16 is not None else u16p(),
    )

    e8_codes = None
    e8_alpha_u16 = None
    if build_e8 and alpha_unit is not None:
        e8_codes = np.empty((nc, D // 8), dtype=np.uint8)
        e8_alpha_u16 = np.empty(nc, dtype=np.uint16)
        _LIB.sph_e8_encode_residuals(
            Y.ctypes.data_as(f32p),
            packed4.ctypes.data_as(u8p),
            alpha_unit.ctypes.data_as(f32p),
            r_eff.ctypes.data_as(f32p),
            nc,
            D,
            int(n_threads),
            e8_codes.ctypes.data_as(u8p),
            e8_alpha_u16.ctypes.data_as(u16p),
        )

    raw_fp16_u16 = None
    if build_fp16:
        src_for_rerank = (Xc * inv_ms) if metric == "mips" else (Xc / safe_norms)
        src_c = np.ascontiguousarray(src_for_rerank, dtype=np.float32)
        raw_fp16_u16 = np.empty((nc, D), dtype=np.uint16)
        _LIB.sph_f32_to_fp16_batch(
            src_c.ctypes.data_as(f32p),
            raw_fp16_u16.ctypes.data_as(u16p),
            nc * D,
            int(n_threads),
        )

    return Y, packed4, alpha4_u16, beta_u16, packed1, alpha1_u16, e8_codes, e8_alpha_u16, raw_fp16_u16


class _PreparedQueryBuffer:
    """
    Reusable zero-allocation single-query state for low-latency VIBE / ANN runners.
    Holds pre-cached transform factors (sign-flip, symmetric Paley H_m matrices)
    and contiguous scratch/output buffers; computes 100% of query math in run().
    """

    def __init__(
        self,
        dim: int,
        blocks: Tuple[Tuple[int, int], ...],
        metric: str,
        use_sign_flip: bool,
        seed: int,
        use_apl: bool,
        mu_pole: Optional[np.ndarray],
        top_k: int = 10,
    ) -> None:
        self.dim = int(dim)
        self.blocks = blocks
        self.metric = metric
        self.use_sign_flip = bool(use_sign_flip)
        self.seed = int(seed)
        self.use_apl = bool(use_apl and mu_pole is not None)
        self.mu_pole = np.ascontiguousarray(mu_pole, dtype=np.float32) if mu_pole is not None else None

        self.sign_flip = (
            np.ascontiguousarray(get_sign_flip(self.dim, seed=self.seed), dtype=np.float32)
            if self.use_sign_flip
            else None
        )
        self.block_plans: list[Tuple[int, int, int, Optional[np.ndarray]]] = []
        off = 0
        for m, p in self.blocks:
            blen = m * p
            Hm = np.ascontiguousarray(build_paley2_matrix(m), dtype=np.float32) if m > 1 else None
            self.block_plans.append((off, m, p, Hm))
            off += blen

        self.q_raw = np.empty(self.dim, dtype=np.float32)
        self.q_unit = np.empty(self.dim, dtype=np.float32)
        self.q_work = np.empty(self.dim, dtype=np.float32)
        self.q_rot = np.empty(self.dim, dtype=np.float32)
        self.q_p1 = np.empty(self.dim // 8, dtype=np.uint8)
        self.q_raw_ptr = self.q_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.q_unit_ptr = self.q_unit.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.q_work_ptr = self.q_work.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.q_rot_ptr = self.q_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.q_p1_ptr = self.q_p1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        self.sub_bufs = (
            [np.empty(m * p, dtype=np.float32) for _, m, p, _ in self.block_plans]
            if len(self.block_plans) > 1
            else []
        )
        self.sub_ptrs = [b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for b in self.sub_bufs]

        self.k_cap = 0
        self.k_eff = 0
        self.out_idx = np.empty(0, dtype=np.int32)
        self.out_sc = np.empty(0, dtype=np.float32)
        self.out_idx_ptr = self.out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        self.out_sc_ptr = self.out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.ensure_top_k(max(1, int(top_k)))

    def ensure_top_k(self, k: int) -> None:
        kk = max(1, int(k))
        if kk > self.k_cap:
            self.k_cap = kk
            self.out_idx = np.empty(kk, dtype=np.int32)
            self.out_sc = np.empty(kk, dtype=np.float32)
            self.out_idx_ptr = self.out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            self.out_sc_ptr = self.out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.k_eff = kk

    def stage_raw(self, vec: np.ndarray, raw_dim: Optional[int] = None) -> None:
        q = np.asarray(vec, dtype=np.float32)
        if q.ndim == 2 and q.shape[0] == 1:
            q = q[0]
        if raw_dim is not None and raw_dim < self.dim:
            if q.ndim != 1 or q.shape[0] != raw_dim:
                raise ValueError(f"Expected 1D query of length {raw_dim}, got {q.shape}")
            self.q_raw[:raw_dim] = q
            self.q_raw[raw_dim:] = 0.0
        else:
            if q.ndim != 1 or q.shape[0] != self.dim:
                raise ValueError(f"Expected 1D query of shape ({self.dim},), got {q.shape}")
            np.copyto(self.q_raw, q)

    def compute_rotated_query(self, validate_finite: bool = True) -> Tuple[float, float]:
        if validate_finite and not np.all(np.isfinite(self.q_raw)):
            raise ValueError("Query contains NaN or Inf")
        norm2 = float(np.dot(self.q_raw, self.q_raw))
        if norm2 < 1e-24:
            self.q_unit.fill(0.0)
            self.q_rot.fill(0.0)
            self.q_p1.fill(0)
            return 0.0, 0.0
        qnorm = math.sqrt(norm2)
        inv_norm = np.float32(1.0 / qnorm)
        np.multiply(self.q_raw, inv_norm, out=self.q_unit)
        eff_scale = qnorm if self.metric == "mips" else 1.0

        if self.use_apl and self.mu_pole is not None:
            bq_unit = float(np.dot(self.q_unit, self.mu_pole))
            if bq_unit > 1.0:
                bq_unit = 1.0
            elif bq_unit < -1.0:
                bq_unit = -1.0
            np.copyto(self.q_work, self.q_unit)
            self.q_work -= np.float32(bq_unit) * self.mu_pole
            u2 = float(np.dot(self.q_work, self.q_work))
            if u2 < 1e-24:
                self.q_rot.fill(0.0)
                self.q_p1.fill(0)
                return bq_unit * eff_scale, 0.0
            self.q_work *= np.float32(1.0 / math.sqrt(u2))
            bq = bq_unit * eff_scale
            rq_perp = math.sqrt(max(0.0, 1.0 - bq_unit * bq_unit)) * eff_scale
        else:
            np.copyto(self.q_work, self.q_raw if self.metric == "mips" else self.q_unit)
            bq = 0.0
            rq_perp = 1.0

        if self.sign_flip is not None:
            self.q_work *= self.sign_flip

        if len(self.block_plans) == 1:
            _, m, p, Hm = self.block_plans[0]
            _LIB.sph_fwht_batch_f32(self.q_work_ptr, m, p, 1)
            if Hm is not None:
                np.matmul(Hm, self.q_work.reshape(m, p), out=self.q_rot.reshape(m, p))
            else:
                np.copyto(self.q_rot, self.q_work)
        else:
            for idx_b, (off, m, p, Hm) in enumerate(self.block_plans):
                blen = m * p
                sb = self.sub_bufs[idx_b]
                np.copyto(sb, self.q_work[off : off + blen])
                _LIB.sph_fwht_batch_f32(self.sub_ptrs[idx_b], m, p, 1)
                if Hm is not None:
                    np.matmul(Hm, sb.reshape(m, p), out=self.q_rot[off : off + blen].reshape(m, p))
                else:
                    np.copyto(self.q_rot[off : off + blen], sb)
            len1 = self.block_plans[0][1] * self.block_plans[0][2]
            len2 = self.block_plans[1][1] * self.block_plans[1][2]
            _apply_seam_butterfly_inplace(
                self.q_rot.reshape(1, self.dim),
                len1,
                len2,
                self.seed if self.use_sign_flip else 0,
                inverse=False,
            )
        return bq, rq_perp


def _prep_queries_batch(
    queries: np.ndarray,
    dim: int,
    blocks: Tuple[Tuple[int, int], ...],
    metric: str,
    use_sign_flip: bool,
    seed: int,
    use_apl: bool,
    mu_pole: Optional[np.ndarray],
    need_1bit: bool,
    n_threads: int = 8,
):
    Q = np.ascontiguousarray(queries, dtype=np.float32)
    if Q.ndim == 1:
        Q = Q[None, :]
    if Q.ndim != 2 or Q.shape[1] != dim:
        raise ValueError(f"Expected queries of shape (B, {dim}), got {Q.shape}")
    if not np.all(np.isfinite(Q)):
        raise ValueError("Queries contain NaN or Inf")
    B = Q.shape[0]
    if B == 0:
        return Q, Q, None, np.zeros(0, dtype=np.float32), np.ones(0, dtype=np.float32)

    q_norms = np.linalg.norm(Q, axis=1, keepdims=True)
    zero_q = (q_norms.squeeze(1) < 1e-12)
    q_safe = np.maximum(q_norms, 1e-12)
    Q_unit = Q / q_safe
    Q_unit[zero_q] = 0.0
    Q_raw = Q if metric == "mips" else Q_unit
    eff_scale = q_norms.squeeze(1) if metric == "mips" else np.ones(B, dtype=np.float32)
    eff_scale = np.where(zero_q, 0.0, eff_scale).astype(np.float32)

    if use_apl and mu_pole is not None:
        bq_unit = np.clip(Q_unit @ mu_pole, -1.0, 1.0).astype(np.float32)
        U = Q_unit - bq_unit[:, None] * mu_pole[None, :]
        un = np.linalg.norm(U, axis=1, keepdims=True)
        deg = (un.squeeze(1) < 1e-12) | zero_q
        Q_in = U / np.maximum(un, 1e-12)
        Q_in[deg] = 0.0
        rq_perp = (np.sqrt(np.maximum(0.0, 1.0 - bq_unit * bq_unit)) * eff_scale).astype(np.float32)
        rq_perp[deg] = 0.0
        bq_arr = (bq_unit * eff_scale).astype(np.float32)
        bq_arr[zero_q] = 0.0
    else:
        Q_in = Q_raw
        bq_arr = np.zeros(B, dtype=np.float32)
        rq_perp = np.where(zero_q, 0.0, 1.0).astype(np.float32)

    Q_rot = paley2_transform_fast_cpp(Q_in, blocks, use_sign_flip=use_sign_flip, seed=seed, n_threads=n_threads)
    Q_p1 = np.ascontiguousarray(np.packbits(Q_rot >= 0.0, axis=1)) if need_1bit else None
    return np.ascontiguousarray(Q_rot, dtype=np.float32), np.ascontiguousarray(Q_raw, dtype=np.float32), Q_p1, np.ascontiguousarray(bq_arr), np.ascontiguousarray(rq_perp)


class SphericalIndex:
    """
    Zero-Training Spherical Paley-II 4-bit (8x) + optional 1-bit (31.7x) Flat/Cascade Vector Index.
    """

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        use_sign_flip: bool = True,
        seed: int = 20261204,
        build_1bit: bool = False,
        use_apl: bool = False,
        exact_int8_lsq: bool = False,
    ) -> None:
        if metric not in ("cosine", "mips"):
            raise ValueError(f"Unsupported metric={metric!r}; expected 'cosine' or 'mips'")
        self.dim = int(dim)
        if self.dim <= 0 or self.dim % 32 != 0:
            raise ValueError(f"SIMD kernel requires positive dim divisible by 32, got {self.dim}")
        self.metric = metric
        self.blocks = decompose_paley2(self.dim)
        self.m_core, self.p_pow2 = factorize_paley2(self.dim)
        self.use_sign_flip = bool(use_sign_flip)
        self.seed = int(seed)
        self.build_1bit = bool(build_1bit)
        self.use_apl = bool(use_apl)
        self.exact_int8_lsq = bool(exact_int8_lsq)

        self._packed4_chunks: list[np.ndarray] = []
        self._alpha4_chunks: list[np.ndarray] = []
        self._beta_chunks: list[np.ndarray] = []
        self._packed1_chunks: list[np.ndarray] = []
        self._alpha1_chunks: list[np.ndarray] = []
        self._meta: list[Any] = []

        self.packed4: Optional[np.ndarray] = None
        self.alpha4: Optional[np.ndarray] = None
        self.beta_apl: Optional[np.ndarray] = None
        self.mu_pole: Optional[np.ndarray] = None
        self.packed1: Optional[np.ndarray] = None
        self.alpha1: Optional[np.ndarray] = None
        self.mips_norm_scale: float = 1.0
        self._mips_scale_set: bool = False
        self._lut4 = np.ascontiguousarray(LLOYD_4BIT_I8_F32 if self.exact_int8_lsq else LLOYD_MAX_4BIT, dtype=np.float32)

    @property
    def ntotal(self) -> int:
        if self.packed4 is not None:
            return int(self.packed4.shape[0])
        return sum(c.shape[0] for c in self._packed4_chunks)

    @property
    def ram_bytes_4bit(self) -> int:
        self._consolidate()
        if self.packed4 is None or self.alpha4 is None:
            return 0
        total = int(self.packed4.nbytes + self.alpha4.nbytes)
        if self.use_apl and self.beta_apl is not None:
            total += int(self.beta_apl.nbytes)
        return total

    @property
    def ram_bytes_1bit(self) -> int:
        self._consolidate()
        if self.packed1 is None or self.alpha1 is None:
            return 0
        return int(self.packed1.nbytes + self.alpha1.nbytes)

    def add(self, vectors: np.ndarray, metadata: Optional[List[Any]] = None, chunk_size: int = 32768, n_threads: int = 8) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        X = np.ascontiguousarray(vectors, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        if X.ndim != 2 or X.shape[1] != self.dim:
            raise ValueError(f"Expected 2D array of shape (N, {self.dim}), got {X.shape}")
        if X.shape[0] == 0:
            return
        if not np.all(np.isfinite(X)):
            raise ValueError("Input vectors contain NaN or Inf")
        if metadata is not None and len(metadata) != X.shape[0]:
            raise ValueError(f"metadata length {len(metadata)} != vectors count {X.shape[0]}")

        if self.use_apl and self.mu_pole is None:
            self.mu_pole = _compute_apl_pole(X, self.dim)
        if self.metric == "mips" and not self._mips_scale_set:
            self.mips_norm_scale = _compute_mips_norm_scale(X)
            self._mips_scale_set = True

        if self.packed4 is not None:
            self._packed4_chunks.append(self.packed4)
            self._alpha4_chunks.append(self.alpha4)
            self.packed4 = None
            self.alpha4 = None
            if self.use_apl and self.beta_apl is not None:
                self._beta_chunks.append(self.beta_apl)
                self.beta_apl = None
            if self.build_1bit and self.packed1 is not None:
                self._packed1_chunks.append(self.packed1)
                self._alpha1_chunks.append(self.alpha1)
                self.packed1 = None
                self.alpha1 = None

        for i0 in range(0, X.shape[0], chunk_size):
            Xc = X[i0 : i0 + chunk_size]
            _, p4, a4_u16, b_u16, p1, a1_u16, _, _, _ = _encode_chunk_cpp(
                Xc, self.blocks, self.metric, self.use_sign_flip, self.seed,
                self.use_apl, self.mu_pole, self._lut4, self.build_1bit,
                False, False, n_threads=n_threads, mips_norm_scale=self.mips_norm_scale,
            )
            self._packed4_chunks.append(p4)
            self._alpha4_chunks.append(a4_u16.view(np.float16))
            if self.use_apl and b_u16 is not None:
                self._beta_chunks.append(b_u16.view(np.float16))
            if self.build_1bit and p1 is not None and a1_u16 is not None:
                self._packed1_chunks.append(p1)
                self._alpha1_chunks.append(a1_u16.view(np.float16))

        if metadata is not None:
            self._meta.extend(metadata)

    def _consolidate(self) -> None:
        if self.packed4 is None and self._packed4_chunks:
            self.packed4 = np.ascontiguousarray(np.concatenate(self._packed4_chunks, axis=0))
            self.alpha4 = np.ascontiguousarray(np.concatenate(self._alpha4_chunks, axis=0), dtype=np.float16)
            self._packed4_chunks.clear()
            self._alpha4_chunks.clear()
            if self.use_apl and self._beta_chunks:
                self.beta_apl = np.ascontiguousarray(np.concatenate(self._beta_chunks, axis=0), dtype=np.float16)
                self._beta_chunks.clear()
            if self.build_1bit and self._packed1_chunks:
                self.packed1 = np.ascontiguousarray(np.concatenate(self._packed1_chunks, axis=0))
                self.alpha1 = np.ascontiguousarray(np.concatenate(self._alpha1_chunks, axis=0), dtype=np.float16)
                self._packed1_chunks.clear()
                self._alpha1_chunks.clear()

    def _prep_query_ext(self, query: np.ndarray) -> Tuple[np.ndarray, float, float]:
        q1 = _validate_single_query(query, self.dim)
        Q_rot, _, _, bq, rq = _prep_queries_batch(
            q1, self.dim, self.blocks, self.metric, self.use_sign_flip,
            self.seed, self.use_apl, self.mu_pole, False, n_threads=1,
        )
        return Q_rot[0], float(bq[0]), float(rq[0])

    def _prep_query(self, query: np.ndarray) -> np.ndarray:
        q_rot, _, _ = self._prep_query_ext(query)
        return q_rot

    def search(self, query: np.ndarray, top_k: int = 10, n_threads: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        q1 = _validate_single_query(query, self.dim)
        self._consolidate()
        if self.packed4 is None or self.alpha4 is None or self.packed4.shape[0] == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        q_rot, bq, rq_perp = self._prep_query_ext(q1)
        N = self.packed4.shape[0]
        k = min(int(top_k), N)
        out_idx = np.empty(k, dtype=np.int32)
        out_sc = np.empty(k, dtype=np.float32)
        beta_ptr = (
            self.beta_apl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            if (self.use_apl and self.beta_apl is not None)
            else ctypes.POINTER(ctypes.c_uint16)()
        )
        _LIB.sph4_search_apl_neon(
            self.packed4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.alpha4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            beta_ptr,
            ctypes.c_float(bq),
            ctypes.c_float(rq_perp),
            N,
            self.dim,
            q_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k,
            int(n_threads),
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if self.metric == "mips" and self.mips_norm_scale != 1.0:
            out_sc *= np.float32(self.mips_norm_scale)
        return out_idx, out_sc

    def search_batch(self, queries: np.ndarray, top_k: int = 10, n_threads: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        self._consolidate()
        Q = np.ascontiguousarray(queries, dtype=np.float32)
        if Q.ndim == 1:
            Q = Q[None, :]
        if Q.ndim != 2 or Q.shape[1] != self.dim:
            raise ValueError(f"Expected queries of shape (B, {self.dim}), got {Q.shape}")
        if not np.all(np.isfinite(Q)):
            raise ValueError("Query batch contains NaN or Inf")
        B = Q.shape[0]
        if self.packed4 is None or self.alpha4 is None or self.packed4.shape[0] == 0 or B == 0:
            return np.empty((B, 0), dtype=np.int32), np.empty((B, 0), dtype=np.float32)
        N = self.packed4.shape[0]
        k = min(int(top_k), N)
        if self.use_apl and self.beta_apl is not None:
            Q_rot, _, _, bq_arr, rq_arr = _prep_queries_batch(
                Q, self.dim, self.blocks, self.metric, self.use_sign_flip,
                self.seed, True, self.mu_pole, False, n_threads=n_threads,
            )
            out_idx = np.empty((B, k), dtype=np.int32)
            out_sc = np.empty((B, k), dtype=np.float32)
            p4_ptr = self.packed4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            a4_ptr = self.alpha4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            b_ptr = self.beta_apl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            for b in range(B):
                _LIB.sph4_search_apl_neon(
                    p4_ptr,
                    a4_ptr,
                    b_ptr,
                    ctypes.c_float(float(bq_arr[b])),
                    ctypes.c_float(float(rq_arr[b])),
                    N,
                    self.dim,
                    Q_rot[b].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    k,
                    int(n_threads),
                    out_idx[b].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_sc[b].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
            if self.metric == "mips" and self.mips_norm_scale != 1.0:
                out_sc *= np.float32(self.mips_norm_scale)
            return out_idx, out_sc

        Q_rot, _, _, _, _ = _prep_queries_batch(
            Q, self.dim, self.blocks, self.metric, self.use_sign_flip,
            self.seed, False, None, False, n_threads=n_threads,
        )
        out_idx = np.empty((B, k), dtype=np.int32)
        out_sc = np.empty((B, k), dtype=np.float32)
        _LIB.sph4_search_batch_neon(
            self.packed4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.alpha4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            N,
            self.dim,
            Q_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            B,
            k,
            int(n_threads),
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if self.metric == "mips" and self.mips_norm_scale != 1.0:
            out_sc *= np.float32(self.mips_norm_scale)
        return out_idx, out_sc

    def search_1bit(self, query: np.ndarray, top_k: int = 100, n_threads: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        if not self.build_1bit:
            raise ValueError("Index was built with build_1bit=False")
        q1 = _validate_single_query(query, self.dim)
        self._consolidate()
        if self.packed1 is None or self.alpha1 is None or self.packed1.shape[0] == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        q_rot, bq, rq_perp = self._prep_query_ext(q1)
        q_p1 = np.ascontiguousarray(np.packbits(q_rot >= 0.0))
        N = self.packed1.shape[0]
        k = min(int(top_k), N)
        out_idx = np.empty(k, dtype=np.int32)
        out_sc = np.empty(k, dtype=np.float32)
        beta_ptr = (
            self.beta_apl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            if (self.use_apl and self.beta_apl is not None)
            else ctypes.POINTER(ctypes.c_uint16)()
        )
        _LIB.sph1_shortlist_apl_neon(
            self.packed1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.alpha1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            beta_ptr,
            ctypes.c_float(bq),
            ctypes.c_float(rq_perp),
            N,
            self.dim,
            q_p1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            k,
            int(n_threads),
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if self.metric == "mips" and self.mips_norm_scale != 1.0:
            out_sc *= np.float32(self.mips_norm_scale)
        return out_idx, out_sc

    def search_cascade(
        self,
        query: np.ndarray,
        shortlist_m: int = 1000,
        top_k: int = 10,
        n_threads: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0 or shortlist_m <= 0:
            raise ValueError(f"top_k ({top_k}) and shortlist_m ({shortlist_m}) must be > 0")
        if not self.build_1bit:
            raise ValueError("Index was built with build_1bit=False")
        q1 = _validate_single_query(query, self.dim)
        self._consolidate()
        if self.packed1 is None or self.packed4 is None or self.packed4.shape[0] == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        q_rot, bq, rq_perp = self._prep_query_ext(q1)
        q_p1 = np.ascontiguousarray(np.packbits(q_rot >= 0.0))
        N = self.packed4.shape[0]
        k = min(int(top_k), N)
        out_idx = np.empty(k, dtype=np.int32)
        out_sc = np.empty(k, dtype=np.float32)
        beta_ptr = (
            self.beta_apl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            if (self.use_apl and self.beta_apl is not None)
            else ctypes.POINTER(ctypes.c_uint16)()
        )
        _LIB.sph1_to_sph4_cascade_apl_neon(
            self.packed1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.alpha1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.packed4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.alpha4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            beta_ptr,
            ctypes.c_float(bq),
            ctypes.c_float(rq_perp),
            N,
            self.dim,
            q_p1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            q_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(shortlist_m),
            k,
            int(n_threads),
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if self.metric == "mips" and self.mips_norm_scale != 1.0:
            out_sc *= np.float32(self.mips_norm_scale)
        return out_idx, out_sc

    def save(self, path: str | Path) -> None:
        self._consolidate()
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": "DOT_SPHERICAL_VECDB_V2_2",
            "dim": self.dim,
            "metric": self.metric,
            "paley2_core": self.m_core,
            "pow2_factor": self.p_pow2,
            "paley2_blocks": [list(b) for b in self.blocks],
            "use_sign_flip": self.use_sign_flip,
            "seed": self.seed,
            "ntotal": self.ntotal,
            "build_1bit": self.build_1bit,
            "use_apl": self.use_apl,
            "exact_int8_lsq": self.exact_int8_lsq,
            "mips_norm_scale": self.mips_norm_scale,
        }
        (p / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self.packed4 is not None:
            np.save(p / "packed4.npy", self.packed4)
            np.save(p / "alpha4_fp16.npy", self.alpha4)
        if self.use_apl and self.beta_apl is not None and self.mu_pole is not None:
            np.save(p / "beta_apl_fp16.npy", self.beta_apl)
            np.save(p / "mu_pole_f32.npy", self.mu_pole)
        if self.packed1 is not None:
            np.save(p / "packed1.npy", self.packed1)
            np.save(p / "alpha1_fp16.npy", self.alpha1)
        if self._meta:
            (p / "metadata.json").write_text(json.dumps(self._meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SphericalIndex":
        p = Path(path)
        meta = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        idx = cls(
            dim=meta["dim"],
            metric=meta.get("metric", "cosine"),
            use_sign_flip=meta["use_sign_flip"],
            seed=meta["seed"],
            build_1bit=meta.get("build_1bit", False),
            use_apl=meta.get("use_apl", False),
            exact_int8_lsq=meta.get("exact_int8_lsq", False),
        )
        idx.mips_norm_scale = float(meta.get("mips_norm_scale", 1.0))
        idx._mips_scale_set = (int(meta.get("ntotal", 0)) > 0)
        if (p / "packed4.npy").exists():
            idx.packed4 = np.ascontiguousarray(np.load(p / "packed4.npy", allow_pickle=False), dtype=np.uint8)
            idx.alpha4 = np.ascontiguousarray(np.load(p / "alpha4_fp16.npy", allow_pickle=False), dtype=np.float16)
            if idx.packed4.ndim != 2 or idx.packed4.shape[1] != idx.dim // 2 or idx.alpha4.shape != (idx.packed4.shape[0],):
                raise ValueError("Corrupted packed4/alpha4 shapes in SphericalIndex.load()")
        N = idx.ntotal
        if idx.use_apl and N > 0:
            if not (p / "beta_apl_fp16.npy").exists() or not (p / "mu_pole_f32.npy").exists():
                raise ValueError("Missing APL arrays (beta_apl_fp16.npy / mu_pole_f32.npy) in SphericalIndex.load()")
            idx.beta_apl = np.ascontiguousarray(np.load(p / "beta_apl_fp16.npy", allow_pickle=False), dtype=np.float16)
            idx.mu_pole = np.ascontiguousarray(np.load(p / "mu_pole_f32.npy", allow_pickle=False), dtype=np.float32)
            if idx.beta_apl.shape != (N,) or idx.mu_pole.shape != (idx.dim,):
                raise ValueError("Corrupted APL shapes in SphericalIndex.load()")
        if idx.build_1bit and N > 0:
            if not (p / "packed1.npy").exists() or not (p / "alpha1_fp16.npy").exists():
                raise ValueError("Missing 1-bit arrays in SphericalIndex.load()")
            idx.packed1 = np.ascontiguousarray(np.load(p / "packed1.npy", allow_pickle=False), dtype=np.uint8)
            idx.alpha1 = np.ascontiguousarray(np.load(p / "alpha1_fp16.npy", allow_pickle=False), dtype=np.float16)
            if idx.packed1.shape != (N, idx.dim // 8) or idx.alpha1.shape != (N,):
                raise ValueError("Corrupted 1-bit shapes in SphericalIndex.load()")
        if (p / "metadata.json").exists():
            idx._meta = json.loads((p / "metadata.json").read_text(encoding="utf-8"))
        return idx


class SphericalIVFIndex:
    """
    Pure C++17 Multi-Probe Spherical IVF Index over 4-Bit Paley Type-II (`IVF-Paley4`).
    Supports:
      - TNR APL Cone Unwarping (`use_apl=True`, +2 bytes/vec -> +2.1% raw Recall@10)
      - 1-bit Popcount intra-list prefiltering (`build_1bit=True`, `prefilter_1bit_m > 0`)
      - Bridge 09 E_8-240 1.00-bit/dim orthogonal residual rerank (`build_e8_residual=True`, 0 raw vectors!)
      - Optional FP16 exact top-R rerank (`build_fp16_rerank=True`)
      - Zero-byte MIPS (`metric="mips"`) and bitwise-deterministic streaming `add()`
      - Checksummed (FNV-1a 64-bit) single-directory persistence (`save()` / `load()`)
    """

    def __init__(
        self,
        dim: int,
        nlist: int = 512,
        metric: str = "cosine",
        use_apl: bool = True,
        build_1bit: bool = False,
        build_e8_residual: bool = False,
        build_fp16_rerank: bool = False,
        use_sign_flip: bool = True,
        seed: int = 20261204,
    ) -> None:
        if metric not in ("cosine", "mips"):
            raise ValueError(f"Unsupported metric={metric!r}")
        self.dim = int(dim)
        if self.dim <= 0 or self.dim % 32 != 0:
            raise ValueError(f"dim must be a positive multiple of 32, got {self.dim}")
        self.nlist = max(1, int(nlist))
        self.metric = metric
        self.blocks = decompose_paley2(self.dim)
        self.use_apl = bool(use_apl)
        self.build_1bit = bool(build_1bit)
        self.build_e8_residual = bool(build_e8_residual)
        self.build_fp16_rerank = bool(build_fp16_rerank)
        self.use_sign_flip = bool(use_sign_flip)
        self.seed = int(seed)
        self.mu_pole: Optional[np.ndarray] = None
        self.is_trained: bool = False
        self.mips_norm_scale: float = 1.0
        self._mips_scale_set: bool = False
        self._lut4 = np.ascontiguousarray(LLOYD_4BIT_I8_F32, dtype=np.float32)

        flags = (
            (1 if self.use_apl else 0)
            | (2 if self.build_1bit else 0)
            | (4 if self.build_e8_residual else 0)
            | (8 if self.build_fp16_rerank else 0)
            | (16 if self.metric == "mips" else 0)
        )
        self._handle = _LIB.sph_ivf_create(self.dim, self.nlist, ctypes.c_uint32(flags))
        if not self._handle:
            raise RuntimeError("Failed to allocate native SphIvfIndex")

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            _LIB.sph_ivf_destroy(h)
            self._handle = None

    @property
    def ntotal(self) -> int:
        return int(_LIB.sph_ivf_ntotal(self._handle)) if self._handle else 0

    @property
    def ram_bytes(self) -> int:
        base = int(_LIB.sph_ivf_ram_bytes(self._handle)) if self._handle else 0
        if self.mu_pole is not None:
            base += int(self.mu_pole.nbytes)
        return base

    def train(self, vectors: np.ndarray, max_train: int = 32768, n_iters: int = 12, n_threads: int = 8) -> None:
        if max_train <= 0 or n_iters <= 0:
            raise ValueError(f"max_train ({max_train}) and n_iters ({n_iters}) must be > 0")
        X = np.ascontiguousarray(vectors, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        if X.ndim != 2 or X.shape[1] != self.dim or X.shape[0] == 0:
            raise ValueError(f"Expected non-empty (N, {self.dim}) training array, got {X.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError("Training vectors contain NaN or Inf")
        if self.use_apl and self.mu_pole is None:
            self.mu_pole = _compute_apl_pole(X, self.dim)
        if self.metric == "mips" and not self._mips_scale_set:
            self.mips_norm_scale = _compute_mips_norm_scale(X)
            self._mips_scale_set = True
        if X.shape[0] > max_train:
            rng = np.random.default_rng(self.seed)
            X_sub = np.ascontiguousarray(X[rng.choice(X.shape[0], size=max_train, replace=False)])
        else:
            X_sub = X

        norms = np.maximum(np.linalg.norm(X_sub, axis=1, keepdims=True), 1e-12)
        Xn = X_sub / norms
        if self.use_apl and self.mu_pole is not None:
            bf = np.clip(Xn @ self.mu_pole, -1.0, 1.0)
            U = Xn - bf[:, None] * self.mu_pole[None, :]
            Xn = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        Y_train = paley2_transform_fast_cpp(Xn, self.blocks, use_sign_flip=self.use_sign_flip, seed=self.seed, n_threads=n_threads)
        _LIB.sph_ivf_train(
            self._handle,
            Y_train.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            Y_train.shape[0],
            int(n_iters),
            ctypes.c_uint32(self.seed & 0xFFFFFFFF),
            int(n_threads),
        )
        if hasattr(_LIB, "sph_ivf_nlist"):
            self.nlist = int(_LIB.sph_ivf_nlist(self._handle))
        self.is_trained = True

    def add(self, vectors: np.ndarray, chunk_size: int = 32768, n_threads: int = 8) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        X = np.ascontiguousarray(vectors, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        if X.ndim != 2 or X.shape[1] != self.dim:
            raise ValueError(f"Expected (N, {self.dim}) array, got {X.shape}")
        if X.shape[0] == 0:
            return
        if not np.all(np.isfinite(X)):
            raise ValueError("Input vectors contain NaN or Inf")
        if not self.is_trained:
            self.train(X, n_threads=n_threads)
        elif self.metric == "mips" and not self._mips_scale_set:
            self.mips_norm_scale = _compute_mips_norm_scale(X)
            self._mips_scale_set = True

        u8p = ctypes.POINTER(ctypes.c_uint8)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        f32p = ctypes.POINTER(ctypes.c_float)

        for i0 in range(0, X.shape[0], chunk_size):
            Xc = X[i0 : i0 + chunk_size]
            Y, p4, a4, b_u16, p1, a1, e8c, e8a, fp16 = _encode_chunk_cpp(
                Xc, self.blocks, self.metric, self.use_sign_flip, self.seed,
                self.use_apl, self.mu_pole, self._lut4,
                self.build_1bit, self.build_e8_residual, self.build_fp16_rerank,
                n_threads=n_threads, mips_norm_scale=self.mips_norm_scale,
            )
            _LIB.sph_ivf_add_batch(
                self._handle,
                Y.ctypes.data_as(f32p),
                p4.ctypes.data_as(u8p),
                a4.ctypes.data_as(u16p),
                b_u16.ctypes.data_as(u16p) if b_u16 is not None else u16p(),
                p1.ctypes.data_as(u8p) if p1 is not None else u8p(),
                a1.ctypes.data_as(u16p) if a1 is not None else u16p(),
                e8c.ctypes.data_as(u8p) if e8c is not None else u8p(),
                e8a.ctypes.data_as(u16p) if e8a is not None else u16p(),
                fp16.ctypes.data_as(u16p) if fp16 is not None else u16p(),
                Xc.shape[0],
                int(n_threads),
            )

    def search(
        self,
        query: np.ndarray,
        top_k: int = 10,
        nprobe: int = 24,
        prefilter_1bit_m: int = 0,
        rerank_k: int = 0,
        n_threads: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        q1 = _validate_single_query(query, self.dim)
        N = self.ntotal
        if N == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        need_1b = (prefilter_1bit_m > 0 and self.build_1bit)
        Q_rot, Q_raw, Q_p1, bq, rq = _prep_queries_batch(
            q1, self.dim, self.blocks, self.metric, self.use_sign_flip,
            self.seed, self.use_apl, self.mu_pole, need_1b, n_threads=1,
        )
        k = min(int(top_k), N)
        out_idx = np.empty(k, dtype=np.int32)
        out_sc = np.empty(k, dtype=np.float32)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        f32p = ctypes.POINTER(ctypes.c_float)
        _LIB.sph_ivf_search(
            self._handle,
            Q_rot[0].ctypes.data_as(f32p),
            Q_p1[0].ctypes.data_as(u8p) if Q_p1 is not None else u8p(),
            Q_raw[0].ctypes.data_as(f32p) if self.build_fp16_rerank else f32p(),
            ctypes.c_float(float(bq[0])),
            ctypes.c_float(float(rq[0])),
            int(nprobe),
            k,
            int(prefilter_1bit_m),
            int(rerank_k),
            int(n_threads),
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_sc.ctypes.data_as(f32p),
        )
        if self.metric == "mips" and self.mips_norm_scale != 1.0:
            out_sc *= np.float32(self.mips_norm_scale)
        return out_idx, out_sc

    def new_prepared_buffer(self, top_k: int = 10) -> _PreparedQueryBuffer:
        """Create a reusable single-query scratch buffer (call outside tight search loops)."""
        return _PreparedQueryBuffer(
            self.dim, self.blocks, self.metric, self.use_sign_flip,
            self.seed, self.use_apl, self.mu_pole, top_k=top_k,
        )

    def run_prepared_query(
        self,
        buf: _PreparedQueryBuffer,
        top_k: int = 10,
        nprobe: int = 24,
        prefilter_1bit_m: int = 0,
        rerank_k: int = 0,
        n_threads: int = 1,
    ) -> int:
        """Execute full query transform + IVF-Paley4 search into `buf.out_idx[:k]`."""
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        N = self.ntotal
        if N == 0:
            return 0
        k = min(int(top_k), N)
        buf.ensure_top_k(k)
        bq, rq_perp = buf.compute_rotated_query(validate_finite=True)
        need_1b = (prefilter_1bit_m > 0 and self.build_1bit)
        if need_1b:
            np.copyto(buf.q_p1, np.packbits(buf.q_rot >= 0.0))
        u8p = ctypes.POINTER(ctypes.c_uint8)
        f32p = ctypes.POINTER(ctypes.c_float)
        q_rerank_ptr = (
            (buf.q_raw_ptr if self.metric == "mips" else buf.q_unit_ptr)
            if self.build_fp16_rerank
            else f32p()
        )
        _LIB.sph_ivf_search(
            self._handle,
            buf.q_rot_ptr,
            buf.q_p1_ptr if need_1b else u8p(),
            q_rerank_ptr,
            ctypes.c_float(float(bq)),
            ctypes.c_float(float(rq_perp)),
            int(nprobe),
            k,
            int(prefilter_1bit_m),
            int(rerank_k),
            int(n_threads),
            buf.out_idx_ptr,
            buf.out_sc_ptr,
        )
        if self.metric == "mips" and self.mips_norm_scale != 1.0:
            buf.out_sc[:k] *= np.float32(self.mips_norm_scale)
        return k

    def search_batch(
        self,
        queries: np.ndarray,
        top_k: int = 10,
        nprobe: int = 24,
        prefilter_1bit_m: int = 0,
        rerank_k: int = 0,
        n_threads: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        need_1b = (prefilter_1bit_m > 0 and self.build_1bit)
        Q_rot, Q_raw, Q_p1, bq, rq = _prep_queries_batch(
            queries, self.dim, self.blocks, self.metric, self.use_sign_flip,
            self.seed, self.use_apl, self.mu_pole, need_1b, n_threads=n_threads,
        )
        B = Q_rot.shape[0]
        N = self.ntotal
        if N == 0 or B == 0:
            return np.empty((B, 0), dtype=np.int32), np.empty((B, 0), dtype=np.float32)
        k = min(int(top_k), N)
        out_idx = np.empty((B, k), dtype=np.int32)
        out_sc = np.empty((B, k), dtype=np.float32)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        f32p = ctypes.POINTER(ctypes.c_float)
        _LIB.sph_ivf_search_batch(
            self._handle,
            Q_rot.ctypes.data_as(f32p),
            Q_p1.ctypes.data_as(u8p) if Q_p1 is not None else u8p(),
            Q_raw.ctypes.data_as(f32p) if self.build_fp16_rerank else f32p(),
            bq.ctypes.data_as(f32p),
            rq.ctypes.data_as(f32p),
            B,
            int(nprobe),
            k,
            int(prefilter_1bit_m),
            int(rerank_k),
            int(n_threads),
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_sc.ctypes.data_as(f32p),
        )
        if self.metric == "mips" and self.mips_norm_scale != 1.0:
            out_sc *= np.float32(self.mips_norm_scale)
        return out_idx, out_sc

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        bin_path = str(p / "ivf_index.svdbivf").encode("utf-8")
        rc = _LIB.sph_ivf_save(self._handle, bin_path)
        if rc != 0:
            raise IOError(f"sph_ivf_save failed with error code {rc}")
        if hasattr(_LIB, "sph_ivf_nlist"):
            self.nlist = int(_LIB.sph_ivf_nlist(self._handle))
        meta = {
            "format": "DOT_SPHERICAL_IVF_V3",
            "dim": self.dim,
            "nlist": self.nlist,
            "metric": self.metric,
            "use_apl": self.use_apl,
            "build_1bit": self.build_1bit,
            "build_e8_residual": self.build_e8_residual,
            "build_fp16_rerank": self.build_fp16_rerank,
            "use_sign_flip": self.use_sign_flip,
            "seed": self.seed,
            "is_trained": self.is_trained,
            "ntotal": self.ntotal,
            "mips_norm_scale": self.mips_norm_scale,
        }
        (p / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self.mu_pole is not None:
            np.save(p / "mu_pole_f32.npy", self.mu_pole)

    @classmethod
    def load(cls, path: str | Path) -> "SphericalIVFIndex":
        p = Path(path)
        meta = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        obj = cls.__new__(cls)
        obj._handle = None
        obj.dim = int(meta["dim"])
        obj.nlist = int(meta["nlist"])
        obj.metric = meta.get("metric", "cosine")
        obj.blocks = decompose_paley2(obj.dim)
        obj.use_apl = bool(meta.get("use_apl", True))
        obj.build_1bit = bool(meta.get("build_1bit", False))
        obj.build_e8_residual = bool(meta.get("build_e8_residual", False))
        obj.build_fp16_rerank = bool(meta.get("build_fp16_rerank", False))
        obj.use_sign_flip = bool(meta.get("use_sign_flip", True))
        obj.seed = int(meta.get("seed", 20261204))
        obj.is_trained = bool(meta.get("is_trained", True))
        obj.mips_norm_scale = float(meta.get("mips_norm_scale", 1.0))
        obj._mips_scale_set = obj.is_trained
        obj._lut4 = np.ascontiguousarray(LLOYD_4BIT_I8_F32, dtype=np.float32)
        obj.mu_pole = (
            np.ascontiguousarray(np.load(p / "mu_pole_f32.npy", allow_pickle=False), dtype=np.float32)
            if (p / "mu_pole_f32.npy").exists()
            else None
        )
        err = ctypes.c_int32(-1)
        h = _LIB.sph_ivf_load(str(p / "ivf_index.svdbivf").encode("utf-8"), ctypes.byref(err))
        if not h or err.value != 0:
            raise ValueError(f"Failed to load SphIvfIndex (error={err.value}; -2=checksum, -3=corrupt structure)")
        obj._handle = h
        if hasattr(_LIB, "sph_ivf_nlist"):
            obj.nlist = int(_LIB.sph_ivf_nlist(h))
        if obj.use_apl and obj.ntotal > 0 and (obj.mu_pole is None or obj.mu_pole.shape != (obj.dim,)):
            raise ValueError("Missing or mismatched mu_pole_f32.npy for APL IVF index")
        return obj


class SphericalHNSWIndex:
    """
    Pure C++17 Zero-Unpack HNSW Proximity Graph over 4-Bit Paley Type-II (`HNSW-Paley4`).
    Builds and searches the multi-layer graph 100% directly on packed 4-bit Paley-II codes
    using hardware `dot_sph4_i8` SIMD (ZERO FP32 vectors in RAM during build or search!).
    At M=12 on 1M x 1536d, total RAM is only ~835 MiB (vs 5,859 MiB FP32 = 7.0x smaller!).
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
        if metric not in ("cosine", "mips"):
            raise ValueError(f"Unsupported metric={metric!r}")
        self.dim = int(dim)
        if self.dim <= 0 or self.dim % 32 != 0:
            raise ValueError(f"dim must be a positive multiple of 32, got {self.dim}")
        self.M = max(4, min(64, int(M)))
        self.ef_construction = max(16, int(ef_construction))
        self.metric = metric
        self.blocks = decompose_paley2(self.dim)
        self.use_apl = bool(use_apl)
        self.build_e8_residual = bool(build_e8_residual)
        self.build_fp16_rerank = bool(build_fp16_rerank)
        self.use_sign_flip = bool(use_sign_flip)
        self.seed = int(seed)
        self.mu_pole: Optional[np.ndarray] = None
        self.mips_norm_scale: float = 1.0
        self._mips_scale_set: bool = False
        self._lut4 = np.ascontiguousarray(LLOYD_4BIT_I8_F32, dtype=np.float32)

        flags = (
            (1 if self.use_apl else 0)
            | (4 if self.build_e8_residual else 0)
            | (8 if self.build_fp16_rerank else 0)
            | (16 if self.metric == "mips" else 0)
        )
        self._handle = _LIB.sph_hnsw_create(self.dim, self.M, self.ef_construction, ctypes.c_uint32(flags))
        if not self._handle:
            raise RuntimeError("Failed to allocate native SphHnswIndex")

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            _LIB.sph_hnsw_destroy(h)
            self._handle = None

    @property
    def ntotal(self) -> int:
        return int(_LIB.sph_hnsw_ntotal(self._handle)) if self._handle else 0

    @property
    def ram_bytes(self) -> int:
        base = int(_LIB.sph_hnsw_ram_bytes(self._handle)) if self._handle else 0
        if self.mu_pole is not None:
            base += int(self.mu_pole.nbytes)
        return base

    def add(self, vectors: np.ndarray, chunk_size: int = 100000, n_threads: int = 8) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        X = np.ascontiguousarray(vectors, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        if X.ndim != 2 or X.shape[1] != self.dim:
            raise ValueError(f"Expected (N, {self.dim}) array, got {X.shape}")
        if X.shape[0] == 0:
            return
        if not np.all(np.isfinite(X)):
            raise ValueError("Input vectors contain NaN or Inf")
        if self.use_apl and self.mu_pole is None:
            self.mu_pole = _compute_apl_pole(X, self.dim)
        if self.metric == "mips" and not self._mips_scale_set:
            self.mips_norm_scale = _compute_mips_norm_scale(X)
            self._mips_scale_set = True

        u8p = ctypes.POINTER(ctypes.c_uint8)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        for i0 in range(0, X.shape[0], chunk_size):
            Xc = X[i0 : i0 + chunk_size]
            _, p4, a4, b_u16, _, _, e8c, e8a, fp16 = _encode_chunk_cpp(
                Xc, self.blocks, self.metric, self.use_sign_flip, self.seed,
                self.use_apl, self.mu_pole, self._lut4,
                False, self.build_e8_residual, self.build_fp16_rerank,
                n_threads=n_threads, mips_norm_scale=self.mips_norm_scale,
            )
            _LIB.sph_hnsw_add_batch(
                self._handle,
                p4.ctypes.data_as(u8p),
                a4.ctypes.data_as(u16p),
                b_u16.ctypes.data_as(u16p) if b_u16 is not None else u16p(),
                e8c.ctypes.data_as(u8p) if e8c is not None else u8p(),
                e8a.ctypes.data_as(u16p) if e8a is not None else u16p(),
                fp16.ctypes.data_as(u16p) if fp16 is not None else u16p(),
                Xc.shape[0],
                ctypes.c_uint32(self.seed & 0xFFFFFFFF),
                int(n_threads),
            )

    def search(
        self,
        query: np.ndarray,
        top_k: int = 10,
        ef_search: int = 64,
        rerank_k: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        q1 = _validate_single_query(query, self.dim)
        N = self.ntotal
        if N == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        Q_rot, Q_raw, _, bq, rq = _prep_queries_batch(
            q1, self.dim, self.blocks, self.metric, self.use_sign_flip,
            self.seed, self.use_apl, self.mu_pole, False, n_threads=1,
        )
        k = min(int(top_k), N)
        out_idx = np.empty(k, dtype=np.int32)
        out_sc = np.empty(k, dtype=np.float32)
        f32p = ctypes.POINTER(ctypes.c_float)
        _LIB.sph_hnsw_search(
            self._handle,
            Q_rot[0].ctypes.data_as(f32p),
            Q_raw[0].ctypes.data_as(f32p) if self.build_fp16_rerank else f32p(),
            ctypes.c_float(float(bq[0])),
            ctypes.c_float(float(rq[0])),
            int(ef_search),
            k,
            int(rerank_k),
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_sc.ctypes.data_as(f32p),
        )
        if self.metric == "mips" and self.mips_norm_scale != 1.0:
            out_sc *= np.float32(self.mips_norm_scale)
        return out_idx, out_sc

    def new_prepared_buffer(self, top_k: int = 10) -> _PreparedQueryBuffer:
        """Create a reusable single-query scratch buffer (call outside tight search loops)."""
        return _PreparedQueryBuffer(
            self.dim, self.blocks, self.metric, self.use_sign_flip,
            self.seed, self.use_apl, self.mu_pole, top_k=top_k,
        )

    def run_prepared_query(
        self,
        buf: _PreparedQueryBuffer,
        top_k: int = 10,
        ef_search: int = 64,
        rerank_k: int = 0,
    ) -> int:
        """Execute full query transform + HNSW-Paley4 search into `buf.out_idx[:k]`."""
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        N = self.ntotal
        if N == 0:
            return 0
        k = min(int(top_k), N)
        buf.ensure_top_k(k)
        bq, rq_perp = buf.compute_rotated_query(validate_finite=True)
        f32p = ctypes.POINTER(ctypes.c_float)
        q_rerank_ptr = (
            (buf.q_raw_ptr if self.metric == "mips" else buf.q_unit_ptr)
            if self.build_fp16_rerank
            else f32p()
        )
        _LIB.sph_hnsw_search(
            self._handle,
            buf.q_rot_ptr,
            q_rerank_ptr,
            ctypes.c_float(float(bq)),
            ctypes.c_float(float(rq_perp)),
            int(ef_search),
            k,
            int(rerank_k),
            buf.out_idx_ptr,
            buf.out_sc_ptr,
        )
        if self.metric == "mips" and self.mips_norm_scale != 1.0:
            buf.out_sc[:k] *= np.float32(self.mips_norm_scale)
        return k

    def search_batch(
        self,
        queries: np.ndarray,
        top_k: int = 10,
        ef_search: int = 64,
        rerank_k: int = 0,
        n_threads: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        Q_rot, Q_raw, _, bq, rq = _prep_queries_batch(
            queries, self.dim, self.blocks, self.metric, self.use_sign_flip,
            self.seed, self.use_apl, self.mu_pole, False, n_threads=n_threads,
        )
        B = Q_rot.shape[0]
        N = self.ntotal
        if N == 0 or B == 0:
            return np.empty((B, 0), dtype=np.int32), np.empty((B, 0), dtype=np.float32)
        k = min(int(top_k), N)
        out_idx = np.empty((B, k), dtype=np.int32)
        out_sc = np.empty((B, k), dtype=np.float32)
        f32p = ctypes.POINTER(ctypes.c_float)
        _LIB.sph_hnsw_search_batch(
            self._handle,
            Q_rot.ctypes.data_as(f32p),
            Q_raw.ctypes.data_as(f32p) if self.build_fp16_rerank else f32p(),
            bq.ctypes.data_as(f32p),
            rq.ctypes.data_as(f32p),
            B,
            int(ef_search),
            k,
            int(rerank_k),
            int(n_threads),
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_sc.ctypes.data_as(f32p),
        )
        if self.metric == "mips" and self.mips_norm_scale != 1.0:
            out_sc *= np.float32(self.mips_norm_scale)
        return out_idx, out_sc

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        bin_path = str(p / "hnsw_index.svdbhnsw").encode("utf-8")
        rc = _LIB.sph_hnsw_save(self._handle, bin_path)
        if rc != 0:
            raise IOError(f"sph_hnsw_save failed with error code {rc}")
        meta = {
            "format": "DOT_SPHERICAL_HNSW_V3",
            "dim": self.dim,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "metric": self.metric,
            "use_apl": self.use_apl,
            "build_e8_residual": self.build_e8_residual,
            "build_fp16_rerank": self.build_fp16_rerank,
            "use_sign_flip": self.use_sign_flip,
            "seed": self.seed,
            "ntotal": self.ntotal,
            "mips_norm_scale": self.mips_norm_scale,
        }
        (p / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self.mu_pole is not None:
            np.save(p / "mu_pole_f32.npy", self.mu_pole)

    @classmethod
    def load(cls, path: str | Path) -> "SphericalHNSWIndex":
        p = Path(path)
        meta = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        obj = cls.__new__(cls)
        obj._handle = None
        obj.dim = int(meta["dim"])
        obj.M = int(meta["M"])
        obj.ef_construction = int(meta["ef_construction"])
        obj.metric = meta.get("metric", "cosine")
        obj.blocks = decompose_paley2(obj.dim)
        obj.use_apl = bool(meta.get("use_apl", True))
        obj.build_e8_residual = bool(meta.get("build_e8_residual", False))
        obj.build_fp16_rerank = bool(meta.get("build_fp16_rerank", False))
        obj.use_sign_flip = bool(meta.get("use_sign_flip", True))
        obj.seed = int(meta.get("seed", 20261204))
        obj.mips_norm_scale = float(meta.get("mips_norm_scale", 1.0))
        obj._mips_scale_set = (int(meta.get("ntotal", 0)) > 0)
        obj._lut4 = np.ascontiguousarray(LLOYD_4BIT_I8_F32, dtype=np.float32)
        obj.mu_pole = (
            np.ascontiguousarray(np.load(p / "mu_pole_f32.npy", allow_pickle=False), dtype=np.float32)
            if (p / "mu_pole_f32.npy").exists()
            else None
        )
        err = ctypes.c_int32(-1)
        h = _LIB.sph_hnsw_load(str(p / "hnsw_index.svdbhnsw").encode("utf-8"), ctypes.byref(err))
        if not h or err.value != 0:
            raise ValueError(f"Failed to load SphHnswIndex (error={err.value}; -2=checksum, -3=corrupt structure)")
        obj._handle = h
        if obj.use_apl and obj.ntotal > 0 and (obj.mu_pole is None or obj.mu_pole.shape != (obj.dim,)):
            raise ValueError("Missing or mismatched mu_pole_f32.npy for APL HNSW index")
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
