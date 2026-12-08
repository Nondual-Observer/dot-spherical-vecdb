#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
spherical_index.py (v2: native __fp16 alpha_db, MIPS support, 1->4 bit cascade)
================================================================================
License: Non-Commercial Research License (see LICENSE).
No patent license is granted for commercial use.
================================================================================
"""
from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

from paley_core import (
    LLOYD_MAX_4BIT,
    factorize_paley2,
    paley2_transform,
)

import sys as _sys
LIB_EXT = "dylib" if _sys.platform == "darwin" else ("dll" if _sys.platform == "win32" else "so")
LIB_PATH = Path(__file__).parent / f"libsph_vecdb_neon.{LIB_EXT}"


def _load_neon_lib() -> ctypes.CDLL:
    if not LIB_PATH.exists():
        raise FileNotFoundError(f"Compiled NEON library not found at {LIB_PATH}. Run `make` in the repository root first.")
    lib = ctypes.CDLL(str(LIB_PATH))

    u8p = ctypes.POINTER(ctypes.c_uint8)
    u16p = ctypes.POINTER(ctypes.c_uint16)  # native __fp16 (2 bytes/vec)
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)

    lib.sph4_pack_codes.argtypes = [u8p, u8p, ctypes.c_int32, ctypes.c_int32]
    lib.sph4_pack_codes.restype = None

    lib.sph4_search_neon.argtypes = [
        u8p, u16p, ctypes.c_int32, ctypes.c_int32,
        f32p, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
    ]
    lib.sph4_search_neon.restype = None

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

    lib.sph1_shortlist_neon.argtypes = [
        u8p, u16p, ctypes.c_int32, ctypes.c_int32,
        u8p, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
    ]
    lib.sph1_shortlist_neon.restype = None

    lib.sph1_to_sph4_cascade_neon.argtypes = [
        u8p, u16p, u8p, u16p, ctypes.c_int32, ctypes.c_int32,
        u8p, f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
    ]
    lib.sph1_to_sph4_cascade_neon.restype = None

    lib.fp32_search_neon.argtypes = [
        f32p, ctypes.c_int32, ctypes.c_int32,
        f32p, ctypes.c_int32, ctypes.c_int32, i32p, f32p,
    ]
    lib.fp32_search_neon.restype = None

    return lib


_LIB = _load_neon_lib()


class SphericalIndex:
    """
    Zero-Training Spherical Paley-II 4-bit (8x) + optional 1-bit (31.7x) Vector Index.
    Stores native float16 per-vector least-squares scalar alpha_i (2 bytes/vector),
    supporting both Cosine (`metric="cosine"`) and MIPS (`metric="mips"`, fused
    alpha_tilde = ||x_i||_2 * alpha_i with zero extra bytes!).
    """

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        use_sign_flip: bool = True,
        seed: int = 20261204,
        build_1bit: bool = False,
    ) -> None:
        assert metric in ("cosine", "mips")
        self.dim = int(dim)
        self.metric = metric
        self.m_core, self.p_pow2 = factorize_paley2(self.dim)
        assert self.dim % 32 == 0, f"NEON kernel requires dim divisible by 32, got {self.dim}"
        self.use_sign_flip = bool(use_sign_flip)
        self.seed = int(seed)
        self.build_1bit = bool(build_1bit)

        self._packed4_chunks: list[np.ndarray] = []
        self._alpha4_chunks: list[np.ndarray] = []
        self._packed1_chunks: list[np.ndarray] = []
        self._alpha1_chunks: list[np.ndarray] = []
        self._meta: list[Any] = []

        self.packed4: Optional[np.ndarray] = None  # [N, D/2] uint8
        self.alpha4: Optional[np.ndarray] = None   # [N] float16 (native __fp16!)
        self.packed1: Optional[np.ndarray] = None  # [N, D/8] uint8
        self.alpha1: Optional[np.ndarray] = None   # [N] float16 (native __fp16!)
        self._mids4 = (0.5 * (LLOYD_MAX_4BIT[:-1] + LLOYD_MAX_4BIT[1:])).astype(np.float32)

    @property
    def ntotal(self) -> int:
        if self.packed4 is not None:
            return int(self.packed4.shape[0])
        return sum(c.shape[0] for c in self._packed4_chunks)

    @property
    def ram_bytes_4bit(self) -> int:
        self._consolidate()
        assert self.packed4 is not None and self.alpha4 is not None
        return int(self.packed4.nbytes + self.alpha4.nbytes)

    @property
    def ram_bytes_1bit(self) -> int:
        self._consolidate()
        if self.packed1 is None or self.alpha1 is None:
            return 0
        return int(self.packed1.nbytes + self.alpha1.nbytes)

    def add(self, vectors: np.ndarray, metadata: Optional[List[Any]] = None, chunk_size: int = 16384) -> None:
        X = np.ascontiguousarray(vectors, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        assert X.shape[1] == self.dim, f"Expected dim={self.dim}, got {X.shape[1]}"

        # Preserve already-consolidated data on incremental streaming add()!
        if self.packed4 is not None:
            self._packed4_chunks.append(self.packed4)
            self._alpha4_chunks.append(self.alpha4)
            self.packed4 = None
            self.alpha4 = None
            if self.build_1bit and self.packed1 is not None:
                self._packed1_chunks.append(self.packed1)
                self._alpha1_chunks.append(self.alpha1)
                self.packed1 = None
                self.alpha1 = None

        N, D = X.shape
        sqrt_d = math.sqrt(D)
        for i0 in range(0, N, chunk_size):
            Xc = X[i0 : i0 + chunk_size]
            norms = np.linalg.norm(Xc, axis=1, keepdims=True)
            safe_norms = np.maximum(norms, 1e-12)
            Xn = Xc / safe_norms
            Y = paley2_transform(Xn, use_sign_flip=self.use_sign_flip, seed=self.seed)

            codes = np.searchsorted(self._mids4, Y * sqrt_d).astype(np.uint8)
            C = LLOYD_MAX_4BIT[codes]
            a4_f32 = np.sum(C * Y, axis=1) / np.maximum(np.sum(C * C, axis=1), 1e-12)
            if self.metric == "mips":
                a4_f32 = a4_f32 * norms.squeeze(1)
            a4 = a4_f32.astype(np.float16)

            nc = codes.shape[0]
            packed = np.empty((nc, D // 2), dtype=np.uint8)
            _LIB.sph4_pack_codes(
                codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                nc,
                D,
            )
            self._packed4_chunks.append(packed)
            self._alpha4_chunks.append(a4)

            if self.build_1bit:
                bits = (Y >= 0.0)
                S = np.where(bits, 1.0, -1.0).astype(np.float32)
                a1_f32 = np.sum(Y * S, axis=1) / D
                if self.metric == "mips":
                    a1_f32 = a1_f32 * norms.squeeze(1)
                a1 = a1_f32.astype(np.float16)
                p1 = np.ascontiguousarray(np.packbits(bits, axis=1))
                self._packed1_chunks.append(p1)
                self._alpha1_chunks.append(a1)

        if metadata is not None:
            self._meta.extend(metadata)

    def _consolidate(self) -> None:
        if self.packed4 is None and self._packed4_chunks:
            self.packed4 = np.ascontiguousarray(np.concatenate(self._packed4_chunks, axis=0))
            self.alpha4 = np.ascontiguousarray(np.concatenate(self._alpha4_chunks, axis=0), dtype=np.float16)
            self._packed4_chunks.clear()
            self._alpha4_chunks.clear()
            if self.build_1bit and self._packed1_chunks:
                self.packed1 = np.ascontiguousarray(np.concatenate(self._packed1_chunks, axis=0))
                self.alpha1 = np.ascontiguousarray(np.concatenate(self._alpha1_chunks, axis=0), dtype=np.float16)
                self._packed1_chunks.clear()
                self._alpha1_chunks.clear()

    def _prep_query(self, query: np.ndarray) -> np.ndarray:
        q = np.ascontiguousarray(query, dtype=np.float32).reshape(1, self.dim)
        if self.metric == "cosine":
            q = q / max(float(np.linalg.norm(q)), 1e-12)
        return np.ascontiguousarray(paley2_transform(q, use_sign_flip=self.use_sign_flip, seed=self.seed)[0], dtype=np.float32)

    def search(self, query: np.ndarray, top_k: int = 10, n_threads: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        self._consolidate()
        assert self.packed4 is not None and self.alpha4 is not None
        q_rot = self._prep_query(query)
        N = self.packed4.shape[0]
        k = min(top_k, N)
        out_idx = np.empty(k, dtype=np.int32)
        out_sc = np.empty(k, dtype=np.float32)
        _LIB.sph4_search_neon(
            self.packed4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.alpha4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            N,
            self.dim,
            q_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k,
            int(n_threads),
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out_idx, out_sc

    def search_batch(self, queries: np.ndarray, top_k: int = 10, n_threads: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        self._consolidate()
        assert self.packed4 is not None and self.alpha4 is not None
        Q = np.ascontiguousarray(queries, dtype=np.float32)
        if self.metric == "cosine":
            Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
        Q_rot = np.ascontiguousarray(paley2_transform(Q, use_sign_flip=self.use_sign_flip, seed=self.seed), dtype=np.float32)
        N, B = self.packed4.shape[0], Q.shape[0]
        k = min(top_k, N)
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
        return out_idx, out_sc

    def search_1bit(self, query: np.ndarray, top_k: int = 100, n_threads: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        self._consolidate()
        assert self.packed1 is not None and self.alpha1 is not None
        q_rot = self._prep_query(query)
        q_p1 = np.ascontiguousarray(np.packbits(q_rot >= 0.0))
        N = self.packed1.shape[0]
        k = min(top_k, N)
        out_idx = np.empty(k, dtype=np.int32)
        out_sc = np.empty(k, dtype=np.float32)
        _LIB.sph1_shortlist_neon(
            self.packed1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.alpha1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            N,
            self.dim,
            q_p1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            k,
            int(n_threads),
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out_idx, out_sc

    def search_cascade(
        self,
        query: np.ndarray,
        shortlist_m: int = 1000,
        top_k: int = 10,
        n_threads: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Two-stage cascade: 1-bit Popcount shortlist M -> 4-bit Zero-Unpack SDOT rerank -> top_k."""
        self._consolidate()
        assert self.packed1 is not None and self.packed4 is not None
        q_rot = self._prep_query(query)
        q_p1 = np.ascontiguousarray(np.packbits(q_rot >= 0.0))
        N = self.packed4.shape[0]
        k = min(top_k, N)
        out_idx = np.empty(k, dtype=np.int32)
        out_sc = np.empty(k, dtype=np.float32)
        _LIB.sph1_to_sph4_cascade_neon(
            self.packed1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.alpha1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.packed4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.alpha4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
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
        return out_idx, out_sc

    def save(self, path: str | Path) -> None:
        self._consolidate()
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": "DOT_SPHERICAL_VECDB_V2",
            "dim": self.dim,
            "metric": self.metric,
            "paley2_core": self.m_core,
            "pow2_factor": self.p_pow2,
            "use_sign_flip": self.use_sign_flip,
            "seed": self.seed,
            "ntotal": self.ntotal,
            "build_1bit": self.build_1bit,
        }
        (p / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self.packed4 is not None:
            np.save(p / "packed4.npy", self.packed4)
            np.save(p / "alpha4_fp16.npy", self.alpha4)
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
        )
        idx.packed4 = np.ascontiguousarray(np.load(p / "packed4.npy"))
        idx.alpha4 = np.ascontiguousarray(np.load(p / "alpha4_fp16.npy"), dtype=np.float16)
        if idx.build_1bit and (p / "packed1.npy").exists():
            idx.packed1 = np.ascontiguousarray(np.load(p / "packed1.npy"))
            idx.alpha1 = np.ascontiguousarray(np.load(p / "alpha1_fp16.npy"), dtype=np.float16)
        if (p / "metadata.json").exists():
            idx._meta = json.loads((p / "metadata.json").read_text(encoding="utf-8"))
        return idx


def fp32_search_neon(db: np.ndarray, q: np.ndarray, top_k: int = 10, n_threads: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    N, D = db.shape
    out_idx = np.empty(top_k, dtype=np.int32)
    out_sc = np.empty(top_k, dtype=np.float32)
    _LIB.fp32_search_neon(
        db.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        N,
        D,
        q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        top_k,
        int(n_threads),
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out_idx, out_sc
