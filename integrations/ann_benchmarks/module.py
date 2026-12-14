#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
erikbern/ann-benchmarks adapter for DOT Spherical VecDB (IVF-Paley4 & HNSW-Paley4).
License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
No patent license is granted for commercial use.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if (_REPO_ROOT / "spherical_index.py").exists() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from ann_benchmarks.algorithms.base import BaseANN  # type: ignore
except ImportError:
    class BaseANN:  # Standalone fallback for offline interface validation
        def done(self) -> None:
            pass

from spherical_index import SphericalHNSWIndex, SphericalIVFIndex


def _align_dim32(dim: int) -> int:
    return ((dim + 31) // 32) * 32


class DotSphericalVecDB(BaseANN):
    """
    erikbern/ann-benchmarks compliant wrapper supporting both single-query `query(v, n)`
    and multi-threaded `--batch` `batch_query(X, n)` execution.
    Zero padding on all dimensions divisible by 32 (128, 256, 384, 512, 768, 960, 1536, 2560, 3072).
    """

    def __init__(self, metric: str, method_param: Dict[str, Any]) -> None:
        if metric in ("angular", "cosine"):
            self._metric = "cosine"
        elif metric in ("ip", "dot", "mips"):
            self._metric = "mips"
        else:
            raise NotImplementedError(f"DOT Spherical VecDB supports angular/cosine and ip/mips, got {metric!r}")

        self.mode = str(method_param.get("mode", "hnsw")).lower()
        self.M = int(method_param.get("M", 16))
        self.ef_construction = int(method_param.get("ef_construction", 128))
        self.nlist = int(method_param.get("nlist", 512))
        self.use_apl = bool(method_param.get("use_apl", True))
        self.e8_residual = bool(method_param.get("e8_residual", False))
        self.fp16_rerank = bool(method_param.get("fp16_rerank", False))
        self.prefilter_1bit_m = int(method_param.get("prefilter_1bit_m", 0))
        self.rerank_k = int(method_param.get("rerank_k", 0))
        self.n_threads = int(method_param.get("n_threads", min(8, os.cpu_count() or 4)))

        self._raw_dim = 0
        self._eff_dim = 0
        self._query_param = 64
        self._index: Any = None
        self._batch_res: np.ndarray = np.empty((0, 0), dtype=np.int32)

    def _pad_if_needed(self, X: np.ndarray) -> np.ndarray:
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        if Xf.ndim == 1:
            if self._eff_dim == self._raw_dim:
                return Xf
            out = np.zeros(self._eff_dim, dtype=np.float32)
            out[: self._raw_dim] = Xf
            return out
        if self._eff_dim == self._raw_dim:
            return Xf
        out = np.zeros((Xf.shape[0], self._eff_dim), dtype=np.float32)
        out[:, : self._raw_dim] = Xf
        return out

    def fit(self, X: np.ndarray) -> None:
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        if Xf.ndim != 2 or Xf.shape[0] == 0 or Xf.shape[1] <= 0:
            raise ValueError(f"Expected non-empty 2D array in fit(), got shape {Xf.shape}")
        self._raw_dim = int(Xf.shape[1])
        self._eff_dim = _align_dim32(self._raw_dim)
        Xp = self._pad_if_needed(Xf)

        if self.mode == "hnsw":
            self._index = SphericalHNSWIndex(
                dim=self._eff_dim,
                M=self.M,
                ef_construction=self.ef_construction,
                metric=self._metric,
                use_apl=self.use_apl,
                build_e8_residual=self.e8_residual,
                build_fp16_rerank=self.fp16_rerank,
            )
            self._index.add(Xp, n_threads=self.n_threads)
        elif self.mode == "ivf":
            c_eff = min(self.nlist, max(1, Xp.shape[0] // 16))
            self._index = SphericalIVFIndex(
                dim=self._eff_dim,
                nlist=c_eff,
                metric=self._metric,
                use_apl=self.use_apl,
                build_1bit=(self.prefilter_1bit_m > 0),
                build_e8_residual=self.e8_residual,
                build_fp16_rerank=self.fp16_rerank,
            )
            self._index.add(Xp, n_threads=self.n_threads)
        else:
            raise ValueError(f"Unknown mode={self.mode!r}; expected 'hnsw' or 'ivf'")

    def set_query_arguments(self, query_param: Any) -> None:
        if isinstance(query_param, (tuple, list)):
            self._query_param = int(query_param[0])
            if len(query_param) >= 2:
                self.rerank_k = int(query_param[1])
        else:
            self._query_param = int(query_param)

    def query(self, v: np.ndarray, n: int) -> np.ndarray:
        if self._index is None:
            raise RuntimeError("DotSphericalVecDB.query() called before fit()")
        q = self._pad_if_needed(v)
        if self.mode == "hnsw":
            ids, _ = self._index.search(q, top_k=n, ef_search=self._query_param, rerank_k=self.rerank_k)
        else:
            ids, _ = self._index.search(
                q,
                top_k=n,
                nprobe=self._query_param,
                prefilter_1bit_m=self.prefilter_1bit_m,
                rerank_k=self.rerank_k,
                n_threads=1,
            )
        return ids[ids >= 0]

    def batch_query(self, X: np.ndarray, n: int) -> None:
        if self._index is None:
            raise RuntimeError("DotSphericalVecDB.batch_query() called before fit()")
        Qp = self._pad_if_needed(X)
        if self.mode == "hnsw":
            self._batch_res, _ = self._index.search_batch(
                Qp, top_k=n, ef_search=self._query_param, rerank_k=self.rerank_k, n_threads=self.n_threads
            )
        else:
            self._batch_res, _ = self._index.search_batch(
                Qp,
                top_k=n,
                nprobe=self._query_param,
                prefilter_1bit_m=self.prefilter_1bit_m,
                rerank_k=self.rerank_k,
                n_threads=self.n_threads,
            )

    def get_batch_results(self) -> Iterable[np.ndarray]:
        return [row[row >= 0] for row in self._batch_res]

    def get_index_ram_bytes(self) -> int:
        return int(self._index.ram_bytes) if self._index is not None else 0

    def __str__(self) -> str:
        tag = f"M={self.M},efc={self.ef_construction},ef={self._query_param}" if self.mode == "hnsw" else f"C={self.nlist},nprobe={self._query_param}"
        extra = "+E8" if self.e8_residual else ("+FP16" if self.fp16_rerank else "")
        return f"DotSphericalVecDB({self.mode}{extra},{tag})"
