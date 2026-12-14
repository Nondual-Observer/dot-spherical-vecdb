#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vector Index Benchmark for Embeddings (VIBE: https://github.com/vector-index-bench/vibe)
adapter for DOT Spherical VecDB (HNSW-Paley4 & IVF-Paley4).

Implements VIBE's single-core `prepare_query` / `run_prepared_query` /
`get_prepared_query_results` hooks using reusable zero-allocation C++/NumPy buffers
while performing 100% of query normalization, APL cone unwarping, Paley-II
transform, and SIMD traversal inside the timed search call.

License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
No patent license is granted for commercial use.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_REPO_ROOT = Path(__file__).resolve().parents[2]
if (_REPO_ROOT / "spherical_index.py").exists() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_OPT_REPO = Path("/opt/dot-spherical-vecdb")
if (_OPT_REPO / "spherical_index.py").exists() and str(_OPT_REPO) not in sys.path:
    sys.path.insert(0, str(_OPT_REPO))

try:
    from vibe.algorithms.base.module import BaseANN  # type: ignore
except ImportError:

    class BaseANN:  # Standalone fallback when VIBE is not installed
        def get_memory_usage(self) -> Optional[float]:
            try:
                import psutil

                return float(psutil.Process().memory_full_info().uss) / 1024.0
            except Exception:
                return None

        def batch_query(self, X: np.ndarray, n: int) -> None:
            self.res = [self.query(q, n) for q in X]

        def get_batch_results(self) -> Any:
            return self.res

        def get_additional(self) -> Dict[str, Any]:
            return {}


from spherical_index import SphericalHNSWIndex, SphericalIVFIndex


def _align_dim32(dim: int) -> int:
    return ((int(dim) + 31) // 32) * 32


def _map_vibe_metric(metric: str) -> str:
    m = str(metric).lower()
    if m in ("cosine", "normalized", "angular"):
        return "cosine"
    if m in ("ip", "dot", "mips"):
        return "mips"
    raise NotImplementedError(
        f"DOT Spherical VecDB supports cosine/normalized/ip metrics, got {metric!r}"
    )


class _DotSphericalVIBEBase(BaseANN):
    """Shared VIBE adapter base with single-core build and prepared-query lifecycle."""

    def __init__(self, metric: str, n_threads: int = 1) -> None:
        self._vibe_metric = str(metric).lower()
        self._metric = _map_vibe_metric(metric)
        self.n_threads = max(1, int(n_threads))
        self._raw_dim = 0
        self._eff_dim = 0
        self._index: Any = None
        self._prep_buf: Any = None
        self._prep_k = 0
        self._prep_nres = 0
        self._batch_res: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._batch_X: Optional[np.ndarray] = None
        self._batch_k = 0
        self.res: Any = None
        self.name = "DotSphericalVecDB"

    def _pad_batch_if_needed(self, X: np.ndarray) -> np.ndarray:
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        if Xf.ndim != 2 or Xf.shape[0] == 0 or Xf.shape[1] <= 0:
            raise ValueError(f"Expected non-empty 2D float32 array, got shape {Xf.shape}")
        if self._eff_dim == self._raw_dim:
            return Xf
        out = np.zeros((Xf.shape[0], self._eff_dim), dtype=np.float32)
        out[:, : self._raw_dim] = Xf
        return out

    def supports_prepared_queries(self) -> bool:
        return True

    def prepare_query(self, v: np.ndarray, n: int) -> None:
        if self._index is None:
            raise RuntimeError(f"{self.__class__.__name__}.prepare_query() called before fit()")
        kk = max(1, int(n))
        if self._prep_buf is None:
            self._prep_buf = self._index.new_prepared_buffer(top_k=kk)
        self._prep_k = kk
        self._prep_buf.stage_raw(v, raw_dim=self._raw_dim)

    def get_prepared_query_results(self) -> np.ndarray:
        if self._prep_nres <= 0 or self._prep_buf is None:
            return np.empty(0, dtype=np.int32)
        ids = self._prep_buf.out_idx[: self._prep_nres]
        valid = ids[ids >= 0]
        return valid.copy()

    def query(self, v: np.ndarray, n: int) -> np.ndarray:
        self.prepare_query(v, n)
        self.run_prepared_query()
        return self.get_prepared_query_results()

    def prepare_batch_query(self, X: np.ndarray, n: int) -> None:
        if self._index is None:
            raise RuntimeError(f"{self.__class__.__name__}.prepare_batch_query() called before fit()")
        self._batch_X = self._pad_batch_if_needed(X)
        self._batch_k = max(1, int(n))

    def batch_query(self, X: np.ndarray, n: int) -> None:
        self.prepare_batch_query(X, n)
        self.run_batch_query()

    def get_batch_results(self) -> Iterable[np.ndarray]:
        self.res = [row[row >= 0] for row in self._batch_res]
        return self.res

    def get_additional(self) -> Dict[str, Any]:
        return {
            "index_ram_bytes": int(self._index.ram_bytes) if self._index is not None else 0,
            "raw_dim": int(self._raw_dim),
            "eff_dim": int(self._eff_dim),
        }

    def done(self) -> None:
        self._prep_buf = None
        self._index = None


class DotSphericalHNSW(_DotSphericalVIBEBase):
    """VIBE HNSW-Paley4 adapter (100% compressed-domain 4-bit graph, optional E8/FP16 rerank)."""

    def __init__(
        self,
        metric: str,
        M: int = 16,
        ef_construction: int = 160,
        e8_residual: bool = False,
        fp16_rerank: bool = False,
        use_apl: bool = True,
    ) -> None:
        super().__init__(metric, n_threads=1)
        self.M = int(M)
        self.ef_construction = int(ef_construction)
        self.e8_residual = bool(e8_residual)
        self.fp16_rerank = bool(fp16_rerank)
        self.use_apl = bool(use_apl)
        self._ef_search = 64
        self._rerank_k = 0
        self.name = f"DotSphericalHNSW(M={self.M},efc={self.ef_construction},e8={int(self.e8_residual)},fp16={int(self.fp16_rerank)})"

    def fit(self, X: np.ndarray) -> None:
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        if Xf.ndim != 2 or Xf.shape[0] == 0 or Xf.shape[1] <= 0:
            raise ValueError(f"Expected non-empty 2D float32 array in fit(), got {Xf.shape}")
        self._raw_dim = int(Xf.shape[1])
        self._eff_dim = _align_dim32(self._raw_dim)
        Xp = self._pad_batch_if_needed(Xf)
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
        self._prep_buf = self._index.new_prepared_buffer(top_k=100)

    def set_query_arguments(self, ef_search: Any, rerank_k: int = 0) -> None:
        if isinstance(ef_search, (tuple, list)):
            self._ef_search = int(ef_search[0])
            self._rerank_k = int(ef_search[1]) if len(ef_search) >= 2 else int(rerank_k)
        else:
            self._ef_search = int(ef_search)
            self._rerank_k = int(rerank_k)
        self.name = (
            f"DotSphericalHNSW(M={self.M},efc={self.ef_construction},"
            f"e8={int(self.e8_residual)},fp16={int(self.fp16_rerank)},"
            f"ef={self._ef_search},rr={self._rerank_k})"
        )

    def run_prepared_query(self) -> None:
        if self._index is None or self._prep_buf is None:
            raise RuntimeError("run_prepared_query() called before prepare_query()")
        self._prep_nres = self._index.run_prepared_query(
            self._prep_buf,
            top_k=self._prep_k,
            ef_search=self._ef_search,
            rerank_k=self._rerank_k,
        )

    def run_batch_query(self) -> None:
        if self._index is None or self._batch_X is None:
            raise RuntimeError("run_batch_query() called before prepare_batch_query()")
        self._batch_res, _ = self._index.search_batch(
            self._batch_X,
            top_k=self._batch_k,
            ef_search=self._ef_search,
            rerank_k=self._rerank_k,
            n_threads=self.n_threads,
        )


class DotSphericalIVF(_DotSphericalVIBEBase):
    """VIBE IVF-Paley4 adapter (cluster-routed 4-bit scan, optional 1b/E8/FP16)."""

    def __init__(
        self,
        metric: str,
        nlist: int = 1024,
        build_1bit: bool = False,
        e8_residual: bool = True,
        fp16_rerank: bool = False,
        use_apl: bool = True,
    ) -> None:
        super().__init__(metric, n_threads=1)
        self.nlist = int(nlist)
        self.build_1bit = bool(build_1bit)
        self.e8_residual = bool(e8_residual)
        self.fp16_rerank = bool(fp16_rerank)
        self.use_apl = bool(use_apl)
        self._nprobe = 32
        self._rerank_k = 0
        self._prefilter_1bit_m = 0
        self.name = f"DotSphericalIVF(C={self.nlist},e8={int(self.e8_residual)},fp16={int(self.fp16_rerank)})"

    def fit(self, X: np.ndarray) -> None:
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        if Xf.ndim != 2 or Xf.shape[0] == 0 or Xf.shape[1] <= 0:
            raise ValueError(f"Expected non-empty 2D float32 array in fit(), got {Xf.shape}")
        self._raw_dim = int(Xf.shape[1])
        self._eff_dim = _align_dim32(self._raw_dim)
        Xp = self._pad_batch_if_needed(Xf)
        c_eff = min(self.nlist, max(1, Xp.shape[0] // 16))
        self.nlist = c_eff
        self._index = SphericalIVFIndex(
            dim=self._eff_dim,
            nlist=c_eff,
            metric=self._metric,
            use_apl=self.use_apl,
            build_1bit=self.build_1bit,
            build_e8_residual=self.e8_residual,
            build_fp16_rerank=self.fp16_rerank,
        )
        self._index.add(Xp, n_threads=self.n_threads)
        self._prep_buf = self._index.new_prepared_buffer(top_k=100)

    def set_query_arguments(self, nprobe: Any, rerank_k: int = 0, prefilter_1bit_m: int = 0) -> None:
        if isinstance(nprobe, (tuple, list)):
            self._nprobe = int(nprobe[0])
            self._rerank_k = int(nprobe[1]) if len(nprobe) >= 2 else int(rerank_k)
            self._prefilter_1bit_m = int(nprobe[2]) if len(nprobe) >= 3 else int(prefilter_1bit_m)
        else:
            self._nprobe = int(nprobe)
            self._rerank_k = int(rerank_k)
            self._prefilter_1bit_m = int(prefilter_1bit_m)
        self.name = (
            f"DotSphericalIVF(C={self.nlist},e8={int(self.e8_residual)},fp16={int(self.fp16_rerank)},"
            f"np={self._nprobe},rr={self._rerank_k})"
        )

    def run_prepared_query(self) -> None:
        if self._index is None or self._prep_buf is None:
            raise RuntimeError("run_prepared_query() called before prepare_query()")
        self._prep_nres = self._index.run_prepared_query(
            self._prep_buf,
            top_k=self._prep_k,
            nprobe=self._nprobe,
            prefilter_1bit_m=self._prefilter_1bit_m,
            rerank_k=self._rerank_k,
            n_threads=self.n_threads,
        )

    def run_batch_query(self) -> None:
        if self._index is None or self._batch_X is None:
            raise RuntimeError("run_batch_query() called before prepare_batch_query()")
        self._batch_res, _ = self._index.search_batch(
            self._batch_X,
            top_k=self._batch_k,
            nprobe=self._nprobe,
            prefilter_1bit_m=self._prefilter_1bit_m,
            rerank_k=self._rerank_k,
            n_threads=self.n_threads,
        )
