#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
zilliztech/VectorDBBench client adapter for DOT Spherical VecDB
(compatible with Performance1536D500K / Performance1536D50K OpenAI-1536 and Cohere-768).

Supports VectorDBBench's multi-process lifecycle:
  Process 1: `with client.init(): client.insert_embeddings(...); client.optimize()` -> persists `.svdbhnsw`/`.svdbivf`
  Process 2: `with client.init(): client.search_embedding(query, k)` -> auto-loads persisted index!

License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
No patent license is granted for commercial use.
"""
from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if (_REPO_ROOT / "spherical_index.py").exists() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from spherical_index import SphericalHNSWIndex, SphericalIVFIndex


class DotSphericalVectorDBClient:
    """Drop-in `VectorDB` client compatible with `vectordb_bench.backend.clients.api.VectorDB`."""

    def __init__(
        self,
        dim: int,
        db_path: str | Path = "./vdbb_dot_spherical_store",
        metric_type: str = "COSINE",
        mode: str = "hnsw",
        M: int = 16,
        ef_construction: int = 128,
        ef_search: int = 96,
        nlist: int = 512,
        nprobe: int = 32,
        e8_residual: bool = True,
        fp16_rerank: bool = False,
        rerank_k: int = 80,
        drop_old: bool = False,
        n_threads: int = 0,
    ) -> None:
        self.dim = int(dim)
        if self.dim <= 0:
            raise ValueError(f"dim must be positive, got {self.dim}")
        self._eff_dim = ((self.dim + 31) // 32) * 32
        self.db_path = Path(db_path)
        self.metric = "mips" if str(metric_type).upper() in ("IP", "MIPS", "DOT") else "cosine"
        self.mode = mode.lower()
        self.M = int(M)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.nlist = int(nlist)
        self.nprobe = int(nprobe)
        self.e8_residual = bool(e8_residual)
        self.fp16_rerank = bool(fp16_rerank)
        self.rerank_k = int(rerank_k)
        self.n_threads = int(n_threads) if n_threads > 0 else min(8, os.cpu_count() or 4)

        self._index: Any = None
        self._id_map: Optional[np.ndarray] = None
        self._pending_ids: List[int] = []
        self._dirty: bool = False

        if drop_old and self.db_path.exists():
            for f in self.db_path.glob("*"):
                if f.is_file():
                    f.unlink()

    def need_normalize_cosine(self) -> bool:
        return False  # Handled natively inside DOT Spherical VecDB!

    @contextmanager
    def init(self):
        self.db_path.mkdir(parents=True, exist_ok=True)
        manifest = self.db_path / "manifest.json"
        if manifest.exists():
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            if "HNSW" in meta.get("format", ""):
                self._index = SphericalHNSWIndex.load(self.db_path)
                self.mode = "hnsw"
            else:
                self._index = SphericalIVFIndex.load(self.db_path)
                self.mode = "ivf"
            self._eff_dim = self._index.dim
            id_file = self.db_path / "ext_ids.npy"
            if id_file.exists():
                self._id_map = np.load(id_file, allow_pickle=False)
                self._pending_ids = self._id_map.tolist()
        else:
            if self.mode == "hnsw":
                self._index = SphericalHNSWIndex(
                    dim=self._eff_dim,
                    M=self.M,
                    ef_construction=self.ef_construction,
                    metric=self.metric,
                    use_apl=True,
                    build_e8_residual=self.e8_residual,
                    build_fp16_rerank=self.fp16_rerank,
                )
            else:
                self._index = SphericalIVFIndex(
                    dim=self._eff_dim,
                    nlist=self.nlist,
                    metric=self.metric,
                    use_apl=True,
                    build_e8_residual=self.e8_residual,
                    build_fp16_rerank=self.fp16_rerank,
                )
            self._pending_ids = []
            self._id_map = None
        self._dirty = False
        try:
            yield self
        finally:
            if self._dirty and self._index is not None and self._index.ntotal > 0:
                self.optimize()
            self._index = None

    def _pad_if_needed(self, arr: np.ndarray) -> np.ndarray:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if self._eff_dim == self.dim:
            return a
        if a.ndim == 1:
            out = np.zeros(self._eff_dim, dtype=np.float32)
            out[: self.dim] = a
            return out
        out = np.zeros((a.shape[0], self._eff_dim), dtype=np.float32)
        out[:, : self.dim] = a
        return out

    def insert_embeddings(
        self,
        embeddings: Iterable[Iterable[float]],
        metadata: Optional[List[int]] = None,
        **kwargs: Any,
    ) -> Tuple[int, Optional[Exception]]:
        try:
            if self._index is None:
                raise RuntimeError("insert_embeddings() called outside init() context")
            arr = np.asarray(embeddings, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.ndim != 2 or arr.shape[1] != self.dim:
                raise ValueError(f"Expected embeddings of shape (N, {self.dim}), got {arr.shape}")
            n = int(arr.shape[0])
            if n == 0:
                return 0, None
            if metadata is not None and len(metadata) != n:
                raise ValueError(f"metadata length {len(metadata)} != embeddings count {n}")
            base = self._index.ntotal
            arr_p = self._pad_if_needed(arr)
            # Atomic commit: mutate external ID map ONLY after C++ index add() succeeds!
            self._index.add(arr_p, n_threads=self.n_threads)
            if metadata is not None:
                self._pending_ids.extend(int(x) for x in metadata)
            else:
                self._pending_ids.extend(range(base, base + n))
            self._id_map = np.asarray(self._pending_ids, dtype=np.int64)
            self._dirty = True
            return n, None
        except Exception as exc:
            return 0, exc

    def optimize(self, data_size: Optional[int] = None) -> None:
        if self._index is not None and self._index.ntotal > 0:
            self._index.save(self.db_path)
            if self._pending_ids:
                self._id_map = np.asarray(self._pending_ids, dtype=np.int64)
                np.save(self.db_path / "ext_ids.npy", self._id_map)
            self._dirty = False

    def search_embedding(
        self,
        query: Iterable[float],
        k: int = 100,
        filters: Optional[dict] = None,
        timeout: Optional[int] = None,
    ) -> List[int]:
        if self._index is None:
            raise RuntimeError("search_embedding() called outside init() context")
        q = np.asarray(query, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self.dim:
            raise ValueError(f"Expected 1D query of length {self.dim}, got {q.shape}")
        q_p = self._pad_if_needed(q)
        if self.mode == "hnsw":
            ef = max(self.ef_search, k)
            ids, _ = self._index.search(q_p, top_k=k, ef_search=ef, rerank_k=max(self.rerank_k, k if self.e8_residual else 0))
        else:
            ids, _ = self._index.search(
                q_p, top_k=k, nprobe=self.nprobe, rerank_k=max(self.rerank_k, k if self.e8_residual else 0), n_threads=1
            )
        valid = ids[ids >= 0]
        if self._id_map is not None:
            return [int(self._id_map[i]) for i in valid]
        return [int(i) for i in valid]
