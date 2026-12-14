#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
zilliztech/VectorDBBench client adapter for DOT Spherical VecDB
(compatible with upstream `vectordb_bench.backend.clients.api.VectorDB`).

Supports VectorDBBench's multi-process lifecycle:
  Process 1: `with client.init(): client.insert_embeddings(...); client.optimize()` -> persists `.svdbhnsw`/`.svdbivf`
  Process 2: `with client.init(): client.search_embedding(query, k)` -> auto-loads persisted index!

License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
No patent license is granted for commercial use.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, Iterable, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if (_REPO_ROOT / "spherical_index.py").exists() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from vectordb_bench.backend.clients.api import (  # type: ignore
        DBCaseConfig,
        IndexType,
        VectorDB,
    )
    from vectordb_bench.backend.filter import FilterOp  # type: ignore
    from vectordb_bench.backend.payload import PayloadProfile  # type: ignore
except ImportError:
    from abc import ABC
    from enum import StrEnum

    class FilterOp(StrEnum):
        NonFilter = "NonFilter"

    class PayloadProfile(StrEnum):
        IDS_ONLY = "ids_only"

    class DBCaseConfig:
        pass

    class IndexType(StrEnum):
        HNSW = "HNSW"

    class VectorDB(ABC):
        supported_filter_types: list[Any] = [FilterOp.NonFilter]
        name: str = ""
        supports_batch_search: bool = False
        thread_safe: bool = True

        def need_normalize_cosine(self) -> bool:
            return False


from spherical_index import SphericalHNSWIndex, SphericalIVFIndex

from .config import (
    DotSphericalConfig,
    DotSphericalE8Config,
    DotSphericalIndexConfig,
    _dot_spherical_case_config,
)


def _norm_metric(metric_type: Any) -> str:
    mt = str(metric_type.value if hasattr(metric_type, "value") else metric_type).upper()
    if mt in ("IP", "MIPS", "DOT", "DP"):
        return "mips"
    if mt in ("COSINE", "ANGULAR", "NORMALIZED"):
        return "cosine"
    msg = f"DOT Spherical VecDB supports COSINE and IP/MIPS metrics, got {metric_type!r}"
    raise ValueError(msg)


class DotSphericalVecDB(VectorDB):
    """
    Upstream `zilliztech/VectorDBBench` client (`vectordb_bench.backend.clients.api.VectorDB`).
    Implements single-query (`search_embedding`), batch-query (`search_embeddings`),
    and multi-process persistence over packed 4-bit Paley-II HNSW / IVF indices.
    """

    name: str = "DotSphericalVecDB"
    supports_batch_search: bool = True
    thread_safe: bool = False
    supported_filter_types: list[Any] = [FilterOp.NonFilter]

    @classmethod
    def config_cls(cls) -> type[DotSphericalConfig]:
        return DotSphericalConfig

    @classmethod
    def case_config_cls(cls, index_type: IndexType | None = None) -> type[DotSphericalIndexConfig]:
        return _dot_spherical_case_config.get(index_type, DotSphericalE8Config)

    def __init__(
        self,
        dim: int,
        db_config: dict[str, Any] | DotSphericalConfig | None = None,
        db_case_config: DBCaseConfig | None = None,
        collection_name: str = "dot_spherical_vdbb",
        drop_old: bool = False,
        **kwargs: Any,
    ) -> None:
        self.dim = int(dim)
        if self.dim <= 0:
            msg = f"dim must be positive, got {self.dim}"
            raise ValueError(msg)
        self._eff_dim = ((self.dim + 31) // 32) * 32
        self.collection_name = str(collection_name or "")

        if db_config is None:
            cfg: dict[str, Any] = {}
        elif isinstance(db_config, DotSphericalConfig):
            cfg = db_config.to_dict()
        else:
            cfg = dict(db_config)
        self.db_config = cfg
        self.case_config = db_case_config

        base_dir = Path(str(cfg.get("db_path") or kwargs.get("db_path") or "/tmp/dot_spherical_vdbb_store"))
        self.db_path = (base_dir / self.collection_name) if self.collection_name else base_dir

        idx_p = db_case_config.index_param() if db_case_config is not None else {}
        srch_p = db_case_config.search_param() if db_case_config is not None else {}

        raw_metric = idx_p.get("metric_type", kwargs.get("metric_type", "COSINE"))
        self.metric = _norm_metric(raw_metric)
        self.mode = str(idx_p.get("mode", kwargs.get("mode", "hnsw"))).lower()
        self.M = int(idx_p.get("M", kwargs.get("M", 16)))
        self.ef_construction = int(idx_p.get("ef_construction", kwargs.get("ef_construction", 160)))
        self.nlist = int(idx_p.get("nlist", kwargs.get("nlist", 512)))
        self.use_apl = bool(idx_p.get("use_apl", kwargs.get("use_apl", True)))
        self.build_1bit = bool(idx_p.get("build_1bit", kwargs.get("build_1bit", False)))
        self.e8_residual = bool(idx_p.get("e8_residual", kwargs.get("e8_residual", True)))
        self.fp16_rerank = bool(idx_p.get("fp16_rerank", kwargs.get("fp16_rerank", False)))

        self.ef_search = int(srch_p.get("ef_search", kwargs.get("ef_search", 96)))
        self.nprobe = int(srch_p.get("nprobe", kwargs.get("nprobe", 32)))
        self.prefilter_1bit_m = int(srch_p.get("prefilter_1bit_m", kwargs.get("prefilter_1bit_m", 0)))
        self.rerank_k = int(srch_p.get("rerank_k", kwargs.get("rerank_k", 96 if self.e8_residual else 0)))

        cfg_threads = int(cfg.get("num_threads") or kwargs.get("n_threads") or 0)
        self.n_threads = cfg_threads if cfg_threads > 0 else min(8, os.cpu_count() or 4)

        self._index: Any = None
        self._prep_buf: Any = None
        self._id_map: Optional[np.ndarray] = None
        self._pending_ids: list[int] = []
        self._dirty: bool = False

        if drop_old and self.db_path.exists():
            for f in self.db_path.glob("*"):
                if f.is_file():
                    f.unlink()

    def copy_for_thread(self) -> "DotSphericalVecDB":
        """Create an isolated worker copy that reloads the persisted index on `init()`."""
        cloned = copy.copy(self)
        cloned._index = None
        cloned._prep_buf = None
        cloned._dirty = False
        return cloned

    def need_normalize_cosine(self) -> bool:
        return False

    @contextmanager
    def init(self) -> Generator["DotSphericalVecDB", None, None]:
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
            self.metric = self._index.metric
            self.e8_residual = self._index.build_e8_residual
            self.fp16_rerank = self._index.build_fp16_rerank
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
                    use_apl=self.use_apl,
                    build_e8_residual=self.e8_residual,
                    build_fp16_rerank=self.fp16_rerank,
                )
            elif self.mode == "ivf":
                self._index = SphericalIVFIndex(
                    dim=self._eff_dim,
                    nlist=self.nlist,
                    metric=self.metric,
                    use_apl=self.use_apl,
                    build_1bit=self.build_1bit,
                    build_e8_residual=self.e8_residual,
                    build_fp16_rerank=self.fp16_rerank,
                )
            else:
                msg = f"Unsupported mode={self.mode!r}; expected 'hnsw' or 'ivf'"
                raise ValueError(msg)
            self._pending_ids = []
            self._id_map = None
        self._prep_buf = None
        self._dirty = False
        try:
            yield self
        finally:
            if self._dirty and self._index is not None and self._index.ntotal > 0:
                self.optimize()
            self._prep_buf = None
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
        metadata: Optional[list[int]] = None,
        labels_data: Optional[list[str]] = None,
        tenant_labels_data: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> tuple[int, Optional[Exception]]:
        try:
            if self._index is None:
                msg = "insert_embeddings() called outside init() context"
                raise RuntimeError(msg)
            arr = np.asarray(embeddings, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.ndim != 2 or arr.shape[1] != self.dim:
                msg = f"Expected embeddings of shape (N, {self.dim}), got {arr.shape}"
                raise ValueError(msg)
            n = int(arr.shape[0])
            if n == 0:
                return 0, None
            if metadata is not None and len(metadata) != n:
                msg = f"metadata length {len(metadata)} != embeddings count {n}"
                raise ValueError(msg)
            base = self._index.ntotal
            arr_p = self._pad_if_needed(arr)
            # Atomic commit: mutate external ID map ONLY after C++ index add() succeeds!
            self._index.add(arr_p, n_threads=self.n_threads)
            if metadata is not None:
                self._pending_ids.extend(int(x) for x in metadata)
            else:
                self._pending_ids.extend(range(base, base + n))
            self._id_map = np.asarray(self._pending_ids, dtype=np.int64)
            self._prep_buf = None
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

    def _effective_rerank_k(self, k: int) -> int:
        if self.e8_residual or self.fp16_rerank:
            return max(self.rerank_k, int(k))
        return int(self.rerank_k)

    def _map_ids(self, valid: np.ndarray) -> list[int]:
        if self._id_map is not None:
            return [int(self._id_map[i]) for i in valid]
        return [int(i) for i in valid]

    def search_embedding(
        self,
        query: Iterable[float],
        k: int = 100,
        payload_profile: Any = PayloadProfile.IDS_ONLY,
        tenant: Optional[str] = None,
        **kwargs: Any,
    ) -> list[int]:
        if self._index is None:
            msg = "search_embedding() called outside init() context"
            raise RuntimeError(msg)
        q = np.asarray(query, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self.dim:
            msg = f"Expected 1D query of length {self.dim}, got {q.shape}"
            raise ValueError(msg)
        kk = max(1, int(k))
        if self._prep_buf is None:
            self._prep_buf = self._index.new_prepared_buffer(top_k=kk)
        self._prep_buf.stage_raw(q, raw_dim=self.dim)
        rr = self._effective_rerank_k(kk)
        if self.mode == "hnsw":
            nres = self._index.run_prepared_query(
                self._prep_buf,
                top_k=kk,
                ef_search=max(self.ef_search, kk),
                rerank_k=rr,
            )
        else:
            nres = self._index.run_prepared_query(
                self._prep_buf,
                top_k=kk,
                nprobe=self.nprobe,
                prefilter_1bit_m=self.prefilter_1bit_m,
                rerank_k=rr,
                n_threads=1,
            )
        ids = self._prep_buf.out_idx[:nres]
        return self._map_ids(ids[ids >= 0])

    def search_embeddings(
        self,
        queries: Iterable[Iterable[float]],
        k: int = 100,
        payload_profile: Any = PayloadProfile.IDS_ONLY,
        tenant: Optional[str] = None,
        **kwargs: Any,
    ) -> list[list[int]]:
        if self._index is None:
            msg = "search_embeddings() called outside init() context"
            raise RuntimeError(msg)
        Q = np.asarray(queries, dtype=np.float32)
        if Q.ndim == 1:
            Q = Q[None, :]
        if Q.ndim != 2 or Q.shape[1] != self.dim:
            msg = f"Expected queries of shape (B, {self.dim}), got {Q.shape}"
            raise ValueError(msg)
        kk = max(1, int(k))
        Qp = self._pad_if_needed(Q)
        rr = self._effective_rerank_k(kk)
        if self.mode == "hnsw":
            ids_mat, _ = self._index.search_batch(
                Qp,
                top_k=kk,
                ef_search=max(self.ef_search, kk),
                rerank_k=rr,
                n_threads=self.n_threads,
            )
        else:
            ids_mat, _ = self._index.search_batch(
                Qp,
                top_k=kk,
                nprobe=self.nprobe,
                prefilter_1bit_m=self.prefilter_1bit_m,
                rerank_k=rr,
                n_threads=self.n_threads,
            )
        return [self._map_ids(row[row >= 0]) for row in ids_mat]


class DotSphericalVectorDBClient(DotSphericalVecDB):
    """Backwards-compatible standalone VectorDBBench client constructor."""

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
        cfg = DotSphericalConfig(db_path=str(db_path), num_threads=int(n_threads))
        case_cfg = DotSphericalIndexConfig(
            metric_type=str(metric_type),
            mode=str(mode).lower(),
            M=int(M),
            ef_construction=int(ef_construction),
            ef_search=int(ef_search),
            nlist=int(nlist),
            nprobe=int(nprobe),
            e8_residual=bool(e8_residual),
            fp16_rerank=bool(fp16_rerank),
            rerank_k=int(rerank_k),
        )
        super().__init__(
            dim=dim,
            db_config=cfg,
            db_case_config=case_cfg,
            collection_name="",
            drop_old=drop_old,
        )
