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
    from enum import Enum

    class _CompatStrEnum(str, Enum):
        """Python 3.9/3.10-compatible StrEnum fallback."""

        def __str__(self) -> str:
            return str(self.value)

    class FilterOp(_CompatStrEnum):
        NonFilter = "NonFilter"

    class PayloadProfile(_CompatStrEnum):
        IDS_ONLY = "ids_only"

    class DBCaseConfig:
        pass

    class IndexType(_CompatStrEnum):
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
    _default_vdbb_dir,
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
    thread_safe: bool = True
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

        base_dir = Path(str(cfg.get("db_path") or kwargs.get("db_path") or _default_vdbb_dir()))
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

        self.use_mmap: bool = bool(cfg.get("mmap", kwargs.get("mmap", False)))
        self._index: Any = None
        self._prep_buf: Any = None
        self._id_chunks: list[np.ndarray] = []
        self._id_map_cache: Optional[np.ndarray] = None
        self._dirty: bool = False

        if drop_old and self.db_path.exists():
            _artifact_names = {"manifest.json", "metadata.json", "ext_ids.npy"}
            _artifact_exts = {".svdbflt", ".svdbivf", ".svdbhnsw", ".svdb3"}
            for f in self.db_path.iterdir():
                if not f.is_file():
                    continue
                if f.name in _artifact_names or f.suffix in _artifact_exts or f.name.startswith("dot_spherical"):
                    f.unlink()

    @property
    def _id_map(self) -> Optional[np.ndarray]:
        if self._id_map_cache is not None:
            return self._id_map_cache
        if not self._id_chunks:
            return None
        self._id_map_cache = (
            self._id_chunks[0] if len(self._id_chunks) == 1 else np.concatenate(self._id_chunks)
        )
        return self._id_map_cache

    def copy_for_thread(self) -> "DotSphericalVecDB":
        """Create an isolated worker copy that opens the persisted index via zero-copy `mmap=True` on `init()`."""
        if self._dirty and self._index is not None and self._index.ntotal > 0 and not self._index.is_readonly:
            self.optimize()
        cloned = copy.copy(self)
        cloned.use_mmap = True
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
                self._index = SphericalHNSWIndex.load(self.db_path, mmap=self.use_mmap)
                self.mode = "hnsw"
            else:
                self._index = SphericalIVFIndex.load(self.db_path, mmap=self.use_mmap)
                self.mode = "ivf"
            self._eff_dim = getattr(self._index, "eff_dim", self._index.dim)
            self.metric = self._index.metric
            self.e8_residual = self._index.build_e8_residual
            self.fp16_rerank = self._index.build_fp16_rerank
            id_file = self.db_path / "ext_ids.npy"
            if not getattr(self._index, "_has_custom_ids", False) and id_file.exists():
                loaded_ids = np.load(id_file, allow_pickle=False)
                self._id_chunks = [loaded_ids]
                self._id_map_cache = loaded_ids
            else:
                self._id_chunks = []
                self._id_map_cache = None
        else:
            if self.mode == "hnsw":
                self._index = SphericalHNSWIndex(
                    dim=self.dim,
                    M=self.M,
                    ef_construction=self.ef_construction,
                    metric=self.metric,
                    use_apl=self.use_apl,
                    build_e8_residual=self.e8_residual,
                    build_fp16_rerank=self.fp16_rerank,
                )
            elif self.mode == "ivf":
                self._index = SphericalIVFIndex(
                    dim=self.dim,
                    nlist=self.nlist,
                    metric=self.metric,
                    use_apl=self.use_apl,
                    build_1bit=self.build_1bit,
                    build_e8_residual=self.e8_residual,
                    build_fp16_rerank=self.fp16_rerank,
                    auto_train_threshold=32768,
                )
            else:
                msg = f"Unsupported mode={self.mode!r}; expected 'hnsw' or 'ivf'"
                raise ValueError(msg)
            self._eff_dim = getattr(self._index, "eff_dim", self._index.dim)
            self._id_chunks = []
            self._id_map_cache = None
        self._prep_buf = None
        self._dirty = False
        try:
            yield self
        finally:
            if self._dirty and self._index is not None and self._index.ntotal > 0 and not self._index.is_readonly:
                self.optimize()
            self._prep_buf = None
            self._index = None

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
            arr_c = np.ascontiguousarray(arr, dtype=np.float32)
            id_arr = (
                np.ascontiguousarray(np.asarray(metadata, dtype=np.int64))
                if metadata is not None
                else np.arange(base, base + n, dtype=np.int64)
            )
            # Atomic commit in C++: stores native 64-bit external IDs directly inside SVDB3 container!
            self._index.add(arr_c, n_threads=self.n_threads, ids=id_arr)
            self._id_chunks.append(id_arr)
            self._id_map_cache = None
            self._prep_buf = None
            self._dirty = True
            return n, None
        except Exception as exc:
            return 0, exc

    def optimize(self, data_size: Optional[int] = None) -> None:
        if self._index is not None and self._index.ntotal > 0 and not self._index.is_readonly:
            self._index.save(self.db_path)
            self._dirty = False

    def _effective_rerank_k(self, k: int) -> int:
        if self.e8_residual or self.fp16_rerank:
            return max(self.rerank_k, int(k))
        return int(self.rerank_k)

    def _map_ids(self, valid: np.ndarray) -> list[int]:
        if not getattr(self._index, "_has_custom_ids", False) and self._id_map is not None:
            m = self._id_map
            return [int(m[i]) for i in valid]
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
        ids = self._prep_buf.ids_view(nres)
        sc = self._prep_buf.out_sc[:nres]
        return self._map_ids(ids[np.isfinite(sc)])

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
        if Q.size == 0 and (Q.ndim == 1 or (Q.ndim == 2 and Q.shape[1] == self.dim)):
            return []
        if Q.ndim == 1:
            Q = Q[None, :]
        if Q.ndim != 2 or Q.shape[1] != self.dim:
            msg = f"Expected queries of shape (B, {self.dim}), got {Q.shape}"
            raise ValueError(msg)
        kk = max(1, int(k))
        Qc = np.ascontiguousarray(Q, dtype=np.float32)
        rr = self._effective_rerank_k(kk)
        ids_mat, sc_mat = (
            self._index.search_batch(
                Qc,
                top_k=kk,
                ef_search=max(self.ef_search, kk),
                rerank_k=rr,
                n_threads=self.n_threads,
            )
            if self.mode == "hnsw"
            else self._index.search_batch(
                Qc,
                top_k=kk,
                nprobe=self.nprobe,
                prefilter_1bit_m=self.prefilter_1bit_m,
                rerank_k=rr,
                n_threads=self.n_threads,
            )
        )
        return [self._map_ids(ids_mat[i][np.isfinite(sc_mat[i])]) for i in range(len(ids_mat))]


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
