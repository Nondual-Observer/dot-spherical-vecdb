from __future__ import annotations

import os
import tempfile
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar

try:
    from pydantic import BaseModel
except ImportError:
    class BaseModel:  # type: ignore[no-redef]
        """Lightweight fallback when optional `pydantic` is not installed."""

        def __init__(self, **kwargs: Any) -> None:
            defaults: dict[str, Any] = {}
            for base in reversed(type(self).__mro__):
                for k, v in base.__dict__.items():
                    if k.startswith("_") or callable(v) or isinstance(v, (classmethod, staticmethod, property)):
                        continue
                    defaults[k] = v
            for k, v in defaults.items():
                setattr(self, k, kwargs.pop(k, v))
            if kwargs:
                bad = ", ".join(sorted(kwargs))
                msg = f"{type(self).__name__} got unexpected field(s): {bad}"
                raise TypeError(msg)

        def model_dump(self) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for base in reversed(type(self).__mro__):
                for k, v in base.__dict__.items():
                    if k.startswith("_") or callable(v) or isinstance(v, (classmethod, staticmethod, property)):
                        continue
                    out[k] = getattr(self, k)
            return out


def _default_vdbb_dir() -> str:
    uid = os.getuid() if hasattr(os, "getuid") else os.getpid()
    return str(Path(tempfile.gettempdir()) / f"dot_spherical_vdbb_store_{uid}")

try:
    from vectordb_bench.backend.clients.api import (  # type: ignore
        DBCaseConfig,
        DBConfig,
        IndexType,
        MetricType,
    )
except ImportError:
    class _CompatStrEnum(str, Enum):
        """Python 3.9/3.10-compatible StrEnum fallback."""

        def __str__(self) -> str:
            return str(self.value)

    class MetricType(_CompatStrEnum):
        L2 = "L2"
        COSINE = "COSINE"
        IP = "IP"
        DP = "DP"

    class IndexType(_CompatStrEnum):
        HNSW = "HNSW"
        HNSW_SQ = "HNSW_SQ"
        IVFFlat = "IVF_FLAT"
        IVF_RABITQ = "IVF_RABITQ"
        Flat = "FLAT"

    class DBConfig(BaseModel):
        def to_dict(self) -> dict[str, Any]:
            return self.model_dump()

    class DBCaseConfig:
        def index_param(self) -> dict[str, Any]:
            raise NotImplementedError

        def search_param(self) -> dict[str, Any]:
            raise NotImplementedError


DOT_SUPPORTED_MODES = frozenset({"hnsw", "ivf"})


class DotSphericalConfig(DBConfig):
    """Connection and storage configuration for DOT Spherical VecDB inside VectorDBBench."""

    _extra_empty_skip: ClassVar[frozenset[str]] = frozenset({"db_path", "lib_path"})

    db_path: str = _default_vdbb_dir()
    num_threads: int = 0
    lib_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "db_path": self.db_path or _default_vdbb_dir(),
            "num_threads": int(self.num_threads),
            "lib_path": self.lib_path or None,
        }


class DotSphericalIndexConfig(BaseModel, DBCaseConfig):
    """Index and search parameter configuration for DOT Spherical VecDB."""

    metric_type: MetricType | str | None = None
    index: IndexType = IndexType.HNSW
    mode: str = "hnsw"
    M: int = 16
    ef_construction: int = 160
    ef_search: int = 96
    nlist: int = 1024
    nprobe: int = 48
    prefilter_1bit_m: int = 0
    build_1bit: bool = False
    use_apl: bool = True
    e8_residual: bool = True
    fp16_rerank: bool = False
    rerank_k: int = 96

    def parse_metric(self) -> str:
        mt = self.metric_type
        if mt is None:
            return "COSINE"
        mt_str = mt.value if isinstance(mt, Enum) else str(mt)
        mt_up = mt_str.upper()
        if mt_up in ("IP", "DP", "DOT", "MIPS"):
            return "IP"
        if mt_up in ("COSINE", "ANGULAR", "NORMALIZED"):
            return "COSINE"
        msg = f"DOT Spherical VecDB supports COSINE and IP/MIPS metrics, got {mt_str!r}"
        raise ValueError(msg)

    def index_param(self) -> dict[str, Any]:
        mode_l = str(self.mode).lower()
        if mode_l not in DOT_SUPPORTED_MODES:
            msg = f"Unsupported DOT Spherical VecDB mode: {self.mode!r}"
            raise ValueError(msg)
        for field_name in ("M", "ef_construction", "nlist", "nprobe", "ef_search", "rerank_k", "prefilter_1bit_m"):
            if int(getattr(self, field_name)) < 0:
                msg = f"{field_name} must be >= 0, got {getattr(self, field_name)}"
                raise ValueError(msg)
        idx_str = self.index.value if isinstance(self.index, Enum) else str(self.index)
        return {
            "index_type": idx_str,
            "metric_type": self.parse_metric(),
            "mode": mode_l,
            "M": int(self.M),
            "ef_construction": int(self.ef_construction),
            "nlist": int(self.nlist),
            "use_apl": bool(self.use_apl),
            "build_1bit": bool(self.build_1bit or self.prefilter_1bit_m > 0),
            "e8_residual": bool(self.e8_residual),
            "fp16_rerank": bool(self.fp16_rerank),
        }

    def search_param(self) -> dict[str, Any]:
        mode_l = str(self.mode).lower()
        if mode_l not in DOT_SUPPORTED_MODES:
            msg = f"Unsupported DOT Spherical VecDB mode: {self.mode!r}"
            raise ValueError(msg)
        return {
            "mode": mode_l,
            "ef_search": int(self.ef_search),
            "nprobe": int(self.nprobe),
            "prefilter_1bit_m": int(self.prefilter_1bit_m),
            "rerank_k": int(self.rerank_k),
        }


class DotSphericalHNSWConfig(DotSphericalIndexConfig):
    """Compressed-domain 4-bit HNSW-Paley4 (zero FP32 vectors in RAM)."""

    index: IndexType = IndexType.HNSW
    mode: str = "hnsw"
    M: int = 12
    ef_construction: int = 128
    ef_search: int = 96
    e8_residual: bool = False
    rerank_k: int = 0


class DotSphericalE8Config(DotSphericalIndexConfig):
    """High-recall HNSW-Paley4 + 1.00-bit/dim E8-240 residual rerank (zero FP16/FP32)."""

    index: IndexType = IndexType.HNSW_SQ
    mode: str = "hnsw"
    M: int = 16
    ef_construction: int = 160
    ef_search: int = 128
    e8_residual: bool = True
    rerank_k: int = 128


class DotSphericalIVFConfig(DotSphericalIndexConfig):
    """Cluster-routed IVF-Paley4 with APL cone unwarping and optional E8 residual."""

    index: IndexType = IndexType.IVF_RABITQ
    mode: str = "ivf"
    nlist: int = 1024
    nprobe: int = 64
    e8_residual: bool = True
    rerank_k: int = 128


_dot_spherical_case_config: dict[Any, type[DotSphericalIndexConfig]] = {
    IndexType.HNSW: DotSphericalHNSWConfig,
    IndexType.HNSW_SQ: DotSphericalE8Config,
    IndexType.IVF_RABITQ: DotSphericalIVFConfig,
    IndexType.IVFFlat: DotSphericalIVFConfig,
    IndexType.Flat: DotSphericalHNSWConfig,
    None: DotSphericalE8Config,
}
