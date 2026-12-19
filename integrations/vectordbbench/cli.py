from __future__ import annotations

from typing import Annotated, Any

try:
    from typing import Unpack
except ImportError:
    try:
        from typing_extensions import Unpack  # type: ignore
    except ImportError:
        Unpack = Any  # type: ignore

try:
    import click
    from ....cli.cli import (  # type: ignore
        CommonTypedDict,
        cli,
        click_parameter_decorators_from_typed_dict,
        run,
    )
    from .. import DB  # type: ignore
    from ..api import IndexType  # type: ignore
    from .config import DotSphericalConfig, DotSphericalIndexConfig, _default_vdbb_dir

    _HAS_UPSTREAM_CLI = True
except ImportError:
    _HAS_UPSTREAM_CLI = False

if _HAS_UPSTREAM_CLI:

    class DotSphericalVecDBTypedDict(CommonTypedDict):
        db_path: Annotated[
            str,
            click.option(
                "--db-path",
                type=str,
                default=_default_vdbb_dir(),
                show_default=True,
                help="Directory for persisted .svdbhnsw/.svdbivf index files",
            ),
        ]
        mode: Annotated[
            str,
            click.option(
                "--mode",
                type=click.Choice(["hnsw", "ivf"], case_sensitive=False),
                default="hnsw",
                show_default=True,
                help="DOT Spherical VecDB index tier (hnsw or ivf).",
            ),
        ]
        M: Annotated[
            int,
            click.option("--M", "M", type=int, default=16, show_default=True, help="HNSW graph out-degree M."),
        ]
        ef_construction: Annotated[
            int,
            click.option(
                "--ef-construction",
                type=int,
                default=160,
                show_default=True,
                help="HNSW construction beam width.",
            ),
        ]
        ef_search: Annotated[
            int,
            click.option("--ef-search", type=int, default=96, show_default=True, help="HNSW query beam width."),
        ]
        nlist: Annotated[
            int,
            click.option("--nlist", type=int, default=1024, show_default=True, help="IVF spherical cluster count."),
        ]
        nprobe: Annotated[
            int,
            click.option("--nprobe", type=int, default=48, show_default=True, help="IVF probe count per query."),
        ]
        e8_residual: Annotated[
            bool,
            click.option(
                "--e8-residual/--no-e8-residual",
                default=True,
                show_default=True,
                help="Enable 1.00-bit/dim E8-240 lattice residual reranking.",
            ),
        ]
        rerank_k: Annotated[
            int,
            click.option("--rerank-k", type=int, default=96, show_default=True, help="Candidate shortlist for E8/FP16 rerank."),
        ]
        num_threads: Annotated[
            int,
            click.option("--num-threads", type=int, default=0, show_default=True, help="CPU worker threads (0 = auto)."),
        ]

    @cli.command()
    @click_parameter_decorators_from_typed_dict(DotSphericalVecDBTypedDict)
    def DotSphericalVecDB(**parameters: Unpack[DotSphericalVecDBTypedDict]) -> None:
        """Run VectorDBBench with DOT Spherical VecDB (zero-padding Paley-II 4-bit engine)."""
        db_cfg = DotSphericalConfig(
            db_label=parameters["db_label"],
            db_path=parameters["db_path"],
            num_threads=parameters["num_threads"],
        )
        mode_l = parameters["mode"].lower()
        if mode_l == "ivf":
            idx_type = IndexType.IVF_RABITQ
        elif parameters["e8_residual"]:
            idx_type = IndexType.HNSW_SQ
        else:
            idx_type = IndexType.HNSW
        case_cfg = DotSphericalIndexConfig(
            index=idx_type,
            mode=mode_l,
            M=parameters["M"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            nlist=parameters["nlist"],
            nprobe=parameters["nprobe"],
            e8_residual=parameters["e8_residual"],
            rerank_k=parameters["rerank_k"],
        )
        run(
            db=DB.DotSphericalVecDB,
            db_config=db_cfg,
            db_case_config=case_cfg,
            **parameters,
        )
else:

    def DotSphericalVecDB(*_args: Any, **_kwargs: Any) -> None:
        msg = "DotSphericalVecDB CLI command requires zilliztech/VectorDBBench to be installed."
        raise RuntimeError(msg)
