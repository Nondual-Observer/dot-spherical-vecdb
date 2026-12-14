#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SISAP Indexing Challenge Runner for DOT Spherical VecDB (8 vCPU / 24 GB RAM profile).
Supports both HDF5 (.h5) SISAP challenge files and .npy local validation arrays.
Outputs 1-based `knns` (shape [Q, k], int32) and `dists` (1 - cosine similarity)
with standard SISAP timing attributes (`build_time`, `query_time`, `algo`, `params`).

License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
No patent license is granted for commercial use.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if (_REPO_ROOT / "spherical_index.py").exists() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from spherical_index import SphericalHNSWIndex, SphericalIVFIndex


def run_sisap_benchmark(
    db: np.ndarray,
    queries: np.ndarray,
    k: int = 30,
    mode: str = "hnsw",
    M: int = 16,
    ef_construction: int = 128,
    query_params: List[int] | None = None,
    e8_residual: bool = True,
    rerank_k: int = 96,
    threads: int = 8,
) -> Tuple[float, List[dict]]:
    D = int(db.shape[1])
    eff_d = ((D + 31) // 32) * 32
    if eff_d != D:
        db_p = np.zeros((db.shape[0], eff_d), dtype=np.float32)
        db_p[:, :D] = db
        q_p = np.zeros((queries.shape[0], eff_d), dtype=np.float32)
        q_p[:, :D] = queries
    else:
        db_p = np.ascontiguousarray(db, dtype=np.float32)
        q_p = np.ascontiguousarray(queries, dtype=np.float32)

    t0 = time.perf_counter()
    if mode == "hnsw":
        index = SphericalHNSWIndex(
            dim=eff_d, M=M, ef_construction=ef_construction,
            metric="cosine", use_apl=True, build_e8_residual=e8_residual,
        )
    else:
        c_eff = min(1024, max(1, db_p.shape[0] // 32))
        index = SphericalIVFIndex(
            dim=eff_d, nlist=c_eff,
            metric="cosine", use_apl=True, build_e8_residual=e8_residual,
        )
    index.add(db_p, n_threads=threads)
    build_sec = time.perf_counter() - t0

    q_list = query_params or ([64, 96, 160] if mode == "hnsw" else [16, 32, 64])
    runs = []
    for qp in q_list:
        tq = time.perf_counter()
        if mode == "hnsw":
            ids0, sims = index.search_batch(q_p, top_k=k, ef_search=qp, rerank_k=max(rerank_k, k), n_threads=threads)
            p_str = f"mode=hnsw,M={M},efc={ef_construction},ef={qp},e8={int(e8_residual)}"
        else:
            ids0, sims = index.search_batch(q_p, top_k=k, nprobe=qp, rerank_k=max(rerank_k, k), n_threads=threads)
            p_str = f"mode=ivf,nprobe={qp},e8={int(e8_residual)}"
        q_sec = time.perf_counter() - tq
        # SISAP convention: 1-based neighbor indices (`knns`, 0 if unfilled) and angular distances `1 - sim`
        knns_1based = np.where(ids0 >= 0, ids0 + 1, 0).astype(np.int32)
        dists = np.where(ids0 >= 0, 1.0 - sims, np.float32(np.inf)).astype(np.float32)
        runs.append({
            "params": p_str,
            "query_time": q_sec,
            "qps": len(q_p) / max(q_sec, 1e-9),
            "ram_mib": index.ram_bytes / (1024.0 ** 2),
            "knns": knns_1based,
            "dists": dists,
        })
    return build_sec, runs


def main() -> None:
    ap = argparse.ArgumentParser(description="SISAP Indexing Challenge Container Runner (8 vCPU / 24 GB RAM)")
    ap.add_argument("--dataset", type=Path, required=True, help="Input .h5 (SISAP HDF5) or .npy DB file")
    ap.add_argument("--queries", type=Path, default=None, help="Optional .npy queries file if --dataset is .npy")
    ap.add_argument("--output", type=Path, required=True, help="Output .h5 or .npz result path")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--mode", choices=["hnsw", "ivf"], default="hnsw")
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--efc", type=int, default=128)
    ap.add_argument("--ef", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    if args.dataset.suffix in (".h5", ".hdf5"):
        import h5py  # type: ignore
        with h5py.File(args.dataset, "r") as f:
            db_key = "train" if "train" in f else ("data" if "data" in f else list(f.keys())[0])
            db = np.asarray(f[db_key], dtype=np.float32)
            if "otest" in f and "queries" in f["otest"]:
                queries = np.asarray(f["otest"]["queries"], dtype=np.float32)
            elif "test" in f:
                queries = np.asarray(f["test"], dtype=np.float32)
            else:
                queries = np.asarray(f["queries"], dtype=np.float32)
    else:
        db = np.load(args.dataset).astype(np.float32)
        if args.queries is None:
            raise ValueError("--queries .npy required when --dataset is .npy")
        queries = np.load(args.queries).astype(np.float32)

    build_sec, runs = run_sisap_benchmark(
        db, queries, k=args.k, mode=args.mode, M=args.M,
        ef_construction=args.efc, query_params=args.ef, threads=args.threads,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    best = runs[-1]
    if args.output.suffix in (".h5", ".hdf5"):
        import h5py  # type: ignore
        with h5py.File(args.output, "w") as out:
            out.create_dataset("knns", data=best["knns"])
            out.create_dataset("dists", data=best["dists"])
            out.attrs["algo"] = "DOT-Spherical-VecDB"
            out.attrs["build_time"] = build_sec
            out.attrs["query_time"] = best["query_time"]
            out.attrs["params"] = best["params"]
    else:
        np.savez(
            args.output,
            knns=best["knns"],
            dists=best["dists"],
            meta=json.dumps({
                "algo": "DOT-Spherical-VecDB",
                "build_time": build_sec,
                "query_time": best["query_time"],
                "params": best["params"],
                "ram_mib": best["ram_mib"],
            }),
        )
    print(f"[SISAP] Done: build={build_sec:.2f}s | {best['params']} -> {best['qps']:,.1f} QPS | RAM={best['ram_mib']:.1f} MiB")


if __name__ == "__main__":
    main()
