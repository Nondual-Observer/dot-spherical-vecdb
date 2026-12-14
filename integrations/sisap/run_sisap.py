#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SISAP Indexing Challenge Runner for DOT Spherical VecDB (8 vCPU / 24 GB RAM profile).

Supports BOTH:
  1) Official SISAP TIRA CLI:
     python3 run_sisap.py --input data/*.h5 --task-description config.json --output results_dir/
     (supports Task 1 self-join k+1 excluding self-references & Task 2 MIPS batch search;
      writes per-point HDF5 outputs with standard `knns`, `dists`, `algo`, `dataset`, `task`,
      `buildtime`, `querytime`, `params` attributes checked by SISAP `eval.py`).
  2) Standalone quick validation CLI:
     python3 run_sisap.py --dataset db.npy --queries q.npy --output out.npz --k 30

License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
No patent license is granted for commercial use.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if (_REPO_ROOT / "spherical_index.py").exists() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from spherical_index import SphericalHNSWIndex, SphericalIVFIndex


def _get_h5_item(root: Any, path_spec: Any) -> Any:
    cur = root
    parts = path_spec if isinstance(path_spec, list) else str(path_spec).split("/")
    for p in parts:
        if p:
            cur = cur[p]
    return cur


def _strip_self_references(ids0: np.ndarray, sims: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Remove self-reference `id == row_idx` from Task 1 self-join results, returning (N, k) 0-based."""
    n = ids0.shape[0]
    out_ids = np.full((n, k), -1, dtype=np.int32)
    out_sims = np.full((n, k), -np.inf, dtype=np.float32)
    for i in range(n):
        pos = 0
        row_i = ids0[i]
        row_s = sims[i]
        for j in range(row_i.shape[0]):
            cand = int(row_i[j])
            if cand >= 0 and cand != i:
                out_ids[i, pos] = cand
                out_sims[i, pos] = row_s[j]
                pos += 1
                if pos == k:
                    break
    return out_ids, out_sims


def run_sisap_benchmark(
    db: np.ndarray,
    queries: Optional[np.ndarray] = None,
    k: int = 30,
    mode: str = "hnsw",
    metric: str = "cosine",
    M: int = 16,
    ef_construction: int = 128,
    query_params: Optional[List[int]] = None,
    e8_residual: bool = True,
    rerank_k: int = 96,
    threads: int = 8,
    self_join: bool = False,
) -> Tuple[float, List[dict]]:
    D = int(db.shape[1])
    eff_d = ((D + 31) // 32) * 32
    if eff_d != D:
        db_p = np.zeros((db.shape[0], eff_d), dtype=np.float32)
        db_p[:, :D] = db
    else:
        db_p = np.ascontiguousarray(db, dtype=np.float32)

    is_self_join = bool(self_join or queries is None)
    if is_self_join:
        q_p = db_p
    else:
        assert queries is not None
        if eff_d != D:
            q_p = np.zeros((queries.shape[0], eff_d), dtype=np.float32)
            q_p[:, :D] = queries
        else:
            q_p = np.ascontiguousarray(queries, dtype=np.float32)

    k_search = int(k) + 1 if is_self_join else int(k)

    t0 = time.perf_counter()
    if mode == "hnsw":
        index: Any = SphericalHNSWIndex(
            dim=eff_d,
            M=M,
            ef_construction=ef_construction,
            metric=metric,
            use_apl=True,
            build_e8_residual=e8_residual,
        )
    else:
        c_eff = min(1024, max(1, db_p.shape[0] // 32))
        index = SphericalIVFIndex(
            dim=eff_d,
            nlist=c_eff,
            metric=metric,
            use_apl=True,
            build_e8_residual=e8_residual,
        )
    index.add(db_p, n_threads=threads)
    build_sec = time.perf_counter() - t0

    q_list = query_params or ([64, 96, 160] if mode == "hnsw" else [16, 32, 64])
    runs = []
    for qp in q_list:
        tq = time.perf_counter()
        if mode == "hnsw":
            ids0, sims = index.search_batch(
                q_p, top_k=k_search, ef_search=qp, rerank_k=max(rerank_k, k_search), n_threads=threads
            )
            p_str = f"mode=hnsw,M={M},efc={ef_construction},ef={qp},e8={int(e8_residual)},metric={metric}"
        else:
            ids0, sims = index.search_batch(
                q_p, top_k=k_search, nprobe=qp, rerank_k=max(rerank_k, k_search), n_threads=threads
            )
            p_str = f"mode=ivf,nprobe={qp},e8={int(e8_residual)},metric={metric}"
        if is_self_join:
            ids0, sims = _strip_self_references(ids0, sims, int(k))
        q_sec = time.perf_counter() - tq
        # SISAP convention: 1-based neighbor indices (`knns`, 0 if unfilled)
        knns_1based = np.where(ids0 >= 0, ids0 + 1, 0).astype(np.int32)
        if metric == "mips":
            dists = np.where(ids0 >= 0, -sims, np.float32(np.inf)).astype(np.float32)
        else:
            dists = np.where(ids0 >= 0, 1.0 - sims, np.float32(np.inf)).astype(np.float32)
        runs.append(
            {
                "params": p_str,
                "param_tag": f"{mode}_{qp}",
                "query_time": q_sec,
                "qps": len(q_p) / max(q_sec, 1e-9),
                "ram_mib": index.ram_bytes / (1024.0**2),
                "knns": knns_1based,
                "dists": dists,
            }
        )
    return build_sec, runs


def _write_h5_result(
    out_path: Path,
    run: dict,
    build_sec: float,
    dataset_name: str,
    task_name: str,
) -> None:
    import h5py  # type: ignore

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as out:
        out.create_dataset("knns", data=run["knns"])
        out.create_dataset("dists", data=run["dists"])
        out.attrs["algo"] = "DOT-Spherical-VecDB"
        out.attrs["dataset"] = dataset_name
        out.attrs["task"] = task_name
        out.attrs["buildtime"] = float(build_sec)
        out.attrs["build_time"] = float(build_sec)
        out.attrs["querytime"] = float(run["query_time"])
        out.attrs["query_time"] = float(run["query_time"])
        out.attrs["params"] = run["params"]


def main() -> None:
    ap = argparse.ArgumentParser(description="SISAP Indexing Challenge Container Runner (8 vCPU / 24 GB RAM)")
    ap.add_argument("--input", type=Path, default=None, help="Official SISAP TIRA HDF5 input path")
    ap.add_argument("--task-description", type=Path, default=None, help="Official SISAP task config.json path")
    ap.add_argument("--dataset", type=Path, default=None, help="Standalone input .h5 or .npy DB file")
    ap.add_argument("--queries", type=Path, default=None, help="Optional .npy queries file if --dataset is .npy")
    ap.add_argument("--output", type=Path, required=True, help="Output directory (TIRA) or .h5/.npz file path")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--mode", choices=["hnsw", "ivf"], default="hnsw")
    ap.add_argument("--metric", choices=["cosine", "mips"], default=None)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--efc", type=int, default=128)
    ap.add_argument("--ef", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    tira_mode = args.input is not None or args.task_description is not None
    dataset_label = "custom"
    task_label = "task2"
    self_join = False
    k_val = int(args.k)
    in_metric = args.metric or "cosine"

    if tira_mode:
        if args.input is None or args.task_description is None:
            raise ValueError("Official TIRA mode requires both --input and --task-description")
        import h5py  # type: ignore

        task_cfg = json.loads(args.task_description.read_text(encoding="utf-8"))
        if task_cfg.get("sparse"):
            raise NotImplementedError("DOT Spherical VecDB targets dense embedding tracks (Task 1 / Task 2)")
        dataset_label = str(task_cfg.get("dataset", args.input.stem))
        task_label = str(task_cfg.get("task", "task1"))
        k_val = int(task_cfg.get("k", 15 if task_label == "task1" else 30))
        self_join = "queries" not in task_cfg or task_label == "task1"
        if args.metric is None:
            in_metric = "mips" if (task_label == "task2" or task_cfg.get("metric") == "ip") else "cosine"
        with h5py.File(args.input, "r") as f:
            db = np.asarray(_get_h5_item(f, task_cfg["data"]), dtype=np.float32)
            queries = None if self_join else np.asarray(_get_h5_item(f, task_cfg["queries"]), dtype=np.float32)
    else:
        if args.dataset is None:
            raise ValueError("Provide either --input + --task-description (TIRA) or --dataset (standalone)")
        dataset_label = args.dataset.stem
        if args.dataset.suffix in (".h5", ".hdf5"):
            import h5py  # type: ignore

            with h5py.File(args.dataset, "r") as f:
                db_key = "train" if "train" in f else ("data" if "data" in f else list(f.keys())[0])
                db = np.asarray(f[db_key], dtype=np.float32)
                if "otest" in f and "queries" in f["otest"]:
                    queries = np.asarray(f["otest"]["queries"], dtype=np.float32)
                elif "test" in f:
                    queries = np.asarray(f["test"], dtype=np.float32)
                elif "queries" in f:
                    queries = np.asarray(f["queries"], dtype=np.float32)
                else:
                    queries = None
                    self_join = True
        else:
            db = np.load(args.dataset).astype(np.float32)
            if args.queries is None:
                queries = None
                self_join = True
            else:
                queries = np.load(args.queries).astype(np.float32)

    build_sec, runs = run_sisap_benchmark(
        db,
        queries,
        k=k_val,
        mode=args.mode,
        metric=in_metric,
        M=args.M,
        ef_construction=args.efc,
        query_params=args.ef,
        threads=args.threads,
        self_join=self_join,
    )

    if tira_mode or (args.output.suffix == "" and not args.output.name.endswith((".h5", ".hdf5", ".npz"))):
        args.output.mkdir(parents=True, exist_ok=True)
        for r in runs:
            out_h5 = args.output / f"dot_spherical_{r['param_tag']}.h5"
            _write_h5_result(out_h5, r, build_sec, dataset_label, task_label)
        best = runs[-1]
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        best = runs[-1]
        if args.output.suffix in (".h5", ".hdf5"):
            _write_h5_result(args.output, best, build_sec, dataset_label, task_label)
        else:
            np.savez(
                args.output,
                knns=best["knns"],
                dists=best["dists"],
                meta=json.dumps(
                    {
                        "algo": "DOT-Spherical-VecDB",
                        "dataset": dataset_label,
                        "task": task_label,
                        "buildtime": build_sec,
                        "querytime": best["query_time"],
                        "params": best["params"],
                        "ram_mib": best["ram_mib"],
                    }
                ),
            )
    print(f"[SISAP] Done: build={build_sec:.2f}s | {best['params']} -> {best['qps']:,.1f} QPS | RAM={best['ram_mib']:.1f} MiB")


if __name__ == "__main__":
    main()
