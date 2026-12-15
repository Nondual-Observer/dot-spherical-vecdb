#!/usr/bin/env python3
"""
DOT Spherical VecDB: Universal CLI Benchmark & Self-Test Tool.
Works out of the box on ARM64 NEON (Apple Silicon / Graviton), x86_64 AVX2,
or portable C++17, with either synthetic heavy-tailed embeddings or your own .npy files.

Examples:
  python3 benchmark_cli.py                                # quick 5s multi-dim suite
  python3 benchmark_cli.py --dim 1536 --n 50000 --threads 8
  python3 benchmark_cli.py --input db.npy --queries-file q.npy --metric mips
"""
from __future__ import annotations

import argparse
import ctypes
import os
import time
from pathlib import Path
import numpy as np

from paley_core import paley2_transform
from spherical_index import SphericalIndex, _load_neon_lib


def backend_name() -> str:
    lib = _load_neon_lib()
    lib.sph_vecdb_backend_name.restype = ctypes.c_char_p
    return lib.sph_vecdb_backend_name().decode("utf-8")


def make_heavy_tailed_embeddings(n: int, dim: int, seed: int = 42, mips: bool = False) -> np.ndarray:
    """Generates realistic anisotropic/heavy-tailed vectors with extreme coordinate outliers."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dim)).astype(np.float32)
    # Inject Matryoshka-style outlier channels (kurtosis ~ 80-200)
    x[:, :4] *= 10.0
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    x /= norms
    if mips:
        scales = rng.uniform(0.25, 4.0, size=(n, 1)).astype(np.float32)
        x *= scales
    return np.ascontiguousarray(x)


def compute_kurtosis(x: np.ndarray) -> float:
    v = x.astype(np.float64).ravel()
    m = v.mean()
    c = v - m
    var = np.mean(c * c) + 1e-12
    return float(np.mean(c ** 4) / (var * var))


def recall_at_k(pred: np.ndarray, gt: np.ndarray, k: int) -> float:
    hits = 0
    for i in range(len(gt)):
        hits += len(set(pred[i, :k].tolist()) & set(gt[i, :k].tolist()))
    return 100.0 * hits / (len(gt) * k)


def run_single(db: np.ndarray, queries: np.ndarray, top_k: int, threads: int, metric: str, cascade_m: int) -> None:
    n_db, dim = db.shape
    n_q = queries.shape[0]
    if n_db == 0 or n_q == 0:
        raise ValueError("Database and queries must be non-empty")
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")
    k_eff = min(int(top_k), n_db)

    # Build index first so arbitrary dims (auto_align_32 & >8192 pow2 fallback) use exact C++ eff_dim
    t0 = time.perf_counter()
    idx = SphericalIndex(dim=dim, metric=metric, build_1bit=(cascade_m > 0))
    idx.add(db, n_threads=threads)
    t_build = time.perf_counter() - t0

    eff_dim = idx.eff_dim
    paley_desc = " + ".join(f"H_{m} x H_{p}" for m, p in idx.blocks)
    pow2_dim = 1 << (dim - 1).bit_length()
    pad_ours_pct = 100.0 * (eff_dim - dim) / dim
    pad_fwht_pct = 100.0 * (pow2_dim - dim) / dim

    sample_n = min(n_db, 2000)
    sample = db[:sample_n]
    kurt_raw = compute_kurtosis(sample)
    if eff_dim > dim:
        sample_pad = np.zeros((sample_n, eff_dim), dtype=np.float32)
        sample_pad[:, :dim] = sample
        kurt_rot = compute_kurtosis(paley2_transform(sample_pad))
    else:
        kurt_rot = compute_kurtosis(paley2_transform(sample))

    # Exact FP32 ground truth (normalize copies for cosine so unnormalized custom .npy files are scored accurately)
    if metric == "cosine":
        db_eval = np.ascontiguousarray(db / np.maximum(np.linalg.norm(db, axis=1, keepdims=True), 1e-12), dtype=np.float32)
        q_eval = np.ascontiguousarray(queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12), dtype=np.float32)
    else:
        db_eval = db
        q_eval = queries
    gt_scores = q_eval @ db_eval.T
    gt_idx = np.argpartition(-gt_scores, k_eff - 1, axis=1)[:, :k_eff]
    for i in range(n_q):
        order = np.argsort(-gt_scores[i, gt_idx[i]])
        gt_idx[i] = gt_idx[i, order]

    # Native FP32 exact scan
    lib = _load_neon_lib()
    out_i = np.empty(k_eff, dtype=np.int32)
    out_s = np.empty(k_eff, dtype=np.float32)
    lat_fp32 = []
    for i in range(min(n_q, 50)):
        t1 = time.perf_counter()
        lib.fp32_search_neon(
            db_eval.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_db, dim,
            q_eval[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k_eff, threads,
            out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        lat_fp32.append((time.perf_counter() - t1) * 1000.0)

    # Ours 4-bit Zero-Unpack search
    preds = np.empty((n_q, k_eff), dtype=np.int32)
    lat_sph4 = []
    for i in range(n_q):
        t1 = time.perf_counter()
        ids, _ = idx.search(queries[i], top_k=k_eff, n_threads=threads)
        lat_sph4.append((time.perf_counter() - t1) * 1000.0)
        preds[i] = ids

    r1 = recall_at_k(preds, gt_idx, 1)
    r10 = recall_at_k(preds, gt_idx, min(10, k_eff))
    med_fp32 = max(float(np.median(lat_fp32)), 1e-9)
    med_sph4 = max(float(np.median(lat_sph4)), 1e-9)
    fp32_mb = (n_db * dim * 4) / 1e6
    sph4_mb = max(idx.ram_bytes / 1e6, 1e-9)

    print(f"\n--- dim={dim} -> eff_dim={eff_dim} (Paley-II {paley_desc}, pad=+{pad_ours_pct:.1f}% vs FWHT +{pad_fwht_pct:.1f}%) | N={n_db:,} | Q={n_q} | metric={metric} ---")
    print(f"  Kurtosis : raw={kurt_raw:.2f} -> Paley-II={kurt_rot:.2f} (ideal sphere=3.00)")
    print(f"  RAM      : FP32={fp32_mb:.2f} MB -> Sph-4bit={sph4_mb:.2f} MB ({fp32_mb/sph4_mb:.2f}x compression)")
    print(f"  Build    : {t_build:.3f}s ({n_db/max(t_build,1e-6):,.0f} vec/s, zero training)")
    print(f"  Recall   : R@1={r1:.2f}% | R@{min(10, k_eff)}={r10:.2f}%")
    print(f"  Latency  : FP32-C++={med_fp32:.3f} ms ({1000.0/med_fp32:.0f} QPS) | Sph-4bit={med_sph4:.3f} ms ({1000.0/med_sph4:.0f} QPS) | Speedup={med_fp32/med_sph4:.2f}x")

    if cascade_m > 0 and n_db > cascade_m:
        preds_c = np.empty((n_q, k_eff), dtype=np.int32)
        lat_c = []
        for i in range(n_q):
            t1 = time.perf_counter()
            ids, _ = idx.search_cascade(queries[i], shortlist_m=cascade_m, top_k=k_eff, n_threads=threads)
            lat_c.append((time.perf_counter() - t1) * 1000.0)
            preds_c[i] = ids
        rc10 = recall_at_k(preds_c, gt_idx, min(10, k_eff))
        med_c = max(float(np.median(lat_c)), 1e-9)
        print(f"  Cascade  : 1b->4b (M={cascade_m}): R@{min(10, k_eff)}={rc10:.2f}% | {med_c:.3f} ms ({1000.0/med_c:.0f} QPS)")


def main() -> None:
    ap = argparse.ArgumentParser(description="DOT Spherical VecDB Universal CLI Benchmark")
    ap.add_argument("--dim", type=int, default=0, help="Single dimension to test (0 = run 768, 1536, 2560, 3072 suite)")
    ap.add_argument("--n", type=int, default=10000, help="Number of DB vectors (synthetic mode)")
    ap.add_argument("--queries", type=int, default=50, help="Number of queries")
    ap.add_argument("--top-k", type=int, default=10, help="Top-K neighbors")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4), help="CPU threads")
    ap.add_argument("--metric", choices=["cosine", "mips"], default="cosine")
    ap.add_argument("--cascade-m", type=int, default=500, help="1-bit->4-bit shortlist M (0 to disable)")
    ap.add_argument("--input", type=Path, default=None, help="Optional .npy file [N, D] of real DB vectors")
    ap.add_argument("--queries-file", type=Path, default=None, help="Optional .npy file [Q, D] of real queries")
    args = ap.parse_args()
    if args.n <= 0 or args.queries <= 0 or args.top_k <= 0 or args.threads <= 0:
        raise ValueError("--n, --queries, --top-k, and --threads must all be > 0")

    print(f"DOT Spherical VecDB | Active C++ SIMD Backend: {backend_name()} | Threads: {args.threads}")

    if args.input is not None:
        db = np.ascontiguousarray(np.load(args.input).astype(np.float32))
        if db.ndim != 2 or db.shape[0] == 0 or db.shape[1] == 0:
            raise ValueError(f"--input must be a non-empty 2D float array, got {db.shape}")
        if args.queries_file is not None:
            q = np.ascontiguousarray(np.load(args.queries_file).astype(np.float32))
        else:
            if len(db) < 2:
                raise ValueError("--input needs at least 2 vectors when --queries-file is omitted")
            n_holdout = min(args.queries, max(1, len(db) // 5))
            q = db[:n_holdout].copy()
            db = db[n_holdout:]
        run_single(db, q, args.top_k, args.threads, args.metric, args.cascade_m)
        return

    dims = [args.dim] if args.dim > 0 else [768, 1536, 2560, 3072]
    for d in dims:
        db = make_heavy_tailed_embeddings(args.n, d, seed=42, mips=(args.metric == "mips"))
        q = make_heavy_tailed_embeddings(args.queries, d, seed=123, mips=(args.metric == "mips"))
        run_single(db, q, args.top_k, args.threads, args.metric, args.cascade_m)


if __name__ == "__main__":
    main()
