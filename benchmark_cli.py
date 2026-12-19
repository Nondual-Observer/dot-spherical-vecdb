#!/usr/bin/env python3
"""
DOT Spherical VecDB (v2.4.0): Universal CLI Benchmark & Self-Test Tool.
Works out of the box with runtime CPUID/HWCAP SIMD dispatch (ARM64 NEON, x86_64 AVX2,
or portable C++17 via `DOT_SPH_FORCE_PORTABLE=1`), using either synthetic heavy-tailed
embeddings or your own `.npy` files.

Benchmarking protocol (v2.4.0):
  - Equal query set `Q` for FP32 exact baseline and compressed paths (never sliced to 50).
  - Separate warm-up pass before timed repeats (`--repeats`).
  - Matched C-ABI native boundary (`FP32-C++` vs `Sph-4bit-C99`) plus end-to-end Python
    `idx.search()` latency with p50 / p95 / p99 percentiles.
  - Explicit separation of logical payload (`ram_bytes`) vs process Peak RSS.

Examples:
  python3 benchmark_cli.py                                # quick multi-dim suite
  python3 benchmark_cli.py --dim 1536 --n 50000 --threads 8 --repeats 3
  python3 benchmark_cli.py --input db.npy --queries-file q.npy --metric mips
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from paley_core import paley2_transform
from spherical_index import SphericalIndex, _LIB, _load_neon_lib


def backend_name() -> str:
    lib = _load_neon_lib()
    lib.dot_sph_backend_name.restype = ctypes.c_char_p
    return lib.dot_sph_backend_name().decode("utf-8")


def process_peak_rss_mb() -> Optional[float]:
    """Return process Peak RSS in MB (decimal 1e6 bytes) where supported by the OS."""
    try:
        import resource

        raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports bytes; Linux / BSD report KiB
        rss_bytes = raw if sys.platform == "darwin" else raw * 1024.0
        return rss_bytes / 1e6
    except Exception:
        return None


def make_heavy_tailed_embeddings(n: int, dim: int, seed: int = 42, mips: bool = False) -> np.ndarray:
    """Generates synthetic anisotropic/heavy-tailed vectors with extreme coordinate outliers."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dim)).astype(np.float32)
    # Inject Matryoshka-style outlier channels (kurtosis ~ 80-200)
    x[:, : min(4, dim)] *= 10.0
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


def _percentiles_ms(samples_ms: list[float]) -> Tuple[float, float, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    p50 = max(float(np.percentile(arr, 50)), 1e-9)
    p95 = max(float(np.percentile(arr, 95)), 1e-9)
    p99 = max(float(np.percentile(arr, 99)), 1e-9)
    return p50, p95, p99


def run_single(
    db: np.ndarray,
    queries: np.ndarray,
    top_k: int,
    threads: int,
    metric: str,
    cascade_m: int,
    repeats: int = 3,
    warmup: int = 5,
) -> None:
    n_db, dim = db.shape
    n_q = queries.shape[0]
    if n_db == 0 or n_q == 0:
        raise ValueError("Database and queries must be non-empty")
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")
    if repeats <= 0:
        raise ValueError(f"repeats must be > 0, got {repeats}")
    k_eff = min(int(top_k), n_db)
    n_warm = min(max(0, int(warmup)), n_q)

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

    # Exact FP32 ground truth
    if metric == "cosine":
        db_eval = np.ascontiguousarray(db / np.maximum(np.linalg.norm(db, axis=1, keepdims=True), 1e-12), dtype=np.float32)
        q_eval = np.ascontiguousarray(queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12), dtype=np.float32)
    else:
        db_eval = np.ascontiguousarray(db, dtype=np.float32)
        q_eval = np.ascontiguousarray(queries, dtype=np.float32)
    gt_scores = q_eval @ db_eval.T
    gt_idx = np.argpartition(-gt_scores, k_eff - 1, axis=1)[:, :k_eff]
    for i in range(n_q):
        order = np.argsort(-gt_scores[i, gt_idx[i]])
        gt_idx[i] = gt_idx[i, order]

    # 1. Native C-ABI FP32 exact scan (ALL n_q queries, warm-up + repeats)
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    i64p = ctypes.POINTER(ctypes.c_int64)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    out_i32 = np.empty(k_eff, dtype=np.int32)
    out_s = np.empty(k_eff, dtype=np.float32)
    db_ptr = db_eval.ctypes.data_as(f32p)
    out_i32_ptr = out_i32.ctypes.data_as(i32p)
    out_s_ptr = out_s.ctypes.data_as(f32p)

    for i in range(n_warm):
        _LIB.fp32_search_neon(db_ptr, n_db, dim, q_eval[i].ctypes.data_as(f32p), k_eff, threads, out_i32_ptr, out_s_ptr)

    lat_fp32: list[float] = []
    for _ in range(repeats):
        for i in range(n_q):
            t1 = time.perf_counter()
            _LIB.fp32_search_neon(db_ptr, n_db, dim, q_eval[i].ctypes.data_as(f32p), k_eff, threads, out_i32_ptr, out_s_ptr)
            lat_fp32.append((time.perf_counter() - t1) * 1000.0)

    # 2. Matched Native C99 ABI Sph-4bit scan (same n_q queries, warm-up + repeats)
    out_i64 = np.empty(k_eff, dtype=np.int64)
    out_i64_ptr = out_i64.ctypes.data_as(i64p)
    null_u64 = u64p()
    q_c = np.ascontiguousarray(queries, dtype=np.float32)

    for i in range(n_warm):
        _LIB.dot_sph_flat_search(idx._handle, q_c[i].ctypes.data_as(f32p), 1, k_eff, 0, 0, null_u64, 0, threads, out_i64_ptr, out_s_ptr)

    lat_sph4_native: list[float] = []
    for _ in range(repeats):
        for i in range(n_q):
            t1 = time.perf_counter()
            _LIB.dot_sph_flat_search(idx._handle, q_c[i].ctypes.data_as(f32p), 1, k_eff, 0, 0, null_u64, 0, threads, out_i64_ptr, out_s_ptr)
            lat_sph4_native.append((time.perf_counter() - t1) * 1000.0)

    # 3. End-to-end Python SDK `idx.search()` (same n_q queries, warm-up + repeats)
    for i in range(n_warm):
        idx.search(q_c[i], top_k=k_eff, n_threads=threads)

    preds = np.empty((n_q, k_eff), dtype=np.int32)
    lat_sph4_py: list[float] = []
    for r in range(repeats):
        for i in range(n_q):
            t1 = time.perf_counter()
            ids, _ = idx.search(q_c[i], top_k=k_eff, n_threads=threads)
            lat_sph4_py.append((time.perf_counter() - t1) * 1000.0)
            if r == 0:
                preds[i] = ids

    r1 = recall_at_k(preds, gt_idx, 1)
    r10 = recall_at_k(preds, gt_idx, min(10, k_eff))
    fp32_p50, fp32_p95, fp32_p99 = _percentiles_ms(lat_fp32)
    nat_p50, nat_p95, nat_p99 = _percentiles_ms(lat_sph4_native)
    py_p50, py_p95, py_p99 = _percentiles_ms(lat_sph4_py)

    fp32_mb = (n_db * dim * 4) / 1e6
    sph4_payload_mb = max(idx.payload_bytes / 1e6, 1e-9)
    peak_rss_mb = process_peak_rss_mb()

    print(
        f"\n--- dim={dim} -> eff_dim={eff_dim} (Paley-II {paley_desc}, pad=+{pad_ours_pct:.1f}% vs FWHT +{pad_fwht_pct:.1f}%) "
        f"| N={n_db:,} | Q={n_q} x {repeats} repeats | metric={metric} ---"
    )
    print(f"  Kurtosis : raw={kurt_raw:.2f} -> Paley-II={kurt_rot:.2f} (ideal sphere=3.00)")
    rss_str = f" | Process Peak RSS={peak_rss_mb:.1f} MB" if peak_rss_mb is not None else ""
    print(
        f"  Memory   : Dense FP32={fp32_mb:.2f} MB -> Sph-4bit logical payload={sph4_payload_mb:.2f} MB "
        f"({fp32_mb/sph4_payload_mb:.2f}x){rss_str}"
    )
    print(f"  Build    : {t_build:.3f}s ({n_db/max(t_build, 1e-6):,.0f} vec/s, zero training)")
    print(f"  Recall   : R@1={r1:.2f}% | R@{min(10, k_eff)}={r10:.2f}%")
    print(
        f"  FP32-C++ : p50={fp32_p50:.3f} ms ({1000.0/fp32_p50:.0f} QPS) | p95={fp32_p95:.3f} ms | p99={fp32_p99:.3f} ms [native C-ABI]"
    )
    print(
        f"  Sph4-C99 : p50={nat_p50:.3f} ms ({1000.0/nat_p50:.0f} QPS) | p95={nat_p95:.3f} ms | p99={nat_p99:.3f} ms "
        f"[native C99, {fp32_p50/nat_p50:.2f}x vs FP32-C++]"
    )
    print(
        f"  Sph4-Py  : p50={py_p50:.3f} ms ({1000.0/py_p50:.0f} QPS) | p95={py_p95:.3f} ms | p99={py_p99:.3f} ms "
        f"[end-to-end Python, {fp32_p50/py_p50:.2f}x vs FP32-C++]"
    )

    if cascade_m > 0 and n_db > cascade_m:
        for i in range(n_warm):
            idx.search_cascade(q_c[i], shortlist_m=cascade_m, top_k=k_eff, n_threads=threads)
        preds_c = np.empty((n_q, k_eff), dtype=np.int32)
        lat_c: list[float] = []
        for r in range(repeats):
            for i in range(n_q):
                t1 = time.perf_counter()
                ids, _ = idx.search_cascade(q_c[i], shortlist_m=cascade_m, top_k=k_eff, n_threads=threads)
                lat_c.append((time.perf_counter() - t1) * 1000.0)
                if r == 0:
                    preds_c[i] = ids
        rc10 = recall_at_k(preds_c, gt_idx, min(10, k_eff))
        c_p50, c_p95, c_p99 = _percentiles_ms(lat_c)
        print(
            f"  Cascade  : 1b->4b (M={cascade_m}): R@{min(10, k_eff)}={rc10:.2f}% | "
            f"p50={c_p50:.3f} ms ({1000.0/c_p50:.0f} QPS) | p95={c_p95:.3f} ms | p99={c_p99:.3f} ms"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="DOT Spherical VecDB Universal CLI Benchmark")
    ap.add_argument("--dim", type=int, default=0, help="Single dimension to test (0 = run 768, 1536, 2560, 3072 suite)")
    ap.add_argument("--n", type=int, default=10000, help="Number of DB vectors (synthetic mode)")
    ap.add_argument("--queries", type=int, default=50, help="Number of queries (measured equally for all paths)")
    ap.add_argument("--top-k", type=int, default=10, help="Top-K neighbors")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4), help="CPU threads")
    ap.add_argument("--metric", choices=["cosine", "mips"], default="cosine")
    ap.add_argument("--cascade-m", type=int, default=500, help="1-bit->4-bit shortlist M (0 to disable)")
    ap.add_argument("--repeats", type=int, default=3, help="Timed measurement repeats across all queries")
    ap.add_argument("--warmup", type=int, default=5, help="Unmeasured warm-up queries per method")
    ap.add_argument("--input", type=Path, default=None, help="Optional .npy file [N, D] of real DB vectors")
    ap.add_argument("--queries-file", type=Path, default=None, help="Optional .npy file [Q, D] of real queries")
    args = ap.parse_args()
    if args.n <= 0 or args.queries <= 0 or args.top_k <= 0 or args.threads <= 0 or args.repeats <= 0 or args.warmup < 0:
        raise ValueError("--n, --queries, --top-k, --threads, --repeats must be > 0 and --warmup >= 0")

    print(
        f"DOT Spherical VecDB v2.4.0 | Active C++ SIMD Backend: {backend_name()} "
        f"| Threads: {args.threads} | Repeats: {args.repeats} (warmup={args.warmup})"
    )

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
        run_single(db, q, args.top_k, args.threads, args.metric, args.cascade_m, args.repeats, args.warmup)
        return

    dims = [args.dim] if args.dim > 0 else [768, 1536, 2560, 3072]
    for d in dims:
        db = make_heavy_tailed_embeddings(args.n, d, seed=42, mips=(args.metric == "mips"))
        q = make_heavy_tailed_embeddings(args.queries, d, seed=123, mips=(args.metric == "mips"))
        run_single(db, q, args.top_k, args.threads, args.metric, args.cascade_m, args.repeats, args.warmup)


if __name__ == "__main__":
    main()
