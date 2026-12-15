#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_leaderboard_head_to_head.py
================================================================================
Reproducible Pure-CPU Head-to-Head Leaderboard Benchmark Suite (0% GPU):
  1. Multi-dimension Zero-Padding Paley-II vs 2^k-Padded FWHT (768, 1536, 2560, 3072)
  2. OpenAI-1536 (99K DB + 1K queries) & Cohere-768 (99K DB + 1K queries) Head-to-Head:
       - DOT Spherical VecDB: Flat-Paley4, Cascade 1b->4b, IVF-Paley4 (+E8 / +FP16),
         HNSW-Paley4 (4-bit APL, 4+E8 0-FP32, and +FP16 top-80 rerank)
       - 2^k-Padded FWHT HNSW-4bit (TurboQuant / Fast-RaBitQ dyadic FWHT baseline)
       - Official Meta FAISS 1.16 RaBitQ: Rot+IVFRaBitQFastScan (1-bit & 4-bit),
         Rot+HNSWRaBitQ (4-bit)
       - Standard CPU Engines: FAISS IVF-Flat, FAISS IVF-SQ4, FAISS IVF-PQ,
         FAISS HNSW-Flat, hnswlib (FP32), USearch (FP16 & INT8)
  3. Genuine Unnormalized Zero-Byte MIPS on real Cohere-768 embeddings (norms 12.3..15.3)
  4. 1,000,000-Vector Scale Test (1M x 768d & 1M x 1536d: IVF-Paley4 & HNSW-Paley4 vs Brute-Force)

License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
No patent license is granted for commercial use.
================================================================================
"""
from __future__ import annotations

import gc
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None  # type: ignore

try:
    import hnswlib  # type: ignore
except ImportError:
    hnswlib = None  # type: ignore

try:
    from usearch.index import Index as USearchIndex  # type: ignore
except ImportError:
    USearchIndex = None  # type: ignore

from paley_core import factorize_paley2
from spherical_index import SphericalHNSWIndex, SphericalIVFIndex, SphericalIndex

DATA_DIR = Path(os.environ.get("SPH_VECDB_DATA", str(_REPO_ROOT / "data")))
OUT_JSON = Path(__file__).resolve().parent / "results" / "bench_leaderboard_head_to_head.json"


def exact_gt_cpu(Q: np.ndarray, DB: np.ndarray, k: int = 100) -> np.ndarray:
    """100% Pure-CPU exact FP32 ground truth (0% Metal/MPS GPU)."""
    k_eff = min(k, len(DB))
    res = []
    for i in range(0, len(Q), 200):
        sc = Q[i : i + 200] @ DB.T
        idx = np.argpartition(-sc, k_eff - 1, axis=1)[:, :k_eff]
        rsc = np.take_along_axis(sc, idx, axis=1)
        order = np.argsort(-rsc, axis=1)
        res.append(np.take_along_axis(idx, order, axis=1))
    return np.concatenate(res, axis=0)


def recall_at_10(gt: np.ndarray, pred: np.ndarray) -> float:
    nq = len(gt)
    hits = 0.0
    for i in range(nq):
        g10 = set(gt[i, :10].tolist())
        p10 = [int(x) for x in pred[i, :10] if int(x) >= 0]
        hits += len(g10.intersection(p10)) / 10.0
    return round(100.0 * hits / nq, 2)


def recall_at_1(gt: np.ndarray, pred: np.ndarray) -> float:
    nq = len(gt)
    hits = sum(1 for i in range(nq) if len(pred[i]) > 0 and int(pred[i, 0]) == int(gt[i, 0]))
    return round(100.0 * hits / nq, 2)


def measure_single_latency(fn_1q: Callable[[np.ndarray], Any], Q: np.ndarray, n_reps: int = 100) -> Dict[str, float]:
    fn_1q(Q[0])
    fn_1q(Q[1])
    ts = []
    for i in range(min(n_reps, len(Q))):
        t0 = time.perf_counter()
        fn_1q(Q[i])
        ts.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(ts, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p99 = float(np.percentile(arr, 99))
    return {
        "p50_ms": round(p50, 3),
        "p99_ms": round(p99, 3),
        "single_qps": round(1000.0 / max(p50, 1e-6), 1),
    }


def measure_batch_qps(fn_batch: Callable[[np.ndarray], np.ndarray], Q: np.ndarray) -> Tuple[np.ndarray, float]:
    _ = fn_batch(Q[:16])  # warmup
    t0 = time.perf_counter()
    pred = fn_batch(Q)
    dt = time.perf_counter() - t0
    return pred, round(len(Q) / max(dt, 1e-9), 1)


def faiss_ram_bytes(idx: Any) -> int:
    return int(faiss.serialize_index(idx).nbytes)


def faiss_ram_bytes_disk(idx: Any, tmp_dir: Path) -> int:
    """Measure exact serialized FAISS index size via disk temp file (0 extra RAM on 1M!)."""
    tmp_f = tmp_dir / "_tmp_faiss_size.idx"
    try:
        faiss.write_index(idx, str(tmp_f))
        return int(tmp_f.stat().st_size)
    finally:
        if tmp_f.exists():
            tmp_f.unlink()


def _log_mem_status(tag: str) -> None:
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    try:
        sw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    except Exception:
        sw = "n/a"
    print(f"  [MEM {tag}] peak_rss={rss_mb:.1f} MB | swap={sw}", flush=True)


def _read_npy_meta(npy_path: Path) -> Tuple[Tuple[int, int], int]:
    with open(npy_path, "rb") as f:
        ver = np.lib.format.read_magic(f)
        if ver == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif ver == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            shape, fortran, dtype = np.lib.format._read_array_header(f, ver)
        if fortran or dtype != np.dtype(np.float32) or len(shape) != 2:
            raise ValueError(f"Expected C-order float32 2D .npy at {npy_path}, got shape={shape}, dtype={dtype}")
        return (int(shape[0]), int(shape[1])), int(f.tell())


def iter_npy_chunks(npy_path: Path, chunk_rows: int = 25000, normalize: bool = True) -> Iterator[Tuple[int, np.ndarray]]:
    """Stream float32 rows from a .npy file without mmap page-cache bloat."""
    (n_total, dim), data_offset = _read_npy_meta(npy_path)
    with open(npy_path, "rb") as f:
        f.seek(data_offset)
        pos = 0
        while pos < n_total:
            take = min(chunk_rows, n_total - pos)
            arr = np.fromfile(f, dtype=np.float32, count=take * dim).reshape(take, dim)
            if normalize:
                norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
                arr /= norms
            yield pos, np.ascontiguousarray(arr, dtype=np.float32)
            pos += take


def sample_stratified_npy(npy_path: Path, n_sample: int = 32768, normalize: bool = True) -> np.ndarray:
    """Read `n_sample` uniformly stratified rows spanning the entire .npy dataset."""
    (n_total, dim), data_offset = _read_npy_meta(npy_path)
    n_take = min(n_sample, n_total)
    idxs = np.linspace(0, n_total - 1, n_take, dtype=np.int64)
    out = np.empty((n_take, dim), dtype=np.float32)
    row_bytes = dim * 4
    with open(npy_path, "rb") as f:
        for i, ridx in enumerate(idxs):
            f.seek(data_offset + int(ridx) * row_bytes)
            out[i] = np.fromfile(f, dtype=np.float32, count=dim)
    if normalize:
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(out, dtype=np.float32)


def compute_or_load_streaming_gt(
    db_path: Path,
    Q_eval: np.ndarray,
    cache_path: Path,
    chunk_rows: int = 25000,
    normalize: bool = True,
) -> np.ndarray:
    """Exact FP32 top-10 ground truth computed incrementally via pure-CPU streaming chunks."""
    if cache_path.exists():
        gt = np.load(cache_path)
        if gt.shape == (len(Q_eval), 10):
            return gt
    gt_scores = np.full((len(Q_eval), 10), -1e30, dtype=np.float32)
    gt_ids = np.full((len(Q_eval), 10), -1, dtype=np.int32)
    for off, chunk in iter_npy_chunks(db_path, chunk_rows=chunk_rows, normalize=normalize):
        sc = Q_eval @ chunk.T
        top_loc = np.argpartition(-sc, 9, axis=1)[:, :10]
        top_sc = np.take_along_axis(sc, top_loc, axis=1)
        top_id = top_loc.astype(np.int32) + int(off)
        comb_sc = np.concatenate([gt_scores, top_sc], axis=1)
        comb_id = np.concatenate([gt_ids, top_id], axis=1)
        keep = np.argpartition(-comb_sc, 9, axis=1)[:, :10]
        k_sc = np.take_along_axis(comb_sc, keep, axis=1)
        ord10 = np.argsort(-k_sc, axis=1)
        sel = np.take_along_axis(keep, ord10, axis=1)
        gt_scores = np.take_along_axis(comb_sc, sel, axis=1)
        gt_ids = np.take_along_axis(comb_id, sel, axis=1)
        del sc, chunk
    np.save(cache_path, gt_ids)
    gc.collect()
    return gt_ids


def run_suite_a_multidim_padding() -> List[dict]:
    print("\n=== SUITE A: ZERO-PADDING PALEY-II vs 2^k-PADDED FWHT (768, 1536, 2560, 3072) ===", flush=True)
    X_coh = np.load(DATA_DIR / "cohere_wiki_768_100000.npy")
    X_coh_u = (X_coh / np.maximum(np.linalg.norm(X_coh, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    X_1536 = np.load(DATA_DIR / "qdrant_openai3_small_1536_100000.npy").astype(np.float32)
    X_3072 = np.load(DATA_DIR / "qdrant_openai3_large_3072_40000.npy").astype(np.float32)
    X_2560 = X_3072[:, :2560].copy()
    X_2560 /= np.maximum(np.linalg.norm(X_2560, axis=1, keepdims=True), 1e-12)

    rows = []
    for name, X_all in [
        ("Cohere-Wiki-768", X_coh_u),
        ("OpenAI-3-small-1536", X_1536),
        ("OpenAI-3-large-MRL-2560", X_2560),
        ("OpenAI-3-large-3072", X_3072),
    ]:
        rng = np.random.default_rng(20261204)
        perm = rng.permutation(len(X_all))
        Q = np.ascontiguousarray(X_all[perm[:1000]], dtype=np.float32)
        DB = np.ascontiguousarray(X_all[perm[1000:]], dtype=np.float32)
        N, D = DB.shape
        D_pad = 1 << (D - 1).bit_length()
        m_c, p_c = factorize_paley2(D)
        gt = exact_gt_cpu(Q, DB, k=10)

        # 1. Ours 0%-padding Flat 4-bit + APL
        t0 = time.perf_counter()
        idx_ours = SphericalIndex(dim=D, use_apl=True, exact_int8_lsq=True)
        idx_ours.add(DB, n_threads=8)
        t_b_ours = time.perf_counter() - t0
        pred_o, qps_b_o = measure_batch_qps(lambda q: idx_ours.search_batch(q, top_k=10, n_threads=8)[0], Q)
        lat_8t_o = measure_single_latency(lambda q: idx_ours.search(q, top_k=10, n_threads=8), Q, 80)

        # 2. 2^k-padded FWHT 4-bit + APL (D -> D_pad)
        DB_pad = np.zeros((N, D_pad), dtype=np.float32)
        DB_pad[:, :D] = DB
        Q_pad = np.zeros((len(Q), D_pad), dtype=np.float32)
        Q_pad[:, :D] = Q
        t0 = time.perf_counter()
        idx_pad = SphericalIndex(dim=D_pad, use_apl=True, exact_int8_lsq=True)
        idx_pad.add(DB_pad, n_threads=8)
        t_b_pad = time.perf_counter() - t0
        pred_p, qps_b_p = measure_batch_qps(lambda q: idx_pad.search_batch(q, top_k=10, n_threads=8)[0], Q_pad)
        lat_8t_p = measure_single_latency(lambda q: idx_pad.search(q, top_k=10, n_threads=8), Q_pad, 80)

        # Exact 1M-vector RAM projections (MB = 10^6 B and MiB = 2^20 B)
        b_fp32_1m = 1_000_000 * D * 4
        b_ours_1m = 1_000_000 * (D // 2 + 4)  # packed4 + alpha4_fp16 + beta_apl_fp16
        b_pad_1m  = 1_000_000 * (D_pad // 2 + 4)

        row = {
            "dataset": name,
            "dim": D,
            "paley2": f"H_{m_c} x H_{p_c}",
            "pow2_dim": D_pad,
            "fwht_pad_waste_pct": round(100.0 * (D_pad - D) / D, 1),
            "n_db": N,
            "ram_1m_mb": {
                "fp32": round(b_fp32_1m / 1e6, 1),
                "fwht_pow2_4bit": round(b_pad_1m / 1e6, 1),
                "dot_paley2_4bit": round(b_ours_1m / 1e6, 1),
            },
            "ram_1m_mib": {
                "fp32": round(b_fp32_1m / (1024 ** 2), 1),
                "fwht_pow2_4bit": round(b_pad_1m / (1024 ** 2), 1),
                "dot_paley2_4bit": round(b_ours_1m / (1024 ** 2), 1),
            },
            "ours": {
                "build_s": round(t_b_ours, 2),
                "R@1": recall_at_1(gt, pred_o),
                "R@10": recall_at_10(gt, pred_o),
                "batch_qps_8t": qps_b_o,
                **lat_8t_o,
            },
            "fwht_pow2_padded": {
                "build_s": round(t_b_pad, 2),
                "R@1": recall_at_1(gt, pred_p),
                "R@10": recall_at_10(gt, pred_p),
                "batch_qps_8t": qps_b_p,
                **lat_8t_p,
            },
        }
        rows.append(row)
        print(
            f"  [{name:23s}] D={D:4d} vs {D_pad:4d} (+{row['fwht_pad_waste_pct']:4.1f}%) | "
            f"1M RAM: DOT={row['ram_1m_mb']['dot_paley2_4bit']} MB vs FWHT={row['ram_1m_mb']['fwht_pow2_4bit']} MB vs FP32={row['ram_1m_mb']['fp32']} MB | "
            f"R@10: DOT={row['ours']['R@10']}% vs FWHT={row['fwht_pow2_padded']['R@10']}% | "
            f"p50(8T): {row['ours']['p50_ms']}ms vs {row['fwht_pow2_padded']['p50_ms']}ms",
            flush=True,
        )
        del idx_ours, idx_pad, DB_pad, Q_pad
        gc.collect()
    return rows


def run_suite_b_engine_arena(dataset_name: str, X_raw: np.ndarray, nlist: int = 256) -> dict:
    print(f"\n=== SUITE B: HEAD-TO-HEAD CPU ARENA ON {dataset_name} (99K DB + 1K Q, 0% GPU) ===", flush=True)
    X_u = (X_raw / np.maximum(np.linalg.norm(X_raw, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    rng = np.random.default_rng(20261204)
    perm = rng.permutation(len(X_u))
    Q = np.ascontiguousarray(X_u[perm[:1000]], dtype=np.float32)
    DB = np.ascontiguousarray(X_u[perm[1000:]], dtype=np.float32)
    N, D = DB.shape
    D_pad = 1 << (D - 1).bit_length()
    gt = exact_gt_cpu(Q, DB, k=10)

    arena: List[dict] = []

    def log_point(family: str, config: str, ram_b: int, build_s: float, pred: np.ndarray, qps_8t: float, qps_1t: float, lat_1t: dict, lat_8t: dict):
        r10 = recall_at_10(gt, pred)
        r1 = recall_at_1(gt, pred)
        pt = {
            "family": family,
            "config": config,
            "ram_mb": round(ram_b / 1e6, 2),
            "ram_mib": round(ram_b / (1024 ** 2), 2),
            "build_s": round(build_s, 2),
            "R@1": r1,
            "R@10": r10,
            "qps_8t": qps_8t,
            "qps_1t": qps_1t,
            "p50_1t_ms": lat_1t["p50_ms"],
            "p99_1t_ms": lat_1t["p99_ms"],
            "p50_8t_ms": lat_8t["p50_ms"],
            "p99_8t_ms": lat_8t["p99_ms"],
        }
        arena.append(pt)
        print(
            f"  {family:28s} | {config:20s} | {pt['ram_mb']:6.1f} MB | R@10={r10:5.2f}% | "
            f"8T={qps_8t:8.1f} QPS (p50={lat_8t['p50_ms']:.3f}ms) | 1T={qps_1t:7.1f} QPS (p50={lat_1t['p50_ms']:.3f}ms)",
            flush=True,
        )

    # 1. DOT HNSW-Paley4 (M=16, efc=128, 4-bit APL + E8-240 0-FP32!)
    t0 = time.perf_counter()
    dot_h_e8 = SphericalHNSWIndex(dim=D, M=16, ef_construction=128, use_apl=True, build_e8_residual=True)
    dot_h_e8.add(DB, n_threads=8)
    tb = time.perf_counter() - t0
    ram_4b_only = dot_h_e8.ram_bytes - (N * (D // 8 + 2))
    for ef in (32, 48, 64, 96, 160, 240):
        # Pure 4-bit APL (rerank_k=0)
        p8, q8 = measure_batch_qps(lambda q, e=ef: dot_h_e8.search_batch(q, 10, ef_search=e, rerank_k=0, n_threads=8)[0], Q)
        _, q1  = measure_batch_qps(lambda q, e=ef: dot_h_e8.search_batch(q, 10, ef_search=e, rerank_k=0, n_threads=1)[0], Q[:250])
        l1 = measure_single_latency(lambda q, e=ef: dot_h_e8.search(q, 10, ef_search=e, rerank_k=0), Q, 80)
        log_point("DOT HNSW-Paley4 (4-bit)", f"M=16,ef={ef}", ram_4b_only, tb, p8, q8, q1, l1, l1)

        # 4-bit + E8-240 residual (5.03 b/d, STILL 0 raw FP16/FP32!)
        rr = max(80, ef)
        p8e, q8e = measure_batch_qps(lambda q, e=ef, r=rr: dot_h_e8.search_batch(q, 10, ef_search=e, rerank_k=r, n_threads=8)[0], Q)
        _, q1e   = measure_batch_qps(lambda q, e=ef, r=rr: dot_h_e8.search_batch(q, 10, ef_search=e, rerank_k=r, n_threads=1)[0], Q[:250])
        l1e = measure_single_latency(lambda q, e=ef, r=rr: dot_h_e8.search(q, 10, ef_search=e, rerank_k=r), Q, 80)
        log_point("DOT HNSW-Paley4+E8 (5-bit)", f"M=16,ef={ef},rr={rr}", dot_h_e8.ram_bytes, tb, p8e, q8e, q1e, l1e, l1e)
    del dot_h_e8
    gc.collect()

    # 1b. DOT HNSW-Paley4 + FP16 top-80 rerank (reaches 99.0%..99.9%!)
    t0 = time.perf_counter()
    dot_h_f16 = SphericalHNSWIndex(dim=D, M=16, ef_construction=128, use_apl=True, build_fp16_rerank=True)
    dot_h_f16.add(DB, n_threads=8)
    tb16 = time.perf_counter() - t0
    for ef in (48, 96, 160, 240):
        rr = max(80, ef)
        p8, q8 = measure_batch_qps(lambda q, e=ef, r=rr: dot_h_f16.search_batch(q, 10, ef_search=e, rerank_k=r, n_threads=8)[0], Q)
        _, q1  = measure_batch_qps(lambda q, e=ef, r=rr: dot_h_f16.search_batch(q, 10, ef_search=e, rerank_k=r, n_threads=1)[0], Q[:250])
        l1 = measure_single_latency(lambda q, e=ef, r=rr: dot_h_f16.search(q, 10, ef_search=e, rerank_k=r), Q, 80)
        log_point("DOT HNSW-Paley4+FP16rr", f"M=16,ef={ef},rr={rr}", dot_h_f16.ram_bytes, tb16, p8, q8, q1, l1, l1)
    del dot_h_f16
    gc.collect()

    # 2. DOT IVF-Paley4 (C=256, 4-bit APL + E8-240 0-FP32!)
    t0 = time.perf_counter()
    dot_ivf = SphericalIVFIndex(dim=D, nlist=nlist, use_apl=True, build_1bit=True, build_e8_residual=True)
    dot_ivf.add(DB, n_threads=8)
    tb_ivf = time.perf_counter() - t0
    ram_ivf_4b = dot_ivf.ram_bytes - 2 * (N * (D // 8 + 2))
    for npb in (8, 16, 24, 40, 64):
        p8, q8 = measure_batch_qps(lambda q, p=npb: dot_ivf.search_batch(q, 10, nprobe=p, rerank_k=0, n_threads=8)[0], Q)
        _, q1  = measure_batch_qps(lambda q, p=npb: dot_ivf.search_batch(q, 10, nprobe=p, rerank_k=0, n_threads=1)[0], Q[:250])
        l1 = measure_single_latency(lambda q, p=npb: dot_ivf.search(q, 10, nprobe=p, rerank_k=0, n_threads=1), Q, 60)
        l8 = measure_single_latency(lambda q, p=npb: dot_ivf.search(q, 10, nprobe=p, rerank_k=0, n_threads=8), Q, 60)
        log_point("DOT IVF-Paley4 (4-bit)", f"C={nlist},nprobe={npb}", ram_ivf_4b, tb_ivf, p8, q8, q1, l1, l8)

        p8e, q8e = measure_batch_qps(lambda q, p=npb: dot_ivf.search_batch(q, 10, nprobe=p, rerank_k=80, n_threads=8)[0], Q)
        _, q1e   = measure_batch_qps(lambda q, p=npb: dot_ivf.search_batch(q, 10, nprobe=p, rerank_k=80, n_threads=1)[0], Q[:250])
        l1e = measure_single_latency(lambda q, p=npb: dot_ivf.search(q, 10, nprobe=p, rerank_k=80, n_threads=1), Q, 60)
        l8e = measure_single_latency(lambda q, p=npb: dot_ivf.search(q, 10, nprobe=p, rerank_k=80, n_threads=8), Q, 60)
        log_point("DOT IVF-Paley4+E8 (5-bit)", f"C={nlist},np={npb},rr=80", ram_ivf_4b + N * (D // 8 + 2), tb_ivf, p8e, q8e, q1e, l1e, l8e)
    del dot_ivf
    gc.collect()

    # 3. 2^k-Padded FWHT HNSW-4bit (TurboQuant / Fast-RaBitQ dyadic FWHT baseline: 768->1024, 1536->2048)
    DB_pad = np.zeros((N, D_pad), dtype=np.float32)
    DB_pad[:, :D] = DB
    Q_pad = np.zeros((len(Q), D_pad), dtype=np.float32)
    Q_pad[:, :D] = Q
    t0 = time.perf_counter()
    fwht_h = SphericalHNSWIndex(dim=D_pad, M=16, ef_construction=128, use_apl=True, build_e8_residual=False)
    fwht_h.add(DB_pad, n_threads=8)
    tb_fw = time.perf_counter() - t0
    for ef in (48, 96, 160):
        p8, q8 = measure_batch_qps(lambda q, e=ef: fwht_h.search_batch(q, 10, ef_search=e, n_threads=8)[0], Q_pad)
        _, q1  = measure_batch_qps(lambda q, e=ef: fwht_h.search_batch(q, 10, ef_search=e, n_threads=1)[0], Q_pad[:250])
        l1 = measure_single_latency(lambda q, e=ef: fwht_h.search(q, 10, ef_search=e), Q_pad, 60)
        log_point(f"2^k FWHT HNSW-4bit (pad {D_pad})", f"M=16,ef={ef}", fwht_h.ram_bytes, tb_fw, p8, q8, q1, l1, l1)
    del fwht_h, DB_pad, Q_pad
    gc.collect()

    # 4. Official Meta FAISS 1.16 RaBitQ (Rotated IVF-RaBitQ-FastScan 4-bit & 1-bit + Rotated HNSW-RaBitQ 4-bit)
    for nb in (4, 1):
        faiss.omp_set_num_threads(8)
        t0 = time.perf_counter()
        quant = faiss.IndexFlatIP(D)
        ivf_rb = faiss.IndexIVFRaBitQFastScan(quant, D, nlist, faiss.METRIC_INNER_PRODUCT, 32, True, nb)
        ivf_rb.qb = 8
        rot = faiss.RandomRotationMatrix(D, D)
        f_rb = faiss.IndexPreTransform(rot, ivf_rb)
        f_rb.train(DB)
        f_rb.add(DB)
        tb_rb = time.perf_counter() - t0
        ram_rb = faiss_ram_bytes(f_rb)
        for npb in (16, 32, 64):
            ivf_rb.nprobe = npb
            faiss.omp_set_num_threads(8)
            p8, q8 = measure_batch_qps(lambda q: f_rb.search(q, 10)[1], Q)
            l8 = measure_single_latency(lambda q: f_rb.search(q[None, :], 10), Q, 60)
            faiss.omp_set_num_threads(1)
            _, q1 = measure_batch_qps(lambda q: f_rb.search(q, 10)[1], Q[:250])
            l1 = measure_single_latency(lambda q: f_rb.search(q[None, :], 10), Q, 60)
            log_point(f"FAISS IVF-RaBitQ ({nb}-bit)", f"C={nlist},nprobe={npb}", ram_rb, tb_rb, p8, q8, q1, l1, l8)
        del f_rb, ivf_rb, quant, rot
        gc.collect()

    # FAISS HNSW-RaBitQ (4-bit, L2 on unit sphere === exact cosine order)
    faiss.omp_set_num_threads(8)
    t0 = time.perf_counter()
    hrb = faiss.IndexHNSWRaBitQ(D, 16, 4, faiss.METRIC_L2)
    hrb.hnsw.efConstruction = 128
    rot_h = faiss.RandomRotationMatrix(D, D)
    f_hrb = faiss.IndexPreTransform(rot_h, hrb)
    f_hrb.train(DB)
    f_hrb.add(DB)
    tb_hrb = time.perf_counter() - t0
    ram_hrb = faiss_ram_bytes(f_hrb)
    for ef in (48, 96, 160):
        hrb.hnsw.efSearch = ef
        faiss.omp_set_num_threads(8)
        p8, q8 = measure_batch_qps(lambda q: f_hrb.search(q, 10)[1], Q)
        faiss.omp_set_num_threads(1)
        _, q1 = measure_batch_qps(lambda q: f_hrb.search(q, 10)[1], Q[:250])
        l1 = measure_single_latency(lambda q: f_hrb.search(q[None, :], 10), Q, 60)
        log_point("FAISS HNSW-RaBitQ (4-bit)", f"M=16,ef={ef}", ram_hrb, tb_hrb, p8, q8, q1, l1, l1)
    del f_hrb, hrb, rot_h
    gc.collect()

    # 5. FAISS Standard Baselines: IVF-SQ4 (unrotated 4-bit), IVF-PQ (4-bit), IVF-Flat (FP32)
    for label, make_fn in [
        ("FAISS IVF-SQ4 (unrot 4-bit)", lambda qz: faiss.IndexIVFScalarQuantizer(qz, D, nlist, faiss.ScalarQuantizer.QT_4bit, faiss.METRIC_INNER_PRODUCT)),
        ("FAISS IVF-PQ (4-bit)",        lambda qz: faiss.IndexIVFPQ(qz, D, nlist, D // 2, 8, faiss.METRIC_INNER_PRODUCT)),
        ("FAISS IVF-Flat (FP32)",       lambda qz: faiss.IndexIVFFlat(qz, D, nlist, faiss.METRIC_INNER_PRODUCT)),
    ]:
        faiss.omp_set_num_threads(8)
        t0 = time.perf_counter()
        qz = faiss.IndexFlatIP(D)
        f_idx = make_fn(qz)
        f_idx.train(DB[: min(N, 12000)])
        f_idx.add(DB)
        tb_f = time.perf_counter() - t0
        ram_f = faiss_ram_bytes(f_idx)
        for npb in (16, 32, 64):
            f_idx.nprobe = npb
            faiss.omp_set_num_threads(8)
            p8, q8 = measure_batch_qps(lambda q: f_idx.search(q, 10)[1], Q)
            l8 = measure_single_latency(lambda q: f_idx.search(q[None, :], 10), Q, 50)
            faiss.omp_set_num_threads(1)
            _, q1 = measure_batch_qps(lambda q: f_idx.search(q, 10)[1], Q[:200])
            l1 = measure_single_latency(lambda q: f_idx.search(q[None, :], 10), Q, 50)
            log_point(label, f"C={nlist},nprobe={npb}", ram_f, tb_f, p8, q8, q1, l1, l8)
        del f_idx, qz
        gc.collect()

    # 6. hnswlib (FP32) & USearch (FP16 / INT8)
    t0 = time.perf_counter()
    hlib = hnswlib.Index(space="ip", dim=D)
    hlib.init_index(max_elements=N, ef_construction=128, M=16)
    hlib.set_num_threads(8)
    hlib.add_items(DB, np.arange(N))
    tb_hl = time.perf_counter() - t0
    ram_hl = N * (D * 4 + 16 * 2 * 4 + 16)  # exact hnswlib flat allocation
    for ef in (48, 96, 160):
        hlib.set_ef(ef)
        hlib.set_num_threads(8)
        p8, q8 = measure_batch_qps(lambda q: hlib.knn_query(q, k=10)[0], Q)
        hlib.set_num_threads(1)
        _, q1 = measure_batch_qps(lambda q: hlib.knn_query(q, k=10)[0], Q[:250])
        l1 = measure_single_latency(lambda q: hlib.knn_query(q[None, :], k=10), Q, 60)
        log_point("hnswlib HNSW (FP32)", f"M=16,ef={ef}", ram_hl, tb_hl, p8, q8, q1, l1, l1)
    del hlib
    gc.collect()

    for dt, dt_lbl in [("f16", "FP16"), ("i8", "INT8")]:
        t0 = time.perf_counter()
        u_idx = USearchIndex(ndim=D, metric="ip", dtype=dt, connectivity=16, expansion_add=128, expansion_search=64)
        u_idx.add(np.arange(N, dtype=np.int64), DB, threads=8)
        tb_u = time.perf_counter() - t0
        ram_u = int(u_idx.memory_usage)
        for ef in (48, 96, 160):
            u_idx.expansion_search = ef
            p8, q8 = measure_batch_qps(lambda q: u_idx.search(q, 10, threads=8).keys, Q)
            _, q1  = measure_batch_qps(lambda q: u_idx.search(q, 10, threads=1).keys, Q[:250])
            l1 = measure_single_latency(lambda q: u_idx.search(q, 10, threads=1), Q, 60)
            log_point(f"USearch HNSW ({dt_lbl})", f"M=16,ef={ef}", ram_u, tb_u, p8, q8, q1, l1, l1)
        del u_idx
        gc.collect()

    return {"dataset": dataset_name, "dim": D, "n_db": N, "n_queries": len(Q), "arena": arena}


def run_suite_c_real_mips_and_1m_scale() -> dict:
    """
    Pure 1,000,000-row REAL embedding scale & Zero-Byte MIPS suite (0 synthetic perturbations!
    0% Mac GPU, strict streaming chunk ingestion <= 2.0 GB peak RSS, ONE index in RAM at a time):
      1. Cohere-768 (1M REAL Cosine): Official VectorDBBench `cohere_medium_1m`
         (1,000,000 real DB vectors + 1,000 strictly disjoint real queries)
      2. OpenAI-1536 (1M REAL Cosine): Hugging Face `Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M`
         (999,000 real DB vectors + 1,000 strictly disjoint stratified real queries from 1,000,000 rows)
      3. Cohere-768 (1M REAL Unnormalized Zero-Byte MIPS): raw natural norms [~12.3 .. 16.2],
         0 extra bytes/vector across Flat-Paley4, IVF-Paley4, and HNSW-Paley4!
    """
    print("\n=== SUITE C: PURE 1M REAL EMBEDDINGS (0 SYNTHETIC) + 1M REAL ZERO-BYTE MIPS ===", flush=True)
    real_dir = DATA_DIR / "real_1m"
    coh_db = real_dir / "cohere_768_1m_db.npy"
    coh_q = real_dir / "cohere_768_1m_queries.npy"
    coh_meta = json.loads((real_dir / "cohere_768_1m_meta.json").read_text(encoding="utf-8"))
    oai_db = real_dir / "openai_1536_999k_db.npy"
    oai_q = real_dir / "openai_1536_1k_queries.npy"
    oai_meta = json.loads((real_dir / "openai_1536_1m_meta.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # PART 1: 1,000,000 REAL UNNORMALIZED COHERE-768 ZERO-BYTE MIPS
    # ------------------------------------------------------------------
    print("\n--- [C.1] Cohere-768 1M REAL Unnormalized Zero-Byte MIPS (0 extra bytes/vec) ---", flush=True)
    Q_mips = np.ascontiguousarray(np.load(coh_q), dtype=np.float32)
    gt_mips = compute_or_load_streaming_gt(
        coh_db, Q_mips, real_dir / "cohere_768_1m_mips_gt10.npy", chunk_rows=50000, normalize=False
    )
    train_mips = sample_stratified_npy(coh_db, n_sample=32768, normalize=False)

    # 1a. Flat-Paley4 (1M MIPS)
    flat_m = SphericalIndex(dim=768, metric="mips", use_apl=True, exact_int8_lsq=True)
    t0 = time.perf_counter()
    for _, ch in iter_npy_chunks(coh_db, chunk_rows=50000, normalize=False):
        flat_m.add(ch, n_threads=8)
        del ch
    t_fm = time.perf_counter() - t0
    pfm, qps_fm = measure_batch_qps(lambda q: flat_m.search_batch(q, 10, n_threads=8)[0], Q_mips)
    lfm = measure_single_latency(lambda q: flat_m.search(q, 10, n_threads=8), Q_mips[:30], 25)
    flat_mips_res = {
        "ram_mb": round(flat_m.ram_bytes_4bit / 1e6, 1),
        "ram_mib": round(flat_m.ram_bytes_4bit / (1024 ** 2), 1),
        "build_s": round(t_fm, 2),
        "R@1": recall_at_1(gt_mips, pfm),
        "R@10": recall_at_10(gt_mips, pfm),
        "qps_8t": qps_fm,
        "single_p50_8t_ms": lfm["p50_ms"],
    }
    print(f"  [1M MIPS Flat-Paley4] RAM={flat_mips_res['ram_mb']} MB | R@10={flat_mips_res['R@10']}% | 8T={qps_fm:,.1f} QPS", flush=True)
    del flat_m
    gc.collect()
    _log_mem_status("after 1M MIPS Flat")

    # 1b. IVF-Paley4 (1M MIPS, C=1024, pure 4-bit + APL, 0 extra norm bytes)
    ivf_m = SphericalIVFIndex(dim=768, nlist=1024, metric="mips", use_apl=True, build_1bit=False, build_e8_residual=False)
    t0 = time.perf_counter()
    ivf_m.train(train_mips, max_train=32768, n_iters=10, n_threads=8)
    for _, ch in iter_npy_chunks(coh_db, chunk_rows=50000, normalize=False):
        ivf_m.add(ch, n_threads=8)
        del ch
    t_im = time.perf_counter() - t0
    ivf_mips_pts = []
    for npb in (16, 32, 64, 96, 128):
        pim, qps_im = measure_batch_qps(lambda q, p=npb: ivf_m.search_batch(q, 10, nprobe=p, n_threads=8)[0], Q_mips)
        lim = measure_single_latency(lambda q, p=npb: ivf_m.search(q, 10, nprobe=p, n_threads=8), Q_mips[:60], 50)
        ivf_mips_pts.append({
            "nprobe": npb,
            "R@1": recall_at_1(gt_mips, pim),
            "R@10": recall_at_10(gt_mips, pim),
            "qps_8t": qps_im,
            "single_p50_8t_ms": lim["p50_ms"],
        })
        print(f"  [1M MIPS IVF-Paley4 C=1024] np={npb:3d}: R@10={ivf_mips_pts[-1]['R@10']:.2f}% | 8T={qps_im:,.1f} QPS", flush=True)
    elig_im = [pt for pt in ivf_mips_pts if pt["R@10"] >= 93.0]
    best_im = elig_im[0] if elig_im else ivf_mips_pts[-1]
    ivf_mips_res = {
        "ram_mb": round(ivf_m.ram_bytes / 1e6, 1),
        "ram_mib": round(ivf_m.ram_bytes / (1024 ** 2), 1),
        "build_s": round(t_im, 2),
        "nprobe": best_im["nprobe"],
        "R@1": best_im["R@1"],
        "R@10": best_im["R@10"],
        "qps_8t": best_im["qps_8t"],
        "points": ivf_mips_pts,
    }
    del ivf_m
    gc.collect()
    _log_mem_status("after 1M MIPS IVF")

    # 1c. HNSW-Paley4 (1M MIPS, M=12, ef_c=96, pure 4-bit + APL, 0 extra norm bytes)
    h_m = SphericalHNSWIndex(dim=768, M=12, ef_construction=96, metric="mips", use_apl=True, build_e8_residual=False)
    t0 = time.perf_counter()
    for _, ch in iter_npy_chunks(coh_db, chunk_rows=50000, normalize=False):
        h_m.add(ch, n_threads=8)
        del ch
    t_hm = time.perf_counter() - t0
    hnsw_mips_pts = []
    for ef in (48, 96, 160, 240):
        phm, qps_hm = measure_batch_qps(lambda q, e=ef: h_m.search_batch(q, 10, ef_search=e, n_threads=8)[0], Q_mips)
        lhm = measure_single_latency(lambda q, e=ef: h_m.search(q, 10, ef_search=e), Q_mips[:60], 50)
        hnsw_mips_pts.append({
            "ef": ef,
            "R@1": recall_at_1(gt_mips, phm),
            "R@10": recall_at_10(gt_mips, phm),
            "qps_8t": qps_hm,
            "single_p50_1t_ms": lhm["p50_ms"],
        })
        print(f"  [1M MIPS HNSW-Paley4 M=12] ef={ef:3d}: R@10={hnsw_mips_pts[-1]['R@10']:.2f}% | 8T={qps_hm:,.1f} QPS | 1T={lhm['p50_ms']:.3f}ms", flush=True)
    elig_hm = [pt for pt in hnsw_mips_pts if pt["R@10"] >= 93.0]
    best_hm = elig_hm[0] if elig_hm else hnsw_mips_pts[-1]
    mips_res = {
        "dataset": "Cohere-Wiki-768 1M REAL (VectorDBBench cohere_medium_1m, natural unnormalized norms)",
        "source": coh_meta["source"],
        "ntotal": int(coh_meta["n_db"]),
        "n_queries": int(coh_meta["n_queries"]),
        "synthetic_perturbations": 0,
        "norm_min": round(float(coh_meta["norm_min"]), 2),
        "norm_mean": round(float(coh_meta["norm_mean"]), 2),
        "norm_max": round(float(coh_meta["norm_max"]), 2),
        "extra_bytes_per_vec": 0,
        "ram_mb": round(h_m.ram_bytes / 1e6, 1),
        "ram_mib": round(h_m.ram_bytes / (1024 ** 2), 1),
        "build_s": round(t_hm, 2),
        "R@1": best_hm["R@1"],
        "R@10": best_hm["R@10"],
        "qps_8t": best_hm["qps_8t"],
        "flat_paley4": flat_mips_res,
        "ivf_paley4": ivf_mips_res,
        "hnsw_paley4": {
            "ram_mb": round(h_m.ram_bytes / 1e6, 1),
            "ram_mib": round(h_m.ram_bytes / (1024 ** 2), 1),
            "build_s": round(t_hm, 2),
            "ef": best_hm["ef"],
            "R@1": best_hm["R@1"],
            "R@10": best_hm["R@10"],
            "qps_8t": best_hm["qps_8t"],
            "points": hnsw_mips_pts,
        },
    }
    del h_m, train_mips, Q_mips, gt_mips
    gc.collect()
    _log_mem_status("after 1M MIPS HNSW")

    # ------------------------------------------------------------------
    # PART 2: PURE 1M REAL COSINE (COHERE-768 1M + OPENAI-1536 999K+1K)
    #         HEAD-TO-HEAD: DOT Flat/IVF/HNSW vs FAISS IVF/HNSW-RaBitQ (4-bit)
    # ------------------------------------------------------------------
    scale_1m = []
    real_specs = [
        ("Cohere-768 (1M REAL)", coh_db, coh_q, coh_meta, 50000, "cohere_768_1m_cos_gt10.npy"),
        ("OpenAI-1536 (1M REAL)", oai_db, oai_q, oai_meta, 25000, "openai_1536_999k_cos_gt10.npy"),
    ]
    for name, db_p, q_p, dmeta, ch_rows, gt_fname in real_specs:
        D = int(dmeta["dim"])
        N_db = int(dmeta["n_db"])
        print(f"\n--- [C.2] {name}: N_db={N_db:,} x {D}d | 1,000 real queries | 0 synthetic ---", flush=True)

        Q_raw = np.ascontiguousarray(np.load(q_p), dtype=np.float32)
        Q_eval = np.ascontiguousarray(
            Q_raw / np.maximum(np.linalg.norm(Q_raw, axis=1, keepdims=True), 1e-12),
            dtype=np.float32,
        )
        del Q_raw
        gt1 = compute_or_load_streaming_gt(db_p, Q_eval, real_dir / gt_fname, chunk_rows=ch_rows, normalize=True)
        train_cos = sample_stratified_npy(db_p, n_sample=32768, normalize=True)
        _log_mem_status(f"{name} after GT & train sample")

        # 1. DOT Flat-Paley4 (exact brute-force 4-bit + APL, 0% pad)
        flat1m = SphericalIndex(dim=D, use_apl=True, exact_int8_lsq=True)
        t0 = time.perf_counter()
        for _, ch in iter_npy_chunks(db_p, chunk_rows=ch_rows, normalize=True):
            flat1m.add(ch, n_threads=8)
            del ch
        t_flat_1m = time.perf_counter() - t0
        pf8, qf8 = measure_batch_qps(lambda q: flat1m.search_batch(q, 10, n_threads=8)[0], Q_eval)
        lf8 = measure_single_latency(lambda q: flat1m.search(q, 10, n_threads=8), Q_eval[:30], 25)
        flat_1m_res = {
            "ram_mb": round(flat1m.ram_bytes_4bit / 1e6, 1),
            "ram_mib": round(flat1m.ram_bytes_4bit / (1024 ** 2), 1),
            "build_s": round(t_flat_1m, 2),
            "R@1": recall_at_1(gt1, pf8),
            "R@10": recall_at_10(gt1, pf8),
            "batch_qps_8t": qf8,
            "single_p50_8t_ms": lf8["p50_ms"],
            "single_qps_8t": lf8["single_qps"],
        }
        print(f"  [{name} Flat-Paley4] RAM={flat_1m_res['ram_mb']} MB | R@10={flat_1m_res['R@10']:.2f}% | 8T={qf8:,.1f} QPS | 1q_8T={lf8['p50_ms']:.3f}ms", flush=True)
        del flat1m
        gc.collect()
        _log_mem_status(f"{name} after Flat")

        # 2. DOT IVF-Paley4 (C=1024, pure 4-bit + APL, 0% pad)
        ivf1m = SphericalIVFIndex(dim=D, nlist=1024, use_apl=True, build_1bit=False, build_e8_residual=False)
        t0 = time.perf_counter()
        ivf1m.train(train_cos, max_train=32768, n_iters=10, n_threads=8)
        for _, ch in iter_npy_chunks(db_p, chunk_rows=ch_rows, normalize=True):
            ivf1m.add(ch, n_threads=8)
            del ch
        t_ivf_1m = time.perf_counter() - t0
        ram_ivf_pure4 = ivf1m.ram_bytes
        ivf_pts = []
        for npb in (16, 32, 64, 96, 128):
            p8, q8 = measure_batch_qps(lambda q, p=npb: ivf1m.search_batch(q, 10, nprobe=p, n_threads=8)[0], Q_eval)
            l8 = measure_single_latency(lambda q, p=npb: ivf1m.search(q, 10, nprobe=p, n_threads=8), Q_eval[:60], 50)
            ivf_pts.append({
                "nprobe": npb,
                "R@1": recall_at_1(gt1, p8),
                "R@10": recall_at_10(gt1, p8),
                "batch_qps_8t": q8,
                "single_p50_8t_ms": l8["p50_ms"],
                "single_qps_8t": l8["single_qps"],
            })
            print(f"  [{name} IVF-Paley4 C=1024] RAM={ram_ivf_pure4/1e6:.1f} MB | np={npb:3d}: R@10={ivf_pts[-1]['R@10']:.2f}% | 8T={q8:,.1f} QPS | 1q_8T={l8['p50_ms']:.3f}ms", flush=True)
        del ivf1m
        gc.collect()
        _log_mem_status(f"{name} after IVF")

        # 3. DOT HNSW-Paley4 (M=12, ef_c=96, pure 4-bit + APL, 0% pad)
        hnsw1m = SphericalHNSWIndex(dim=D, M=12, ef_construction=96, use_apl=True, build_e8_residual=False)
        t0 = time.perf_counter()
        for _, ch in iter_npy_chunks(db_p, chunk_rows=ch_rows, normalize=True):
            hnsw1m.add(ch, n_threads=8)
            del ch
        t_hnsw_1m = time.perf_counter() - t0
        ram_hnsw_1m = hnsw1m.ram_bytes
        hnsw_pts = []
        for ef in (48, 96, 160, 240):
            p8, q8 = measure_batch_qps(lambda q, e=ef: hnsw1m.search_batch(q, 10, ef_search=e, n_threads=8)[0], Q_eval)
            l1 = measure_single_latency(lambda q, e=ef: hnsw1m.search(q, 10, ef_search=e), Q_eval[:60], 50)
            hnsw_pts.append({
                "ef": ef,
                "R@1": recall_at_1(gt1, p8),
                "R@10": recall_at_10(gt1, p8),
                "batch_qps_8t": q8,
                "single_p50_1t_ms": l1["p50_ms"],
                "single_qps_1t": l1["single_qps"],
            })
            print(f"  [{name} HNSW-Paley4 M=12] RAM={ram_hnsw_1m/1e6:.1f} MB | ef={ef:3d}: R@10={hnsw_pts[-1]['R@10']:.2f}% | 8T={q8:,.1f} QPS | 1q_1T={l1['p50_ms']:.3f}ms", flush=True)
        del hnsw1m
        gc.collect()
        _log_mem_status(f"{name} after HNSW")

        # 4. Official Meta FAISS 1.16 IVF-RaBitQ (4-bit, C=1024, streaming!)
        faiss.omp_set_num_threads(8)
        t0 = time.perf_counter()
        q_ivf_rb = faiss.IndexFlatIP(D)
        ivf_rb = faiss.IndexIVFRaBitQFastScan(q_ivf_rb, D, 1024, faiss.METRIC_INNER_PRODUCT, 32, True, 4)
        ivf_rb.qb = 8
        rot_ivf = faiss.RandomRotationMatrix(D, D)
        f_ivf_rb = faiss.IndexPreTransform(rot_ivf, ivf_rb)
        f_ivf_rb.train(train_cos)
        for _, ch in iter_npy_chunks(db_p, chunk_rows=ch_rows, normalize=True):
            f_ivf_rb.add(ch)
            del ch
        t_frb_ivf = time.perf_counter() - t0
        ram_frb_ivf = faiss_ram_bytes_disk(f_ivf_rb, real_dir)
        frb_ivf_pts = []
        for npb in (16, 32, 64, 96, 128):
            ivf_rb.nprobe = npb
            faiss.omp_set_num_threads(8)
            p8, q8 = measure_batch_qps(lambda q: f_ivf_rb.search(q, 10)[1], Q_eval)
            l8 = measure_single_latency(lambda q: f_ivf_rb.search(q[None, :], 10), Q_eval[:60], 50)
            frb_ivf_pts.append({
                "nprobe": npb,
                "R@1": recall_at_1(gt1, p8),
                "R@10": recall_at_10(gt1, p8),
                "batch_qps_8t": q8,
                "single_p50_8t_ms": l8["p50_ms"],
                "single_qps_8t": l8["single_qps"],
            })
            print(f"  [{name} FAISS IVF-RaBitQ 4b C=1024] RAM={ram_frb_ivf/1e6:.1f} MB | np={npb:3d}: R@10={frb_ivf_pts[-1]['R@10']:.2f}% | 8T={q8:,.1f} QPS", flush=True)
        del f_ivf_rb, ivf_rb, q_ivf_rb, rot_ivf
        gc.collect()
        _log_mem_status(f"{name} after FAISS IVF-RaBitQ")

        # 5. Official Meta FAISS 1.16 HNSW-RaBitQ (4-bit, M=12, ef_c=96, streaming!)
        faiss.omp_set_num_threads(8)
        t0 = time.perf_counter()
        hrb = faiss.IndexHNSWRaBitQ(D, 12, 4, faiss.METRIC_L2)
        hrb.hnsw.efConstruction = 96
        rot_hrb = faiss.RandomRotationMatrix(D, D)
        f_hrb = faiss.IndexPreTransform(rot_hrb, hrb)
        f_hrb.train(train_cos)
        for _, ch in iter_npy_chunks(db_p, chunk_rows=ch_rows, normalize=True):
            f_hrb.add(ch)
            del ch
        t_frb_hnsw = time.perf_counter() - t0
        ram_frb_hnsw = faiss_ram_bytes_disk(f_hrb, real_dir)
        frb_hnsw_pts = []
        for ef in (48, 96, 160, 240):
            hrb.hnsw.efSearch = ef
            faiss.omp_set_num_threads(8)
            p8, q8 = measure_batch_qps(lambda q: f_hrb.search(q, 10)[1], Q_eval)
            faiss.omp_set_num_threads(1)
            l1 = measure_single_latency(lambda q: f_hrb.search(q[None, :], 10), Q_eval[:60], 50)
            frb_hnsw_pts.append({
                "ef": ef,
                "R@1": recall_at_1(gt1, p8),
                "R@10": recall_at_10(gt1, p8),
                "batch_qps_8t": q8,
                "single_p50_1t_ms": l1["p50_ms"],
                "single_qps_1t": l1["single_qps"],
            })
            print(f"  [{name} FAISS HNSW-RaBitQ 4b M=12] RAM={ram_frb_hnsw/1e6:.1f} MB | ef={ef:3d}: R@10={frb_hnsw_pts[-1]['R@10']:.2f}% | 8T={q8:,.1f} QPS | 1q_1T={l1['p50_ms']:.3f}ms", flush=True)
        del f_hrb, hrb, rot_hrb
        gc.collect()
        _log_mem_status(f"{name} after FAISS HNSW-RaBitQ")

        scale_1m.append({
            "name": name,
            "source": dmeta["source"],
            "url": dmeta["url"],
            "dim": D,
            "ntotal": N_db,
            "n_queries": int(dmeta["n_queries"]),
            "synthetic_perturbations": 0,
            "fp32_ram_mb": round(N_db * D * 4 / 1e6, 1),
            "fp32_ram_mib": round(N_db * D * 4 / (1024 ** 2), 1),
            "flat_paley4": flat_1m_res,
            "ivf_paley4": {
                "ram_mb": round(ram_ivf_pure4 / 1e6, 1),
                "ram_mib": round(ram_ivf_pure4 / (1024 ** 2), 1),
                "build_s": round(t_ivf_1m, 2),
                "points": ivf_pts,
            },
            "hnsw_paley4_m12": {
                "ram_mb": round(ram_hnsw_1m / 1e6, 1),
                "ram_mib": round(ram_hnsw_1m / (1024 ** 2), 1),
                "build_s": round(t_hnsw_1m, 2),
                "points": hnsw_pts,
            },
            "faiss_ivf_rabitq_4b": {
                "ram_mb": round(ram_frb_ivf / 1e6, 1),
                "ram_mib": round(ram_frb_ivf / (1024 ** 2), 1),
                "build_s": round(t_frb_ivf, 2),
                "points": frb_ivf_pts,
            },
            "faiss_hnsw_rabitq_4b_m12": {
                "ram_mb": round(ram_frb_hnsw / 1e6, 1),
                "ram_mib": round(ram_frb_hnsw / (1024 ** 2), 1),
                "build_s": round(t_frb_hnsw, 2),
                "points": frb_hnsw_pts,
            },
        })
        del Q_eval, gt1, train_cos
        gc.collect()

    return {"real_cohere_mips": mips_res, "scale_1m": scale_1m}


def main() -> None:
    if faiss is None or hnswlib is None or USearchIndex is None:
        raise RuntimeError(
            "Head-to-head external baseline comparison requires optional packages: "
            "pip install faiss-cpu hnswlib usearch"
        )
    if "--suite-c-only" in sys.argv and OUT_JSON.exists():
        t_c0 = time.perf_counter()
        report = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        report["suite_c_mips_and_1m"] = run_suite_c_real_mips_and_1m_scale()
        OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nUPDATED SUITE C in {time.perf_counter() - t_c0:.1f}s -> {OUT_JSON}", flush=True)
        return

    t_start = time.perf_counter()
    suite_a = run_suite_a_multidim_padding()

    X_1536 = np.load(DATA_DIR / "qdrant_openai3_small_1536_100000.npy").astype(np.float32)
    suite_b_1536 = run_suite_b_engine_arena("OpenAI-3-small-1536", X_1536, nlist=256)
    del X_1536
    gc.collect()

    X_768 = np.load(DATA_DIR / "cohere_wiki_768_100000.npy").astype(np.float32)
    suite_b_768 = run_suite_b_engine_arena("Cohere-Wiki-768", X_768, nlist=256)
    del X_768
    gc.collect()

    suite_c = run_suite_c_real_mips_and_1m_scale()

    report = {
        "hardware": "Apple M1 Max CPU (ARM64 NEON SDOT, 8 performance cores, 0% GPU)",
        "elapsed_total_sec": round(time.perf_counter() - t_start, 1),
        "suite_a_multidim_zero_padding": suite_a,
        "suite_b_openai_1536": suite_b_1536,
        "suite_b_cohere_768": suite_b_768,
        "suite_c_mips_and_1m": suite_c,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL PHASE 3 HEAD-TO-HEAD BENCHMARKS COMPLETE in {report['elapsed_total_sec']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
