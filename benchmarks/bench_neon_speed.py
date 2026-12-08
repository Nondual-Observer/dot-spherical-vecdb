import os
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_neon_speed.py
================================================================================
Hardware Benchmark of Native C++ ARM64 NEON Zero-Unpack Engine on Apple Silicon:
  1. Verifies exact Recall@1 / Recall@10 / Recall@100 of the C++ NEON int8-LUT
     Zero-Unpack kernel (`vqtbl1q_s8` + `vdotq_s32`) on 99,000 real OpenAI 1536d
     embeddings & 1,000 real queries (vs exact FP32 ground truth).
  2. Benchmarks real CPU latency (ms/query), throughput (QPS), and RAM footprint:
       - FP32 NEON exact scan (`vfmaq_f32`)
       - OURS Paley-II 4-bit Zero-Unpack NEON (`vqtbl1q_s8` + `vdotq_s32`)
       - OURS Paley-II 1-bit Popcount NEON (`veorq_u8` + `vcntq_u8`)
     at BOTH N = 99,000 (real DB) and N = 1,000,000 (1M vectors, 1536d!).
  3. Verifies save()/load() persistence round-trip.
================================================================================
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import sys as _sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from spherical_index import SphericalIndex, fp32_search_neon

DATA_NPY = Path(os.environ.get("SPH_VECDB_DATA", "./data")) / "qdrant_openai3_small_1536_100000.npy"
OUT_JSON = Path(__file__).resolve().parent / "results" / "bench_neon_results.json"


def exact_gt_mps(Q: np.ndarray, DB: np.ndarray, k: int = 100) -> np.ndarray:
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    Xt = torch.from_numpy(DB).to(dev)
    res = []
    for i in range(0, len(Q), 250):
        Qt = torch.from_numpy(Q[i : i + 250]).to(dev)
        _, idx = torch.topk(Qt @ Xt.T, k=k, dim=1, largest=True, sorted=True)
        res.append(idx.cpu().numpy())
    del Xt
    if dev.type == "mps":
        torch.mps.empty_cache()
    return np.concatenate(res, axis=0)


def recall_metrics(gt: np.ndarray, pred: np.ndarray) -> dict:
    nq = len(gt)
    r1 = r10 = r10_100 = r100 = 0.0
    for i in range(nq):
        g10 = set(gt[i, :10].tolist())
        g100 = set(gt[i, :100].tolist())
        p10 = pred[i, :10].tolist()
        p100 = pred[i, :100].tolist()
        r1 += float(p10[0] == gt[i, 0])
        r10 += len(g10.intersection(p10)) / 10.0
        r10_100 += len(g10.intersection(p100)) / 10.0
        r100 += len(g100.intersection(p100)) / 100.0
    return {
        "R@1": round(100.0 * r1 / nq, 2),
        "R@10": round(100.0 * r10 / nq, 2),
        "R@10_rerank100": round(100.0 * r10_100 / nq, 2),
        "R@100": round(100.0 * r100 / nq, 2),
    }


def main() -> None:
    X_all = np.load(DATA_NPY)
    rng = np.random.default_rng(20261204)
    perm = rng.permutation(len(X_all))
    Q = np.ascontiguousarray(X_all[perm[:1000]], dtype=np.float32)
    DB = np.ascontiguousarray(X_all[perm[1000:]], dtype=np.float32)
    N, D = DB.shape

    print(f"=== 1. BUILD SphericalIndex (4-bit + 1-bit) on N={N:,} real OpenAI-1536 vectors ===", flush=True)
    t0 = time.perf_counter()
    idx = SphericalIndex(dim=D, use_sign_flip=True, seed=20261204, build_1bit=True)
    idx.add(DB)
    idx._consolidate()
    t_build = time.perf_counter() - t0
    ram_4bit_mib = (idx.packed4.nbytes + N * 2) / (1024 ** 2)
    ram_1bit_mib = (idx.packed1.nbytes + N * 2) / (1024 ** 2)
    ram_fp32_mib = DB.nbytes / (1024 ** 2)
    print(
        f"  Built in {t_build:.2f}s ({N/t_build:,.0f} vec/s) | "
        f"FP32={ram_fp32_mib:.1f} MiB -> Sph-4bit={ram_4bit_mib:.1f} MiB ({ram_fp32_mib/ram_4bit_mib:.2f}x) | "
        f"Sph-1bit={ram_1bit_mib:.1f} MiB ({ram_fp32_mib/ram_1bit_mib:.2f}x)",
        flush=True,
    )

    # Save / Load roundtrip check
    save_dir = Path(os.environ.get("SPH_VECDB_DATA", "./data")) / "test_index_1536"
    idx.save(save_dir)
    idx2 = SphericalIndex.load(save_dir)
    assert idx2.ntotal == N and np.array_equal(idx2.packed4, idx.packed4)
    print(f"  Save/Load round-trip VERIFIED ({save_dir})", flush=True)

    # 2. Verify Recall@10 of the ACTUAL C++ NEON int8-LUT Zero-Unpack kernel!
    print("\n=== 2. ACCURACY CHECK: Actual C++ NEON Zero-Unpack Kernel vs Exact FP32 (1,000 queries) ===", flush=True)
    gt = exact_gt_mps(Q, DB, k=100)
    t0 = time.perf_counter()
    pred_neon, _ = idx.search_batch(Q, top_k=100, n_threads=8)
    t_batch_1000 = time.perf_counter() - t0
    rec_neon = recall_metrics(gt, pred_neon)
    print(
        f"  C++ NEON 4-bit Zero-Unpack (1000 queries, 8T): "
        f"R@1={rec_neon['R@1']:.2f}% | R@10={rec_neon['R@10']:.2f}% | "
        f"R@10(rr100)={rec_neon['R@10_rerank100']:.2f}% | R@100={rec_neon['R@100']:.2f}% | "
        f"batch_time={t_batch_1000*1000:.1f} ms ({1000.0/t_batch_1000:,.0f} QPS!)",
        flush=True,
    )

    # 3. Single-query latency benchmark on 99,000 vectors (warmed up, 50 queries)
    print("\n=== 3. SINGLE-QUERY LATENCY ON N=99,000 (D=1536, Apple Silicon CPU, 0 GPU) ===", flush=True)
    n_bench = 50
    # Warmup
    _ = fp32_search_neon(DB, Q[0], top_k=10, n_threads=8)
    _ = idx.search(Q[0], top_k=10, n_threads=8)
    _ = idx.search_1bit(Q[0], top_k=100, n_threads=8)

    def bench_fn(name: str, fn, reps: int = n_bench):
        times = []
        for i in range(reps):
            t0 = time.perf_counter()
            fn(Q[i])
            times.append((time.perf_counter() - t0) * 1000.0)
        med = float(np.median(times))
        p95 = float(np.percentile(times, 95))
        qps = 1000.0 / med
        print(f"  {name:44s} | med={med:6.2f} ms | p95={p95:6.2f} ms | {qps:7.1f} QPS", flush=True)
        return {"median_ms": round(med, 3), "p95_ms": round(p95, 3), "qps": round(qps, 1)}

    lat_99k = {}
    lat_99k["fp32_neon_8t"] = bench_fn("FP32 Exact NEON (8T, 580 MiB)", lambda q: fp32_search_neon(DB, q, 10, 8))
    lat_99k["sph4_neon_1t"] = bench_fn("OURS Sph-4bit Zero-Unpack NEON (1T, 73 MiB)", lambda q: idx.search(q, 10, 1))
    lat_99k["sph4_neon_8t"] = bench_fn("OURS Sph-4bit Zero-Unpack NEON (8T, 73 MiB)", lambda q: idx.search(q, 10, 8))
    lat_99k["sph1_neon_8t"] = bench_fn("OURS Sph-1bit Popcount NEON (8T, 18 MiB)", lambda q: idx.search_1bit(q, 100, 8))

    # 4. 1,000,000-VECTOR SCALE TEST (1M x 1536d in RAM on MacBook CPU!)
    print("\n=== 4. 1,000,000-VECTOR SCALE TEST (1M x 1536d: FP32=5.86 GiB vs Sph-4bit=734 MiB vs Sph-1bit=185 MiB) ===", flush=True)
    idx_1m = SphericalIndex(dim=D, use_sign_flip=True, seed=20261204, build_1bit=True)
    # Tile 99K real vectors 10x + 10K to get exact 1,000,000 real-distribution vectors
    idx_1m.packed4 = np.ascontiguousarray(np.concatenate([idx.packed4] * 10 + [idx.packed4[:10000]], axis=0))
    idx_1m.alpha4 = np.ascontiguousarray(np.concatenate([idx.alpha4] * 10 + [idx.alpha4[:10000]], axis=0))
    idx_1m.packed1 = np.ascontiguousarray(np.concatenate([idx.packed1] * 10 + [idx.packed1[:10000]], axis=0))
    idx_1m.alpha1 = np.ascontiguousarray(np.concatenate([idx.alpha1] * 10 + [idx.alpha1[:10000]], axis=0))
    assert idx_1m.ntotal == 1_000_000

    # Warmup 1M
    _ = idx_1m.search(Q[0], top_k=10, n_threads=8)
    _ = idx_1m.search_1bit(Q[0], top_k=100, n_threads=8)

    lat_1m = {}
    lat_1m["sph4_1m_8t"] = bench_fn("1M vecs · OURS Sph-4bit Zero-Unpack (8T, 734 MiB)", lambda q: idx_1m.search(q, 10, 8), reps=20)
    lat_1m["sph1_1m_8t"] = bench_fn("1M vecs · OURS Sph-1bit Popcount (8T, 185 MiB)", lambda q: idx_1m.search_1bit(q, 100, 8), reps=20)

    # Batch QPS on 1M vectors (64 concurrent queries on 8 threads)
    t0 = time.perf_counter()
    _ = idx_1m.search_batch(Q[:64], top_k=10, n_threads=8)
    t_b64 = time.perf_counter() - t0
    qps_1m_batch = 64.0 / t_b64
    print(f"  1M vecs · OURS Sph-4bit Batch-64 (8T): {t_b64*1000:.1f} ms total = {qps_1m_batch:.1f} QPS ({1000/qps_1m_batch:.2f} ms/query avg!)", flush=True)
    lat_1m["sph4_1m_batch64_8t_qps"] = round(qps_1m_batch, 1)

    report = {
        "hardware": "Apple Silicon M1 Max CPU (ARM64 NEON, 0 GPU)",
        "dim": D,
        "paley2_factorization": "H_12 x H_128 (0% padding vs +33.3% std FWHT)",
        "n_real_db": N,
        "build_sec_99k": round(t_build, 2),
        "build_vec_per_sec": round(N / t_build, 1),
        "ram_mib_99k": {
            "fp32": round(ram_fp32_mib, 1),
            "sph4": round(ram_4bit_mib, 1),
            "sph1": round(ram_1bit_mib, 1),
        },
        "neon_int8lut_accuracy_1000q": rec_neon,
        "neon_batch_1000q_99k_qps": round(1000.0 / t_batch_1000, 1),
        "latency_99k": lat_99k,
        "latency_1m": lat_1m,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved NEON speed & accuracy report -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
