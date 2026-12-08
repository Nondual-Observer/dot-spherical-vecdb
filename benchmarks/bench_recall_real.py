#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_recall_real.py
================================================================================
Real-data ANN Quantization Benchmark on 100,000 real OpenAI embeddings
(Qdrant/dbpedia-entities-openai3-text-embedding-3-small-1536-100K, D=1536=12*128,
and optional 3072d = 12*256).

Compares ZERO-TRAINING non-power-of-two Paley-II Spherical Codec (4/3/2/1-bit)
against FP32 Exact, SQ8 (INT8), Naive SQ4, Naive Binary, and Standard Power-of-2
FWHT (padded 1536->2048, +33.3% RAM overhead).
================================================================================
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
import sys as _sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download

from paley_core import (
    LLOYD_MAX_4BIT,
    S63_LUT,
    build_sylvester_matrix,
    decode_spherical_lloyd_rotated,
    encode_spherical_1bit_rabitq,
    encode_spherical_lloyd,
    encode_spherical_s63_sg64,
    paley2_transform,
)

DATA_DIR = Path(os.environ.get("SPH_VECDB_DATA", "./data"))
OUT_JSON = Path(__file__).resolve().parent / "results" / "bench_recall_results.json"


def load_qdrant_openai_1536(max_rows: int = 100_000) -> np.ndarray:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_npy = DATA_DIR / f"qdrant_openai3_small_1536_{max_rows}.npy"
    if cache_npy.exists():
        print(f"[DATA] Loading cached {cache_npy}...", flush=True)
        return np.load(cache_npy)

    repo = "Qdrant/dbpedia-entities-openai3-text-embedding-3-small-1536-100K"
    api = HfApi()
    pfiles = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet"))
    print(f"[DATA] Downloading {len(pfiles)} parquet files from {repo}...", flush=True)
    chunks = []
    tot = 0
    for pf in pfiles:
        lp = hf_hub_download(repo_id=repo, filename=pf, repo_type="dataset", local_dir=str(DATA_DIR / "hf_1536"))
        tbl = pq.read_table(lp)
        # Find embedding column
        col = None
        for name in tbl.column_names:
            if "embed" in name.lower() or "openai" in name.lower() or "vector" in name.lower():
                col = name
                break
        if col is None:
            raise RuntimeError(f"Could not find embedding column in {tbl.column_names}")
        arr = np.vstack(tbl[col].to_pylist()).astype(np.float32)
        chunks.append(arr)
        tot += len(arr)
        print(f"  loaded {pf}: shape={arr.shape} (total={tot})", flush=True)
        if tot >= max_rows:
            break
    X = np.concatenate(chunks, axis=0)[:max_rows]
    # Normalize to unit sphere (OpenAI embeddings are already ~unit norm, make exact)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = (X / np.maximum(norms, 1e-12)).astype(np.float32)
    np.save(cache_npy, X)
    print(f"[DATA] Saved {cache_npy} shape={X.shape} ({X.nbytes/1e6:.1f} MB)", flush=True)
    return X


def topk_indices_torch(Q: np.ndarray, X: np.ndarray, k: int = 100, batch_q: int = 250) -> np.ndarray:
    """Fast exact top-k using Apple Silicon MPS (or CPU BLAS fallback)."""
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(dev)
    res = []
    for i in range(0, len(Q), batch_q):
        Qt = torch.from_numpy(np.ascontiguousarray(Q[i : i + batch_q], dtype=np.float32)).to(dev)
        sim = Qt @ Xt.T
        _, idx = torch.topk(sim, k=k, dim=1, largest=True, sorted=True)
        res.append(idx.cpu().numpy())
    del Xt
    if dev.type == "mps":
        torch.mps.empty_cache()
    return np.concatenate(res, axis=0)


def compute_recalls(gt_idx: np.ndarray, pred_idx: np.ndarray) -> dict:
    nq = len(gt_idx)
    r1 = r10 = r10_100 = r100 = 0.0
    for i in range(nq):
        g1 = gt_idx[i, 0]
        g10 = set(gt_idx[i, :10].tolist())
        g100 = set(gt_idx[i, :100].tolist())
        p10 = pred_idx[i, :10].tolist()
        p100 = pred_idx[i, :100].tolist()
        r1 += float(p10[0] == g1)
        r10 += len(g10.intersection(p10)) / 10.0
        r10_100 += len(g10.intersection(p100)) / 10.0  # Recall@10 after top-100 rerank!
        r100 += len(g100.intersection(p100)) / 100.0
    return {
        "R@1": round(100.0 * r1 / nq, 2),
        "R@10": round(100.0 * r10 / nq, 2),
        "R@10_rerank100": round(100.0 * r10_100 / nq, 2),
        "R@100": round(100.0 * r100 / nq, 2),
    }


def main() -> None:
    X_all = load_qdrant_openai_1536(100_000)
    rng = np.random.default_rng(20261204)
    perm = rng.permutation(len(X_all))
    n_q = 1000
    Q = X_all[perm[:n_q]]
    DB = X_all[perm[n_q:]]
    N, D = DB.shape
    fp32_mb = DB.nbytes / (1024 ** 2)
    print(f"\n=== BENCHMARK SETUP: N={N:,} DB vectors, Q={n_q:,} queries, D={D} (12 x 128), FP32={fp32_mb:.1f} MiB ===", flush=True)

    # Check anisotropy / outlier kurtosis before vs after Paley-II
    kurt_raw = float(np.mean((DB / (np.std(DB, axis=1, keepdims=True) + 1e-12)) ** 4))
    max_raw = float(np.mean(np.max(np.abs(DB), axis=1) * math.sqrt(D)))
    DB_rot_preview = paley2_transform(DB[:2000], use_sign_flip=True)
    kurt_rot = float(np.mean((DB_rot_preview / (np.std(DB_rot_preview, axis=1, keepdims=True) + 1e-12)) ** 4))
    max_rot = float(np.mean(np.max(np.abs(DB_rot_preview), axis=1) * math.sqrt(D)))
    print(f"[ISOTROPY] Raw OpenAI-1536: kurtosis={kurt_raw:.2f} (Gaussian=3.00), mean max|z|={max_raw:.2f}", flush=True)
    print(f"[ISOTROPY] After Paley-II:  kurtosis={kurt_rot:.2f} (Gaussian=3.00), mean max|z|={max_rot:.2f}", flush=True)

    t0 = time.perf_counter()
    gt_idx = topk_indices_torch(Q, DB, k=100)
    print(f"[GT] Exact FP32 top-100 computed in {time.perf_counter()-t0:.2f}s\n", flush=True)

    results = []

    def record(name: str, bytes_per_vec: float, enc_sec: float, pred_idx: np.ndarray, extra: dict | None = None):
        rec = compute_recalls(gt_idx, pred_idx)
        comp = (D * 4.0) / bytes_per_vec
        mb = (N * bytes_per_vec) / (1024 ** 2)
        row = {
            "method": name,
            "bits_eff": round(8.0 * bytes_per_vec / D, 3),
            "compression": round(comp, 2),
            "ram_mib_99k": round(mb, 1),
            "encode_s": round(enc_sec, 2),
            **rec,
        }
        if extra:
            row.update(extra)
        results.append(row)
        print(
            f"  {name:38s} | {row['bits_eff']:5.2f} b/d | {comp:5.2f}x | {mb:6.1f} MiB | "
            f"R@1={rec['R@1']:5.2f}% | R@10={rec['R@10']:5.2f}% | R@10(rr100)={rec['R@10_rerank100']:5.2f}% | R@100={rec['R@100']:5.2f}%",
            flush=True,
        )

    # 1. Baseline: Scalar INT8 per-vector (Qdrant/FAISS SQ8)
    t0 = time.perf_counter()
    sc8 = np.max(np.abs(DB), axis=1, keepdims=True) / 127.0
    q8 = np.clip(np.round(DB / np.maximum(sc8, 1e-12)), -127, 127).astype(np.int8)
    t_enc = time.perf_counter() - t0
    DB_sq8 = q8.astype(np.float32) * sc8.astype(np.float16).astype(np.float32)
    record("SQ8 (Scalar INT8, no rotation)", D * 1.0 + 2.0, t_enc, topk_indices_torch(Q, DB_sq8, 100))
    del DB_sq8, q8

    # 2. Baseline: Naive Scalar INT4 (no rotation)
    t0 = time.perf_counter()
    sc4 = np.max(np.abs(DB), axis=1, keepdims=True) / 7.0
    q4 = np.clip(np.round(DB / np.maximum(sc4, 1e-12)), -7, 7).astype(np.int8)
    t_enc = time.perf_counter() - t0
    DB_sq4 = q4.astype(np.float32) * sc4.astype(np.float16).astype(np.float32)
    record("SQ4 Naive (INT4, no rotation)", D * 0.5 + 2.0, t_enc, topk_indices_torch(Q, DB_sq4, 100))
    del DB_sq4, q4

    # 3. Baseline: Naive Binary (1-bit sign, no rotation, Qdrant BQ)
    t0 = time.perf_counter()
    DB_bq = np.where(DB >= 0.0, 1.0, -1.0).astype(np.float32)
    t_enc = time.perf_counter() - t0
    record("Binary Naive (1-bit, no rotation)", D / 8.0, t_enc, topk_indices_torch(Q, DB_bq, 100))
    del DB_bq

    # 4. Baseline: Standard Power-of-2 FWHT (padded 1536 -> 2048, +33.3% RAM!) + 4-bit Lloyd
    t0 = time.perf_counter()
    D_pad = 2048
    H2048 = build_sylvester_matrix(D_pad)
    DB_pad = np.zeros((N, D_pad), dtype=np.float32)
    DB_pad[:, :D] = DB
    Y_pad = DB_pad @ H2048
    Z_pad = Y_pad * math.sqrt(D_pad)
    mids4 = 0.5 * (LLOYD_MAX_4BIT[:-1] + LLOYD_MAX_4BIT[1:])
    c_pad = np.searchsorted(mids4, Z_pad).astype(np.uint8)
    C_pad = LLOYD_MAX_4BIT[c_pad]
    a_pad = (np.sum(C_pad * Y_pad, axis=1) / np.maximum(np.sum(C_pad * C_pad, axis=1), 1e-12)).astype(np.float16)
    t_enc = time.perf_counter() - t0
    Q_pad = np.zeros((n_q, D_pad), dtype=np.float32)
    Q_pad[:, :D] = Q
    Yq_pad = Q_pad @ H2048
    DB_pad_rec = C_pad * a_pad.astype(np.float32)[:, None]
    record("Std FWHT 2^k (pad 1536->2048) 4-bit", D_pad * 0.5 + 2.0, t_enc, topk_indices_torch(Yq_pad, DB_pad_rec, 100))
    del DB_pad, Y_pad, Z_pad, c_pad, C_pad, DB_pad_rec

    # Pre-rotate queries once with Paley-II (takes < 1 ms!)
    Yq_sf = paley2_transform(Q, use_sign_flip=True)
    Yq_pure = paley2_transform(Q, use_sign_flip=False)

    # 5. OURS: Paley-II Spherical 4-bit (S63 sg=64, exact Cuckoo codec, 0% padding)
    t0 = time.perf_counter()
    enc_s63 = encode_spherical_s63_sg64(DB, group_size=64, use_sign_flip=True)
    t_enc = time.perf_counter() - t0
    C_s63 = S63_LUT[enc_s63["codes"]].reshape(N, D // 64, 64) * enc_s63["scales"].astype(np.float32)[:, :, None]
    record(
        "OURS Paley-II Sph-4bit (S63 sg=64)",
        D * 0.5 + (D // 64) * 2.0,
        t_enc,
        topk_indices_torch(Yq_sf, C_s63.reshape(N, D), 100),
    )
    del enc_s63, C_s63

    # 6. OURS: Paley-II Spherical 4-bit (Lloyd-Max, 1 FP16 scale/vec, 0% padding -> 7.98x!)
    t0 = time.perf_counter()
    enc_4 = encode_spherical_lloyd(DB, bits=4, use_sign_flip=True)
    t_enc = time.perf_counter() - t0
    DB_4 = decode_spherical_lloyd_rotated(enc_4)
    record(
        "OURS Paley-II Sph-4bit (1-scale, 8x)",
        D * 0.5 + 2.0,
        t_enc,
        topk_indices_torch(Yq_sf, DB_4, 100),
    )

    # 6b. Check PURE self-inverse Paley-II (no sign flip) at 4-bit
    t0 = time.perf_counter()
    enc_4p = encode_spherical_lloyd(DB, bits=4, use_sign_flip=False)
    t_enc = time.perf_counter() - t0
    DB_4p = decode_spherical_lloyd_rotated(enc_4p)
    record(
        "OURS Paley-II PURE (no flip) 4-bit",
        D * 0.5 + 2.0,
        t_enc,
        topk_indices_torch(Yq_pure, DB_4p, 100),
    )
    del enc_4p, DB_4p

    # 7. OURS: Paley-II Spherical 3-bit (Lloyd-Max, 1-scale -> 10.6x!)
    t0 = time.perf_counter()
    enc_3 = encode_spherical_lloyd(DB, bits=3, use_sign_flip=True)
    t_enc = time.perf_counter() - t0
    DB_3 = decode_spherical_lloyd_rotated(enc_3)
    record(
        "OURS Paley-II Sph-3bit (1-scale, 10.6x)",
        D * (3.0 / 8.0) + 2.0,
        t_enc,
        topk_indices_torch(Yq_sf, DB_3, 100),
    )
    del enc_3, DB_3

    # 8. OURS: Paley-II Spherical 2-bit (Lloyd-Max, 1-scale -> 15.9x!)
    t0 = time.perf_counter()
    enc_2 = encode_spherical_lloyd(DB, bits=2, use_sign_flip=True)
    t_enc = time.perf_counter() - t0
    DB_2 = decode_spherical_lloyd_rotated(enc_2)
    record(
        "OURS Paley-II Sph-2bit (1-scale, 15.9x)",
        D * 0.25 + 2.0,
        t_enc,
        topk_indices_torch(Yq_sf, DB_2, 100),
    )
    del enc_2, DB_2

    # 9. OURS: Paley-II Spherical 1-bit (RaBitQ-style exact projection -> 31.7x!)
    t0 = time.perf_counter()
    enc_1 = encode_spherical_1bit_rabitq(DB, use_sign_flip=True)
    t_enc = time.perf_counter() - t0
    bits_unp = np.unpackbits(enc_1["packed"], axis=1)[:, :D]
    DB_1 = np.where(bits_unp == 1, 1.0, -1.0).astype(np.float32) * enc_1["alpha"].astype(np.float32)[:, None]
    record(
        "OURS Paley-II Sph-1bit (RaBitQ, 31.7x)",
        D / 8.0 + 2.0,
        t_enc,
        topk_indices_torch(Yq_sf, DB_1, 100),
    )
    del enc_1, bits_unp, DB_1, enc_4, DB_4

    payload = {
        "dataset": "Qdrant/dbpedia-entities-openai3-text-embedding-3-small-1536-100K",
        "n_db": int(N),
        "n_queries": int(n_q),
        "dim": int(D),
        "fp32_mib": round(fp32_mb, 2),
        "isotropy": {
            "raw_kurtosis": round(kurt_raw, 3),
            "paley2_kurtosis": round(kurt_rot, 3),
            "raw_mean_max_z": round(max_raw, 3),
            "paley2_mean_max_z": round(max_rot, 3),
        },
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved benchmark report -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
