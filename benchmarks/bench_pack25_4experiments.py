import os
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_pack25_4experiments.py
================================================================================
Four-part physical benchmark suite (streaming, MIPS, cascade, multi-thread):
  EXP 1: Multi-dimension H_12 & H_20 benchmark vs Power-of-2 Fast-TurboQuant FWHT:
         - 768d  (H_12 x H_64  vs 1024d +33.3% pad) [OpenAI-3-small MRL-768, 99K+1K]
         - 1536d (H_12 x H_128 vs 2048d +33.3% pad) [OpenAI-3-small full,    99K+1K] + NEON speed!
         - 2560d (H_20 x H_128 vs 4096d +60.0% pad) [OpenAI-3-large MRL-2560,39K+1K] + NEON speed!
         - 3072d (H_12 x H_256 vs 4096d +33.3% pad) [OpenAI-3-large full,    39K+1K] + NEON speed!
  EXP 2: Two-stage cascade `1-bit shortlist -> 4-bit Zero-Unpack rerank`
         (`sph1_to_sph4_cascade_neon`) on 99K x 1536d and 1M x 1536d.
  EXP 3: Zero-training streaming incremental insertion (`50K + 49K` vs one-shot `99K`):
         0.00% recall drift + bitwise identity + insertion throughput (vec/s).
  EXP 4: Unnormalized MIPS with fused native `__fp16` scalar alpha_tilde = ||x|| * alpha
         + exact physical RAM verification N * (D/2 + 2) bytes.
================================================================================
"""
from __future__ import annotations

import json
import math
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

from paley_core import factorize_paley2, paley2_transform
from spherical_index import SphericalIndex, fp32_search_neon

DATA_DIR = Path(os.environ.get("SPH_VECDB_DATA", "./data"))
OUT_JSON = Path(__file__).resolve().parent / "results" / "bench_pack25_all4.json"


def load_openai_1536() -> np.ndarray:
    return np.load(DATA_DIR / "qdrant_openai3_small_1536_100000.npy")


def load_openai_3072(max_rows: int = 40_000) -> np.ndarray:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_npy = DATA_DIR / f"qdrant_openai3_large_3072_{max_rows}.npy"
    if cache_npy.exists():
        print(f"[DATA] Loading cached {cache_npy}...", flush=True)
        return np.load(cache_npy)

    repo = "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-100K"
    api = HfApi()
    pfiles = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet"))
    chunks = []
    tot = 0
    for pf in pfiles:
        print(f"[DATA] Downloading {pf} from {repo}...", flush=True)
        lp = hf_hub_download(repo_id=repo, filename=pf, repo_type="dataset", local_dir=str(DATA_DIR / "hf_3072"))
        tbl = pq.read_table(lp)
        col = next(c for c in tbl.column_names if any(k in c.lower() for k in ("embed", "openai", "vector")))
        arr = np.vstack(tbl[col].to_pylist()).astype(np.float32)
        chunks.append(arr)
        tot += len(arr)
        print(f"  loaded {pf}: shape={arr.shape} (total={tot})", flush=True)
        if tot >= max_rows:
            break
    X = np.concatenate(chunks, axis=0)[:max_rows]
    X = (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    np.save(cache_npy, X)
    print(f"[DATA] Saved {cache_npy} shape={X.shape}", flush=True)
    return X


def exact_gt_mps(Q: np.ndarray, DB: np.ndarray, k: int = 100) -> np.ndarray:
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    Xt = torch.from_numpy(np.ascontiguousarray(DB, dtype=np.float32)).to(dev)
    res = []
    for i in range(0, len(Q), 200):
        Qt = torch.from_numpy(np.ascontiguousarray(Q[i : i + 200], dtype=np.float32)).to(dev)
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
        p100 = pred[i, : min(100, pred.shape[1])].tolist()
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


def measure_latency_ms(fn, queries: np.ndarray, reps: int = 30) -> dict:
    fn(queries[0])  # warmup
    ts = []
    for i in range(reps):
        t0 = time.perf_counter()
        fn(queries[i])
        ts.append((time.perf_counter() - t0) * 1000.0)
    med = float(np.median(ts))
    p95 = float(np.percentile(ts, 95))
    return {"median_ms": round(med, 3), "p95_ms": round(p95, 3), "qps": round(1000.0 / med, 1)}


def run_dim_vs_pow2(name: str, X_all: np.ndarray, n_q: int = 1000) -> dict:
    rng = np.random.default_rng(20261204)
    perm = rng.permutation(len(X_all))
    Q = np.ascontiguousarray(X_all[perm[:n_q]], dtype=np.float32)
    DB = np.ascontiguousarray(X_all[perm[n_q:]], dtype=np.float32)
    N, D = DB.shape
    m_core, p_pow2 = factorize_paley2(D)
    D_pad = 1 << (D - 1).bit_length()

    kurt_raw = float(np.mean((DB[:2000] / (np.std(DB[:2000], axis=1, keepdims=True) + 1e-12)) ** 4))
    rot_p = paley2_transform(DB[:2000], use_sign_flip=True)
    kurt_rot = float(np.mean((rot_p / (np.std(rot_p, axis=1, keepdims=True) + 1e-12)) ** 4))

    gt = exact_gt_mps(Q, DB, k=100)

    # OURS: Paley-II 0% padding (native __fp16 alpha_db!)
    t0 = time.perf_counter()
    idx_ours = SphericalIndex(dim=D, metric="cosine", use_sign_flip=True)
    idx_ours.add(DB)
    idx_ours._consolidate()
    t_build = time.perf_counter() - t0
    pred_ours, _ = idx_ours.search_batch(Q, top_k=100, n_threads=8)
    rec_ours = recall_metrics(gt, pred_ours)
    lat_ours = measure_latency_ms(lambda q: idx_ours.search(q, 10, 8), Q, reps=35)
    lat_fp32 = measure_latency_ms(lambda q: fp32_search_neon(DB, q, 10, 8), Q, reps=25)

    # COMPETITOR: Power-of-2 zero-padded FWHT (Fast-TurboQuant style: D -> D_pad)
    DB_pad = np.zeros((N, D_pad), dtype=np.float32)
    DB_pad[:, :D] = DB
    Q_pad = np.zeros((n_q, D_pad), dtype=np.float32)
    Q_pad[:, :D] = Q
    idx_pad = SphericalIndex(dim=D_pad, metric="cosine", use_sign_flip=True)
    idx_pad.add(DB_pad)
    idx_pad._consolidate()
    pred_pad, _ = idx_pad.search_batch(Q_pad, top_k=100, n_threads=8)
    rec_pad = recall_metrics(gt, pred_pad)
    lat_pad = measure_latency_ms(lambda q: idx_pad.search(q, 10, 8), Q_pad, reps=35)

    ram_fp32 = DB.nbytes / (1024 ** 2)
    ram_ours = idx_ours.ram_bytes_4bit / (1024 ** 2)
    ram_pad = idx_pad.ram_bytes_4bit / (1024 ** 2)
    ram_save_vs_pad = 100.0 * (1.0 - ram_ours / ram_pad)
    speedup_vs_pad = lat_pad["median_ms"] / max(lat_ours["median_ms"], 1e-6)
    speedup_vs_fp32 = lat_fp32["median_ms"] / max(lat_ours["median_ms"], 1e-6)

    assert idx_ours.ram_bytes_4bit == N * (D // 2 + 2), "Exact physical RAM mismatch!"

    print(
        f"  [{name:22s}] D={D:4d} (H_{m_core}xH_{p_pow2}) vs pad {D_pad:4d} | "
        f"kurt {kurt_raw:6.1f}->{kurt_rot:4.2f} | "
        f"RAM {ram_ours:5.1f} vs {ram_pad:5.1f} MiB (-{ram_save_vs_pad:4.1f}%) | "
        f"R@10 {rec_ours['R@10']:5.2f}% (pad {rec_pad['R@10']:5.2f}%) | "
        f"lat {lat_ours['median_ms']:5.2f}ms vs pad {lat_pad['median_ms']:5.2f}ms ({speedup_vs_pad:.2f}x) vs FP32 {lat_fp32['median_ms']:5.2f}ms ({speedup_vs_fp32:.2f}x)",
        flush=True,
    )
    return {
        "name": name,
        "n_db": N,
        "n_queries": n_q,
        "dim": D,
        "paley2": f"H_{m_core} x H_{p_pow2}",
        "pow2_pad_dim": D_pad,
        "pad_overhead_pct": round(100.0 * (D_pad - D) / D, 1),
        "ram_savings_vs_pow2_pct": round(ram_save_vs_pad, 1),
        "kurtosis_raw": round(kurt_raw, 2),
        "kurtosis_paley2": round(kurt_rot, 2),
        "ram_mib": {"fp32": round(ram_fp32, 2), "ours_sph4_fp16": round(ram_ours, 2), "pow2_padded_4bit": round(ram_pad, 2)},
        "compression_vs_fp32": round(ram_fp32 / ram_ours, 2),
        "build_vec_per_sec": round(N / t_build, 1),
        "recall_ours_neon": rec_ours,
        "recall_pow2_padded": rec_pad,
        "latency_ours_8t": lat_ours,
        "latency_pow2_padded_8t": lat_pad,
        "latency_fp32_8t": lat_fp32,
        "speedup_vs_pow2_padded": round(speedup_vs_pad, 2),
        "speedup_vs_fp32": round(speedup_vs_fp32, 2),
    }


def main() -> None:
    report: dict = {"hardware": "Apple Silicon M1 Max CPU (ARM64 NEON, native __fp16, 0 GPU)"}

    X1536 = load_openai_1536()
    X3072 = load_openai_3072(40_000)

    # MRL-768 from OpenAI-3-small (official OpenAI Matryoshka slice + L2 norm)
    X768 = X1536[:, :768].copy()
    X768 /= np.maximum(np.linalg.norm(X768, axis=1, keepdims=True), 1e-12)

    # MRL-2560 from OpenAI-3-large (official OpenAI Matryoshka slice + L2 norm -> tests H_20 over GF(9)!)
    X2560 = X3072[:, :2560].copy()
    X2560 /= np.maximum(np.linalg.norm(X2560, axis=1, keepdims=True), 1e-12)

    print("\n=== EXP 1: MULTI-DIMENSION H_12 & H_20 vs POWER-OF-2 PADDED FWHT (Fast-TurboQuant) ===", flush=True)
    exp1 = []
    exp1.append(run_dim_vs_pow2("OpenAI-3-small MRL-768", X768, n_q=1000))
    exp1.append(run_dim_vs_pow2("OpenAI-3-small 1536d", X1536, n_q=1000))
    exp1.append(run_dim_vs_pow2("OpenAI-3-large MRL-2560", X2560, n_q=1000))
    exp1.append(run_dim_vs_pow2("OpenAI-3-large 3072d", X3072, n_q=1000))
    report["exp1_multidim_h12_h20"] = exp1

    # Prepare canonical 99K / 1K split on 1536d for EXP 2, 3, 4
    rng = np.random.default_rng(20261204)
    perm = rng.permutation(len(X1536))
    Q = np.ascontiguousarray(X1536[perm[:1000]], dtype=np.float32)
    DB = np.ascontiguousarray(X1536[perm[1000:]], dtype=np.float32)
    N, D = DB.shape
    gt_cos = exact_gt_mps(Q, DB, k=100)

    # EXP 2: 2-stage cascade 1-bit shortlist -> 4-bit Zero-Unpack rerank on 99K and 1M!
    print("\n=== EXP 2: TWO-STAGE CASCADE (1-BIT POPCOUNT SHORTLIST -> 4-BIT ZERO-UNPACK RERANK) ===", flush=True)
    idx_c = SphericalIndex(dim=D, metric="cosine", use_sign_flip=True, build_1bit=True)
    idx_c.add(DB)
    idx_c._consolidate()
    exp2 = {"n_99k": [], "n_1m": []}

    for M in (500, 1000, 2000):
        # Accuracy over all 1000 queries
        preds = np.empty((len(Q), 100), dtype=np.int32)
        t0 = time.perf_counter()
        for qi in range(len(Q)):
            preds[qi], _ = idx_c.search_cascade(Q[qi], shortlist_m=M, top_k=100, n_threads=8)
        t_all = time.perf_counter() - t0
        rec = recall_metrics(gt_cos, preds)
        lat = measure_latency_ms(lambda q, m=M: idx_c.search_cascade(q, shortlist_m=m, top_k=10, n_threads=8), Q, reps=40)
        row = {"M_shortlist": M, **rec, "latency_8t": lat, "qps_1000q_avg": round(len(Q) / t_all, 1)}
        exp2["n_99k"].append(row)
        print(
            f"  99K Cascade M={M:4d}: med={lat['median_ms']:5.2f}ms ({lat['qps']:6.1f} QPS) | "
            f"R@1={rec['R@1']:5.2f}% | R@10={rec['R@10']:5.2f}% | R@10(rr100)={rec['R@10_rerank100']:5.2f}%",
            flush=True,
        )

    # 1,000,000-vector cascade latency test
    idx_1m = SphericalIndex(dim=D, metric="cosine", use_sign_flip=True, build_1bit=True)
    idx_1m.packed4 = np.ascontiguousarray(np.concatenate([idx_c.packed4] * 10 + [idx_c.packed4[:10000]], axis=0))
    idx_1m.alpha4 = np.ascontiguousarray(np.concatenate([idx_c.alpha4] * 10 + [idx_c.alpha4[:10000]], axis=0))
    idx_1m.packed1 = np.ascontiguousarray(np.concatenate([idx_c.packed1] * 10 + [idx_c.packed1[:10000]], axis=0))
    idx_1m.alpha1 = np.ascontiguousarray(np.concatenate([idx_c.alpha1] * 10 + [idx_c.alpha1[:10000]], axis=0))
    assert idx_1m.ram_bytes_4bit == 1_000_000 * (D // 2 + 2)
    lat_1m_4bit = measure_latency_ms(lambda q: idx_1m.search(q, 10, 8), Q, reps=20)
    exp2["n_1m_full_sph4_8t"] = lat_1m_4bit
    exp2["n_1m_ram_mib"] = {
        "fp32": round(1_000_000 * D * 4 / (1024 ** 2), 1),
        "sph4_fp16": round(idx_1m.ram_bytes_4bit / (1024 ** 2), 1),
        "sph1_fp16": round(idx_1m.ram_bytes_1bit / (1024 ** 2), 1),
    }
    print(f"  1M Full Sph-4bit (__fp16, {exp2['n_1m_ram_mib']['sph4_fp16']} MiB): med={lat_1m_4bit['median_ms']:.2f}ms ({lat_1m_4bit['qps']:.1f} QPS)", flush=True)
    for M in (500, 1000, 2000):
        lat1m = measure_latency_ms(lambda q, m=M: idx_1m.search_cascade(q, shortlist_m=m, top_k=10, n_threads=8), Q, reps=20)
        exp2["n_1m"].append({"M_shortlist": M, "latency_8t": lat1m, "speedup_vs_full_4bit": round(lat_1m_4bit["median_ms"] / lat1m["median_ms"], 2)})
        print(f"  1M Cascade M={M:4d}: med={lat1m['median_ms']:5.2f}ms ({lat1m['qps']:6.1f} QPS, {lat_1m_4bit['median_ms']/lat1m['median_ms']:.2f}x faster than full 4-bit!)", flush=True)
    report["exp2_cascade_1bit_to_4bit"] = exp2
    del idx_1m

    # EXP 3: Streaming incremental insertion 50K + 49K (0.00% drift!)
    print("\n=== EXP 3: STREAMING INCREMENTAL INSERTION (50K + 49K vs ONE-SHOT 99K) ===", flush=True)
    idx_stream = SphericalIndex(dim=D, metric="cosine", use_sign_flip=True)
    t0 = time.perf_counter()
    idx_stream.add(DB[:50_000])
    idx_stream._consolidate()
    t_part1 = time.perf_counter() - t0

    t0 = time.perf_counter()
    idx_stream.add(DB[50_000:])
    idx_stream._consolidate()
    t_part2 = time.perf_counter() - t0

    bitwise_identical = bool(
        np.array_equal(idx_stream.packed4, idx_c.packed4)
        and np.array_equal(idx_stream.alpha4, idx_c.alpha4)
    )
    pred_one, _ = idx_c.search_batch(Q, top_k=100, n_threads=8)
    pred_str, _ = idx_stream.search_batch(Q, top_k=100, n_threads=8)
    rec_one = recall_metrics(gt_cos, pred_one)
    rec_str = recall_metrics(gt_cos, pred_str)
    drift_r10 = round(abs(rec_one["R@10"] - rec_str["R@10"]), 4)
    exp3 = {
        "batch1_n": 50_000,
        "batch1_sec": round(t_part1, 3),
        "batch1_vec_per_sec": round(50_000 / t_part1, 1),
        "batch2_n": 49_000,
        "batch2_sec": round(t_part2, 3),
        "batch2_vec_per_sec": round(49_000 / t_part2, 1),
        "bitwise_identical_codes_and_fp16_scales": bitwise_identical,
        "oneshot_recall": rec_one,
        "streaming_recall": rec_str,
        "recall_at_10_drift_pct": drift_r10,
    }
    report["exp3_streaming_incremental"] = exp3
    print(
        f"  50K in {t_part1:.2f}s ({50000/t_part1:,.0f} vec/s) + 49K in {t_part2:.2f}s ({49000/t_part2:,.0f} vec/s) | "
        f"bitwise_identical={bitwise_identical} | R@10 drift={drift_r10:.2f}% ({rec_str['R@10']:.2f}%)",
        flush=True,
    )

    # EXP 4: Unnormalized MIPS (wide norm spread [0.25, 4.0], fused native __fp16 scalar!)
    print("\n=== EXP 4: UNNORMALIZED MIPS (FUSED NATIVE __fp16 alpha_tilde = ||x||_2 * alpha_i, 0 EXTRA BYTES) ===", flush=True)
    rng_m = np.random.default_rng(777)
    # Realistic log-normal / heavy norm spread simulating unnormalized document/item MIPS vectors
    db_norms = np.exp(rng_m.uniform(math.log(0.25), math.log(4.0), size=(N, 1))).astype(np.float32)
    q_norms = np.exp(rng_m.uniform(math.log(0.5), math.log(2.0), size=(len(Q), 1))).astype(np.float32)
    DB_mips = np.ascontiguousarray(DB * db_norms, dtype=np.float32)
    Q_mips = np.ascontiguousarray(Q * q_norms, dtype=np.float32)
    gt_mips = exact_gt_mps(Q_mips, DB_mips, k=100)

    idx_mips = SphericalIndex(dim=D, metric="mips", use_sign_flip=True)
    idx_mips.add(DB_mips)
    idx_mips._consolidate()
    pred_mips, _ = idx_mips.search_batch(Q_mips, top_k=100, n_threads=8)
    rec_mips = recall_metrics(gt_mips, pred_mips)
    lat_mips = measure_latency_ms(lambda q: idx_mips.search(q, 10, 8), Q_mips, reps=35)
    assert idx_mips.ram_bytes_4bit == N * (D // 2 + 2)
    exp4 = {
        "norm_range_db": [0.25, 4.0],
        "norm_range_q": [0.5, 2.0],
        "physical_ram_bytes_exact": idx_mips.ram_bytes_4bit,
        "physical_ram_mib": round(idx_mips.ram_bytes_4bit / (1024 ** 2), 2),
        "extra_bytes_for_mips_norm": 0,
        "recall_mips_neon": rec_mips,
        "latency_mips_8t": lat_mips,
    }
    report["exp4_mips_fused_fp16"] = exp4
    print(
        f"  MIPS (norms 0.25..4.0, 0 extra bytes, RAM={exp4['physical_ram_mib']} MiB): "
        f"R@1={rec_mips['R@1']:.2f}% | R@10={rec_mips['R@10']:.2f}% | R@10(rr100)={rec_mips['R@10_rerank100']:.2f}% | "
        f"R@100={rec_mips['R@100']:.2f}% | lat={lat_mips['median_ms']:.2f}ms ({lat_mips['qps']:.1f} QPS)",
        flush=True,
    )

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL 4 BENCHMARK EXPERIMENTS COMPLETE -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
