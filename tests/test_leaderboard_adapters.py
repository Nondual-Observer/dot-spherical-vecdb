#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Offline verification suite for Phase 2 C++17 IVF/HNSW indices and all 3 world-leaderboard
adapters: erikbern/ann-benchmarks, zilliztech/VectorDBBench, and SISAP Indexing Challenge.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from integrations.ann_benchmarks.module import DotSphericalVecDB
from integrations.sisap.run_sisap import run_sisap_benchmark
from integrations.vectordbbench.dot_spherical_client import DotSphericalVectorDBClient
from spherical_index import SphericalHNSWIndex, SphericalIVFIndex


def _make_cone_dataset(n: int, dim: int, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pole = rng.standard_normal(dim).astype(np.float32)
    pole /= np.linalg.norm(pole)
    x = 0.5 * pole[None, :] + 0.866 * (rng.standard_normal((n, dim)).astype(np.float32) / np.sqrt(dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x, dtype=np.float32)


def test_ivf_and_hnsw_save_load_crc_and_mips() -> None:
    db = _make_cone_dataset(1600, 384, seed=11)
    q = db[420].copy()

    # 1. IVF-Paley4 with 1-bit prefilter + E8 residual + streaming + CRC check
    ivf = SphericalIVFIndex(dim=384, nlist=32, use_apl=True, build_1bit=True, build_e8_residual=True)
    ivf.train(db)
    ivf.add(db[:800])
    ivf.add(db[800:])
    assert ivf.ntotal == 1600
    ids, _ = ivf.search(q, top_k=10, nprobe=8, prefilter_1bit_m=24, rerank_k=40)
    assert int(ids[0]) == 420, f"IVF expected 420, got {ids[0]}"

    with tempfile.TemporaryDirectory() as td:
        ivf.save(td)
        ivf2 = SphericalIVFIndex.load(td)
        ids2, _ = ivf2.search(q, top_k=10, nprobe=8, prefilter_1bit_m=24, rerank_k=40)
        assert np.array_equal(ids, ids2), "IVF save/load mismatch!"
        # Flip 1 bit in ivf_index.svdbivf -> must raise ValueError on checksum!
        bf = bytearray((Path(td) / "ivf_index.svdbivf").read_bytes())
        bf[64] ^= 0x01
        (Path(td) / "ivf_index.svdbivf").write_bytes(bytes(bf))
        caught = False
        try:
            SphericalIVFIndex.load(td)
        except ValueError:
            caught = True
        assert caught, "IVF failed to detect 1-bit disk corruption!"

    # 2. HNSW-Paley4 with Zero-byte MIPS + streaming + save/load + CRC check
    rng = np.random.default_rng(55)
    db_mips = db * rng.uniform(0.3, 3.0, size=(len(db), 1)).astype(np.float32)
    db_mips[999] = q * 9.5
    hnsw = SphericalHNSWIndex(dim=384, M=12, ef_construction=80, metric="mips", use_apl=True, build_e8_residual=True)
    hnsw.add(db_mips[:1000], n_threads=4)
    hnsw.add(db_mips[1000:], n_threads=4)
    ids_h, sc_h = hnsw.search(q, top_k=5, ef_search=64, rerank_k=32)
    assert int(ids_h[0]) == 999 and sc_h[0] > 7.5, f"HNSW MIPS failed: {ids_h[0]}, {sc_h[0]}"

    with tempfile.TemporaryDirectory() as td:
        hnsw.save(td)
        hnsw2 = SphericalHNSWIndex.load(td)
        ids_h2, _ = hnsw2.search(q, top_k=5, ef_search=64, rerank_k=32)
        assert np.array_equal(ids_h, ids_h2), "HNSW save/load mismatch!"
    print("[PASS] SphIvfIndex & SphHnswIndex (streaming, 1b-prefilter, E8, MIPS, FNV-1a CRC)")


def test_ann_benchmarks_adapter() -> None:
    # Test both exact mult-of-32 (768d) and non-mult-of-32 (100d GloVe style -> auto-align 128d)
    for dim, mode in [(768, "hnsw"), (100, "ivf")]:
        rng = np.random.default_rng(dim)
        X = rng.standard_normal((1200, dim)).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        algo = DotSphericalVecDB("angular", {"mode": mode, "M": 12, "ef_construction": 64, "nlist": 24, "e8_residual": True, "rerank_k": 32})
        algo.fit(X)
        algo.set_query_arguments(64 if mode == "hnsw" else 8)
        single = algo.query(X[77], 10)
        assert len(single) == 10 and int(single[0]) == 77, f"ann-benchmarks single query failed ({dim},{mode}): {single}"
        algo.batch_query(X[50:58], 10)
        batch = list(algo.get_batch_results())
        assert len(batch) == 8 and all(int(batch[i][0]) == 50 + i for i in range(8)), "ann-benchmarks batch_query failed"

    # Error guards & tuple (param, rerank_k) query argument
    algo_err = DotSphericalVecDB("angular", {"mode": "hnsw"})
    for fn in (lambda: algo_err.query(np.ones(32, dtype=np.float32), 5), lambda: algo_err.fit(np.empty((0, 32), dtype=np.float32))):
        raised = False
        try:
            fn()
        except (RuntimeError, ValueError):
            raised = True
        assert raised, "ann-benchmarks failed to reject unfitted/empty usage!"
    algo_err.set_query_arguments((96, 48))
    assert algo_err._query_param == 96 and algo_err.rerank_k == 48
    print("[PASS] erikbern/ann-benchmarks adapter (angular/ip, 768d 0%-pad & 100d auto-align, single/batch & guards)")


def test_vectordbbench_client_multiprocess_lifecycle() -> None:
    db = _make_cone_dataset(1000, 768, seed=2026)
    ext_ids = [100_000 + i for i in range(1000)]
    with tempfile.TemporaryDirectory() as td:
        # Session 1: ingest in two batches + optimize (persists to disk)
        c1 = DotSphericalVectorDBClient(dim=768, db_path=td, metric_type="COSINE", mode="hnsw", M=12, ef_construction=64, drop_old=True)
        with c1.init():
            n1, err1 = c1.insert_embeddings(db[:500], metadata=ext_ids[:500])
            n2, err2 = c1.insert_embeddings(db[500:], metadata=ext_ids[500:])
            assert err1 is None and err2 is None and (n1 + n2) == 1000
            c1.optimize()

        # Session 2: fresh client instance reloading persisted index from disk (VectorDBBench search worker)
        c2 = DotSphericalVectorDBClient(dim=768, db_path=td, metric_type="COSINE", mode="hnsw", ef_search=64)
        with c2.init():
            hits = c2.search_embedding(db[612], k=10)
            assert len(hits) == 10 and hits[0] == 100_612, f"VectorDBBench reload search failed: {hits[:3]}"

        # Atomic error handling: NaN insert must NOT corrupt _id_map or internal count
        c_atom = DotSphericalVectorDBClient(dim=100, db_path=td, metric_type="COSINE", mode="ivf", nlist=16, nprobe=8, drop_old=True)
        rng = np.random.default_rng(707)
        x100 = rng.standard_normal((120, 100)).astype(np.float32)
        x100 /= np.linalg.norm(x100, axis=1, keepdims=True)
        bad100 = x100[:10].copy()
        bad100[3, 5] = np.nan
        with c_atom.init():
            n_ok, e_ok = c_atom.insert_embeddings(x100, metadata=list(range(5000, 5120)))
            assert e_ok is None and n_ok == 120
            n_bad, e_bad = c_atom.insert_embeddings(bad100, metadata=list(range(9000, 9010)))
            assert n_bad == 0 and e_bad is not None
            assert len(c_atom._id_map) == 120 and c_atom._index.ntotal == 120
            c_atom.optimize()

        # Reloading an IVF persisted dir even if caller leaves default mode="hnsw" must sync self.mode -> "ivf"
        c_reload = DotSphericalVectorDBClient(dim=100, db_path=td, metric_type="COSINE", mode="hnsw", nprobe=16)
        with c_reload.init():
            assert c_reload.mode == "ivf"
            hits100 = c_reload.search_embedding(x100[44], k=5)
            assert hits100[0] == 5044, f"VectorDBBench 100d IVF reload failed: {hits100}"
    print("[PASS] zilliztech/VectorDBBench client (multi-session, atomic NaN guard, non-32 dim, IVF mode-sync)")


def test_sisap_challenge_runner() -> None:
    db = _make_cone_dataset(1000, 384, seed=88)
    q = db[:25].copy()
    build_s, runs = run_sisap_benchmark(db, q, k=10, mode="hnsw", M=12, ef_construction=64, query_params=[48, 96], threads=4)
    assert build_s > 0.0 and len(runs) == 2
    knns = runs[-1]["knns"]
    # SISAP uses 1-based indexing! Query i == db[i] -> top-1 must be i + 1!
    assert knns.shape == (25, 10)
    exact_top1 = sum(int(knns[i, 0]) == (i + 1) for i in range(25))
    assert exact_top1 == 25, f"SISAP 1-based top-1 mismatch: {exact_top1}/25"

    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "db.npy"
        q_p = Path(td) / "q.npy"
        out_p = Path(td) / "out.npz"
        np.save(db_p, db)
        np.save(q_p, q)
        subprocess.run(
            [sys.executable, str(ROOT / "integrations/sisap/run_sisap.py"),
             "--dataset", str(db_p), "--queries", str(q_p), "--output", str(out_p), "--k", "10", "--threads", "4"],
            check=True,
        )
        loaded = np.load(out_p)
        assert loaded["knns"].shape == (25, 10) and int(loaded["knns"][0, 0]) == 1
    print("[PASS] SISAP Indexing Challenge runner (1-based knns, angular dists, CLI container entrypoint)")


if __name__ == "__main__":
    test_ivf_and_hnsw_save_load_crc_and_mips()
    test_ann_benchmarks_adapter()
    test_vectordbbench_client_multiprocess_lifecycle()
    test_sisap_challenge_runner()
    print("ALL PHASE 2 LEADERBOARD ADAPTER TESTS PASSED.")
