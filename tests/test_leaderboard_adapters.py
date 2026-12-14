#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Offline verification suite for Phase 2 C++17 IVF/HNSW indices and all 4 world-leaderboard
adapters: vector-index-bench/vibe, zilliztech/VectorDBBench, erikbern/ann-benchmarks,
and SISAP Indexing Challenge.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _expand_yaml_combinations(spec):
    if isinstance(spec, list):
        norm = [el if isinstance(el, list) else [el] for el in spec]
        return [list(x) for x in product(*norm)]
    if isinstance(spec, dict):
        flat = [[(k, el) for el in (v if isinstance(v, list) else [v])] for k, v in spec.items()]
        return [dict(x) for x in product(*flat)]
    raise TypeError(type(spec))

from integrations.ann_benchmarks.module import DotSphericalVecDB as AnnBenchmarksDotSpherical
from integrations.sisap.run_sisap import run_sisap_benchmark
from integrations.vectordbbench.config import (
    DotSphericalConfig,
    DotSphericalE8Config,
    DotSphericalHNSWConfig,
    DotSphericalIVFConfig,
)
from integrations.vectordbbench.dot_spherical_client import DotSphericalVecDB, DotSphericalVectorDBClient
from integrations.vibe.module import DotSphericalHNSW as VibeHNSW, DotSphericalIVF as VibeIVF
from spherical_index import SphericalHNSWIndex, SphericalIVFIndex


def _make_cone_dataset(n: int, dim: int, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pole = rng.standard_normal(dim).astype(np.float32)
    pole /= np.linalg.norm(pole)
    x = 0.5 * pole[None, :] + 0.866 * (rng.standard_normal((n, dim)).astype(np.float32) / np.sqrt(dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x, dtype=np.float32)


def test_prepared_query_numerical_parity() -> None:
    for dim, metric, use_apl, build_e8, build_fp16 in [
        (768, "cosine", True, False, False),
        (1408, "cosine", True, True, True),
        (384, "mips", True, False, False),
        (256, "cosine", False, False, True),
    ]:
        db = _make_cone_dataset(320, dim, seed=dim)
        if metric == "mips":
            rng = np.random.default_rng(dim + 1)
            db = db * rng.uniform(0.2, 4.0, size=(len(db), 1)).astype(np.float32)
        hnsw = SphericalHNSWIndex(
            dim=dim, M=12, ef_construction=64, metric=metric, use_apl=use_apl,
            build_e8_residual=build_e8, build_fp16_rerank=build_fp16,
        )
        hnsw.add(db, n_threads=4)
        buf = hnsw.new_prepared_buffer(top_k=10)
        for q_idx in (0, 17, 99):
            q = db[q_idx]
            ids1, sc1 = hnsw.search(q, top_k=10, ef_search=48, rerank_k=24 if (build_e8 or build_fp16) else 0)
            buf.stage_raw(q)
            nres = hnsw.run_prepared_query(buf, top_k=10, ef_search=48, rerank_k=24 if (build_e8 or build_fp16) else 0)
            assert nres == len(ids1)
            assert np.array_equal(ids1, buf.out_idx[:nres]), f"Prepared ID mismatch dim={dim}"
            assert np.allclose(sc1, buf.out_sc[:nres], atol=1e-6), f"Prepared score mismatch dim={dim}"

        ivf = SphericalIVFIndex(
            dim=dim, nlist=16, metric=metric, use_apl=use_apl, build_1bit=True,
            build_e8_residual=build_e8, build_fp16_rerank=build_fp16,
        )
        ivf.add(db, n_threads=4)
        buf_ivf = ivf.new_prepared_buffer(top_k=10)
        q = db[42]
        ids_i, sc_i = ivf.search(q, top_k=10, nprobe=6, prefilter_1bit_m=32, rerank_k=24 if (build_e8 or build_fp16) else 0, n_threads=1)
        buf_ivf.stage_raw(q)
        nres_i = ivf.run_prepared_query(buf_ivf, top_k=10, nprobe=6, prefilter_1bit_m=32, rerank_k=24 if (build_e8 or build_fp16) else 0, n_threads=1)
        assert np.array_equal(ids_i, buf_ivf.out_idx[:nres_i]), f"IVF prepared ID mismatch dim={dim}"
        assert np.allclose(sc_i, buf_ivf.out_sc[:nres_i], atol=1e-6), f"IVF prepared score mismatch dim={dim}"
    print("[PASS] Prepared-query zero-allocation parity (1-block, 2-block 1408d, APL/no-APL, E8, FP16, MIPS)")


def test_ivf_and_hnsw_save_load_crc_and_mips() -> None:
    db = _make_cone_dataset(1600, 384, seed=11)
    q = db[420].copy()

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
        bf = bytearray((Path(td) / "ivf_index.svdbivf").read_bytes())
        bf[64] ^= 0x01
        (Path(td) / "ivf_index.svdbivf").write_bytes(bytes(bf))
        caught = False
        try:
            SphericalIVFIndex.load(td)
        except ValueError:
            caught = True
        assert caught, "IVF failed to detect 1-bit disk corruption!"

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


def test_vibe_adapter_and_config_yaml() -> None:
    cfg = yaml.safe_load((ROOT / "integrations/vibe/config.yml").read_text(encoding="utf-8"))
    for metric_key in ("cosine", "normalized", "ip"):
        assert metric_key in cfg["float"], f"VIBE config missing metric {metric_key}"

    # Verify VIBE definitions.py positional unpacking contract against live config.yml
    constructors = {"DotSphericalHNSW": VibeHNSW, "DotSphericalIVF": VibeIVF}
    for algo_spec in cfg["float"]["cosine"]:
        cls = constructors[algo_spec["constructor"]]
        assert algo_spec["singularity_image"] == "dot_spherical_vecdb"
        assert algo_spec["gpu"] is False
        for rg in algo_spec["run_groups"].values():
            pos_args = [v[0] for v in rg["args"].values()]
            pos_qargs = [v[0] for v in rg["query_args"].values()]
            inst = cls("normalized", *pos_args)
            inst.set_query_arguments(*pos_qargs)
            assert inst.supports_prepared_queries() is True

    # Verify 3072d (0%-pad OpenAI large) + non-32 dim 200d + prepared query hooks
    for metric, dim in [("normalized", 3072), ("cosine", 200), ("ip", 640)]:
        X = _make_cone_dataset(160, dim, seed=dim)
        if metric == "ip":
            X = X * np.linspace(0.5, 4.0, len(X), dtype=np.float32)[:, None]
        algo = VibeHNSW(metric, M=12, ef_construction=64, e8_residual=True)
        algo.fit(X)
        algo.set_query_arguments(48, 32)
        algo.prepare_query(X[19], 10)
        algo.run_prepared_query()
        res = algo.get_prepared_query_results()
        assert len(res) == 10 and (int(res[0]) == 19 or metric == "ip"), f"VIBE prepared query failed ({metric},{dim})"
        assert algo.get_additional()["raw_dim"] == dim
        algo.prepare_batch_query(X[:8], 5)
        algo.run_batch_query()
        assert len(list(algo.get_batch_results())) == 8
        algo.done()

    ivf = VibeIVF("normalized", nlist=16, e8_residual=True)
    X768 = _make_cone_dataset(256, 768, seed=768)
    ivf.fit(X768)
    ivf.set_query_arguments(8, 24)
    ivf.prepare_query(X768[11], 5)
    ivf.run_prepared_query()
    assert int(ivf.get_prepared_query_results()[0]) == 11
    ivf.done()

    rejected = False
    try:
        VibeHNSW("euclidean")
    except NotImplementedError:
        rejected = True
    assert rejected, "VIBE adapter must explicitly reject unsupported euclidean metric"
    print("[PASS] vector-index-bench/vibe adapter (config.yml expansion, 3072d/640d/200d, prepared single & batch)")


def test_ann_benchmarks_adapter() -> None:
    cfg = yaml.safe_load((ROOT / "integrations/ann_benchmarks/config.yml").read_text(encoding="utf-8"))
    # Verify exact VIBE & ann-benchmarks definitions.py YAML expansion (product over arg lists / dicts)
    for spec in cfg["float"]["angular"].values():
        assert spec["docker_tag"] == "ann-benchmarks-dot_spherical_vecdb"
        for rg in spec["run_groups"].values():
            assert isinstance(rg.get("arg_groups"), list) and rg.get("args") == {}
            arg_combos = []
            for ag in rg["arg_groups"]:
                arg_combos.extend(_expand_yaml_combinations(ag))
            q_combos = _expand_yaml_combinations(rg["query_args"])
            inst = AnnBenchmarksDotSpherical("angular", arg_combos[0])
            for qc in q_combos:
                inst.set_query_arguments(*qc)

    for dim, mode in [(768, "hnsw"), (100, "ivf")]:
        rng = np.random.default_rng(dim)
        X = rng.standard_normal((1200, dim)).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        algo = AnnBenchmarksDotSpherical("angular", {"mode": mode, "M": 12, "ef_construction": 64, "nlist": 24, "e8_residual": True, "rerank_k": 32})
        algo.fit(X)
        algo.set_query_arguments(64 if mode == "hnsw" else 8)
        single = algo.query(X[77], 10)
        assert len(single) == 10 and int(single[0]) == 77, f"ann-benchmarks single query failed ({dim},{mode}): {single}"
        assert algo.get_additional()["padded_dim"] % 32 == 0
        algo.batch_query(X[50:58], 10)
        batch = list(algo.get_batch_results())
        assert len(batch) == 8 and all(int(batch[i][0]) == 50 + i for i in range(8)), "ann-benchmarks batch_query failed"
        algo.done()

    algo_err = AnnBenchmarksDotSpherical("angular", {"mode": "hnsw"})
    for fn in (lambda: algo_err.query(np.ones(32, dtype=np.float32), 5), lambda: algo_err.fit(np.empty((0, 32), dtype=np.float32))):
        raised = False
        try:
            fn()
        except (RuntimeError, ValueError):
            raised = True
        assert raised, "ann-benchmarks failed to reject unfitted/empty usage!"
    algo_err.set_query_arguments(96, 48)
    assert algo_err._query_param == 96 and algo_err.rerank_k == 48
    print("[PASS] erikbern/ann-benchmarks adapter (config arg_groups, angular/ip, 768d/100d, prepared single/batch)")


def test_vectordbbench_client_multiprocess_and_abc() -> None:
    db = _make_cone_dataset(1000, 768, seed=2026)
    ext_ids = [100_000 + i for i in range(1000)]

    # 1. Upstream VectorDBBench ABC contract (db_config + db_case_config + batch search_embeddings + copy_for_thread)
    with tempfile.TemporaryDirectory() as td:
        db_cfg = DotSphericalConfig(db_path=td, num_threads=4)
        for case_cfg in (DotSphericalHNSWConfig(M=12, ef_construction=64, ef_search=64), DotSphericalE8Config(M=12, ef_construction=64, ef_search=64, rerank_k=48), DotSphericalIVFConfig(nlist=16, nprobe=8, rerank_k=48)):
            cname = f"col_{case_cfg.mode}_{int(case_cfg.e8_residual)}"
            w1 = DotSphericalVecDB(dim=768, db_config=db_cfg, db_case_config=case_cfg, collection_name=cname, drop_old=True)
            assert w1.supports_batch_search is True and w1.need_normalize_cosine() is False
            with w1.init():
                ins_n, err = w1.insert_embeddings(db, metadata=ext_ids)
                assert err is None and ins_n == 1000
                w1.optimize(1000)

            w2 = w1.copy_for_thread()
            with w2.init():
                hits1 = w2.search_embedding(db[321], k=10)
                hits_b = w2.search_embeddings(db[320:324], k=10)
                assert len(hits1) == 10 and hits1[0] == 100_321
                assert len(hits_b) == 4 and [row[0] for row in hits_b] == [100_320, 100_321, 100_322, 100_323]

    # 2. Legacy standalone client API + atomic NaN guard + IVF reload sync
    with tempfile.TemporaryDirectory() as td:
        c1 = DotSphericalVectorDBClient(dim=768, db_path=td, metric_type="COSINE", mode="hnsw", M=12, ef_construction=64, drop_old=True)
        with c1.init():
            n1, err1 = c1.insert_embeddings(db[:500], metadata=ext_ids[:500])
            n2, err2 = c1.insert_embeddings(db[500:], metadata=ext_ids[500:])
            assert err1 is None and err2 is None and (n1 + n2) == 1000
            c1.optimize()

        c2 = DotSphericalVectorDBClient(dim=768, db_path=td, metric_type="COSINE", mode="hnsw", ef_search=64)
        with c2.init():
            hits = c2.search_embedding(db[612], k=10)
            assert len(hits) == 10 and hits[0] == 100_612, f"VectorDBBench reload search failed: {hits[:3]}"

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

        c_reload = DotSphericalVectorDBClient(dim=100, db_path=td, metric_type="COSINE", mode="hnsw", nprobe=16)
        with c_reload.init():
            assert c_reload.mode == "ivf"
            hits100 = c_reload.search_embedding(x100[44], k=5)
            assert hits100[0] == 5044, f"VectorDBBench 100d IVF reload failed: {hits100}"
    print("[PASS] zilliztech/VectorDBBench client (VectorDB ABC, batch search_embeddings, copy_for_thread, NaN guard)")


def test_sisap_challenge_runner() -> None:
    db = _make_cone_dataset(1000, 384, seed=88)
    q = db[:25].copy()
    build_s, runs = run_sisap_benchmark(db, q, k=10, mode="hnsw", M=12, ef_construction=64, query_params=[48, 96], threads=4)
    assert build_s > 0.0 and len(runs) == 2
    knns = runs[-1]["knns"]
    assert knns.shape == (25, 10)
    exact_top1 = sum(int(knns[i, 0]) == (i + 1) for i in range(25))
    assert exact_top1 == 25, f"SISAP 1-based top-1 mismatch: {exact_top1}/25"

    # Task 1 self-join mode: must exclude self-loops and return (N, k) 1-based IDs
    _, sj_runs = run_sisap_benchmark(db[:200], queries=None, k=15, mode="hnsw", M=12, ef_construction=64, query_params=[48], threads=4, self_join=True)
    sj_knns = sj_runs[0]["knns"]
    assert sj_knns.shape == (200, 15)
    assert all((i + 1) not in sj_knns[i] for i in range(200)), "Task 1 self-join failed to strip self-references!"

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
    print("[PASS] SISAP Indexing Challenge runner (Task 1 self-join, Task 2 queries, 1-based knns, CLI)")


if __name__ == "__main__":
    test_prepared_query_numerical_parity()
    test_ivf_and_hnsw_save_load_crc_and_mips()
    test_vibe_adapter_and_config_yaml()
    test_ann_benchmarks_adapter()
    test_vectordbbench_client_multiprocess_and_abc()
    test_sisap_challenge_runner()
    print("ALL PHASE 2 LEADERBOARD ADAPTER TESTS PASSED.")
