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


def _check(cond: bool, msg: str = "assertion failed") -> None:
    """Always-on test check (never stripped even if executed under `python -O`)."""
    if not cond:
        raise AssertionError(msg)


def _expand_yaml_combinations(spec):
    if isinstance(spec, list):
        norm = [el if isinstance(el, list) else [el] for el in spec]
        return [list(x) for x in product(*norm)]
    if isinstance(spec, dict):
        flat = [[(k, el) for el in (v if isinstance(v, list) else [v])] for k, v in spec.items()]
        return [dict(x) for x in product(*flat)]
    raise TypeError(type(spec))

import integrations.ann_benchmarks.module as _ann_mod
import integrations.sisap.run_sisap as _sisap_mod
import integrations.vibe.module as _vibe_mod
from integrations.ann_benchmarks.module import DotSphericalVecDB as AnnBenchmarksDotSpherical
from integrations.sisap.run_sisap import run_sisap_benchmark
from integrations.vectordbbench.config import (
    DotSphericalConfig,
    DotSphericalE8Config,
    DotSphericalHNSWConfig,
    DotSphericalIndexConfig,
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
            _check(nres == len(ids1))
            _check(np.array_equal(ids1, buf.out_idx[:nres]), f"Prepared ID mismatch dim={dim}")
            _check(np.allclose(sc1, buf.out_sc[:nres], atol=1e-6), f"Prepared score mismatch dim={dim}")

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
        _check(np.array_equal(ids_i, buf_ivf.out_idx[:nres_i]), f"IVF prepared ID mismatch dim={dim}")
        _check(np.allclose(sc_i, buf_ivf.out_sc[:nres_i], atol=1e-6), f"IVF prepared score mismatch dim={dim}")
    print("[PASS] Prepared-query zero-allocation parity (1-block, 2-block 1408d, APL/no-APL, E8, FP16, MIPS)")


def test_ivf_and_hnsw_save_load_crc_and_mips() -> None:
    db = _make_cone_dataset(1600, 384, seed=11)
    q = db[420].copy()

    ivf = SphericalIVFIndex(dim=384, nlist=32, use_apl=True, build_1bit=True, build_e8_residual=True)
    ivf.train(db)
    ivf.add(db[:800])
    ivf.add(db[800:])
    _check(ivf.ntotal == 1600)
    ids, _ = ivf.search(q, top_k=10, nprobe=8, prefilter_1bit_m=24, rerank_k=40)
    _check(int(ids[0]) == 420, f"IVF expected 420, got {ids[0]}")

    with tempfile.TemporaryDirectory() as td:
        ivf.save(td)
        ivf2 = SphericalIVFIndex.load(td)
        ids2, _ = ivf2.search(q, top_k=10, nprobe=8, prefilter_1bit_m=24, rerank_k=40)
        _check(np.array_equal(ids, ids2), "IVF save/load mismatch!")
        bf = bytearray((Path(td) / "ivf_index.svdbivf").read_bytes())
        bf[64] ^= 0x01
        (Path(td) / "ivf_index.svdbivf").write_bytes(bytes(bf))
        caught = False
        try:
            SphericalIVFIndex.load(td)
        except ValueError:
            caught = True
        _check(caught, "IVF failed to detect 1-bit disk corruption!")

    rng = np.random.default_rng(55)
    db_mips = db * rng.uniform(0.3, 3.0, size=(len(db), 1)).astype(np.float32)
    db_mips[999] = q * 9.5
    hnsw = SphericalHNSWIndex(dim=384, M=12, ef_construction=80, metric="mips", use_apl=True, build_e8_residual=True)
    hnsw.add(db_mips[:1000], n_threads=4)
    hnsw.add(db_mips[1000:], n_threads=4)
    ids_h, sc_h = hnsw.search(q, top_k=5, ef_search=64, rerank_k=32)
    _check(int(ids_h[0]) == 999 and sc_h[0] > 7.5, f"HNSW MIPS failed: {ids_h[0]}, {sc_h[0]}")

    with tempfile.TemporaryDirectory() as td:
        hnsw.save(td)
        hnsw2 = SphericalHNSWIndex.load(td)
        ids_h2, _ = hnsw2.search(q, top_k=5, ef_search=64, rerank_k=32)
        _check(np.array_equal(ids_h, ids_h2), "HNSW save/load mismatch!")
    print("[PASS] SphIvfIndex & SphHnswIndex (streaming, 1b-prefilter, E8, MIPS, FNV-1a CRC)")


def test_vibe_adapter_and_config_yaml() -> None:
    vibe_cfg_path = Path(_vibe_mod.__file__).parent / "config.yml"
    cfg = yaml.safe_load(vibe_cfg_path.read_text(encoding="utf-8"))
    for metric_key in ("cosine", "normalized", "ip"):
        _check(metric_key in cfg["float"], f"VIBE config missing metric {metric_key}")

    # Verify VIBE definitions.py positional unpacking contract + uniqueness + ef_search >= rerank_k
    constructors = {"DotSphericalHNSW": VibeHNSW, "DotSphericalIVF": VibeIVF}
    for algo_spec in cfg["float"]["cosine"]:
        cls = constructors[algo_spec["constructor"]]
        _check(algo_spec["singularity_image"] == "dot_spherical_vecdb")
        _check(algo_spec["gpu"] is False)
        for rg_name, rg in algo_spec["run_groups"].items():
            q_dict = rg["query_args"]
            if "ef_search" in q_dict and "rerank_k" in q_dict:
                _check(min(q_dict["ef_search"]) >= max(q_dict["rerank_k"]), f"VIBE {rg_name}: ef_search < rerank_k produces duplicate effective runs!")
            seen_names: set[str] = set()
            for a_comb in _expand_yaml_combinations(rg["args"]):
                inst = cls("normalized", *a_comb.values())
                for q_comb in _expand_yaml_combinations(q_dict):
                    inst.set_query_arguments(*q_comb.values())
                    _check(inst.supports_prepared_queries() is True)
                    _check(inst.name not in seen_names, f"VIBE duplicate name {inst.name} in {rg_name}")
                    seen_names.add(inst.name)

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
        _check(len(res) == 10 and (int(res[0]) == 19 or metric == "ip"), f"VIBE prepared query failed ({metric},{dim})")
        _check(algo.get_additional()["raw_dim"] == dim)
        algo.prepare_batch_query(X[:8], 5)
        algo.run_batch_query()
        _check(len(list(algo.get_batch_results())) == 8)
        algo.done()

    ivf = VibeIVF("normalized", nlist=16, e8_residual=True)
    X768 = _make_cone_dataset(256, 768, seed=768)
    ivf.fit(X768)
    ivf.set_query_arguments(8, 24)
    ivf.prepare_query(X768[11], 5)
    ivf.run_prepared_query()
    _check(int(ivf.get_prepared_query_results()[0]) == 11)
    ivf.done()

    rejected = False
    try:
        VibeHNSW("euclidean")
    except NotImplementedError:
        rejected = True
    _check(rejected, "VIBE adapter must explicitly reject unsupported euclidean metric")
    print("[PASS] vector-index-bench/vibe adapter (config.yml expansion, 3072d/640d/200d, prepared single & batch)")


def test_ann_benchmarks_adapter() -> None:
    ann_cfg_path = Path(_ann_mod.__file__).parent / "config.yml"
    cfg = yaml.safe_load(ann_cfg_path.read_text(encoding="utf-8"))
    # Verify exact ann-benchmarks definitions.py YAML expansion + unique HDF5 str(algo) + ef >= rerank_k
    for metric_key in ("angular", "ip"):
        for spec in cfg["float"][metric_key].values():
            _check(spec["docker_tag"] == "ann-benchmarks-dot_spherical_vecdb")
            for rg_name, rg in spec["run_groups"].items():
                _check(isinstance(rg.get("arg_groups"), list) and rg.get("args") == {})
                arg_combos = []
                for ag in rg["arg_groups"]:
                    arg_combos.extend(_expand_yaml_combinations(ag))
                q_combos = _expand_yaml_combinations(rg["query_args"])
                seen_strs: set[str] = set()
                for ac in arg_combos:
                    inst = AnnBenchmarksDotSpherical(metric_key, ac)
                    for qc in q_combos:
                        inst.set_query_arguments(*qc)
                        if inst.mode == "hnsw" and inst.rerank_k > 0:
                            _check(inst._query_param >= inst.rerank_k, f"ann-benchmarks {rg_name}: ef_search={inst._query_param} < rerank_k={inst.rerank_k}")
                        s = str(inst)
                        _check(s not in seen_strs, f"ann-benchmarks HDF5 key collision: {s} in {rg_name}")
                        seen_strs.add(s)

    for dim, mode in [(768, "hnsw"), (100, "ivf")]:
        rng = np.random.default_rng(dim)
        X = rng.standard_normal((1200, dim)).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        algo = AnnBenchmarksDotSpherical("angular", {"mode": mode, "M": 12, "ef_construction": 64, "nlist": 24, "e8_residual": True, "rerank_k": 32})
        algo.fit(X)
        algo.set_query_arguments(64 if mode == "hnsw" else 8)
        single = algo.query(X[77], 10)
        _check(len(single) == 10 and int(single[0]) == 77, f"ann-benchmarks single query failed ({dim},{mode}): {single}")
        _check(algo.get_additional()["padded_dim"] % 32 == 0)
        algo.batch_query(X[50:58], 10)
        batch = list(algo.get_batch_results())
        _check(len(batch) == 8 and all(int(batch[i][0]) == 50 + i for i in range(8)), "ann-benchmarks batch_query failed")
        algo.done()

    algo_err = AnnBenchmarksDotSpherical("angular", {"mode": "hnsw"})
    for fn in (lambda: algo_err.query(np.ones(32, dtype=np.float32), 5), lambda: algo_err.fit(np.empty((0, 32), dtype=np.float32))):
        raised = False
        try:
            fn()
        except (RuntimeError, ValueError):
            raised = True
        _check(raised, "ann-benchmarks failed to reject unfitted/empty usage!")
    algo_err.set_query_arguments(96, 48)
    _check(algo_err._query_param == 96 and algo_err.rerank_k == 48)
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
            _check(w1.supports_batch_search is True and w1.need_normalize_cosine() is False)
            with w1.init():
                ins_n, err = w1.insert_embeddings(db, metadata=ext_ids)
                _check(err is None and ins_n == 1000)
                w1.optimize(1000)

            w2 = w1.copy_for_thread()
            with w2.init():
                hits1 = w2.search_embedding(db[321], k=10)
                hits_b = w2.search_embeddings(db[320:324], k=10)
                _check(len(hits1) == 10 and hits1[0] == 100_321)
                _check(len(hits_b) == 4 and [row[0] for row in hits_b] == [100_320, 100_321, 100_322, 100_323])

    # 2. Legacy standalone client API + atomic NaN guard + IVF reload sync
    with tempfile.TemporaryDirectory() as td:
        c1 = DotSphericalVectorDBClient(dim=768, db_path=td, metric_type="COSINE", mode="hnsw", M=12, ef_construction=64, drop_old=True)
        with c1.init():
            n1, err1 = c1.insert_embeddings(db[:500], metadata=ext_ids[:500])
            n2, err2 = c1.insert_embeddings(db[500:], metadata=ext_ids[500:])
            _check(err1 is None and err2 is None and (n1 + n2) == 1000)
            c1.optimize()

        c2 = DotSphericalVectorDBClient(dim=768, db_path=td, metric_type="COSINE", mode="hnsw", ef_search=64)
        with c2.init():
            hits = c2.search_embedding(db[612], k=10)
            _check(len(hits) == 10 and hits[0] == 100_612, f"VectorDBBench reload search failed: {hits[:3]}")

        c_atom = DotSphericalVectorDBClient(dim=100, db_path=td, metric_type="COSINE", mode="ivf", nlist=16, nprobe=8, drop_old=True)
        rng = np.random.default_rng(707)
        x100 = rng.standard_normal((120, 100)).astype(np.float32)
        x100 /= np.linalg.norm(x100, axis=1, keepdims=True)
        bad100 = x100[:10].copy()
        bad100[3, 5] = np.nan
        with c_atom.init():
            n_ok, e_ok = c_atom.insert_embeddings(x100, metadata=list(range(5000, 5120)))
            _check(e_ok is None and n_ok == 120)
            n_bad, e_bad = c_atom.insert_embeddings(bad100, metadata=list(range(9000, 9010)))
            _check(n_bad == 0 and e_bad is not None)
            _check(len(c_atom._id_map) == 120 and c_atom._index.ntotal == 120)
            c_atom.optimize()

        c_reload = DotSphericalVectorDBClient(dim=100, db_path=td, metric_type="COSINE", mode="hnsw", nprobe=16)
        with c_reload.init():
            _check(c_reload.mode == "ivf")
            hits100 = c_reload.search_embedding(x100[44], k=5)
            _check(hits100[0] == 5044, f"VectorDBBench 100d IVF reload failed: {hits100}")

        # 3. C7 regressions: UID-scoped default db_path, CLI module Py3.9+ import, and k=100 rerank_k=96 -> 100 activation
        import importlib
        default_path = DotSphericalConfig().to_dict()["db_path"]
        _check(default_path != "/tmp/dot_spherical_vdbb_store", f"Fixed /tmp store path must include UID: {default_path}")
        cli_mod = importlib.import_module("integrations.vectordbbench.cli")
        _check(hasattr(cli_mod, "DotSphericalVecDB"))

        # Compare k=100 with default rerank_k=96 (_effective_rerank_k(100)==100) vs e8_residual=False
        cone120 = _make_cone_dataset(180, 128, seed=2027)
        c_e8 = DotSphericalVecDB(
            dim=128,
            db_config=DotSphericalConfig(db_path=td, num_threads=2),
            db_case_config=DotSphericalIndexConfig(mode="hnsw", M=12, ef_construction=64, ef_search=128, e8_residual=True, rerank_k=96),
            collection_name="col_rr100_e8",
            drop_old=True,
        )
        c_no = DotSphericalVecDB(
            dim=128,
            db_config=DotSphericalConfig(db_path=td, num_threads=2),
            db_case_config=DotSphericalIndexConfig(mode="hnsw", M=12, ef_construction=64, ef_search=128, e8_residual=False, rerank_k=0),
            collection_name="col_rr100_no",
            drop_old=True,
        )
        _check(c_e8._effective_rerank_k(100) == 100)
        with c_e8.init(), c_no.init():
            c_e8.insert_embeddings(cone120)
            c_no.insert_embeddings(cone120)
            # Empty batch query must return [] cleanly instead of raising ValueError
            _check(c_e8.search_embeddings([], k=10) == [])
            _check(c_e8.search_embeddings(np.empty((0, 128), dtype=np.float32), k=10) == [])
            # Across 10 queries at k=100, E8 rerank ordering at rerank_k==k==100 must diverge from pure 4-bit ordering
            changed_orders = sum(
                c_e8.search_embedding(cone120[q], k=100) != c_no.search_embedding(cone120[q], k=100)
                for q in range(10)
            )
            _check(changed_orders > 0, "VectorDBBench k=100, rerank_k=96 -> 100 silently skipped E8 reranking!")

        # drop_old=True must remove only DOT Spherical VecDB artifacts and keep unrelated files untouched
        keep_file = Path(td) / "unrelated_user_notes.txt"
        keep_file.write_text("keep-me", encoding="utf-8")
        _ = DotSphericalVectorDBClient(dim=128, db_path=td, metric_type="COSINE", mode="hnsw", drop_old=True)
        _check(keep_file.is_file() and keep_file.read_text(encoding="utf-8") == "keep-me", "drop_old=True deleted unrelated user file outside DOT Spherical VecDB artifacts!")
    print("[PASS] zilliztech/VectorDBBench client (VectorDB ABC, batch, empty queries, safe drop_old, copy_for_thread, NaN guard, UID path, CLI import, k=100 E8 rerank)")


def test_sisap_challenge_runner() -> None:
    db = _make_cone_dataset(1000, 384, seed=88)
    q = db[:25].copy()
    build_s, runs = run_sisap_benchmark(db, q, k=10, mode="hnsw", M=12, ef_construction=64, query_params=[48, 96], threads=4)
    _check(build_s > 0.0 and len(runs) == 2)
    knns = runs[-1]["knns"]
    _check(knns.shape == (25, 10))
    exact_top1 = sum(int(knns[i, 0]) == (i + 1) for i in range(25))
    _check(exact_top1 == 25, f"SISAP 1-based top-1 mismatch: {exact_top1}/25")

    # Task 1 self-join mode: must exclude self-loops and return (N, k) 1-based IDs
    _, sj_runs = run_sisap_benchmark(db[:200], queries=None, k=15, mode="hnsw", M=12, ef_construction=64, query_params=[48], threads=4, self_join=True)
    sj_knns = sj_runs[0]["knns"]
    _check(sj_knns.shape == (200, 15))
    _check(all((i + 1) not in sj_knns[i] for i in range(200)), "Task 1 self-join failed to strip self-references!")

    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "db.npy"
        q_p = Path(td) / "q.npy"
        out_p = Path(td) / "out.npz"
        np.save(db_p, db)
        np.save(q_p, q)
        subprocess.run(
            [sys.executable, str(Path(_sisap_mod.__file__).resolve()),
             "--dataset", str(db_p), "--queries", str(q_p), "--output", str(out_p), "--k", "10", "--threads", "4"],
            check=True,
        )
        loaded = np.load(out_p)
        _check(loaded["knns"].shape == (25, 10) and int(loaded["knns"][0, 0]) == 1)
    print("[PASS] SISAP Indexing Challenge runner (Task 1 self-join, Task 2 queries, 1-based knns, CLI)")


def test_local_apl_ivf_complete() -> None:
    """Comprehensive v2.3 Local-APL IVF audit: accuracy, 1b/E8/FP16, streaming, MIPS 1e-5..1e6, 2-block, legacy."""
    rng = np.random.default_rng(20261215)
    D, N, Qn, C = 768, 4000, 100, 16
    # Multi-cluster anisotropic cone (realistic embedding geometry)
    pole = rng.standard_normal(D).astype(np.float32)
    pole /= np.linalg.norm(pole)
    centers = 0.80 * pole[None, :] + 0.60 * rng.standard_normal((C, D)).astype(np.float32) / np.sqrt(D)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    cid = rng.integers(0, C, size=N)
    db = centers[cid] + 0.35 * rng.standard_normal((N, D)).astype(np.float32) / np.sqrt(D)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    q = db[:Qn] + 0.12 * rng.standard_normal((Qn, D)).astype(np.float32) / np.sqrt(D)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    gt = np.argsort(-(q @ db.T), axis=1)[:, :10]

    # 1. Local-APL with 1-bit + E8-240 + prepared parity + streaming bitwise invariance + save/load
    idx_all = SphericalIVFIndex(D, nlist=C, metric="cosine", use_apl=True, local_apl=True,
                                build_1bit=True, build_e8_residual=True, seed=77)
    idx_all.train(db, n_iters=15)
    idx_all.add(db, n_threads=4)
    _check(idx_all.local_apl is True)

    i4, s4 = idx_all.search_batch(q, top_k=10, nprobe=8, n_threads=4)
    r1_4b = float(np.mean(i4[:, 0] == gt[:, 0]))
    r10_4b = float(np.mean([len(set(i4[j]) & set(gt[j])) / 10.0 for j in range(Qn)]))
    _check(r1_4b >= 0.98 and r10_4b >= 0.88, f"Local-APL 4-bit recall too low: R@1={r1_4b:.3f}, R@10={r10_4b:.3f}")

    # Single-query & prepared-buffer exact numerical parity
    buf = idx_all.new_prepared_buffer(top_k=10)
    for j in range(5):
        ij, sj = idx_all.search(q[j], top_k=10, nprobe=8)
        _check(np.array_equal(ij, i4[j]) and np.allclose(sj, s4[j], atol=1e-5))
        buf.stage_raw(q[j])
        k_out = idx_all.run_prepared_query(buf, top_k=10, nprobe=8)
        _check(k_out == 10 and np.array_equal(buf.out_idx[:10], ij) and np.allclose(buf.out_sc[:10], sj, atol=1e-5))

    # 1-bit intra-list prefilter with Local-APL
    i1b, _ = idx_all.search_batch(q, top_k=10, nprobe=8, prefilter_1bit_m=96, n_threads=4)
    r1_1b = float(np.mean(i1b[:, 0] == gt[:, 0]))
    _check(r1_1b >= 0.90, f"Local-APL 1-bit prefilter R@1 too low: {r1_1b:.3f}")

    # E8-240 residual rerank with Local-APL
    ie8, _ = idx_all.search_batch(q, top_k=10, nprobe=8, rerank_k=64, n_threads=4)
    r10_e8 = float(np.mean([len(set(ie8[j]) & set(gt[j])) / 10.0 for j in range(Qn)]))
    _check(r10_e8 >= r10_4b - 0.005, f"Local-APL E8 rerank regressed: 4b={r10_4b:.4f}, E8={r10_e8:.4f}")

    # Streaming bitwise invariance (chunked add vs one-shot add)
    idx_stream = SphericalIVFIndex(D, nlist=C, metric="cosine", use_apl=True, local_apl=True,
                                   build_1bit=True, build_e8_residual=True, seed=77)
    idx_stream.train(db, n_iters=15)
    idx_stream.add(db[:1337], n_threads=4)
    idx_stream.add(db[1337:2801], n_threads=2)
    idx_stream.add(db[2801:], n_threads=4)
    is4, ss4 = idx_stream.search_batch(q, top_k=10, nprobe=8, n_threads=4)
    _check(np.array_equal(is4, i4) and np.allclose(ss4, s4, atol=0.0), "Local-APL streaming not bitwise invariant!")

    # Save / Load round-trip for Local-APL AND legacy Global-APL
    with tempfile.TemporaryDirectory() as td:
        p_loc = Path(td) / "ivf_local"
        idx_all.save(p_loc)
        loaded_loc = SphericalIVFIndex.load(p_loc)
        _check(loaded_loc.local_apl is True)
        il4, sl4 = loaded_loc.search_batch(q, top_k=10, nprobe=8, n_threads=4)
        _check(np.array_equal(il4, i4) and np.allclose(sl4, s4, atol=0.0))

        idx_glob = SphericalIVFIndex(D, nlist=C, metric="cosine", use_apl=True, local_apl=False, seed=77)
        idx_glob.train(db, n_iters=15)
        idx_glob.add(db, n_threads=4)
        _check(idx_glob.local_apl is False)
        ig4, sg4 = idx_glob.search_batch(q, top_k=10, nprobe=8, n_threads=4)
        p_glob = Path(td) / "ivf_global"
        idx_glob.save(p_glob)
        loaded_glob = SphericalIVFIndex.load(p_glob)
        _check(loaded_glob.local_apl is False)
        igl4, sgl4 = loaded_glob.search_batch(q, top_k=10, nprobe=8, n_threads=4)
        _check(np.array_equal(igl4, ig4) and np.allclose(sgl4, sg4, atol=0.0))

    # 2. Extreme MIPS (1e-5 & 1e6 scales), zero vector, zero query, FP16 rerank, 2-block 1408d
    for scale in (1e-5, 1e6):
        D2 = 1408
        X2 = _make_cone_dataset(600, D2, seed=99)
        norms = np.linspace(0.5, 2.0, 600, dtype=np.float32) * np.float32(scale)
        X2 = (X2 * norms[:, None]).astype(np.float32)
        X2[0] = 0.0  # zero vector edge case
        ivf_m = SphericalIVFIndex(D2, nlist=8, metric="mips", use_apl=True, local_apl=True,
                                  build_fp16_rerank=True, seed=55)
        ivf_m.train(X2)
        ivf_m.add(X2, n_threads=4)
        q_m = (X2[550] / np.linalg.norm(X2[550]) * np.float32(scale)).astype(np.float32)
        gt_m = int(np.argmax(X2 @ q_m))
        im_4, sm_4 = ivf_m.search(q_m, top_k=5, nprobe=8)
        im_16, sm_16 = ivf_m.search(q_m, top_k=5, nprobe=8, rerank_k=32)
        _check(np.all(np.isfinite(sm_4)) and np.all(np.isfinite(sm_16)))
        _check(int(im_16[0]) == gt_m, f"Local-APL MIPS scale={scale} FP16 top-1 mismatch: {im_16[0]} vs {gt_m}")
        _check(gt_m in set(im_4[:3].tolist()), f"Local-APL MIPS scale={scale} 4-bit missed top-3: {im_4} vs {gt_m}")
        # Zero query must produce finite 0 scores without NaN/Inf
        iz, sz = ivf_m.search(np.zeros(D2, dtype=np.float32), top_k=5, nprobe=4)
        _check(len(iz) == 5 and np.all(np.isfinite(sz)) and np.allclose(sz, 0.0, atol=1e-6))

    print(f"[PASS] Local-APL IVF complete audit (R@1={r1_4b:.3f}, R@10={r10_4b:.3f}, E8={r10_e8:.3f}, 1b={r1_1b:.3f}, streaming, CRC, MIPS 1e-5..1e6, 2-block 1408d)")


if __name__ == "__main__":
    test_prepared_query_numerical_parity()
    test_ivf_and_hnsw_save_load_crc_and_mips()
    test_local_apl_ivf_complete()
    test_vibe_adapter_and_config_yaml()
    test_ann_benchmarks_adapter()
    test_vectordbbench_client_multiprocess_and_abc()
    test_sisap_challenge_runner()
    print("ALL PHASE 2 LEADERBOARD ADAPTER TESTS PASSED.")
