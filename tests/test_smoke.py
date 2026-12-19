#!/usr/bin/env python3
import ctypes
import json
import sys
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paley_core import decompose_paley2, factorize_paley2, paley2_inverse, paley2_transform
from spherical_index import (
    SphericalHNSWIndex,
    SphericalIVFIndex,
    SphericalIndex,
    _load_neon_lib,
    fp32_search_neon,
)


def _check(cond: bool, msg: str = "assertion failed") -> None:
    """Always-on test check (never stripped even if executed under `python -O`)."""
    if not cond:
        raise AssertionError(msg)


def get_backend() -> str:
    lib = _load_neon_lib()
    lib.sph_vecdb_backend_name.restype = ctypes.c_char_p
    return lib.sph_vecdb_backend_name().decode("utf-8")


def test_paley_orthogonality_and_all_256_dims():
    rng = np.random.default_rng(42)
    # Verify 0% padding decomposition on ALL 256 multiples of 32 up to 8192
    for k in range(1, 257):
        d = 32 * k
        plan = decompose_paley2(d)
        _check(sum(m * p for m, p in plan) == d, f"Bad decomposition for {d}: {plan}")

    # Verify orthogonality, inverse, and inner-product invariance across key dims (incl. GF(25) 1664 & 2-block 1408)
    for dim in (384, 512, 768, 1024, 1280, 1408, 1536, 1664, 2560, 3072, 3584, 4096, 5120):
        plan = decompose_paley2(dim)
        x = rng.standard_normal((8, dim)).astype(np.float32)
        y = paley2_transform(x, use_sign_flip=False)
        x_rec = paley2_inverse(y, use_sign_flip=False)
        if len(plan) == 1:
            m, p2 = factorize_paley2(dim)
            _check(m * p2 == dim)
            _check(float(np.max(np.abs(x - paley2_transform(y, use_sign_flip=False)))) < 1e-4)
        err = float(np.max(np.abs(x - x_rec)))
        _check(err < 1e-4, f"Inverse failed for dim={dim}: err={err}")
        ys = paley2_transform(x, use_sign_flip=True)
        _check(float(np.max(np.abs(x - paley2_inverse(ys, use_sign_flip=True)))) < 1e-4)
        ip_raw = x @ x.T
        ip_rot = ys @ ys.T
        _check(float(np.max(np.abs(ip_raw - ip_rot))) < 1e-2, f"Inner product mismatch for {dim}")
    print("[PASS] Paley-II 0%-padding (256/256 mult-of-32 dims 32..8192, incl. GF(25) 1664 & 2-block 1408)")


def test_cosine_cascade_apl_streaming_save_load():
    rng = np.random.default_rng(7)
    n_db, dim = 2000, 1536
    # Anisotropic cone distribution (realistic text embeddings)
    pole = rng.standard_normal(dim).astype(np.float32)
    pole /= np.linalg.norm(pole)
    db = 0.55 * pole[None, :] + 0.835 * (rng.standard_normal((n_db, dim)).astype(np.float32) / np.sqrt(dim))
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    q = db[777].copy() + 0.005 * rng.standard_normal(dim).astype(np.float32)
    q /= np.linalg.norm(q)

    # One-shot build (standard + APL Cone + Exact Int8-LUT LSQ)
    idx1 = SphericalIndex(dim=dim, metric="cosine", build_1bit=True)
    idx1.add(db)
    ids1, sc1 = idx1.search(q, top_k=5, n_threads=4)
    _check(int(ids1[0]) == 777, f"Expected top-1=777, got {ids1[0]}")

    idx_apl = SphericalIndex(dim=dim, metric="cosine", use_apl=True, exact_int8_lsq=True)
    idx_apl.add(db)
    ids_apl, sc_apl = idx_apl.search(q, top_k=5, n_threads=4)
    _check(int(ids_apl[0]) == 777, f"APL expected top-1=777, got {ids_apl[0]}")

    # 1-bit -> 4-bit cascade
    idc, _ = idx1.search_cascade(q, shortlist_m=200, top_k=5, n_threads=4)
    _check(int(idc[0]) == 777, f"Cascade expected top-1=777, got {idc[0]}")

    # Streaming incremental add must be bitwise identical to one-shot!
    idx_s = SphericalIndex(dim=dim, metric="cosine", build_1bit=True)
    idx_s.add(db[:1000])
    idx_s.add(db[1000:])
    ids_s, _ = idx_s.search(q, top_k=5, n_threads=4)
    _check(np.array_equal(idx1.packed4, idx_s.packed4), "Streaming packed4 drift!")
    _check(np.array_equal(idx1.alpha4, idx_s.alpha4), "Streaming alpha4 drift!")
    _check(np.array_equal(ids1, ids_s), "Streaming search mismatch!")

    # Batch search
    Q = np.stack([q, db[42]])
    idb, _ = idx1.search_batch(Q, top_k=5, n_threads=2)
    _check(int(idb[0, 0]) == 777 and int(idb[1, 0]) == 42, f"Batch search failed: {idb[:, 0]}")

    # Save / Load persistence (both standard and APL)
    with tempfile.TemporaryDirectory() as td:
        idx_apl.save(td)
        idx2 = SphericalIndex.load(td)
        ids2, sc2 = idx2.search(q, top_k=5, n_threads=4)
        _check(np.array_equal(ids_apl, ids2) and np.allclose(sc_apl, sc2), "APL save/load mismatch!")
    print(f"[PASS] Cosine + APL Cone + 1b->4b cascade + bitwise streaming + save/load (backend={get_backend()}, top1={sc_apl[0]:.4f})")


def test_mips_and_edge_cases():
    rng = np.random.default_rng(99)
    n_db, dim = 1500, 768
    db = rng.standard_normal((n_db, dim)).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    db *= rng.uniform(0.25, 4.0, size=(n_db, 1)).astype(np.float32)
    q = rng.standard_normal(dim).astype(np.float32)
    q /= np.linalg.norm(q)
    db[500] = q * 8.0

    idx = SphericalIndex(dim=dim, metric="mips")
    idx.add(db)
    _check(idx.ram_bytes_4bit == n_db * (dim // 2 + 2), "MIPS must use 0 extra bytes!")
    ids, sc = idx.search(q, top_k=5, n_threads=4)
    _check(int(ids[0]) == 500 and sc[0] > 6.5, f"MIPS failed: top1={ids[0]}, sc={sc[0]}")

    # Edge cases: empty index, empty add, zero vector, k > N, NaN/Inf rejection, top_k <= 0
    empty_idx = SphericalIndex(dim=384)
    empty_idx.add(np.empty((0, 384), dtype=np.float32))
    e_ids, e_sc = empty_idx.search(np.ones(384, dtype=np.float32), top_k=5)
    _check(len(e_ids) == 0 and len(e_sc) == 0)

    small_db = np.zeros((3, 384), dtype=np.float32)
    small_db[1, 0] = 1.0
    empty_idx.add(small_db)
    s_ids, s_sc = empty_idx.search(small_db[1], top_k=10, n_threads=4)
    _check(len(s_ids) == 3 and int(s_ids[0]) == 1 and np.all(np.isfinite(s_sc)))
    f_ids, _ = fp32_search_neon(small_db, small_db[1], top_k=10, n_threads=4)
    _check(len(f_ids) == 3 and int(f_ids[0]) == 1)

    for bad_val in (np.nan, np.inf, -np.inf):
        bad = np.ones((2, 384), dtype=np.float32)
        bad[0, 5] = bad_val
        raised = False
        try:
            empty_idx.add(bad)
        except ValueError:
            raised = True
        _check(raised, f"Failed to reject {bad_val} in add()")

    raised_k = False
    try:
        empty_idx.search(small_db[1], top_k=0)
    except ValueError:
        raised_k = True
    _check(raised_k, "Failed to reject top_k=0")
    print(f"[PASS] Zero-overhead MIPS + Edge cases (N=0, zero vec, k>N, NaN/Inf, top_k<=0)")


def test_readme_quickstart():
    """Verify exact Quickstart API snippet documented in README.md and README_RU.md."""
    rng = np.random.default_rng(20261214)
    vectors_fp32 = rng.standard_normal((512, 1536), dtype=np.float32)
    vectors_fp32 /= np.linalg.norm(vectors_fp32, axis=1, keepdims=True)
    queries_fp32 = vectors_fp32[:8].copy()

    hnsw = SphericalHNSWIndex(dim=1536, M=16, ef_construction=128, build_e8_residual=True)
    hnsw.add(vectors_fp32, n_threads=8)
    ids_h, scores_h = hnsw.search_batch(queries_fp32, top_k=10, ef_search=96, n_threads=8)
    _check(ids_h.shape == (8, 10) and scores_h.shape == (8, 10))
    _check(np.all(ids_h[:, 0] == np.arange(8)), f"Quickstart HNSW top-1 mismatch: {ids_h[:, 0]}")
    with tempfile.TemporaryDirectory() as td:
        out_p = str(Path(td) / "my_hnsw_index")
        hnsw.save(out_p)
        hnsw2 = SphericalHNSWIndex.load(out_p)
        ids_h2, _ = hnsw2.search_batch(queries_fp32, top_k=10, ef_search=96, n_threads=8)
        _check(np.array_equal(ids_h, ids_h2))

    ivf = SphericalIVFIndex(dim=1536, nlist=64, metric="mips")
    ivf.add(vectors_fp32, n_threads=8)
    ids_i, scores_i = ivf.search_batch(queries_fp32, top_k=10, nprobe=32, n_threads=8)
    _check(ids_i.shape == (8, 10) and scores_i.shape == (8, 10))
    _check(np.all(ids_i[:, 0] == np.arange(8)), f"Quickstart IVF top-1 mismatch: {ids_i[:, 0]}")
    print("[PASS] README Quickstart API (SphericalHNSWIndex & SphericalIVFIndex search_batch)")


def test_adversarial_boundaries_and_regressions():
    """Exhaustive boundary & regression suite: APL 1-bit/cascade, extreme MIPS norms,
    strict single-query validation, degenerate datasets, 1-by-1 streaming, and 2-block 1408d."""
    rng = np.random.default_rng(202699)

    # 1. APL Cone + 1-bit shortlist & 1b->4b cascade MUST preserve pole component
    dim = 384
    pole = rng.standard_normal(dim).astype(np.float32)
    pole /= np.linalg.norm(pole)
    # Strong cone (mean cosine ~ 0.85) with target aligned closely to pole
    db_cone = 0.85 * pole[None, :] + 0.52 * (rng.standard_normal((1200, dim)).astype(np.float32) / np.sqrt(dim))
    db_cone /= np.linalg.norm(db_cone, axis=1, keepdims=True)
    # Give vector 333 high longitudinal projection + distinctive orthogonal residual
    q_cone = db_cone[333].copy()
    idx_apl1 = SphericalIndex(dim=dim, metric="cosine", use_apl=True, build_1bit=True)
    idx_apl1.add(db_cone)
    ids_1b, sc_1b = idx_apl1.search_1bit(q_cone, top_k=10, n_threads=4)
    ids_ca, sc_ca = idx_apl1.search_cascade(q_cone, shortlist_m=120, top_k=5, n_threads=4)
    _check(333 in ids_1b[:5], f"APL search_1bit missed target 333: {ids_1b[:5]}")
    _check(int(ids_ca[0]) == 333, f"APL search_cascade missed top-1 333: {ids_ca[:5]}")
    _check(np.all(np.isfinite(sc_1b)) and np.all(np.isfinite(sc_ca)))

    # 2. Extreme MIPS norm scales (1e-5..1e-4 AND 1e+5..1e+6) across Flat, IVF, HNSW + save/load
    base = rng.standard_normal((600, 384)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    for scale in (1e-5, 1e6):
        db_ext = (base * rng.uniform(0.5, 2.0, size=(600, 1)).astype(np.float32) * np.float32(scale)).astype(np.float32)
        q_ext = (base[123] * np.float32(scale)).astype(np.float32)
        db_ext[123] = base[123] * np.float32(6.0 * scale)
        expected_ip = float(db_ext[123] @ q_ext)

        for cls, kwargs, search_kw in [
            (SphericalIndex, dict(dim=384, metric="mips", use_apl=True), dict(top_k=5, n_threads=4)),
            (SphericalIVFIndex, dict(dim=384, nlist=16, metric="mips", use_apl=True, build_e8_residual=True), dict(top_k=5, nprobe=16, rerank_k=24)),
            (SphericalHNSWIndex, dict(dim=384, M=12, ef_construction=64, metric="mips", use_apl=True, build_fp16_rerank=True), dict(top_k=5, ef_search=64, rerank_k=5)),
        ]:
            ix = cls(**kwargs)
            ix.add(db_ext)
            ids_e, sc_e = ix.search(q_ext, **search_kw)
            _check(int(ids_e[0]) == 123, f"{cls.__name__} scale={scale} missed 123: {ids_e}")
            rel_err = abs(float(sc_e[0]) - expected_ip) / (abs(expected_ip) + 1e-30)
            _check(np.isfinite(sc_e[0]) and rel_err < 0.20, f"{cls.__name__} scale={scale} bad score {sc_e[0]} vs {expected_ip}")
            with tempfile.TemporaryDirectory() as td:
                ix.save(td)
                ix2 = cls.load(td)
                ids_e2, sc_e2 = ix2.search(q_ext, **search_kw)
                _check(np.array_equal(ids_e, ids_e2) and np.allclose(sc_e, sc_e2, rtol=1e-4), f"{cls.__name__} scale={scale} save/load mismatch")

    # 3. Strict single-query validation: passing batch (4, D) to .search() MUST raise ValueError
    batch_q = db_cone[:4]
    for obj, meth in [
        (idx_apl1, "search"),
        (idx_apl1, "search_1bit"),
        (idx_apl1, "search_cascade"),
    ]:
        raised = False
        try:
            getattr(obj, meth)(batch_q, top_k=5)
        except ValueError:
            raised = True
        _check(raised, f"SphericalIndex.{meth} silently accepted multi-query batch!")

    ivf_s = SphericalIVFIndex(dim=384, nlist=32)
    ivf_s.add(db_cone[:20])  # n_train (20) < nlist (32) -> nlist clamped to 20!
    _check(ivf_s.nlist == 20, f"IVF failed to sync clamped nlist: {ivf_s.nlist}")
    hnsw_s = SphericalHNSWIndex(dim=384, M=8, ef_construction=32)
    hnsw_s.add(db_cone[:20])
    for obj in (ivf_s, hnsw_s):
        raised = False
        try:
            obj.search(batch_q, top_k=5)
        except ValueError:
            raised = True
        _check(raised, f"{type(obj).__name__}.search silently accepted multi-query batch!")

    # 4. Degenerate datasets: all-zero DB, all-identical DB, N=1, top_k > N, empty N=0 save/load
    for deg_db in [
        np.zeros((16, 384), dtype=np.float32),
        np.repeat(db_cone[0:1], 16, axis=0),
        db_cone[0:1].copy(),
    ]:
        for cls, kwargs, skw in [
            (SphericalIndex, dict(dim=384, metric="cosine", use_apl=True), dict(top_k=25)),
            (SphericalIVFIndex, dict(dim=384, nlist=8, metric="cosine", use_apl=True), dict(top_k=25, nprobe=8)),
            (SphericalHNSWIndex, dict(dim=384, M=8, ef_construction=32, metric="cosine", use_apl=True), dict(top_k=25, ef_search=32)),
        ]:
            ix = cls(**kwargs)
            ix.add(deg_db)
            ids_d, sc_d = ix.search(db_cone[0], **skw)
            _check(len(ids_d) == len(deg_db) and np.all(np.isfinite(sc_d)))
            _check(np.all((ids_d >= 0) & (ids_d < len(deg_db))))

    for cls, kwargs in [
        (SphericalIndex, dict(dim=384)),
        (SphericalIVFIndex, dict(dim=384, nlist=8)),
        (SphericalHNSWIndex, dict(dim=384, M=8)),
    ]:
        ix_empty = cls(**kwargs)
        with tempfile.TemporaryDirectory() as td:
            ix_empty.save(td)
            ix_rel = cls.load(td)
            _check(ix_rel.ntotal == 0)
            ei, es = ix_rel.search(db_cone[0], top_k=5)
            _check(len(ei) == 0 and len(es) == 0)

    # 5. 1-by-1 streaming (50 x 1) + HNSW chunk-size bitwise invariance (1x200 vs 4x50, use_apl=False)
    h_one = SphericalHNSWIndex(dim=384, M=8, ef_construction=40, use_apl=False, seed=1337)
    h_one.add(db_cone[:200], n_threads=1)
    h_chunk = SphericalHNSWIndex(dim=384, M=8, ef_construction=40, use_apl=False, seed=1337)
    for start in range(0, 200, 50):
        h_chunk.add(db_cone[start : start + 50], n_threads=1)
    ids_o, sc_o = h_one.search(db_cone[111], top_k=5, ef_search=40)
    ids_c, sc_c = h_chunk.search(db_cone[111], top_k=5, ef_search=40)
    _check(np.array_equal(ids_o, ids_c) and np.allclose(sc_o, sc_c), "HNSW 1x200 vs 4x50 streaming drift!")

    # Also check APL streaming (frozen mu_pole from first chunk) preserves top-1 accuracy
    h_apl_st = SphericalHNSWIndex(dim=384, M=8, ef_construction=40, use_apl=True, seed=1337)
    for start in range(0, 200, 50):
        h_apl_st.add(db_cone[start : start + 50], n_threads=4)
    ids_as, _ = h_apl_st.search(db_cone[111], top_k=5, ef_search=40)
    _check(int(ids_as[0]) == 111, f"HNSW APL streaming missed 111: {ids_as}")

    h_1by1 = SphericalHNSWIndex(dim=384, M=8, ef_construction=32, seed=7)
    for i in range(50):
        h_1by1.add(db_cone[i : i + 1], n_threads=1)
    _check(h_1by1.ntotal == 50)
    ids_1b1, _ = h_1by1.search(db_cone[37], top_k=5, ef_search=32)
    _check(int(ids_1b1[0]) == 37)

    # 6. Heavy-tailed 2-block 1408d (1344 + 64) recall check (spike inside small 64d block)
    db_1408 = rng.standard_normal((800, 1408)).astype(np.float32)
    db_1408[:, 1360] += rng.standard_normal(800).astype(np.float32) * 8.0
    db_1408 /= np.linalg.norm(db_1408, axis=1, keepdims=True)
    ix_1408 = SphericalIndex(dim=1408, metric="cosine")
    ix_1408.add(db_1408)
    ids_14, _ = ix_1408.search(db_1408[512], top_k=5, n_threads=4)
    _check(int(ids_14[0]) == 512, f"2-block heavy-tailed 1408d failed: {ids_14}")

    print("[PASS] Adversarial boundaries (APL 1b/cascade, extreme MIPS 1e-5..1e6, batch guard, degenerate sets, 1x1 streaming, 2-block 1408d)")


def test_svdb3_mmap_crud_filters_and_threads():
    """Verify SVDB3 v2.3.0 features: non-mult32 dims, 64-bit IDs, remove_ids, allow_mask, mmap=True,
    exact MIPS FP16 scale, 100% HNSW Prop 2(b)(ii) reachability, and Python ThreadPoolExecutor safety."""
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(20261230)
    N, raw_dim = 800, 300  # non-multiple of 32 -> auto-aligns to 320 in C++!
    X = rng.standard_normal((N, raw_dim), dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    ext_ids = np.arange(10_000_000_000, 10_000_000_000 + N, dtype=np.int64)

    for cls, kwargs, skw in [
        (SphericalIndex, dict(dim=raw_dim, use_apl=True, build_e8_residual=True), dict(top_k=5, rerank_k=25)),
        (SphericalIVFIndex, dict(dim=raw_dim, nlist=16, build_e8_residual=True), dict(top_k=5, nprobe=8, rerank_k=25)),
        (SphericalHNSWIndex, dict(dim=raw_dim, M=8, ef_construction=48, build_e8_residual=True), dict(top_k=5, ef_search=48, rerank_k=25)),
    ]:
        ix = cls(**kwargs)
        _check(ix.dim == 300 and ix.eff_dim == 320)
        ix.add(X, ids=ext_ids, n_threads=4)
        if isinstance(ix, SphericalHNSWIndex):
            _check(ix.reachable_layer0 == N, f"Prop 2(b)(ii) reachability {ix.reachable_layer0} != {N}")

        ids0, _ = ix.search(X[123], **skw)
        _check(ids0.dtype == np.int64 and int(ids0[0]) == int(ext_ids[123]))

        # Narrow <1% boolean filter mask (only 4 allowed out of 800 = 0.5%)
        mask = np.zeros(N, dtype=bool)
        mask[[10, 123, 456, 789]] = True
        f_ids, _ = ix.search(X[456], allow_mask=mask, **skw)
        _check(len(f_ids) == 4 and int(f_ids[0]) == int(ext_ids[456]))

        # Tombstone delete
        removed = ix.remove_ids([int(ext_ids[123])])
        _check(removed == 1)
        d_ids, _ = ix.search(X[123], **skw)
        _check(int(ext_ids[123]) not in set(d_ids.tolist()))

        # Zero-copy `mmap=True` load + read-only mutation guard
        with tempfile.TemporaryDirectory() as td:
            ix.save(td)
            mm = cls.load(td, mmap=True)
            _check(mm.is_readonly is True)
            m_ids, m_sc = mm.search(X[456], **skw)
            r_ids, r_sc = ix.search(X[456], **skw)
            _check(np.array_equal(m_ids, r_ids) and np.allclose(m_sc, r_sc, atol=1e-5))
            blocked = False
            try:
                mm.add(X[:2], ids=ext_ids[:2])
            except PermissionError:
                blocked = True
            _check(blocked, f"{cls.__name__} mmap=True failed to reject add()")
            del mm

    # Exact MIPS 1e6 + Local-APL + FP16 rerank score scale ([P0-1] Python gate)
    X_mips = (X[:300] * np.float32(1e5)).astype(np.float32)
    ivf_m = SphericalIVFIndex(dim=raw_dim, nlist=12, metric="mips", local_apl=True, build_fp16_rerank=True)
    ivf_m.add(X_mips, n_threads=4)
    im, sm = ivf_m.search(X_mips[77], top_k=5, nprobe=12, rerank_k=20)
    exact_ip = float(X_mips[77] @ X_mips[77])
    _check(int(im[0]) == 77 and abs(float(sm[0]) - exact_ip) / exact_ip < 5e-3)

    # Multi-threaded Python ThreadPoolExecutor concurrent read/write
    h_mt = SphericalHNSWIndex(dim=64, M=8, ef_construction=32)
    X64 = rng.standard_normal((400, 64), dtype=np.float32)
    h_mt.add(X64[:200], n_threads=2)

    def _worker(tid: int) -> int:
        if tid == 0:
            h_mt.add(X64[200:300], n_threads=2)
            h_mt.add(X64[300:400], n_threads=2)
            return h_mt.ntotal
        ids_t, _ = h_mt.search_batch(X64[:32], top_k=5, ef_search=24, n_threads=1)
        return int(ids_t.shape[0])

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_worker, t) for t in range(8)]
        res = [f.result() for f in futs]
    _check(h_mt.ntotal == 400 and h_mt.reachable_layer0 == 400 and all(r > 0 for r in res))
    print("[PASS] SVDB3 v2.3.0 features (300d auto-align, int64 IDs, remove_ids, <1% allow_mask, mmap=True, MIPS FP16, MT safety)")


def test_redteam_python_regressions() -> None:
    import gc
    import importlib
    import os

    rng = np.random.default_rng(20261215)

    # 1. [Pub-P0-2]: SphericalHNSWIndex custom seed=42 preserved across save -> load & mmap=True
    X128 = rng.standard_normal((50, 128), dtype=np.float32)
    h42 = SphericalHNSWIndex(dim=128, M=16, ef_construction=48, seed=42, use_apl=False)
    h42.add(X128)
    with tempfile.TemporaryDirectory() as td:
        h42.save(td)
        h42_ram = SphericalHNSWIndex.load(td, mmap=False)
        h42_mm = SphericalHNSWIndex.load(td, mmap=True)
        _check(h42_ram.seed == 42 and h42_mm.seed == 42)
        ids_r, _ = h42_ram.search_batch(X128, top_k=1, ef_search=48)
        ids_m, _ = h42_mm.search_batch(X128, top_k=1, ef_search=48)
        _check(int(np.sum(ids_r[:, 0] == np.arange(50))) == 50)
        _check(int(np.sum(ids_m[:, 0] == np.arange(50))) == 50)
        del h42_mm
        gc.collect()

    # 2. [Pub-P0-3]: Read-only & GC-pinned zero-copy mmap views (0 SIGBUS, 0 SIGSEGV) + safe mutable snapshots
    f64 = SphericalIndex(dim=64, build_1bit=True)
    X64 = rng.standard_normal((32, 64), dtype=np.float32)
    f64.add(X64[:16])
    ram_p4 = f64.packed4
    _check(ram_p4.flags.writeable is False)
    snap_first = int(ram_p4[0, 0])
    f64.add(X64[16:])  # triggers C++ vector reallocation; snapshot must stay valid
    _check(int(ram_p4[0, 0]) == snap_first)

    with tempfile.TemporaryDirectory() as td:
        f64.save(td)
        mm_f = SphericalIndex.load(td, mmap=True)
        _check(mm_f.packed4.flags.writeable is False)
        wrote = False
        try:
            mm_f.packed4[0, 0] = 42
            wrote = True
        except ValueError:
            pass
        _check(not wrote, "PROT_READ mmap view must be read-only (no SIGBUS)")

        # Detached view must pin owner index lifetime across GC
        detached = SphericalIndex.load(td, mmap=True).packed4
        gc.collect()
        _check(detached.shape == (32, 32) and 0 <= int(detached[0, 0]) <= 255)
        del mm_f, detached
        gc.collect()

    # 3. [Pub-P1-5] & [Pub-P2-6]: 64-bit custom IDs restored without manifest.json + run_prepared_query ids_view()
    ext64 = np.array([10**12 + i for i in range(40)], dtype=np.int64)
    for cls, kw, skw in [
        (SphericalIndex, dict(dim=64), dict(top_k=3)),
        (SphericalIVFIndex, dict(dim=64, nlist=4), dict(top_k=3, nprobe=4)),
        (SphericalHNSWIndex, dict(dim=64, M=8, ef_construction=24), dict(top_k=3, ef_search=24)),
    ]:
        ix = cls(**kw)
        ix.add(X64[:40] if X64.shape[0] >= 40 else np.vstack([X64, X64[:8]]), ids=ext64)
        with tempfile.TemporaryDirectory() as td:
            ix.save(td)
            os.remove(os.path.join(td, "manifest.json"))
            ix2 = cls.load(td, mmap=False)
            _check(ix2._has_custom_ids is True)
            r_ids, _ = ix2.search(X64[5], **skw)
            _check(int(r_ids[0]) == int(ext64[5]))
            if cls is SphericalHNSWIndex:
                buf = ix2.new_prepared_buffer(top_k=3)
                buf.q_raw[:] = X64[5]
                ix2.run_prepared_query(buf, top_k=3, ef_search=24)
                _check(int(buf.ids_view()[0]) == int(ext64[5]))

    # 4. [Math-P2-1] & [Pub-P2-6]: High-dimensional 2-block (8288 -> 8288) & pow2 fallback (11680 -> 16384, 20000 -> 32768) & cap > 65536
    for big_d, exp_eff in [(8288, 8288), (11680, 16384), (20000, 32768)]:
        Xb = rng.standard_normal((8, big_d), dtype=np.float32)
        ib = SphericalIndex(dim=big_d)
        _check(ib.eff_dim == exp_eff)
        ib.add(Xb)
        bid, _ = ib.search(Xb[3], top_k=2)
        _check(int(bid[0]) == 3)

    rejected_70k = False
    try:
        SphericalIndex(dim=70000)
    except ValueError:
        rejected_70k = True
    _check(rejected_70k, "dim > 65536 must raise ValueError")

    # 5. [Pub-P1-5]: Benchmark leaderboard module imports cleanly without removed internal symbols
    if (Path(__file__).resolve().parent.parent / "benchmarks").is_dir():
        mod_bench = importlib.import_module("benchmarks.bench_leaderboard_head_to_head")
        _check(hasattr(mod_bench, "main"))
    print("[PASS] Red-Team Python regressions (HNSW seed=42, zero-copy read-only mmap GC pin, manifest-free int64 IDs, dim=20000)")


def test_deep_python_boundary_effects() -> None:
    from integrations.vectordbbench.dot_spherical_client import DotSphericalVectorDBClient

    rng = np.random.default_rng(20261216)

    # 1. [Edge-7]: SphericalIVFIndex.nlist dynamic sync when nlist > N_train & tombstone prepared-query valid count
    X20 = rng.standard_normal((20, 64), dtype=np.float32)
    ivf = SphericalIVFIndex(dim=64, nlist=512)
    _check(ivf.nlist == 512)
    ivf.add(X20)
    ivf.flush()
    _check(ivf.nlist == 20, f"Expected clamped nlist=20, got {ivf.nlist}")

    # Tombstone 18 of 20 vectors -> run_prepared_query(top_k=10) must return 2 valid hits (0 trailing -1s!)
    _check(ivf.remove_ids(list(range(18))) == 18)
    buf_i = ivf.new_prepared_buffer(top_k=10)
    buf_i.stage_raw(X20[19])
    n_i = ivf.run_prepared_query(buf_i, top_k=10, nprobe=4)
    _check(n_i == 2 and set(buf_i.ids_view().tolist()) == {18, 19})

    hn = SphericalHNSWIndex(dim=64, M=4, ef_construction=16)
    hn.add(X20)
    _check(hn.remove_ids(list(range(18))) == 18)
    buf_h = hn.new_prepared_buffer(top_k=10)
    buf_h.stage_raw(X20[18])
    n_h = hn.run_prepared_query(buf_h, top_k=10, ef_search=16)
    _check(n_h == 2 and set(buf_h.ids_view().tolist()) == {18, 19})

    # 2. Non-contiguous strided views, Fortran-order matrices, dim=1, INT64_MIN/MAX IDs & empty allow_mask=[]
    X_big = rng.standard_normal((40, 32), dtype=np.float32)
    X_strided = X_big[::2, :]  # non-contiguous row stride
    X_fortran = np.asfortranarray(X_big[1::2, :])  # column-major memory layout
    extreme_ids = np.array(
        [np.iinfo(np.int64).min, np.iinfo(np.int64).max] + [-(1 << 60) + i * (1 << 55) for i in range(18)],
        dtype=np.int64,
    )

    f1 = SphericalIndex(dim=1)
    f1.add(np.array([[1.0], [-1.0]], dtype=np.float32), ids=[extreme_ids[0], extreme_ids[-1]])
    r1_ids, _ = f1.search(np.array([0.5], dtype=np.float32), top_k=2)
    _check(int(r1_ids[0]) == int(extreme_ids[0]))
    e_ids, e_sc = f1.search(np.array([0.5], dtype=np.float32), top_k=2, allow_mask=[])
    _check(e_ids.size == 0 and e_sc.size == 0)

    h_layout = SphericalHNSWIndex(dim=32, M=8, ef_construction=32)
    h_layout.add(X_strided, ids=extreme_ids)
    h_layout.add(X_fortran, ids=np.arange(100, 120, dtype=np.int64))
    q_ids, _ = h_layout.search(X_strided[7], top_k=3)
    _check(int(q_ids[0]) == int(extreme_ids[7]))

    # 3. [Edge-8]: VectorDBBench copy_for_thread() called while dirty (before explicit optimize())
    with tempfile.TemporaryDirectory() as td:
        client = DotSphericalVectorDBClient(dim=32, db_path=td, mode="hnsw", M=8, ef_construction=24, ef_search=24)
        with client.init():
            cnt, err = client.insert_embeddings(X_strided.tolist(), metadata=[int(x) for x in range(1000, 1020)])
            _check(cnt == 20 and err is None)
            worker = client.copy_for_thread()  # auto-flushes dirty index so mmap worker succeeds immediately!
            with worker.init():
                _check(worker._index.is_readonly is True)
                hits = worker.search_embedding(X_strided[3].tolist(), k=3)
                _check(hits[0] == 1003)

    print("[PASS] Deep Python boundary effects (IVF nlist sync, prepared tombstone count, Fortran/strided/1D/INT64_MAX, VDBB dirty clone)")


def test_neon_python_and_cli_regressions() -> None:
    import benchmark_cli
    from integrations.ann_benchmarks.module import DotSphericalVecDB as AnnAdapter
    from integrations.vectordbbench.dot_spherical_client import DotSphericalVectorDBClient
    from integrations.vibe.module import DotSphericalHNSW as VibeHNSW

    rng = np.random.default_rng(20261217)
    X64 = rng.standard_normal((32, 64), dtype=np.float32)

    # 1. [Neon-9]: Failed add(..., ids=...) on read-only mmap view must NOT flip _has_custom_ids
    for cls, kw, skw in [
        (SphericalIndex, dict(dim=64), dict(top_k=3)),
        (SphericalIVFIndex, dict(dim=64, nlist=4), dict(top_k=3, nprobe=4)),
        (SphericalHNSWIndex, dict(dim=64, M=8, ef_construction=24), dict(top_k=3, ef_search=24)),
    ]:
        ix = cls(**kw)
        ix.add(X64)
        with tempfile.TemporaryDirectory() as td:
            ix.save(td)
            mm = cls.load(td, mmap=True)
            _check(mm._has_custom_ids is False)
            caught = False
            try:
                mm.add(X64[:2], ids=[1001, 1002])
            except PermissionError:
                caught = True
            _check(caught and mm._has_custom_ids is False)
            ids_after, _ = mm.search(X64[0], **skw)
            _check(ids_after.dtype == np.int32)
            del mm

    # Float allow_mask must raise TypeError instead of silent truncation
    ix_flt = SphericalIndex(dim=64)
    ix_flt.add(X64)
    caught_flt = False
    try:
        ix_flt.search(X64[0], top_k=2, allow_mask=np.array([0.5, 1.5], dtype=np.float32))
    except TypeError:
        caught_flt = True
    _check(caught_flt, "Floating-point allow_mask must raise TypeError")

    # 2. [Neon-3]: IVF train() after add() raises ValueError without corrupting ntotal
    ivf_t = SphericalIVFIndex(dim=64, nlist=4)
    ivf_t.add(X64)
    caught_retrain = False
    try:
        ivf_t.train(X64)
    except ValueError:
        caught_retrain = True
    _check(caught_retrain and ivf_t.ntotal == 32)

    # 3. [Neon-8]: benchmark_cli handles non-mult32 dim=100 cleanly
    X100 = rng.standard_normal((40, 100), dtype=np.float32)
    Q100 = rng.standard_normal((4, 100), dtype=np.float32)
    benchmark_cli.run_single(X100, Q100, top_k=5, threads=2, metric="cosine", cascade_m=0)

    # 4. [Neon-10]: Adapters sync true eff_dim from C++ (e.g. dim=11680 -> 16384) and avoid duplicate _id_chunks
    X11k = rng.standard_normal((4, 11680), dtype=np.float32)
    vibe_h = VibeHNSW("cosine", M=4, ef_construction=16)
    vibe_h.fit(X11k)
    _check(vibe_h.get_additional()["eff_dim"] == 16384)
    ann_h = AnnAdapter("cosine", {"mode": "hnsw", "M": 4, "ef_construction": 16, "n_threads": 2})
    ann_h.fit(X11k)
    _check(ann_h.get_additional()["padded_dim"] == 16384)

    with tempfile.TemporaryDirectory() as td:
        vdbb = DotSphericalVectorDBClient(dim=11680, db_path=td, mode="hnsw", M=4, ef_construction=16, ef_search=16)
        with vdbb.init():
            _check(vdbb._eff_dim == 16384)
            n_ins, err = vdbb.insert_embeddings(X11k.tolist(), metadata=[500, 501, 502, 503])
            _check(n_ins == 4 and err is None and len(vdbb._id_map) == 4)

    # 5. rerank_k == top_k E8 rerank activation + manifest-free seed/use_sign_flip preservation
    X128 = rng.standard_normal((160, 128), dtype=np.float32)
    X128 /= np.linalg.norm(X128, axis=1, keepdims=True)
    with tempfile.TemporaryDirectory() as td:
        for name, factory, load_fn, skw in [
            ("flat", lambda: SphericalIndex(dim=128, build_e8_residual=True, use_sign_flip=False, seed=42), SphericalIndex.load, {"top_k": 16}),
            ("ivf", lambda: SphericalIVFIndex(dim=128, nlist=4, build_e8_residual=True, use_sign_flip=False, seed=42), SphericalIVFIndex.load, {"top_k": 16, "nprobe": 4}),
            ("hnsw", lambda: SphericalHNSWIndex(dim=128, M=8, ef_construction=32, build_e8_residual=True, use_sign_flip=False, seed=42), SphericalHNSWIndex.load, {"top_k": 16, "ef_search": 32}),
        ]:
            obj = factory()
            if isinstance(obj, SphericalIVFIndex):
                obj.train(X128)
            obj.add(X128)
            _, s0 = obj.search(X128[0], rerank_k=0, **skw)
            _, seq = obj.search(X128[0], rerank_k=16, **skw)
            _check(not np.allclose(s0, seq, atol=1e-5), f"{name}: rerank_k == top_k silently skipped E8 rerank!")

            p_dir = Path(td) / f"nomani_{name}"
            obj.save(p_dir)
            (p_dir / "manifest.json").unlink()
            for use_mm in (False, True):
                reloaded = load_fn(p_dir, mmap=use_mm)
                _check(reloaded.seed == 42 and reloaded.use_sign_flip is False, f"{name} (mmap={use_mm}): manifest-free load drifted seed={reloaded.seed}, sign={reloaded.use_sign_flip}")
            reloaded_rw = load_fn(p_dir, mmap=False)
            p_resave = Path(td) / f"resave_{name}"
            reloaded_rw.save(p_resave)
            mani = json.loads((p_resave / "manifest.json").read_text(encoding="utf-8"))
            _check(mani["seed"] == 42 and mani["use_sign_flip"] is False)

    print("[PASS] Neon Python/CLI/Adapter & C7 regressions (rerank_k==top_k, manifest-free seed/sign, float allow_mask, CLI 100d, 11680d eff_dim)")


def test_v240_engineering_audit_regressions():
    """Verify v2.4.0 engineering audit fixes AUD-01..AUD-15 in Python SDK & CLI."""
    import ctypes
    import json
    import tempfile
    import threading
    import benchmark_cli
    import spherical_index as si

    _check(si.__version__ == "2.4.0", f"Expected SDK version 2.4.0, got {si.__version__}")
    rng = np.random.default_rng(2026240)

    # 1. [AUD-01] Concurrent Python raw views vs growing mutable Flat index (zero UAF/TOCTOU)
    # 1a. With use_apl=True (all 5 buffers: packed4, alpha4, beta_apl, packed1, alpha1)
    idx_uaf = SphericalIndex(dim=64, build_1bit=True, use_apl=True)
    idx_uaf.add(rng.standard_normal((24, 64), dtype=np.float32), n_threads=1)
    first_snap_ev = threading.Event()
    grown_snap_ev = threading.Event()
    stop_ev = threading.Event()
    errors: list[Exception] = []
    snaps = [0]

    def _reader_apl():
        try:
            while not stop_ev.is_set():
                p4, a4, b4, p1, a1 = idx_uaf._raw_views()
                if p4 is not None:
                    n = p4.shape[0]
                    _check(
                        a4.shape == (n,) and b4 is not None and b4.shape == (n,)
                        and p1.shape == (n, 8) and a1.shape == (n,),
                        f"AUD-01 APL snapshot shape mismatch for n={n}",
                    )
                    _check(
                        not p4.flags.writeable and not a4.flags.writeable and not b4.flags.writeable,
                        "AUD-01 APL snapshot buffers must be read-only",
                    )
                    _check(np.all(np.isfinite(a4)) and np.all(np.isfinite(b4)), "AUD-01 APL non-finite values")
                    snaps[0] += 1
                    first_snap_ev.set()
                    if n > 24:
                        grown_snap_ev.set()
        except Exception as exc:
            errors.append(exc)
            first_snap_ev.set()
            grown_snap_ev.set()

    th = threading.Thread(target=_reader_apl)
    th.start()
    try:
        _check(first_snap_ev.wait(timeout=5.0), "AUD-01 APL reader thread failed to start within 5s")
        for _ in range(49):
            idx_uaf.add(rng.standard_normal((24, 64), dtype=np.float32), n_threads=1)
        _check(grown_snap_ev.wait(timeout=5.0), "AUD-01 APL reader did not observe grown buffer within 5s")
    finally:
        stop_ev.set()
        th.join()
    _check(not errors, f"AUD-01 concurrent _raw_views (use_apl=True) raised: {errors}")
    _check(idx_uaf.ntotal == 1200 and snaps[0] >= 2, "AUD-01 APL snapshots did not run")

    # 1b. With default use_apl=False (beta_apl must be None; remaining 4 buffers must stay consistent & read-only)
    idx_uaf_noapl = SphericalIndex(dim=64, build_1bit=True, use_apl=False)
    idx_uaf_noapl.add(rng.standard_normal((24, 64), dtype=np.float32), n_threads=1)
    first_snap_ev2 = threading.Event()
    grown_snap_ev2 = threading.Event()
    stop_ev2 = threading.Event()
    errors2: list[Exception] = []
    snaps2 = [0]

    def _reader_noapl():
        try:
            while not stop_ev2.is_set():
                p4, a4, b4, p1, a1 = idx_uaf_noapl._raw_views()
                if p4 is not None:
                    n = p4.shape[0]
                    _check(
                        b4 is None and a4.shape == (n,) and p1.shape == (n, 8) and a1.shape == (n,),
                        f"AUD-01 no-APL snapshot shape/beta mismatch for n={n}",
                    )
                    _check(not p4.flags.writeable and not a4.flags.writeable, "AUD-01 no-APL read-only")
                    _check(np.all(np.isfinite(a4)), "AUD-01 no-APL non-finite alpha4")
                    snaps2[0] += 1
                    first_snap_ev2.set()
                    if n > 24:
                        grown_snap_ev2.set()
        except Exception as exc:
            errors2.append(exc)
            first_snap_ev2.set()
            grown_snap_ev2.set()

    th2 = threading.Thread(target=_reader_noapl)
    th2.start()
    try:
        _check(first_snap_ev2.wait(timeout=5.0), "AUD-01 no-APL reader thread failed to start within 5s")
        for _ in range(29):
            idx_uaf_noapl.add(rng.standard_normal((24, 64), dtype=np.float32), n_threads=1)
        _check(grown_snap_ev2.wait(timeout=5.0), "AUD-01 no-APL reader did not observe grown buffer within 5s")
    finally:
        stop_ev2.set()
        th2.join()
    _check(not errors2, f"AUD-01 concurrent _raw_views (use_apl=False) raised: {errors2}")
    _check(idx_uaf_noapl.ntotal == 720 and snaps2[0] >= 2, "AUD-01 no-APL snapshots did not run")

    # 2. [AUD-05] Strict int64 ID validation in add(ids=...) and remove_ids(...) across Flat, IVF, HNSW
    X16 = rng.standard_normal((16, 64), dtype=np.float32)
    bad_id_cases = [
        (np.array([True] * 16, dtype=np.bool_), TypeError),
        ([True] + [1] * 15, TypeError),
        (np.arange(16, dtype=np.float32) + 0.9, TypeError),
        ([1.9] + list(range(15)), TypeError),
        (np.array([1 << 63] + list(range(15)), dtype=np.uint64), OverflowError),
        ([1 << 63] + list(range(15)), OverflowError),
    ]
    for cls, kwargs in [
        (SphericalIndex, {"dim": 64}),
        (SphericalIVFIndex, {"dim": 64, "nlist": 2}),
        (SphericalHNSWIndex, {"dim": 64, "M": 8, "ef_construction": 32}),
    ]:
        ix = cls(**kwargs)
        for bad_ids, exc_type in bad_id_cases:
            caught = False
            try:
                ix.add(X16, ids=bad_ids)
            except exc_type:
                caught = True
            _check(caught, f"AUD-05 {cls.__name__}.add accepted bad ids ({type(bad_ids)})")
        ix.add(X16, ids=np.arange(100, 116, dtype=np.int64))
        for bad_rm, exc_type in [
            ([True], TypeError),
            (np.array([100.9], dtype=np.float64), TypeError),
            (np.array([1 << 63], dtype=np.uint64), OverflowError),
            ([1 << 63], OverflowError),
        ]:
            caught = False
            try:
                ix.remove_ids(bad_rm)
            except exc_type:
                caught = True
            _check(caught, f"AUD-05 {cls.__name__}.remove_ids accepted bad ids ({bad_rm!r})")
        _check(ix.remove_ids([100, 101]) == 2)

    # 3. [AUD-07] Golden bit-exact Python paley2_transform == C++ PaleyPlan parity (1-block & 2-block, seed=20261204 & seed=0)
    f32p = ctypes.POINTER(ctypes.c_float)
    for d in (32, 64, 96, 160, 768, 1536):
        X_g = np.ascontiguousarray(rng.standard_normal((8, d)), dtype=np.float32)
        for seed in (20261204, 0):
            y_py = paley2_transform(X_g, use_sign_flip=True, seed=seed)
            hp = ctypes.c_void_p()
            rc = si._LIB.dot_sph_paley_create(d, ctypes.c_uint32(seed), si.DOT_SPH_SIGN_SPLITMIX64, ctypes.byref(hp))
            _check(rc == si.DOT_SPH_OK)
            try:
                y_cpp = np.empty_like(y_py)
                rc = si._LIB.dot_sph_paley_transform_batch(
                    hp, X_g.ctypes.data_as(f32p), X_g.shape[0], y_cpp.ctypes.data_as(f32p), 2
                )
                _check(rc == si.DOT_SPH_OK)
            finally:
                si._LIB.dot_sph_paley_destroy(hp)
            max_diff = float(np.max(np.abs(y_py - y_cpp)))
            _check(max_diff < 1e-4, f"AUD-07 Python vs C++ PaleyPlan mismatch at D={d}, seed={seed}: {max_diff}")

    # 4. [AUD-10] Per-chunk metadata commit + inserted_count on mid-batch failure
    idx_meta = SphericalIndex(dim=64)
    X30 = rng.standard_normal((30, 64), dtype=np.float32)
    meta30 = [f"doc_{i}" for i in range(30)]
    orig_flat_add = si._LIB.dot_sph_flat_add
    call_cnt = [0]

    def _fail_second_chunk(*args):
        call_cnt[0] += 1
        if call_cnt[0] == 2:
            return si.DOT_SPH_ERR_OUT_OF_MEM
        return orig_flat_add(*args)

    si._LIB.dot_sph_flat_add = _fail_second_chunk
    caught_oom = False
    try:
        idx_meta.add(X30, metadata=meta30, chunk_size=10, n_threads=1)
    except MemoryError as exc:
        caught_oom = True
        _check(getattr(exc, "inserted_count", -1) == 10, f"Expected inserted_count=10, got {getattr(exc, 'inserted_count', None)}")
    finally:
        si._LIB.dot_sph_flat_add = orig_flat_add
    _check(caught_oom and idx_meta.ntotal == 10 and len(idx_meta._meta) == 10 and idx_meta._meta == meta30[:10])

    # 5. [AUD-13] Packed uint64 allow_mask exact length enforcement
    idx_bs = SphericalIndex(dim=64)
    idx_bs.add(rng.standard_normal((100, 64), dtype=np.float32))  # ceil(100/64) == 2 words
    for bad_len in (0, 1, 3):
        caught_bs = False
        try:
            idx_bs.search(X16[0], top_k=5, allow_mask=np.ones(bad_len, dtype=np.uint64))
        except ValueError:
            caught_bs = True
        _check(caught_bs, f"AUD-13 uint64 allow_mask len={bad_len} must raise ValueError for N=100")
    good_bits = np.array([0x3, 0x0], dtype=np.uint64)  # allows internal IDs 0 and 1
    bs_ids, _ = idx_bs.search(X16[0], top_k=5, allow_mask=good_bits)
    _check(set(bs_ids.tolist()) == {0, 1}, f"AUD-13 exact uint64 bitset failed: {bs_ids}")

    # 6. Atomic sidecar save/load generation_id & metadata length mismatch guard
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "atomic_flat"
        idx_meta.save(p)
        mani = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        _check(mani.get("schema_version") == 3 and len(mani.get("generation_id", "")) == 32)
        (p / "metadata.json").write_text(json.dumps(["only_one"]), encoding="utf-8")
        caught_mm = False
        try:
            SphericalIndex.load(p)
        except ValueError:
            caught_mm = True
        _check(caught_mm, "Mismatched metadata.json length must raise ValueError on load()")

        # [RC2-P2-7] C99 dot_sph_flat_raw_buffers rejects mutable RAM index and permits immutable mmap
        p4_ptr = ctypes.POINTER(ctypes.c_uint8)()
        rc_mut = si._LIB.dot_sph_flat_raw_buffers(
            idx_meta._handle, ctypes.byref(p4_ptr), None, None, None, None
        )
        _check(rc_mut == si.DOT_SPH_ERR_INVALID_ARG, f"Expected raw_buffers to reject mutable RAM, got {rc_mut}")
        (p / "metadata.json").write_text(json.dumps([{"k": i} for i in range(idx_meta.ntotal)]), encoding="utf-8")
        idx_mm = SphericalIndex.load(p, mmap=True)
        rc_mm = si._LIB.dot_sph_flat_raw_buffers(
            idx_mm._handle, ctypes.byref(p4_ptr), None, None, None, None
        )
        _check(rc_mm == si.DOT_SPH_OK and bool(p4_ptr), "raw_buffers must succeed on immutable mmap")
        del idx_mm

    # 7. [AUD-14 / AUD-15] Equal-Q (>50) repeats benchmark_cli & payload_bytes alias
    _check(idx_bs.payload_bytes == idx_bs.ram_bytes)
    benchmark_cli.run_single(
        rng.standard_normal((120, 64), dtype=np.float32),
        rng.standard_normal((55, 64), dtype=np.float32),
        top_k=5,
        threads=2,
        metric="cosine",
        cascade_m=0,
        repeats=2,
        warmup=3,
    )
    print("[PASS] v2.4.0 Engineering Audit regressions (AUD-01 UAF, AUD-05 IDs, AUD-07 SplitMix64, AUD-10 chunk meta, AUD-13 bitset, AUD-14/15 CLI)")


if __name__ == "__main__":
    print(f"Running DOT Spherical VecDB smoke & audit suite | backend={get_backend()}")
    test_paley_orthogonality_and_all_256_dims()
    test_cosine_cascade_apl_streaming_save_load()
    test_mips_and_edge_cases()
    test_readme_quickstart()
    test_adversarial_boundaries_and_regressions()
    test_svdb3_mmap_crud_filters_and_threads()
    test_redteam_python_regressions()
    test_deep_python_boundary_effects()
    test_neon_python_and_cli_regressions()
    test_v240_engineering_audit_regressions()
    print("ALL TESTS PASSED.")
