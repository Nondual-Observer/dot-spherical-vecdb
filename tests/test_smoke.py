#!/usr/bin/env python3
import ctypes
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
        assert sum(m * p for m, p in plan) == d, f"Bad decomposition for {d}: {plan}"

    # Verify orthogonality, inverse, and inner-product invariance across key dims (incl. GF(25) 1664 & 2-block 1408)
    for dim in (384, 512, 768, 1024, 1280, 1408, 1536, 1664, 2560, 3072, 3584, 4096, 5120):
        plan = decompose_paley2(dim)
        x = rng.standard_normal((8, dim)).astype(np.float32)
        y = paley2_transform(x, use_sign_flip=False)
        x_rec = paley2_inverse(y, use_sign_flip=False)
        if len(plan) == 1:
            m, p2 = factorize_paley2(dim)
            assert m * p2 == dim
            assert float(np.max(np.abs(x - paley2_transform(y, use_sign_flip=False)))) < 1e-4
        err = float(np.max(np.abs(x - x_rec)))
        assert err < 1e-4, f"Inverse failed for dim={dim}: err={err}"
        ys = paley2_transform(x, use_sign_flip=True)
        assert float(np.max(np.abs(x - paley2_inverse(ys, use_sign_flip=True)))) < 1e-4
        ip_raw = x @ x.T
        ip_rot = ys @ ys.T
        assert float(np.max(np.abs(ip_raw - ip_rot))) < 1e-2, f"Inner product mismatch for {dim}"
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
    assert int(ids1[0]) == 777, f"Expected top-1=777, got {ids1[0]}"

    idx_apl = SphericalIndex(dim=dim, metric="cosine", use_apl=True, exact_int8_lsq=True)
    idx_apl.add(db)
    ids_apl, sc_apl = idx_apl.search(q, top_k=5, n_threads=4)
    assert int(ids_apl[0]) == 777, f"APL expected top-1=777, got {ids_apl[0]}"

    # 1-bit -> 4-bit cascade
    idc, _ = idx1.search_cascade(q, shortlist_m=200, top_k=5, n_threads=4)
    assert int(idc[0]) == 777, f"Cascade expected top-1=777, got {idc[0]}"

    # Streaming incremental add must be bitwise identical to one-shot!
    idx_s = SphericalIndex(dim=dim, metric="cosine", build_1bit=True)
    idx_s.add(db[:1000])
    idx_s.add(db[1000:])
    ids_s, _ = idx_s.search(q, top_k=5, n_threads=4)
    assert np.array_equal(idx1.packed4, idx_s.packed4), "Streaming packed4 drift!"
    assert np.array_equal(idx1.alpha4, idx_s.alpha4), "Streaming alpha4 drift!"
    assert np.array_equal(ids1, ids_s), "Streaming search mismatch!"

    # Batch search
    Q = np.stack([q, db[42]])
    idb, _ = idx1.search_batch(Q, top_k=5, n_threads=2)
    assert int(idb[0, 0]) == 777 and int(idb[1, 0]) == 42, f"Batch search failed: {idb[:, 0]}"

    # Save / Load persistence (both standard and APL)
    with tempfile.TemporaryDirectory() as td:
        idx_apl.save(td)
        idx2 = SphericalIndex.load(td)
        ids2, sc2 = idx2.search(q, top_k=5, n_threads=4)
        assert np.array_equal(ids_apl, ids2) and np.allclose(sc_apl, sc2), "APL save/load mismatch!"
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
    assert idx.ram_bytes_4bit == n_db * (dim // 2 + 2), "MIPS must use 0 extra bytes!"
    ids, sc = idx.search(q, top_k=5, n_threads=4)
    assert int(ids[0]) == 500 and sc[0] > 6.5, f"MIPS failed: top1={ids[0]}, sc={sc[0]}"

    # Edge cases: empty index, empty add, zero vector, k > N, NaN/Inf rejection, top_k <= 0
    empty_idx = SphericalIndex(dim=384)
    empty_idx.add(np.empty((0, 384), dtype=np.float32))
    e_ids, e_sc = empty_idx.search(np.ones(384, dtype=np.float32), top_k=5)
    assert len(e_ids) == 0 and len(e_sc) == 0

    small_db = np.zeros((3, 384), dtype=np.float32)
    small_db[1, 0] = 1.0
    empty_idx.add(small_db)
    s_ids, s_sc = empty_idx.search(small_db[1], top_k=10, n_threads=4)
    assert len(s_ids) == 3 and int(s_ids[0]) == 1 and np.all(np.isfinite(s_sc))
    f_ids, _ = fp32_search_neon(small_db, small_db[1], top_k=10, n_threads=4)
    assert len(f_ids) == 3 and int(f_ids[0]) == 1

    for bad_val in (np.nan, np.inf, -np.inf):
        bad = np.ones((2, 384), dtype=np.float32)
        bad[0, 5] = bad_val
        raised = False
        try:
            empty_idx.add(bad)
        except ValueError:
            raised = True
        assert raised, f"Failed to reject {bad_val} in add()"

    raised_k = False
    try:
        empty_idx.search(small_db[1], top_k=0)
    except ValueError:
        raised_k = True
    assert raised_k, "Failed to reject top_k=0"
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
    assert ids_h.shape == (8, 10) and scores_h.shape == (8, 10)
    assert np.all(ids_h[:, 0] == np.arange(8)), f"Quickstart HNSW top-1 mismatch: {ids_h[:, 0]}"
    with tempfile.TemporaryDirectory() as td:
        out_p = str(Path(td) / "my_hnsw_index")
        hnsw.save(out_p)
        hnsw2 = SphericalHNSWIndex.load(out_p)
        ids_h2, _ = hnsw2.search_batch(queries_fp32, top_k=10, ef_search=96, n_threads=8)
        assert np.array_equal(ids_h, ids_h2)

    ivf = SphericalIVFIndex(dim=1536, nlist=64, metric="mips")
    ivf.add(vectors_fp32, n_threads=8)
    ids_i, scores_i = ivf.search_batch(queries_fp32, top_k=10, nprobe=32, n_threads=8)
    assert ids_i.shape == (8, 10) and scores_i.shape == (8, 10)
    assert np.all(ids_i[:, 0] == np.arange(8)), f"Quickstart IVF top-1 mismatch: {ids_i[:, 0]}"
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
    assert 333 in ids_1b[:5], f"APL search_1bit missed target 333: {ids_1b[:5]}"
    assert int(ids_ca[0]) == 333, f"APL search_cascade missed top-1 333: {ids_ca[:5]}"
    assert np.all(np.isfinite(sc_1b)) and np.all(np.isfinite(sc_ca))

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
            assert int(ids_e[0]) == 123, f"{cls.__name__} scale={scale} missed 123: {ids_e}"
            rel_err = abs(float(sc_e[0]) - expected_ip) / (abs(expected_ip) + 1e-30)
            assert np.isfinite(sc_e[0]) and rel_err < 0.20, f"{cls.__name__} scale={scale} bad score {sc_e[0]} vs {expected_ip}"
            with tempfile.TemporaryDirectory() as td:
                ix.save(td)
                ix2 = cls.load(td)
                ids_e2, sc_e2 = ix2.search(q_ext, **search_kw)
                assert np.array_equal(ids_e, ids_e2) and np.allclose(sc_e, sc_e2, rtol=1e-4), f"{cls.__name__} scale={scale} save/load mismatch"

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
        assert raised, f"SphericalIndex.{meth} silently accepted multi-query batch!"

    ivf_s = SphericalIVFIndex(dim=384, nlist=32)
    ivf_s.add(db_cone[:20])  # n_train (20) < nlist (32) -> nlist clamped to 20!
    assert ivf_s.nlist == 20, f"IVF failed to sync clamped nlist: {ivf_s.nlist}"
    hnsw_s = SphericalHNSWIndex(dim=384, M=8, ef_construction=32)
    hnsw_s.add(db_cone[:20])
    for obj in (ivf_s, hnsw_s):
        raised = False
        try:
            obj.search(batch_q, top_k=5)
        except ValueError:
            raised = True
        assert raised, f"{type(obj).__name__}.search silently accepted multi-query batch!"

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
            assert len(ids_d) == len(deg_db) and np.all(np.isfinite(sc_d))
            assert np.all((ids_d >= 0) & (ids_d < len(deg_db)))

    for cls, kwargs in [
        (SphericalIndex, dict(dim=384)),
        (SphericalIVFIndex, dict(dim=384, nlist=8)),
        (SphericalHNSWIndex, dict(dim=384, M=8)),
    ]:
        ix_empty = cls(**kwargs)
        with tempfile.TemporaryDirectory() as td:
            ix_empty.save(td)
            ix_rel = cls.load(td)
            assert ix_rel.ntotal == 0
            ei, es = ix_rel.search(db_cone[0], top_k=5)
            assert len(ei) == 0 and len(es) == 0

    # 5. 1-by-1 streaming (50 x 1) + HNSW chunk-size bitwise invariance (1x200 vs 4x50, use_apl=False)
    h_one = SphericalHNSWIndex(dim=384, M=8, ef_construction=40, use_apl=False, seed=1337)
    h_one.add(db_cone[:200], n_threads=1)
    h_chunk = SphericalHNSWIndex(dim=384, M=8, ef_construction=40, use_apl=False, seed=1337)
    for start in range(0, 200, 50):
        h_chunk.add(db_cone[start : start + 50], n_threads=1)
    ids_o, sc_o = h_one.search(db_cone[111], top_k=5, ef_search=40)
    ids_c, sc_c = h_chunk.search(db_cone[111], top_k=5, ef_search=40)
    assert np.array_equal(ids_o, ids_c) and np.allclose(sc_o, sc_c), "HNSW 1x200 vs 4x50 streaming drift!"

    # Also check APL streaming (frozen mu_pole from first chunk) preserves top-1 accuracy
    h_apl_st = SphericalHNSWIndex(dim=384, M=8, ef_construction=40, use_apl=True, seed=1337)
    for start in range(0, 200, 50):
        h_apl_st.add(db_cone[start : start + 50], n_threads=4)
    ids_as, _ = h_apl_st.search(db_cone[111], top_k=5, ef_search=40)
    assert int(ids_as[0]) == 111, f"HNSW APL streaming missed 111: {ids_as}"

    h_1by1 = SphericalHNSWIndex(dim=384, M=8, ef_construction=32, seed=7)
    for i in range(50):
        h_1by1.add(db_cone[i : i + 1], n_threads=1)
    assert h_1by1.ntotal == 50
    ids_1b1, _ = h_1by1.search(db_cone[37], top_k=5, ef_search=32)
    assert int(ids_1b1[0]) == 37

    # 6. Heavy-tailed 2-block 1408d (1344 + 64) recall check (spike inside small 64d block)
    db_1408 = rng.standard_normal((800, 1408)).astype(np.float32)
    db_1408[:, 1360] += rng.standard_normal(800).astype(np.float32) * 8.0
    db_1408 /= np.linalg.norm(db_1408, axis=1, keepdims=True)
    ix_1408 = SphericalIndex(dim=1408, metric="cosine")
    ix_1408.add(db_1408)
    ids_14, _ = ix_1408.search(db_1408[512], top_k=5, n_threads=4)
    assert int(ids_14[0]) == 512, f"2-block heavy-tailed 1408d failed: {ids_14}"

    print("[PASS] Adversarial boundaries (APL 1b/cascade, extreme MIPS 1e-5..1e6, batch guard, degenerate sets, 1x1 streaming, 2-block 1408d)")


if __name__ == "__main__":
    print(f"Running DOT Spherical VecDB smoke & audit suite | backend={get_backend()}")
    test_paley_orthogonality_and_all_256_dims()
    test_cosine_cascade_apl_streaming_save_load()
    test_mips_and_edge_cases()
    test_readme_quickstart()
    test_adversarial_boundaries_and_regressions()
    print("ALL TESTS PASSED.")
