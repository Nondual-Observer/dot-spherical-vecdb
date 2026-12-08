#!/usr/bin/env python3
import ctypes
import sys
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paley_core import factorize_paley2, paley2_transform
from spherical_index import SphericalIndex, _load_neon_lib


def get_backend() -> str:
    lib = _load_neon_lib()
    lib.sph_vecdb_backend_name.restype = ctypes.c_char_p
    return lib.sph_vecdb_backend_name().decode("utf-8")


def test_paley_orthogonality():
    rng = np.random.default_rng(42)
    for dim in (768, 1536, 2560, 3072, 5120):
        m, p2 = factorize_paley2(dim)
        assert m * p2 == dim, f"Bad factorization for {dim}: {(m, p2)}"
        x = rng.standard_normal((8, dim)).astype(np.float32)
        y = paley2_transform(x)
        x_rec = paley2_transform(y)
        err = float(np.max(np.abs(x - x_rec)))
        assert err < 1e-4, f"Self-inverse failed for dim={dim}: err={err}"
        ip_raw = x @ x.T
        ip_rot = y @ y.T
        assert float(np.max(np.abs(ip_raw - ip_rot))) < 1e-2, f"Inner product mismatch for {dim}"
    print("[PASS] Paley-II self-inverse & inner-product preservation (768, 1536, 2560, 3072, 5120)")


def test_cosine_cascade_streaming_save_load():
    rng = np.random.default_rng(7)
    n_db, dim = 2000, 1536
    db = rng.standard_normal((n_db, dim)).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    q = db[777].copy() + 0.01 * rng.standard_normal(dim).astype(np.float32)
    q /= np.linalg.norm(q)

    # One-shot build
    idx1 = SphericalIndex(dim=dim, metric="cosine", build_1bit=True)
    idx1.add(db)
    ids1, sc1 = idx1.search(q, top_k=5, n_threads=4)
    assert int(ids1[0]) == 777, f"Expected top-1=777, got {ids1[0]}"

    # 1-bit -> 4-bit cascade
    idc, scc = idx1.search_cascade(q, shortlist_m=200, top_k=5, n_threads=4)
    assert int(idc[0]) == 777, f"Cascade expected top-1=777, got {idc[0]}"

    # Streaming incremental add must be bitwise identical to one-shot!
    idx_s = SphericalIndex(dim=dim, metric="cosine", build_1bit=True)
    idx_s.add(db[:1000])
    idx_s.add(db[1000:])
    ids_s, sc_s = idx_s.search(q, top_k=5, n_threads=4)
    assert np.array_equal(idx1.packed4, idx_s.packed4), "Streaming packed4 drift!"
    assert np.array_equal(idx1.alpha4, idx_s.alpha4), "Streaming alpha4 drift!"
    assert np.array_equal(ids1, ids_s), "Streaming search mismatch!"

    # Batch search
    Q = np.stack([q, db[42]])
    idb, _ = idx1.search_batch(Q, top_k=5, n_threads=2)
    assert int(idb[0, 0]) == 777 and int(idb[1, 0]) == 42, f"Batch search failed: {idb[:, 0]}"

    # Save / Load persistence
    with tempfile.TemporaryDirectory() as td:
        idx1.save(td)
        idx2 = SphericalIndex.load(td)
        ids2, sc2 = idx2.search(q, top_k=5, n_threads=4)
        assert np.array_equal(ids1, ids2) and np.allclose(sc1, sc2), "Save/load mismatch!"
    print(f"[PASS] Cosine + 1b->4b cascade + bitwise streaming + batch + save/load (backend={get_backend()}, top1_score={sc1[0]:.4f})")


def test_mips_zero_overhead():
    rng = np.random.default_rng(99)
    n_db, dim = 1500, 768
    db = rng.standard_normal((n_db, dim)).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    db *= rng.uniform(0.25, 4.0, size=(n_db, 1)).astype(np.float32)
    # Force vector 500 to have huge norm aligned with query
    q = rng.standard_normal(dim).astype(np.float32)
    q /= np.linalg.norm(q)
    db[500] = q * 8.0

    idx = SphericalIndex(dim=dim, metric="mips")
    idx.add(db)
    assert idx.ram_bytes_4bit == n_db * (dim // 2 + 2), "MIPS must use 0 extra bytes!"
    ids, sc = idx.search(q, top_k=5, n_threads=4)
    assert int(ids[0]) == 500 and sc[0] > 6.5, f"MIPS failed: top1={ids[0]}, sc={sc[0]}"
    print(f"[PASS] Zero-overhead MIPS (dim=768, exact RAM={idx.ram_bytes_4bit} B, top1=500, score={sc[0]:.3f})")


if __name__ == "__main__":
    print(f"Running DOT Spherical VecDB smoke suite | backend={get_backend()}")
    test_paley_orthogonality()
    test_cosine_cascade_streaming_save_load()
    test_mips_zero_overhead()
    print("ALL TESTS PASSED.")
