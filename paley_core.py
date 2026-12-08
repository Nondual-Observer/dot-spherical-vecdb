#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
paley_core.py
================================================================================
Non-Power-of-Two Self-Inverse Paley Type-II Orthogonal Transform &
Zero-Training Spherical Vector Codec (4-bit / 3-bit / 2-bit / 1-bit).

License: Non-Commercial Research License (see LICENSE).
No patent license is granted for commercial use.
================================================================================
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Tuple

import numpy as np

# ------------------------------------------------------------------------------
# 1. Exact Optimal Spherical / Gaussian Lloyd-Max Codebooks (0-training!)
#    For unit-norm vector x in R^D after orthogonal Paley-II rotation y = Q_D x,
#    each coordinate y_j ~ N(0, 1/D). Rescaling z = sqrt(D) * y gives z_j ~ N(0,1).
# ------------------------------------------------------------------------------

# Canonical 16-level Cuckoo S63 spherical codebook (max-normalized to [-1, 1])
S63_POS = np.array(
    [0.04814, 0.14543, 0.24589, 0.35224, 0.46844, 0.60124, 0.76462, 1.00000],
    dtype=np.float32,
)
S63_LUT = np.concatenate([-S63_POS[::-1], S63_POS]).astype(np.float32)

# Exact Gaussian N(0,1) Lloyd-Max centroids (symmetric, unit-variance optimal)
LLOYD_MAX_4BIT_POS = np.array(
    [0.12840, 0.38805, 0.65676, 0.94234, 1.25623, 1.61805, 2.06902, 2.73259],
    dtype=np.float32,
)
LLOYD_MAX_4BIT = np.concatenate([-LLOYD_MAX_4BIT_POS[::-1], LLOYD_MAX_4BIT_POS]).astype(np.float32)

LLOYD_MAX_3BIT_POS = np.array(
    [0.24509, 0.75601, 1.34391, 2.15195],
    dtype=np.float32,
)
LLOYD_MAX_3BIT = np.concatenate([-LLOYD_MAX_3BIT_POS[::-1], LLOYD_MAX_3BIT_POS]).astype(np.float32)

LLOYD_MAX_2BIT_POS = np.array(
    [0.45278, 1.51042],
    dtype=np.float32,
)
LLOYD_MAX_2BIT = np.concatenate([-LLOYD_MAX_2BIT_POS[::-1], LLOYD_MAX_2BIT_POS]).astype(np.float32)


# ------------------------------------------------------------------------------
# 2. Exact Symmetric Self-Inverse Paley Type-II Core Matrices H_m (m = 2(q+1))
#    H_m in {-1, +1}^{m x m}, H_m^T == H_m, H_m @ H_m == m * I_m.
#    Covers ALL major embedding dims with ZERO padding:
#      768  = 12 * 64   (q=5)
#      1536 = 12 * 128  (q=5)
#      2560 = 20 * 128  (q=9, GF(3^2))
#      3072 = 12 * 256  (q=5)
#      5120 = 20 * 256  (q=9, GF(3^2))
# ------------------------------------------------------------------------------

def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for d in range(2, int(math.isqrt(n)) + 1):
        if n % d == 0:
            return False
    return True


def _gf9_jacobsthal() -> np.ndarray:
    """
    Build exact symmetric 9x9 Jacobsthal matrix Q over GF(9) = F_3[x]/(x^2 + 1).
    Elements: a + b*x with a, b in {0, 1, 2}. Non-zero squares in GF(9):
    (a + b*x)^2 = (a^2 - b^2) + (2ab)*x mod 3.
    """
    elems = [(a, b) for a in range(3) for b in range(3)]
    idx = {e: i for i, e in enumerate(elems)}
    squares = set()
    for a, b in elems:
        if a == 0 and b == 0:
            continue
        sq = ((a * a - b * b) % 3, (2 * a * b) % 3)
        squares.add(sq)
    assert len(squares) == 4, f"Expected 4 non-zero squares in GF(9), got {len(squares)}"
    Q = np.zeros((9, 9), dtype=np.int32)
    for i, (a1, b1) in enumerate(elems):
        for j, (a2, b2) in enumerate(elems):
            if i == j:
                continue
            diff = ((a1 - a2) % 3, (b1 - b2) % 3)
            Q[i, j] = 1 if diff in squares else -1
    assert np.array_equal(Q, Q.T), "GF(9) Jacobsthal must be symmetric (q=9 == 1 mod 4)"
    assert np.array_equal(Q @ Q, 9 * np.eye(9, dtype=np.int32) - np.ones((9, 9), dtype=np.int32))
    return Q


@lru_cache(maxsize=32)
def build_paley2_matrix(m: int) -> np.ndarray:
    """
    Build exact symmetric self-inverse Paley Type-II Hadamard matrix H_m of order m = 2(q+1)
    where q = m//2 - 1 is an odd prime power with q == 1 (mod 4).
    Also supports m = 1 (pure power-of-two Hadamard).
    Returns float32 matrix normalized by 1/sqrt(m), so H @ H = I and H == H.T.
    """
    if m == 1:
        return np.array([[1.0]], dtype=np.float32)
    if m % 4 != 0:
        raise ValueError(f"Paley-II core order m={m} must be divisible by 4")
    q = m // 2 - 1
    if q % 4 != 1:
        raise ValueError(f"Paley-II requires q = m/2 - 1 == 1 (mod 4); got q={q} for m={m}")

    if q == 9:
        Q = _gf9_jacobsthal()
    elif _is_prime(q):
        squares = {(x * x) % q for x in range(1, q)}
        Q = np.zeros((q, q), dtype=np.int32)
        for i in range(q):
            for j in range(q):
                if i != j:
                    Q[i, j] = 1 if ((i - j) % q) in squares else -1
    else:
        raise ValueError(f"Prime power q={q} not yet implemented")

    # Conference matrix C of order q+1 (symmetric since q == 1 mod 4)
    n = q + 1
    C = np.zeros((n, n), dtype=np.int32)
    C[0, 1:] = 1
    C[1:, 0] = 1
    C[1:, 1:] = Q
    assert np.array_equal(C, C.T)
    assert np.array_equal(C @ C, q * np.eye(n, dtype=np.int32))

    # Paley Type-II doubling: replace 0 -> [[1, -1], [-1, -1]], +1 -> [[1, 1], [1, -1]], -1 -> [[-1, -1], [-1, 1]]
    # Notice ALL three 2x2 blocks are symmetric, so H_m is strictly SYMMETRIC and SELF-INVERSE!
    B0 = np.array([[1, -1], [-1, -1]], dtype=np.int32)
    Bp = np.array([[1, 1], [1, -1]], dtype=np.int32)
    Bm = -Bp

    H = np.empty((m, m), dtype=np.int32)
    for i in range(n):
        for j in range(n):
            v = C[i, j]
            blk = B0 if v == 0 else (Bp if v == 1 else Bm)
            H[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = blk

    assert np.array_equal(H, H.T), f"H_{m} not symmetric!"
    assert np.array_equal(H @ H, m * np.eye(m, dtype=np.int32)), f"H_{m} not self-inverse Hadamard!"
    return (H.astype(np.float32) / math.sqrt(m))


@lru_cache(maxsize=32)
def build_sylvester_matrix(p: int) -> np.ndarray:
    """Normalized Sylvester Hadamard matrix H_p (p = 2^k), symmetric & self-inverse."""
    if p < 1 or (p & (p - 1)) != 0:
        raise ValueError(f"p={p} must be a power of 2")
    H = np.array([[1.0]], dtype=np.float32)
    cur = 1
    while cur < p:
        H = np.block([[H, H], [H, -H]])
        cur *= 2
    return (H / math.sqrt(p)).astype(np.float32)


def factorize_paley2(dim: int) -> Tuple[int, int]:
    """
    Factorize dim = m * 2^k with ZERO padding, choosing the smallest valid Paley-II core m
    (m in {1, 12, 20, 28, 36, 52, 60, ...}) so that 2^k is maximized.
    Examples:
      768  -> (12, 64)
      1536 -> (12, 128)
      2560 -> (20, 128)
      3072 -> (12, 256)
      5120 -> (20, 256)
      1024 -> (1, 1024)
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    # Pure power of 2
    if (dim & (dim - 1)) == 0:
        return (1, dim)
    # Try supported Paley-II cores m = 2(q+1), q == 1 mod 4
    for m in (12, 20, 28, 36, 52, 60, 76, 84, 108, 124):
        if dim % m == 0:
            p = dim // m
            if p >= 1 and (p & (p - 1)) == 0:
                return (m, p)
    raise ValueError(
        f"Dimension {dim} does not factor cleanly into m * 2^k for supported Paley-II cores."
    )


def get_sign_flip(dim: int, seed: int = 20261204) -> np.ndarray:
    """Deterministic Rademacher sign vector s in {-1, +1}^dim for randomized Paley-II."""
    rng = np.random.default_rng(seed + dim)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=dim)


def paley2_transform(X: np.ndarray, use_sign_flip: bool = False, seed: int = 20261204) -> np.ndarray:
    """
    Apply exact orthogonal non-power-of-two Paley-II transform Q_D to X of shape (..., D).
    Complexity: O(N * D * (m + P)) via Kronecker reshape (or O(N * D * log D) with FWHT).
    Zero padding! Preserves Euclidean norms and inner products <Q q, Q x> == <q, x>.
    """
    orig_shape = X.shape
    D = orig_shape[-1]
    m, p = factorize_paley2(D)
    X2 = np.ascontiguousarray(X, dtype=np.float32).reshape(-1, D)
    if use_sign_flip:
        s = get_sign_flip(D, seed=seed)
        X2 = X2 * s
    if m == 1:
        Hp = build_sylvester_matrix(p)
        Y = X2 @ Hp
    else:
        Hm = build_paley2_matrix(m)
        Hp = build_sylvester_matrix(p)
        # X2: (N, m, p) -> apply Hp on last axis, then Hm on axis 1
        Y = X2.reshape(-1, m, p)
        Y = Y @ Hp
        Y = np.einsum("ij,njk->nik", Hm, Y, optimize=True).reshape(-1, D)
    return Y.reshape(orig_shape)


def paley2_inverse(Y: np.ndarray, use_sign_flip: bool = False, seed: int = 20261204) -> np.ndarray:
    """
    Exact inverse transform Q_D^T.
    For pure Paley-II (use_sign_flip=False), Q_D is STRICTLY SELF-INVERSE (Q_D^2 = I)!
    For sign-flipped Q_D = P_D @ diag(s), inverse is diag(s) @ P_D.
    """
    Z = paley2_transform(Y, use_sign_flip=False)
    if use_sign_flip:
        s = get_sign_flip(Y.shape[-1], seed=seed)
        Z = Z * s
    return Z


# ------------------------------------------------------------------------------
# 3. Spherical Quantizers (4-bit, 3-bit, 2-bit, 1-bit), ZERO TRAINING
# ------------------------------------------------------------------------------

def _normalize_rows(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    X = np.ascontiguousarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    safe = np.maximum(norms, 1e-12)
    return X / safe, norms.squeeze(-1)


def encode_spherical_lloyd(
    X: np.ndarray,
    bits: int = 4,
    use_sign_flip: bool = True,
    seed: int = 20261204,
) -> dict:
    """
    Zero-training Spherical Paley-II Codec with 1 FP16 norm/scale per vector.
    For unit-normalized vector x -> y = Q_D x, coordinates have std = 1/sqrt(D).
    We quantize z = sqrt(D) * y onto the exact Gaussian Lloyd-Max codebook,
    and store the optimal least-squares rescaling factor alpha = <y, c> / ||c||^2
    in FP16 (only 2 bytes per vector!), making reconstruction unbiased & optimal!
    """
    lut = {4: LLOYD_MAX_4BIT, 3: LLOYD_MAX_3BIT, 2: LLOYD_MAX_2BIT}[bits]
    mids = 0.5 * (lut[:-1] + lut[1:])

    Xn, norms = _normalize_rows(X)
    D = Xn.shape[-1]
    Y = paley2_transform(Xn, use_sign_flip=use_sign_flip, seed=seed)  # ||Y_i||_2 == 1
    Z = Y * math.sqrt(D)  # coords ~ N(0, 1)

    codes = np.searchsorted(mids, Z).astype(np.uint8)
    C = lut[codes]  # reconstructed unscaled codes in rotated domain
    # Optimal per-vector least-squares scale so alpha * C is exact projection of Y onto C
    c_dot_y = np.sum(C * Y, axis=-1)
    c_norm2 = np.maximum(np.sum(C * C, axis=-1), 1e-12)
    alpha = (c_dot_y / c_norm2).astype(np.float16)

    return {
        "codes": codes,
        "alpha": alpha,
        "norms": norms.astype(np.float16),
        "lut": lut,
        "bits": bits,
        "dim": D,
        "use_sign_flip": use_sign_flip,
        "seed": seed,
    }


def decode_spherical_lloyd_rotated(enc: dict) -> np.ndarray:
    """Reconstruct vectors in the rotated domain (used to verify Zero-Unpack exactness)."""
    C = enc["lut"][enc["codes"]]
    return C * enc["alpha"].astype(np.float32)[:, None]


def encode_spherical_s63_sg64(
    X: np.ndarray,
    group_size: int = 64,
    use_sign_flip: bool = True,
    seed: int = 20261204,
) -> dict:
    """
    Exact Cuckoo v2 S63 4-bit codec with per-block (sg=64) FP16 scale (4.25 bits/dim).
    """
    Xn, norms = _normalize_rows(X)
    N, D = Xn.shape
    assert D % group_size == 0
    Y = paley2_transform(Xn, use_sign_flip=use_sign_flip, seed=seed)
    Yg = Y.reshape(N, D // group_size, group_size)
    sc = np.max(np.abs(Yg), axis=-1, keepdims=True)
    sc_safe = np.maximum(sc, 1e-8)
    Yn = Yg / sc_safe
    mids = 0.5 * (S63_LUT[:-1] + S63_LUT[1:])
    codes = np.searchsorted(mids, Yn).astype(np.uint8).reshape(N, D)
    return {
        "codes": codes,
        "scales": sc.squeeze(-1).astype(np.float16),
        "norms": norms.astype(np.float16),
        "lut": S63_LUT,
        "group_size": group_size,
        "bits": 4,
        "dim": D,
        "use_sign_flip": use_sign_flip,
        "seed": seed,
    }


def encode_spherical_1bit_rabitq(
    X: np.ndarray,
    use_sign_flip: bool = True,
    seed: int = 20261204,
) -> dict:
    """
    1-bit Spherical Paley-II (RaBitQ-style exact cosine estimator, ZERO padding!).
    Stores 1 bit/dim (sign of y_j) + 1 FP16 optimal projection factor <y, s>/D per vector.
    Compression: ~31x vs FP32!
    """
    Xn, norms = _normalize_rows(X)
    N, D = Xn.shape
    Y = paley2_transform(Xn, use_sign_flip=use_sign_flip, seed=seed)
    bits = (Y >= 0.0)
    S = np.where(bits, 1.0, -1.0).astype(np.float32)
    # Exact projection of unit vector Y onto {-1,+1}^D vector S:
    # <Y, S> / ||S||^2 = <Y, S> / D, so reconstructed vector is (alpha * S)
    alpha = (np.sum(Y * S, axis=-1) / D).astype(np.float16)
    packed = np.packbits(bits, axis=-1)
    return {
        "packed": packed,
        "alpha": alpha,
        "norms": norms.astype(np.float16),
        "bits": 1,
        "dim": D,
        "use_sign_flip": use_sign_flip,
        "seed": seed,
    }


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    print("=== PALEY-II SELF-INVERSE ORTHOGONALITY & INNER PRODUCT TEST ===")
    for D in (768, 1024, 1536, 2560, 3072, 5120):
        m, p = factorize_paley2(D)
        X = rng.standard_normal((32, D)).astype(np.float32)
        Q = rng.standard_normal((8, D)).astype(np.float32)
        # Pure self-inverse test: Q_D(Q_D(X)) == X
        Y = paley2_transform(X, use_sign_flip=False)
        X_rec = paley2_transform(Y, use_sign_flip=False)  # SAME function!
        err_inv = float(np.max(np.abs(X - X_rec)))
        # Inner product invariance: <Q_D q, Q_D x> == <q, x>
        Yq = paley2_transform(Q, use_sign_flip=True)
        Yx = paley2_transform(X, use_sign_flip=True)
        err_ip = float(np.max(np.abs((Q @ X.T) - (Yq @ Yx.T))))
        pad_std = (1 << (D - 1).bit_length()) - D
        print(
            f"  D={D:4d} = H_{m:<2d} x H_{p:<4d} | pad=0 (vs std FWHT +{100*pad_std/D:4.1f}%) "
            f"| max|Q^2 X - X|={err_inv:.2e} | max|<Qq,Qx>-<q,x>|={err_ip:.2e}"
        )
        assert err_inv < 1e-4, f"Self-inverse failed for D={D}: {err_inv}"
        assert err_ip < 1e-3, f"Inner product failed for D={D}: {err_ip}"
    print("ALL PALEY-II MATHEMATICAL INVARIANTS PASSED 100%!")


if __name__ == "__main__":
    run_self_test()
