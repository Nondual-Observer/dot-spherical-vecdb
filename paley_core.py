#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
paley_core.py
================================================================================
Non-Power-of-Two Self-Inverse Paley Type-II Orthogonal Transform &
Zero-Training Spherical Vector Codec (4-bit / 3-bit / 2-bit / 1-bit / E8-240).

Covers 100% (256/256) of embedding dimensions divisible by 32 up to 8192 with
ZERO padding via single-block Paley Type-II (including GF(9) m=20 and GF(25) m=52)
and 2-block direct sums coupled by a 2-stage orthogonal seam butterfly.

License: Non-Commercial Research License (see LICENSE).
No patent license is granted for commercial use.
================================================================================
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import List, Optional, Tuple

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

# Exact runtime Int8 SIMD register LUT used by C++ zero-unpack kernels (`kLloyd4LutI8 / 46.0`)
LLOYD_4BIT_I8 = np.array(
    [-126, -95, -74, -58, -43, -30, -18, -6, 6, 18, 30, 43, 58, 74, 95, 126],
    dtype=np.int8,
)
LLOYD_4BIT_I8_F32 = (LLOYD_4BIT_I8.astype(np.float32) / 46.0).astype(np.float32)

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
#      384  = 12 * 32   (q=5)
#      768  = 12 * 64   (q=5)
#      1024 = 1  * 1024 (dyadic)
#      1280 = 20 * 64   (q=9, GF(3^2))
#      1408 = 1344 + 64 (H_84 x H_16 + H_1 x H_64, 2-stage orthogonal seam)
#      1536 = 12 * 128  (q=5)
#      1664 = 52 * 32   (q=25, GF(5^2))
#      2560 = 20 * 128  (q=9, GF(3^2))
#      3072 = 12 * 256  (q=5)
#      3584 = 28 * 128  (q=13)
#      4096 = 1  * 4096 (dyadic)
#      5120 = 20 * 256  (q=9, GF(3^2))
# ------------------------------------------------------------------------------

SUPPORTED_PALEY_M = (1, 12, 20, 28, 36, 52, 60, 76, 84, 108, 124, 148, 204, 220, 228)


def _is_odd_prime(n: int) -> bool:
    if n < 3 or (n % 2 == 0):
        return False
    for d in range(3, int(math.isqrt(n)) + 1, 2):
        if n % d == 0:
            return False
    return True


def _gf9_jacobsthal() -> np.ndarray:
    """
    Build exact symmetric 9x9 Jacobsthal matrix Q over GF(9) = F_3[x]/(x^2 + 1).
    Non-zero squares in GF(9): (a + b*x)^2 = (a^2 - b^2) + (2ab)*x mod 3.
    """
    elems = [(a, b) for a in range(3) for b in range(3)]
    squares = {
        ((a * a - b * b) % 3, (2 * a * b) % 3)
        for a, b in elems
        if not (a == 0 and b == 0)
    }
    if len(squares) != 4:
        raise RuntimeError(f"GF(9) expected 4 non-zero squares, got {len(squares)}")
    Q = np.zeros((9, 9), dtype=np.int32)
    for i, (a1, b1) in enumerate(elems):
        for j, (a2, b2) in enumerate(elems):
            if i != j:
                Q[i, j] = 1 if (((a1 - a2) % 3, (b1 - b2) % 3) in squares) else -1
    if not np.array_equal(Q, Q.T):
        raise RuntimeError("GF(9) Jacobsthal matrix Q is not symmetric")
    if not np.array_equal(Q @ Q, 9 * np.eye(9, dtype=np.int32) - np.ones((9, 9), dtype=np.int32)):
        raise RuntimeError("GF(9) Jacobsthal matrix Q failed Q^2 = 9I - J")
    return Q


def _gf25_jacobsthal() -> np.ndarray:
    """
    Build exact symmetric 25x25 Jacobsthal matrix Q over GF(25) = F_5[x]/(x^2 - 2)
    (2 is a quadratic non-residue mod 5).
    Non-zero squares in GF(25): (a + b*x)^2 = (a^2 + 2*b^2) + (2*a*b)*x mod 5.
    """
    elems = [(a, b) for a in range(5) for b in range(5)]
    squares = {
        ((a * a + 2 * b * b) % 5, (2 * a * b) % 5)
        for a, b in elems
        if not (a == 0 and b == 0)
    }
    if len(squares) != 12:
        raise RuntimeError(f"GF(25) expected 12 non-zero squares, got {len(squares)}")
    Q = np.zeros((25, 25), dtype=np.int32)
    for i, (a1, b1) in enumerate(elems):
        for j, (a2, b2) in enumerate(elems):
            if i != j:
                Q[i, j] = 1 if (((a1 - a2) % 5, (b1 - b2) % 5) in squares) else -1
    if not np.array_equal(Q, Q.T):
        raise RuntimeError("GF(25) Jacobsthal matrix Q is not symmetric")
    if not np.array_equal(Q @ Q, 25 * np.eye(25, dtype=np.int32) - np.ones((25, 25), dtype=np.int32)):
        raise RuntimeError("GF(25) Jacobsthal matrix Q failed Q^2 = 25I - J")
    return Q


@lru_cache(maxsize=64)
def build_paley2_matrix(m: int) -> np.ndarray:
    """
    Build exact symmetric self-inverse Paley Type-II Hadamard matrix H_m of order m = 2(q+1)
    where q = m//2 - 1 is an odd prime power with q == 1 (mod 4).
    Also supports m = 1 (pure power-of-two Hadamard).
    Returns float32 matrix normalized by 1/sqrt(m), so H @ H = I and H == H.T.
    """
    if m == 1:
        return np.array([[1.0]], dtype=np.float32)
    if m <= 0 or m % 4 != 0:
        raise ValueError(f"Paley-II core order m={m} must be a positive multiple of 4")
    q = m // 2 - 1
    if q % 4 != 1:
        raise ValueError(f"Paley-II requires q = m/2 - 1 == 1 (mod 4); got q={q} for m={m}")

    if q == 9:
        Q = _gf9_jacobsthal()
    elif q == 25:
        Q = _gf25_jacobsthal()
    elif _is_odd_prime(q):
        squares = {(x * x) % q for x in range(1, q)}
        Q = np.zeros((q, q), dtype=np.int32)
        for i in range(q):
            for j in range(q):
                if i != j:
                    Q[i, j] = 1 if ((i - j) % q) in squares else -1
    else:
        raise ValueError(f"Prime power q={q} not supported")

    n = q + 1
    C = np.zeros((n, n), dtype=np.int32)
    C[0, 1:] = 1
    C[1:, 0] = 1
    C[1:, 1:] = Q
    if not np.array_equal(C, C.T):
        raise RuntimeError(f"Paley conference matrix C_{n} is not symmetric")
    if not np.array_equal(C @ C, q * np.eye(n, dtype=np.int32)):
        raise RuntimeError(f"Paley conference matrix C_{n} failed C^2 = qI")

    B0 = np.array([[1, -1], [-1, -1]], dtype=np.int32)
    Bp = np.array([[1, 1], [1, -1]], dtype=np.int32)
    Bm = -Bp

    H = np.empty((m, m), dtype=np.int32)
    for i in range(n):
        for j in range(n):
            v = C[i, j]
            H[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = B0 if v == 0 else (Bp if v == 1 else Bm)

    if not np.array_equal(H, H.T):
        raise RuntimeError(f"H_{m} not symmetric!")
    if not np.array_equal(H @ H, m * np.eye(m, dtype=np.int32)):
        raise RuntimeError(f"H_{m} not self-inverse Hadamard!")
    out = (H.astype(np.float32) / math.sqrt(m)).astype(np.float32)
    out.setflags(write=False)
    return out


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
    out = (H / math.sqrt(p)).astype(np.float32)
    out.setflags(write=False)
    return out


def _fwht_last_axis_inplace(X: np.ndarray) -> None:
    """Fast O(p log p) vectorized Radix-4/2 FWHT along the last axis (normalized by 1/sqrt(p))."""
    p = X.shape[-1]
    if p <= 1:
        return
    if (p & (p - 1)) != 0:
        raise ValueError(f"FWHT axis length p={p} must be a power of 2")
    flat = X.reshape(-1, p)
    h = 1
    while (h << 2) <= p:
        step = h << 2
        V = flat.reshape(-1, p // step, 4, h)
        x0 = V[:, :, 0, :].copy()
        x1 = V[:, :, 1, :].copy()
        x2 = V[:, :, 2, :].copy()
        x3 = V[:, :, 3, :].copy()
        t0 = x0 + x1
        t1 = x0 - x1
        t2 = x2 + x3
        t3 = x2 - x3
        V[:, :, 0, :] = t0 + t2
        V[:, :, 1, :] = t1 + t3
        V[:, :, 2, :] = t0 - t2
        V[:, :, 3, :] = t1 - t3
        h = step
    if h < p:
        V = flat.reshape(-1, 2, h)
        x0 = V[:, 0, :].copy()
        x1 = V[:, 1, :].copy()
        V[:, 0, :] = x0 + x1
        V[:, 1, :] = x0 - x1
    flat *= np.float32(1.0 / math.sqrt(p))


def _valid_single_paley(dim: int, require_mult32: bool = False) -> Tuple[int, int] | None:
    if dim <= 0 or (require_mult32 and dim % 32 != 0):
        return None
    if (dim & (dim - 1)) == 0:
        return (1, dim)
    for m in SUPPORTED_PALEY_M:
        if m == 1:
            continue
        if dim % m == 0:
            p = dim // m
            if p >= 1 and (p & (p - 1)) == 0:
                if not require_mult32 or ((m * p) % 32 == 0 and p >= 8):
                    return (m, p)
    return None


def factorize_paley2(dim: int) -> Tuple[int, int]:
    """
    Factorize single-block dim = m * 2^k with ZERO padding, choosing the smallest valid
    Paley-II core m so that 2^k is maximized. For 2-block composite dims (e.g. 1408),
    returns (0, dim) and `decompose_paley2(dim)` provides the exact 2-block plan.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    s = _valid_single_paley(dim, require_mult32=False)
    if s is not None:
        return s
    if dim % 32 == 0:
        # Verify 2-block decomposition exists
        _ = decompose_paley2(dim)
        return (0, dim)
    raise ValueError(
        f"Dimension {dim} does not factor cleanly into m * 2^k or 2-block Paley-II multiple of 32."
    )


@lru_cache(maxsize=256)
def decompose_paley2(dim: int) -> Tuple[Tuple[int, int], ...]:
    """
    Universal zero-padding Paley-II plan (1 or at most 2 blocks).
    Covers 100% (256/256) of dimensions divisible by 32 in [32, 8192]!
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    s1 = _valid_single_paley(dim, require_mult32=False)
    if s1 is not None:
        return (s1,)
    if dim % 32 == 0:
        for d1 in range(dim - 32, 31, -32):
            d2 = dim - d1
            if d1 < d2:
                break
            b1 = _valid_single_paley(d1, require_mult32=True)
            b2 = _valid_single_paley(d2, require_mult32=True)
            if b1 is not None and b2 is not None:
                return (b1, b2)
    raise ValueError(f"No 1-block or 2-block Paley-II decomposition for dim={dim}")


_U64_MASK = 0xFFFFFFFFFFFFFFFF


def _splitmix64(x: int) -> int:
    """Stateless 64-bit SplitMix64 mixing function (bit-identical to `dot_sph::splitmix64` in C++)."""
    x = (x + 0x9E3779B97F4A7C15) & _U64_MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return (x ^ (x >> 31)) & _U64_MASK


@lru_cache(maxsize=128)
def get_sign_flip(dim: int, seed: int = 20261204) -> np.ndarray:
    """Cached deterministic SplitMix64 Rademacher sign vector s in {-1, +1}^dim (bit-identical to C++ PaleyPlan)."""
    s = np.empty(dim, dtype=np.float32)
    h = _splitmix64(((int(seed) & 0xFFFFFFFF) + int(dim)) & _U64_MASK)
    for j in range(dim):
        if (j & 63) == 0:
            h = _splitmix64(h)
        s[j] = 1.0 if ((h >> (j & 63)) & 1) else -1.0
    s.setflags(write=False)
    return s


@lru_cache(maxsize=128)
def _get_seam_signs(dim: int, seed: int = 20261204) -> np.ndarray:
    """Cached secondary SplitMix64 sign vector for 2-block seam mixing (bit-identical to C++ PaleyPlan)."""
    s = np.empty(dim, dtype=np.float32)
    h = _splitmix64(((int(seed) & 0xFFFFFFFF) + int(dim) + 7919) & _U64_MASK)
    for j in range(dim):
        if (j & 63) == 0:
            h = _splitmix64(h)
        s[j] = 1.0 if ((h >> (j & 63)) & 1) else -1.0
    s.setflags(write=False)
    return s


def _apply_paley_block_inplace(Y_blk: np.ndarray, m: int, p: int) -> None:
    # Y_blk has shape (N, m * p)
    N = Y_blk.shape[0]
    if p <= 256:
        Hp = build_sylvester_matrix(p)
        V = Y_blk.reshape(N, m, p) @ Hp
    else:
        V = Y_blk.reshape(N, m, p).copy()
        _fwht_last_axis_inplace(V)
    if m > 1:
        Hm = build_paley2_matrix(m)
        # Hm is symmetric (m, m): (Hm @ V_n) for each row n === (V.transpose(0,2,1) @ Hm).transpose(0,2,1)
        V = np.matmul(Hm, V)
    Y_blk[:] = V.reshape(N, m * p)


def _apply_seam_butterfly_inplace(Y: np.ndarray, len1: int, len2: int, seed: Optional[int], inverse: bool) -> None:
    """
    2-stage orthogonal seam butterfly mixing BOTH head and tail of block 1 with block 2.
    When `seed is None`, uses pure symmetric Hadamard butterfly without diagonal seam signs.
    """
    half_mix = min(len1, len2)
    off2 = len1
    inv_s2 = np.float32(1.0 / math.sqrt(2.0))
    s2 = _get_seam_signs(len1 + len2, seed) if seed is not None else None

    if not inverse:
        a = Y[:, :half_mix] * s2[:half_mix] if s2 is not None else Y[:, :half_mix].copy()
        b = Y[:, off2 : off2 + half_mix] * s2[off2 : off2 + half_mix] if s2 is not None else Y[:, off2 : off2 + half_mix].copy()
        Y[:, :half_mix] = (a + b) * inv_s2
        Y[:, off2 : off2 + half_mix] = (a - b) * inv_s2
        if len1 > half_mix:
            ts = len1 - half_mix
            a2 = Y[:, ts:len1].copy()
            b2 = Y[:, off2 : off2 + half_mix].copy()
            Y[:, ts:len1] = (a2 + b2) * inv_s2
            Y[:, off2 : off2 + half_mix] = (a2 - b2) * inv_s2
    else:
        if len1 > half_mix:
            ts = len1 - half_mix
            a2 = Y[:, ts:len1].copy()
            b2 = Y[:, off2 : off2 + half_mix].copy()
            Y[:, ts:len1] = (a2 + b2) * inv_s2
            Y[:, off2 : off2 + half_mix] = (a2 - b2) * inv_s2
        a = Y[:, :half_mix].copy()
        b = Y[:, off2 : off2 + half_mix].copy()
        if s2 is not None:
            Y[:, :half_mix] = ((a + b) * inv_s2) * s2[:half_mix]
            Y[:, off2 : off2 + half_mix] = ((a - b) * inv_s2) * s2[off2 : off2 + half_mix]
        else:
            Y[:, :half_mix] = (a + b) * inv_s2
            Y[:, off2 : off2 + half_mix] = (a - b) * inv_s2


def paley2_transform(X: np.ndarray, use_sign_flip: bool = False, seed: int = 20261204) -> np.ndarray:
    """
    Apply exact orthogonal non-power-of-two Paley-II transform Q_D to X of shape (..., D).
    Zero padding! Preserves Euclidean norms and inner products <Q q, Q x> == <q, x>.
    """
    orig_shape = X.shape
    D = orig_shape[-1]
    blocks = decompose_paley2(D)
    Y = np.array(X, dtype=np.float32, copy=True, order="C").reshape(-1, D)
    if use_sign_flip:
        Y *= get_sign_flip(D, seed=seed)

    off = 0
    for m, p in blocks:
        blen = m * p
        _apply_paley_block_inplace(Y[:, off : off + blen], m, p)
        off += blen

    if len(blocks) == 2:
        len1 = blocks[0][0] * blocks[0][1]
        len2 = blocks[1][0] * blocks[1][1]
        _apply_seam_butterfly_inplace(Y, len1, len2, seed if use_sign_flip else None, inverse=False)

    return Y.reshape(orig_shape)


def paley2_inverse(Y: np.ndarray, use_sign_flip: bool = False, seed: int = 20261204) -> np.ndarray:
    """
    Exact inverse transform Q_D^T (||Q_D^T (Q_D x) - x||_max < 1e-5).
    For single-block pure Paley-II (use_sign_flip=False), Q_D is strictly self-inverse (Q_D^2 = I)!
    """
    orig_shape = Y.shape
    D = orig_shape[-1]
    blocks = decompose_paley2(D)
    Z = np.array(Y, dtype=np.float32, copy=True, order="C").reshape(-1, D)

    if len(blocks) == 2:
        len1 = blocks[0][0] * blocks[0][1]
        len2 = blocks[1][0] * blocks[1][1]
        _apply_seam_butterfly_inplace(Z, len1, len2, seed if use_sign_flip else None, inverse=True)

    off = 0
    for m, p in blocks:
        blen = m * p
        _apply_paley_block_inplace(Z[:, off : off + blen], m, p)
        off += blen

    if use_sign_flip:
        Z *= get_sign_flip(D, seed=seed)
    return Z.reshape(orig_shape)


# ------------------------------------------------------------------------------
# 3. Spherical Quantizers (4-bit, 3-bit, 2-bit, 1-bit, E8-240), ZERO TRAINING
# ------------------------------------------------------------------------------

def _normalize_rows(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    X = np.ascontiguousarray(X, dtype=np.float32)
    if not np.all(np.isfinite(X)):
        raise ValueError("Input vectors contain NaN or Inf")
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
    """
    lut = {4: LLOYD_MAX_4BIT, 3: LLOYD_MAX_3BIT, 2: LLOYD_MAX_2BIT}[bits]
    mids = 0.5 * (lut[:-1] + lut[1:])

    Xn, norms = _normalize_rows(X)
    D = Xn.shape[-1]
    Y = paley2_transform(Xn, use_sign_flip=use_sign_flip, seed=seed)
    Z = Y * math.sqrt(D)

    codes = np.searchsorted(mids, Z).astype(np.uint8)
    C = lut[codes]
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
    """Exact Cuckoo v2 S63 4-bit codec with per-block (sg=64) FP16 scale (4.25 bits/dim)."""
    Xn, norms = _normalize_rows(X)
    N, D = Xn.shape
    if group_size <= 0 or D % group_size != 0:
        raise ValueError(f"Dimension D={D} must be divisible by positive group_size={group_size}")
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
    """
    Xn, norms = _normalize_rows(X)
    N, D = Xn.shape
    Y = paley2_transform(Xn, use_sign_flip=use_sign_flip, seed=seed)
    bits = (Y >= 0.0)
    S = np.where(bits, 1.0, -1.0).astype(np.float32)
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


@lru_cache(maxsize=1)
def build_e8_roots() -> np.ndarray:
    """
    Bridge 09 (Theorem KD.3.2): Exact 240 unit roots of the E_8 lattice on S^7.
    Codes 0..111: D_8 integer roots (+/-1, +/-1, 0^6) / sqrt(2).
    Codes 112..239: Half-integer even-parity roots (+/-1)^8 / sqrt(8).
    """
    roots = np.zeros((240, 8), dtype=np.float32)
    inv_s2 = np.float32(1.0 / math.sqrt(2.0))
    inv_s8 = np.float32(1.0 / math.sqrt(8.0))
    idx = 0
    for i in range(7):
        for j in range(i + 1, 8):
            for sb in range(4):
                roots[idx, i] = inv_s2 if (sb & 2) == 0 else -inv_s2
                roots[idx, j] = inv_s2 if (sb & 1) == 0 else -inv_s2
                idx += 1
    if idx != 112:
        raise RuntimeError(f"Expected 112 D8 integer roots, built {idx}")
    for m in range(128):
        neg_cnt = 0
        for b in range(7):
            is_neg = ((m >> b) & 1) == 1
            neg_cnt += int(is_neg)
            roots[idx, b] = -inv_s8 if is_neg else inv_s8
        roots[idx, 7] = -inv_s8 if (neg_cnt % 2 == 1) else inv_s8
        idx += 1
    if idx != 240:
        raise RuntimeError(f"Expected 240 E8 roots, built {idx}")
    roots.setflags(write=False)
    return roots


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    print("=== PALEY-II SELF-INVERSE ORTHOGONALITY & 256/256 MULTIPLES OF 32 TEST ===")
    all_mult32 = [32 * k for k in range(1, 257)]
    for d in all_mult32:
        plan = decompose_paley2(d)
        if sum(m * p for m, p in plan) != d:
            raise RuntimeError(f"Paley decomposition length mismatch for d={d}: {plan}")
    print(f"  Verified 0% padding decomposition on {len(all_mult32)}/{len(all_mult32)} multiples of 32 (32..8192)!")

    for D in (384, 512, 768, 1024, 1280, 1408, 1536, 1664, 2560, 3072, 3584, 4096, 5120):
        plan = decompose_paley2(D)
        X = rng.standard_normal((16, D)).astype(np.float32)
        Q = rng.standard_normal((6, D)).astype(np.float32)
        Y = paley2_transform(X, use_sign_flip=False)
        X_rec = paley2_inverse(Y, use_sign_flip=False)
        if len(plan) == 1:
            # Single-block pure Paley-II is strictly involutive (Q_D == Q_D^T)!
            X_self = paley2_transform(Y, use_sign_flip=False)
            if float(np.max(np.abs(X - X_self))) >= 1e-4:
                raise RuntimeError(f"Single-block involution failed for D={D}")
        err_inv = float(np.max(np.abs(X - X_rec)))
        Yq = paley2_transform(Q, use_sign_flip=True)
        Yx = paley2_transform(X, use_sign_flip=True)
        err_ip = float(np.max(np.abs((Q @ X.T) - (Yq @ Yx.T))))
        pad_std = (1 << (D - 1).bit_length()) - D
        desc = " + ".join(f"H_{m}xH_{p}" for m, p in plan)
        print(
            f"  D={D:4d} ({desc:22s}) | pad=0 (vs FWHT +{100*pad_std/D:4.1f}%) "
            f"| max|Q^-1 Q X - X|={err_inv:.2e} | max|<Qq,Qx>-<q,x>|={err_ip:.2e}"
        )
        if err_inv >= 1e-4:
            raise RuntimeError(f"Inverse failed for D={D}: {err_inv}")
        if err_ip >= 1e-3:
            raise RuntimeError(f"Inner product failed for D={D}: {err_ip}")
    print("ALL PALEY-II MATHEMATICAL INVARIANTS PASSED 100%!")


if __name__ == "__main__":
    run_self_test()
