# DOT Spherical VecDB Technical Note: Paley Type-II Codec and Single-Register SIMD Search

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Document:** Technical Specification for DOT Spherical VecDB Prototype · **Русская версия:** [TECHNICAL_NOTE_RU.md](TECHNICAL_NOTE_RU.md)  
**Theoretical Foundation (DOT):** *Distinction-Observable Theory* ([Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
**Patent Application (FIPS, RU):** No. 2026138011 (priority date December 6, 2026).

---

## 1. Scope and Prototype Boundaries

Training-free 4-bit compression of dense vector embeddings faces two obstacles: coordinate outliers break direct scalar quantization (SQ4), while equalizing outliers via Fast Walsh-Hadamard Transforms (FWHT) forces power-of-two widths, wasting 33..60% RAM on standard embedding sizes such as 768, 1536, 2560, 3072, and 5120.

DOT Spherical VecDB addresses both at the codec and SIMD-scanner layer: it replaces dyadic Hadamard padding with non-power-of-two Paley Type-II factorization and evaluates inner products directly on packed nibbles inside a single 128-bit CPU register. This prototype covers the core codec and multi-threaded brute-force scanner (without an HNSW graph layer or distributed server) for embedding inside vector engines or standalone in-RAM search up to millions of vectors.

---

## 2. Non-Power-of-Two Paley Type-II Orthogonal Operators

For any dimension $D = m \cdot 2^k$, where $m = 2(q + 1)$ and $q \equiv 1 \pmod 4$ is an odd prime power, there exists a symmetric self-inverse Paley Type-II Hadamard matrix $H_m \in \{-1, +1\}^{m \times m}$ [Paley, 1933] satisfying $H_m^\top = H_m$ and $H_m^2 = m I_m$.

The full orthogonal operator in $\mathbb{R}^D$ is formed via Kronecker product with a diagonal matrix of fixed Rademacher signs $D_s = \operatorname{diag}(s)$, $s \in \{-1, +1\}^D$:

$$Q_D = D_s \left(\frac{H_m \otimes H_{2^k}}{\sqrt{D}}\right) D_s, \qquad Q_D^\top Q_D = I_D, \qquad \langle Q_D q, Q_D x \rangle = \langle q, x \rangle.$$

The module [`paley_core.py`](../paley_core.py) implements exact cores $H_{12}$ over $\mathbb{F}_5$ ($q = 5$: widths 768, 1536, 3072) and $H_{20}$ over $\mathbb{F}_9 = \mathbb{F}_3[x]/(x^2 + 1)$ ($q = 9$: widths 2560, 5120). On real OpenAI 1536d embeddings, one $Q_{1536}$ rotation drops mean kurtosis from 258.6 to 2.65 (ideal sphere = 3.0) with zero training and zero padding.

---

## 3. Spherical Grid, Zero-Byte MIPS, and Streaming Ingestion

After rotating a unit vector $y = Q_D x$, the rescaled coordinates $z_j = \sqrt{D} \, y_j$ follow an approximately standard normal distribution $\mathcal{N}(0, 1)$, enabling a fixed optimal 16-level Lloyd-Max codebook [Lloyd, 1982] with zero $k$-means codebook training.

Each vector stores $D/2$ bytes of packed 4-bit codes plus one 2-byte least-squares scale $\alpha_i$ in IEEE-754 `__fp16`. Exact RAM usage for $N$ vectors is:

$$M_{\text{bytes}} = N \cdot \left(\frac{D}{2} + 2\right).$$

This layout yields two direct properties:
- **Zero-drift streaming ingestion:** because $Q_D$ and the Lloyd-Max codebook are data-independent, incremental batches (50K + 49K) produce bitwise-identical codes and `__fp16` scales compared to a one-shot build (0.0% recall drift).
- **Zero-overhead MIPS:** for unnormalized vectors, the Euclidean norm $\|x_i\|_2$ folds directly into $\alpha_i$ before writing the existing `__fp16` scalar, so maximum inner product search runs on the exact same SIMD kernel with 0 extra bytes.

---

## 4. Single-Register Zero-Unpack SIMD and 1-Bit -> 4-Bit Cascade

In [`sph_vecdb_neon.cpp`](../sph_vecdb_neon.cpp), all 16 Lloyd-Max centroids are quantized to signed `int8` (`kLloyd4LutI8 = [-126, -95, ..., +126]`) and stay resident inside a single 128-bit SIMD register. The rotated query $Q_D q$ is quantized to `int8` and split into even/odd lanes so the inner loop multiplies packed nibbles directly without unpacking to FP16 or FP32:

- **ARM64 NEON (`arm64_neon_sdot`):** table lookup via `vqtbl1q_s8` + 4-way dot accumulation via `vdotq_s32` (ARMv8.2 SDOT) and native `__fp16` loads.
- **x86_64 AVX2 (`x86_64_avx2_pshufb`):** lookup via `_mm256_shuffle_epi8`, integer accumulation via `pmaddubsw`/`pmaddwd`, hardware F16C conversion, and `POPCNT`.
- **Portable C++17 (`portable_cpp17`):** bit-exact integer reference path for any architecture.

For million-vector scale, a two-stage cascade pairs a 1-bit sign index (`popcount` / `vcntq_u8`, 185 MiB for 1M 1536d vectors) to shortlist $M$ candidates ($M = 500..2000$) before exact 4-bit SIMD scoring.

---

## 5. Ablations on Real OpenAI 1536d Embeddings

Comparison across quantization baselines on 99,000 real OpenAI `text-embedding-3-small` vectors (1536d, 1000 queries, exact FP32 ground truth):

| Method (1536d, 99K vectors) | Compression vs. FP32 ↑ | RAM, MiB ↓ | R@1, % ↑ | R@10, % ↑ | R@10 (rerank 100), % ↑ |
| :--- | :---: | ---: | ---: | ---: | ---: |
| SQ8 (INT8, unrotated) | 4.0x | 145.2 | 93.7 | 95.2 | 100.0 |
| SQ4 Naive (INT4, unrotated) | 8.0x | 72.7 | 4.4 | 6.6 | 20.5 |
| Binary Naive (1-bit, unrotated) | 32.0x | 18.1 | 71.5 | 74.1 | 99.8 |
| Standard FWHT $2^k$ (padded to 2048) | 6.0x | 96.9 | 95.0 | 95.0 | 100.0 |
| **Paley II 4-bit (1 scale, default)** | **8.0x** | **72.7** | **94.0** | **94.7** | **100.0** |
| Paley II 3-bit (1 scale) | 10.6x | 54.6 | 89.0 | 89.7 | 100.0 |
| Paley II 2-bit (1 scale) | 15.9x | 36.4 | 76.3 | 80.6 | 99.99 |
| Paley II 1-bit (Popcount) | 31.7x | 18.3 | 52.6 | 59.9 | 96.8 |

*Source: [`benchmarks/results/bench_recall_results.json`](../benchmarks/results/bench_recall_results.json). With the 1-bit -> 4-bit cascade ($M = 500..2000$, [`bench_pack25_all4.json`](../benchmarks/results/bench_pack25_all4.json)), R@10 reaches 93.9..94.6% (98.7..99.9% after rerank 100), and 1M-vector latency drops from 7.56 ms to 3.01..4.02 ms.*

### Reproducibility and References

- Offline CPU build and verification: `make && make test`.
- License: **DOT Spherical VecDB Non-Commercial Research License v1.0** ([`LICENSE`](../LICENSE)). **No patent license is granted for commercial use.**

1. R. E. A. C. Paley (1933). *On orthogonal matrices*. Journal of Mathematics and Physics, 12, 311-320. [DOI: 10.1002/sapm1933121311](https://doi.org/10.1002/sapm1933121311).
2. S. P. Lloyd (1982). *Least squares quantization in PCM*. IEEE Transactions on Information Theory, 28(2), 129-137. [DOI: 10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489).
3. I. M. Zhuk (2026). *Distinction-Observable Theory (DOT), Parts I and II*. [Hexagon Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643).
4. I. M. Zhuk (2026). *Cuckoo v2: 4-Bit Spherical Build of Qwen3.8-27B*. [GitHub: Nondual-Observer/cuckoo-v2](https://github.com/Nondual-Observer/cuckoo-v2).
