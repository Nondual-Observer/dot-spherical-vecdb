# DOT Spherical VecDB v2.4.0 Technical Note: Paley Type-II Codec, Runtime SIMD Dispatch, and SVDB3 Storage

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Document:** Technical Specification for DOT Spherical VecDB v2.4.0 · **Русская версия:** [TECHNICAL_NOTE_RU.md](TECHNICAL_NOTE_RU.md) · **Release Article:** [ARTICLE_EN.md](../article/ARTICLE_EN.md)  
**Preprint:** [Hexagon 2612.00749v1](https://hexagonmath.org/2612.00749v1) · [Zenodo: 10.5281/zenodo.25258596](https://doi.org/10.5281/zenodo.25258596) (Concept [10.5281/zenodo.24958495](https://doi.org/10.5281/zenodo.24958495))  
**Theoretical Foundation (DOT):** *Distinction-Observable Theory* ([Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
**Patent Application (FIPS, RU):** No. 2026138011 (priority date December 6, 2026).

---

## 1. Scope and Modular C++17 Architecture

Training-free 4-bit compression of dense embeddings faces two obstacles: coordinate outliers break direct scalar quantization (SQ4), while equalizing outliers via dyadic Fast Walsh-Hadamard Transforms (FWHT) forces power-of-two widths, wasting 33 – 60% RAM on standard embedding sizes such as 768, 1536, 2560, 3072, and 5120.

DOT Spherical VecDB v2.4.0 replaces dyadic padding with non-power-of-two Paley Type-II factorization and computes inner products directly over packed 4-bit nibbles inside a single 128-bit CPU register. The zero-dependency modular C++17 core (`include/dot_sph/` and `src/`) compiles main translation units for baseline ISA while dispatching isolated SIMD units at runtime via CPUID, HWCAP, and `sysctlbyname`, exporting a stable 74-symbol hidden-visibility C99 ABI (`include/dot_sph/c_api.h`) over three index tiers:

- `FlatIndex` (`include/dot_sph/flat_index.hpp`): exact 4-bit scan, calibrated 1-bit sign scan, optional 1-bit-to-4-bit cascade with $E_8$-240 or FP16 reranking, and atomic `ReadLock` snapshot copies (`dot_sph_flat_copy_raw_buffers`) for concurrent safety.
- `IvfIndex` (`include/dot_sph/ivf_index.hpp`): multi-probe spherical inverted file with Local-APL cluster poles, list-major CSR layout, grouped `2v×4q` SIMD scoring, and OOM-safe staging flush and rollback.
- `HnswIndex` (`include/dot_sph/hnsw_index.hpp`): multi-layer compressed-domain proximity graph built and searched directly over packed 4-bit codes with zero FP32 vectors in memory, transactional OOM rollback on insertion, and guaranteed layer-0 spanning-tree reachability across persistence (`kSecPinned0`).

---

## 2. Non-Power-of-Two Paley Type-II Orthogonal Operators

For any dimension $D = m \cdot 2^k$, where $m = 2(q + 1)$ and $q \equiv 1 \pmod 4$ is an odd prime power, there exists a symmetric self-inverse Paley Type-II Hadamard matrix $H_m \in \{-1, +1\}^{m \times m}$ [Paley, 1933] satisfying $H_m^\top = H_m$ and $H_m^2 = m I_m$. Let $P_D = (H_m \otimes H_{2^k}) / \sqrt{D}$ denote the normalized block operator ($P_D^\top = P_D$, $P_D^2 = I_D$).

The executable orthogonal operator in $\mathbb{R}^D$ multiplies the input by fixed SplitMix64 diagonal Rademacher signs $D_s = \operatorname{diag}(s)$, $s \in \{-1, +1\}^D$, before applying the Paley-Hadamard block transform (and a two-stage orthogonal seam butterfly $S_{\text{seam}}$ for two-block decompositions $D = d_1 + d_2$):

$$Q_D^{\text{(1-block)}} = P_D D_s, \qquad Q_D^{\text{(2-block)}} = S_{\text{seam}} (P_{d_1} \oplus P_{d_2}) D_s,$$

with exact orthogonal inverse $Q_D^\top = D_s P_D^\top$ (single block) or $Q_D^\top = D_s (P_{d_1} \oplus P_{d_2}) S_{\text{seam}}^\top$ (two blocks), satisfying $Q_D^\top Q_D = I_D$ and $\langle Q_D q, Q_D x \rangle = \langle q, x \rangle$. When `use_sign_flip=False` ($D_s = I_D$) on a single block, $Q_D = P_D$ is strictly symmetric and self-inverse ($Q_D^2 = I_D$).

Both [`include/dot_sph/paley.hpp`](../include/dot_sph/paley.hpp) and [`paley_core.py`](../paley_core.py) share the exact same SplitMix64 sign sequence and implement 15 Paley-II cores (including $H_{12}$ over $\mathbb{F}_5$, $H_{20}$ over $\mathbb{F}_9$, and $H_{52}$ over $\mathbb{F}_{25}$) plus the two-block orthogonal seam butterfly covering all 256 multiples of 32 from 32 to 8192 with 0% padding (and power-of-two fallback up to $D_{\max} = 65536$). On real OpenAI 1536d embeddings, one $Q_{1536}$ rotation drops mean kurtosis from 259.2 to 2.65 (ideal sphere = 3.0) with zero training.

---

## 3. Polar-Cone Decomposition, Zero-Byte MIPS, and 1-Bit Calibration

After extracting the anisotropic corpus pole $\mu$ ($\|\mu\|_2 = 1$), each unit vector decomposes into longitudinal projection $\beta_i = \langle x_i, \mu \rangle$ and transverse residual $u_i = x_i - \beta_i \mu$ computed in FP32 with exact norm $r_{\perp, i} = \|u_i\|_2$ (avoiding binary16 precision collapse inside the polar cap $\theta < 1.26^\circ$ where $\operatorname{fp16}(\beta_i) = 1$). Rotating $y_i = Q_D(u_i / r_{\perp, i})$ yields nearly Gaussian coordinates $\mathcal{N}(0, 1/\sqrt{D})$, quantized onto a fixed 16-level Lloyd-Max spherical grid [Lloyd, 1982].

Each vector stores $D/2$ bytes of packed 4-bit nibbles plus 2-byte least-squares scale $\alpha_i$ (and 2-byte $\beta_i$ when APL is enabled) in IEEE-754 binary16:

$$M_{\text{bytes}} = N \cdot \left(\frac{D}{2} + 2 + 2 \cdot \mathbb{I}_{\text{APL}}\right).$$

Key numerical properties verified in v2.4.0:
- **Zero-drift streaming ingestion:** incremental insertion (50K + 49K) produces bitwise-identical codes and scales compared to a one-shot 99K build (0.00% R@10 drift at 704,766 vec/s).
- **Full-corpus zero-byte MIPS:** for unnormalized corpora, `compute_mips_norm_scale` scans all $N$ vectors and sets global scale $s_{\text{norm}} = R_{\max} / 64$, folding $\|x_i\|_2 / s_{\text{norm}}$ directly into $\alpha_i$ with 0 extra bytes per vector and preventing binary16 overflow/underflow across extreme norm ranges ($10^{-5}$ to $10^{6}$).
- **Calibrated 1-bit Sheppard estimator:** transverse 1-bit scores map normalized Hamming agreement $t = 1-2d_H/D \in [-1, 1]$ through a strictly monotone odd 5th-order polynomial approximation $P_5(t) \approx \frac{2}{\pi} \arcsin(t)$ ($\sup |P_5-\frac{2}{\pi}\arcsin| = 5.44 \times 10^{-4}$), paired with query amplitude normalization so transverse 1-bit terms remain calibrated against longitudinal cone projections $\beta_q \beta_i$.
- **Strict input validation:** both the C99 ABI and Python SDK reject NaN / Inf inputs (`DOT_SPH_ERR_INVALID_ARG` / `ValueError`), non-integer or out-of-range external IDs, and mis-sized packed `uint64` bitsets. Duplicate external IDs are allowed (deletions tombstone all matching entries).
- **Determinism and multiprocessing:** HNSW construction is deterministic with `n_threads=1`; parallel multi-thread builds use dynamic scheduling and may produce slightly different graph topologies. For Python multiprocessing, prefer `spawn` or `forkserver` over POSIX fork during active index operations.

---

## 4. Runtime SIMD Dispatch, List-Major IVF, and SVDB3 Persistence

In [`include/dot_sph/simd_kernels.hpp`](../include/dot_sph/simd_kernels.hpp) and [`src/simd_dispatch.cpp`](../src/simd_dispatch.cpp), the 16 Lloyd-Max centroids reside as signed `int8` values (`kLloyd4LutI8 = [-126, -95, ..., +126]`) inside one 128-bit SIMD register, dispatched at runtime so baseline binaries never emit illegal instructions on older CPUs:
- **ARM64 NEON (`arm64_neon_sdot`):** `vqtbl1q_s8` lookup and `vdotq_s32` accumulation in isolated unit `src/simd_neon.cpp` (enabled only when runtime hardware detection confirms DotProd and FP16 support).
- **x86_64 AVX2 (`x86_64_avx2_pshufb`):** `_mm256_shuffle_epi8` and `_mm256_maddubs_epi16` (max pair sum $2 \times 126 \times 127 = 32{,}004 < 32{,}767$, overflow-free) plus hardware F16C and POPCNT in isolated unit `src/simd_avx2.cpp` (enabled only after CPUID and XGETBV verification).
- **Portable C++17 (`portable_cpp17`):** bit-exact integer reference path (0 ULP divergence vs. NEON and AVX2), selectable at runtime via `DOT_SPH_FORCE_PORTABLE=1` or at build time via `make portable` and CMake `SPH_PORTABLE=ON`.

Key engineering guarantees governing throughput, memory reporting, and persistence:
- **List-major `2v×4q` IVF (`ivf_index.hpp`):** inverted lists store contiguous CSR payloads with per-cluster Local-APL centroids and execute grouped 2-vector by 4-query SIMD kernels (`dot_sph4_2v_4q`), lifting 99K/1M IVF QPS 2.1 – 3.3x over v2.2.
- **Guaranteed HNSW Layer-0 connectivity and OOM rollback (`hnsw_index.hpp`):** section `kSecPinned0 = 35` persists bidirectional spanning-tree pins across persistence, and transactional pre-mutation logging restores all modified neighbor lists and metadata cleanly if `std::bad_alloc` occurs mid-batch.
- **Logical payload vs. process RSS:** `ram_bytes` (aliased as `payload_bytes`) reports logical active buffer payload size in bytes, excluding allocator overhead, vector capacity slack, and scratch buffers; [`benchmark_cli.py`](../benchmark_cli.py) reports both logical payload and OS process Peak RSS.
- **64-byte aligned `SVDB3` container (`io_mmap.hpp`):** atomic write-rename persistence with 64-bit addressing above 4 GB, 64 MB chunked streaming I/O, 64-bit FNV-1a integrity checksum (detects accidental corruption and truncation; not a cryptographic MAC against untrusted tampering), read-only lifetime-safe NumPy mmap views, and embedded rotation seed and sign-mode metadata (manifest-free reloads preserve exact seeds).
- **`SVDB3` startup profile:** opening persisted IVF indices via `mmap` takes 0.49 – 0.81 ms at 99K and 9.75 – 17.32 ms at 1M (`verify_crc=False`), or 54.5 – 105.4 ms (99K) and 539.8 – 1,111.7 ms (1M) with full FNV-1a verification ([`bench_svdb3_mmap_v230.json`](../benchmarks/results/bench_svdb3_mmap_v230.json)).

---

## 5. Quantization Ablations on Real OpenAI 1536d Embeddings

Comparison on 99,000 real OpenAI `text-embedding-3-small` vectors (1536d, 1,000 queries, exact FP32 ground truth):

| Method (1536d, 99K vectors) | Compression vs. FP32 ↑ | Memory, MB ↓ | R@1, % ↑ | R@10, % ↑ | R@10 (rerank 100), % ↑ |
| :--- | :---: | ---: | ---: | ---: | ---: |
| SQ8 (INT8, unrotated) | 4.0x | 152.3 | 93.7 | 95.2 | 100.0 |
| SQ4 Naive (INT4, unrotated) | 8.0x | 76.2 | 4.4 | 6.6 | 20.5 |
| Binary Naive (1-bit, unrotated) | 32.0x | 19.0 | 71.5 | 74.1 | 99.8 |
| Standard FWHT $2^k$ (padded to 2048) | 6.0x | 101.6 | 95.0 | 95.0 | 100.0 |
| **Paley II 4-bit (1 scale, default)** | **8.0x** | **76.2** | **94.0** | **94.7** | **100.0** |
| Paley II 3-bit (1 scale) | 10.6x | 57.3 | 89.0 | 89.7 | 100.0 |
| Paley II 2-bit (1 scale) | 15.9x | 38.2 | 76.3 | 80.6 | 99.99 |
| Paley II 1-bit (Popcount) | 31.7x | 19.2 | 52.6 | 59.9 | 96.8 |

*Source: [`bench_recall_results.json`](../benchmarks/results/bench_recall_results.json) and [`bench_pack25_all4.json`](../benchmarks/results/bench_pack25_all4.json). On 1M 1536d vectors (8T Apple M1 Max), full 4-bit flat scan runs in 7.05 ms per query (141.8 QPS single, 439.9 QPS at batch 64), outpacing the 1-bit-to-4-bit shortlist cascade with single-thread candidate sorting (10.44 – 12.02 ms for M = 500 – 2000).*

---

## 6. Million-Scale Real Benchmarks (0% Synthetic, 0% GPU)

Measured on Apple M1 Max CPU (8 threads, ARM64 NEON SDOT, 0 MB swap, exact streaming FP32 ground truth across 1,000 real queries per corpus, [`bench_leaderboard_head_to_head.json`](../benchmarks/results/bench_leaderboard_head_to_head.json)):

- **OpenAI-1536 (999,000 DB, 1,000 queries, FP32 = 6,137.9 MB):** DOT Flat-Paley4 uses 771.2 MB (97.17% R@10 at 353.3 QPS). DOT IVF-Paley4 (C = 1024, 781.5 MB) beats FAISS IVF-RaBitQ (823.5 MB) at all five points: at nprobe 96, 95.61% at 3,402 QPS (1.71 ms single-query 8T) vs. 95.05% at 1,594 QPS (6.12 ms); at nprobe 128, 96.14% at 2,493 QPS vs. 95.58% at 1,591 QPS. DOT HNSW-Paley4 (M = 12, 877.5 MB) reaches 93.64% at 14,307 QPS (0.95 ms 1T), 94.97% at 9,332 QPS, and 95.60% at 6,064 QPS vs. FAISS HNSW-RaBitQ (908.9 MB, ceiling 93.97% at 7,605 QPS and 1.58 ms 1T).
- **Cohere-768 (1,000,000 DB, 1,000 queries, FP32 = 3,072.0 MB, raw norms 12.3 – 17.5):** DOT IVF-Paley4 (C = 1024, 395.1 MB) vs. FAISS IVF-RaBitQ (424.5 MB): FAISS leads R@10 by 0.26 – 0.49 pp at nprobe 16 and 32 (88.70% vs. 88.21%, 93.19% vs. 92.93%) while trailing 1.66 – 1.68x in QPS; from nprobe 64 to 128, DOT leads on all axes (at nprobe 64, 95.36% at 5,608 QPS vs. 95.18% at 3,004 QPS). DOT HNSW-Paley4 (M = 12, 494.4 MB) reaches 93.36% at 13,072 QPS and 94.21% at 8,163 QPS vs. FAISS HNSW-RaBitQ (518.7 MB, ceiling 85.55% at 12,080 QPS, +8.66 pp from APL unwarping). In unnormalized 1M Zero-Byte MIPS (0 extra bytes/vector), DOT Flat-Paley4 hits 96.27% at 492.2 QPS, DOT IVF-Paley4 hits 94.49% at 3,028 QPS (nprobe 96) and 95.20% at 1,874 QPS (nprobe 128), and DOT HNSW-Paley4 hits 94.35% at 15,128 QPS (ef 160) and 94.80% at 10,785 QPS (ef 240).

### Reproducibility and References

- Offline CPU build, C++17 unit suites, and Python checks: `make && make test`.
- License: **DOT Spherical VecDB Non-Commercial Research License v1.0** ([`LICENSE`](../LICENSE)). **No patent license is granted for commercial use.**

1. R. E. A. C. Paley (1933). *On orthogonal matrices*. Journal of Mathematics and Physics, 12, 311–320. [DOI: 10.1002/sapm1933121311](https://doi.org/10.1002/sapm1933121311).
2. S. P. Lloyd (1982). *Least squares quantization in PCM*. IEEE Transactions on Information Theory, 28(2), 129–137. [DOI: 10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489).
3. M. Douze et al. (2024). *The Faiss library*. [arXiv:2401.08281](https://arxiv.org/abs/2401.08281).
4. J. Gao, C. Long (2024). *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search*. SIGMOD 2024. [DOI: 10.1145/3654970](https://doi.org/10.1145/3654970) · [arXiv:2405.12497](https://arxiv.org/abs/2405.12497).
5. J. Gao et al. (2024). *Practical and Asymptotically Optimal Quantization of High-Dimensional Vectors in Euclidean Space for Approximate Nearest Neighbor Search*. [arXiv:2409.09913](https://arxiv.org/abs/2409.09913).
6. I. M. Zhuk (2026). *Dataset-Free Zero-Padding Orthogonal Spherical Quantization and Compressed-Domain Indices for Non-Power-of-Two Vector Databases*. [Hexagon 2612.00749v1](https://hexagonmath.org/2612.00749v1) · [Zenodo DOI: 10.5281/zenodo.25258596](https://doi.org/10.5281/zenodo.25258596).
