# DOT Spherical VecDB v2.4.0: Zero-Padding 4-Bit Vector Search Engine

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Release Date:** December 16, 2026  
**Document:** Main Release Article for v2.4.0 (architecture, 99K and 1M real CPU benchmarks, method comparison, and limitations)  
**Related Documents:** [Concise README (EN)](../README.md) · [Technical Note (EN)](../docs/TECHNICAL_NOTE_EN.md) · [Статья о релизе (RU)](ARTICLE_RU.md) · [Preprint Hexagon 2612.00749v1](https://hexagonmath.org/2612.00749v1)  
**Repository & Archive:** [GitHub: Nondual-Observer/dot-spherical-vecdb](https://github.com/Nondual-Observer/dot-spherical-vecdb) · [Zenodo DOI: 10.5281/zenodo.25258596](https://doi.org/10.5281/zenodo.25258596) (Concept [10.5281/zenodo.24958495](https://doi.org/10.5281/zenodo.24958495))  
**Theoretical Foundation (DOT):** *Distinction-Observable Theory* ([Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
**Patent Application (FIPS, RU):** No. 2026138011 (priority date December 6, 2026).

---

## 1. Introduction

Production text embedding models rarely use power-of-two widths. In practice, vector stores hold embeddings of dimension 384, 768, 1536, 2560, 3072, or 5120. Compressing such vectors to 4 bits without training codebooks creates two competing bottlenecks. Direct scalar quantization breaks on heavy coordinate outliers, whereas fast Walsh-Hadamard rotation forces zero-padding up to the next power of two, wasting 25% to 37.5% of index memory on dummy coordinates.

An alternative path uses dense random orthogonal rotations, as in RaBitQ [Gao & Long, 2024; Gao et al., 2024]. Dense rotation preserves accuracy at arbitrary widths, yet every query must multiply by a full $D \times D$ matrix, adding memory overhead for the transform and raising single-query latency.

The goal of **DOT Spherical VecDB v2.4.0** is to combine three properties inside a standalone C++17 search engine with zero external C++ dependencies: zero padding across non-power-of-two widths, $O(D \log D)$ orthogonal rotation, and direct inner-product evaluation on packed 4-bit nibbles without unpacking to 32-bit floats.

In this article, we evaluate DOT Spherical VecDB v2.4.0 head-to-head on a single CPU against five open baselines:

- **FAISS RaBitQ (4-bit):** official Meta FAISS 1.16 [Douze et al., 2024] in inverted-file (`IndexIVFRaBitQFastScan`) and graph (`IndexHNSWRaBitQ`) configurations with dense random rotation.
- **Dyadic FWHT ($2^k$):** the same 4-bit graph and linear pipeline, constrained to power-of-two padding (1536 padded to 2048, 2560 padded to 4096).
- **FAISS SQ4 and PQ:** unrotated 4-bit scalar quantization and classical Product Quantization [Jégou et al., 2011].
- **USearch (FP16 and INT8):** embeddable proximity graph engine at half-precision and unrotated 8-bit quantization.
- **hnswlib (FP32):** exact 32-bit HNSW graph baseline [Malkov & Yashunin, 2020].

Every R@10 score is measured against exact 32-bit ground truth over 1,000 strictly disjoint real queries per dataset. At 1,000 queries, sampling uncertainty is roughly ±0.5 – 1.0 percentage points, so all conclusions rely on full Pareto curves, memory footprint, and multi-fold speed ratios.

---

## 2. Engine Architecture and Zero-Padding Layout

Release v2.4.0 builds on the modular C++17 core behind a stable 74-symbol C99 ABI and zero external C++ library dependencies. Main translation units target baseline ISA while runtime CPUID and HWCAP dispatch selects a bit-exact SIMD backend for the host processor (ARM64 NEON, x86_64 AVX2, or portable C++17), paired with transactional OOM rollback across Flat, IVF, and HNSW insertion paths.

Four design choices distinguish the v2.4.0 engine from conventional quantized indices:

1. **Non-power-of-two Paley Type-II orthogonal operators.** Instead of dyadic $2^k$ transforms, rotation is built from self-inverse Paley Type-II Hadamard cores $H_{12}$ (over $\mathbb{F}_5$), $H_{20}$ (over $\mathbb{F}_9$), $H_{52}$ (over $\mathbb{F}_{25}$), and a two-block orthogonal seam [Paley, 1933]. This factorization covers all 256 multiples of 32 up to 8192 with 0% padding and zero codebook training.
2. **Anisotropic polar cone and optional 5-bit residual.** Real embedding corpora cluster inside a narrow cone around a global mean pole. Extracting the pole projection into one 16-bit scalar before rotation raises raw 4-bit recall by 2 – 9 percentage points, and an optional 1-bit-per-dimension $E_8$-240 lattice residual lifts recall to 97.3 – 97.5% without storing raw vectors.
3. **In-register SIMD scoring and list-major grouped traversal.** All 16 Lloyd-Max centroids [Lloyd, 1982] remain resident inside one 128-bit SIMD register. The inverted file uses list-major CSR storage with grouped scoring over two vectors and four queries at once, raising IVF throughput more than 3x over v2.2.
4. **64-byte aligned `SVDB3` storage with zero-copy `mmap`.** The persistence format stores 64-byte aligned sections with 64-bit addressing above 4 GB, 64 MB chunked I/O, and 64-bit FNV-1a integrity checksums (detecting accidental corruption and truncation; not a cryptographic MAC). Opening a persisted index via `mmap` without full checksum verification takes 0.5 – 0.8 ms at 99K vectors and 9.8 – 17.3 ms at 1M vectors; enabling full 64-bit FNV-1a verification takes 0.54 – 1.11 s at 1M scale. HNSW persistence records layer-0 spanning-tree pins so incremental inserts after reload preserve full graph reachability.

![Index memory footprint across four embedding widths (EN)](../cards/card_vecdb_01_ram_padding_en.png)

*Across four common embedding widths, removing power-of-two padding cuts index memory by one quarter on 768d, 1536d, and 3072d and by more than one third on 2560d: one million 1536d vectors fit in 0.77 GB instead of 1.03 GB under dyadic FWHT and 6.14 GB in FP32.*

| Embedding Width | Paley-II Structure | 1M Flat 4-Bit, GB ↓ | Savings vs. $2^k$ FWHT |
| :---: | :---: | :---: | :---: |
| 768 | $H_{12} \otimes H_{64}$ ($\mathbb{F}_5$) | **0.39** | **-25.0%** (vs. 0.52) |
| 1536 | $H_{12} \otimes H_{128}$ ($\mathbb{F}_5$) | **0.77** | **-25.0%** (vs. 1.03) |
| 2560 | $H_{20} \otimes H_{128}$ ($\mathbb{F}_9$) | **1.28** | **-37.5%** (vs. 2.05) |
| 3072 | $H_{12} \otimes H_{256}$ ($\mathbb{F}_5$) | **1.54** | **-25.0%** (vs. 2.05) |

*Flat 4-bit layout including 16-bit scale and polar-cone metadata (4 bytes per vector); certified in [`bench_leaderboard_head_to_head.json`](../benchmarks/results/bench_leaderboard_head_to_head.json). Exact derivations and `SVDB3` section layouts are documented in the [Technical Note](../docs/TECHNICAL_NOTE_EN.md).*

---

## 3. Speed-Recall Pareto Frontier at 99,000 Vectors

On real embeddings, unrotated quantizers hit a hard recall wall because extreme coordinate spikes dominate quantization error: on OpenAI 1536d, FAISS SQ4 stalls at 77.3% recall and 8-bit USearch caps at 84.6%. A single deterministic Paley-II transform drops mean coordinate kurtosis from 259.2 to 2.65 (ideal sphere = 3.0) with zero training.

![Pareto frontier of query throughput vs top-10 recall on OpenAI 1536d (EN)](../cards/card_vecdb_02_pareto_qps_en.png)

*Both DOT HNSW and DOT IVF trace strictly above both 4-bit Meta FAISS 1.16 RaBitQ curves across the full 90% to 97.5% recall operating range. With list-major grouped scanning in v2.3.0, the 78.4 MB DOT IVF index surpasses both FAISS IVF and FAISS HNSW in batch throughput.*

Near the 95.3 – 95.8% R@10 operating point, DOT IVF-Paley4 sustains 22,829 queries per second against 7,707 for FAISS IVF-RaBitQ. That delivers 2.96x higher throughput with +0.56 percentage points higher recall and 16% less memory. Median single-query 8-thread latency drops 6.27x (0.248 ms vs. 1.555 ms) because Paley-II avoids multiplying queries by a dense $1536 \times 1536$ matrix.

| Engine (99K OpenAI 1536d) | Memory, MB ↓ | Recall@10, % ↑ | Throughput (8T), QPS ↑ |
| :--- | ---: | ---: | ---: |
| FAISS IVF-SQ4 (unrotated 4-bit) | 78.4 | 77.3 | 374 |
| USearch HNSW (8-bit) | 286.3 | 84.6 | 9,572 |
| FAISS IVF-PQ (4-bit) | 80.0 | 93.9 | 445 |
| FAISS IVF-RaBitQ (4-bit, nprobe 32) | 93.0 | 95.3 | 7,707 |
| **DOT IVF-Paley4 (4-bit, nprobe 40)** | **78.4** | **95.8** | **22,829** |
| FAISS HNSW-RaBitQ (4-bit, ef 160) | 101.7 | 95.5 | 16,698 |
| $2^k$ FWHT HNSW (4-bit, pad 2048) | 115.5 | 95.1 | 27,417 |
| **DOT HNSW-Paley4 (4-bit, ef 64)** | **90.1** | **95.3** | **29,793** |
| **DOT HNSW-Paley4 + E8 (5-bit, ef 160)** | **109.3** | **97.3** | **12,063** |
| **DOT HNSW-Paley4 + FP16 rerank (ef 48)** | **394.2** | **98.1** | **21,041** |
| hnswlib HNSW (32-bit exact, ef 160) | 622.5 | 99.1 | 2,156 |

*Protocol: Apple M1 Max CPU (8 threads, ARM64 NEON SDOT, 0% GPU), 99,000 database vectors and 1,000 queries from `Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M` (`text-embedding-3-small`, 1536d); raw logs in [`bench_leaderboard_head_to_head.json`](../benchmarks/results/bench_leaderboard_head_to_head.json). At ef 240, DOT HNSW with FP16 reranking reaches 99.1% recall at 8,301 QPS (3.85x faster than 32-bit hnswlib using 37% less RAM).*

The second 99K benchmark on Cohere-768d confirms the same pattern: at 39.6 MB RAM, DOT IVF-Paley4 reaches 96.3% recall at 31,748 QPS vs. 6,227 QPS for FAISS IVF-RaBitQ at 96.4% (5.1x faster), and adding the 1-bit $E_8$ residual lifts recall to 97.7% in 49.3 MB.

---

## 4. Million-Vector Scaling and Zero-Byte MIPS

Benchmarks at 99K vectors can mask L3 cache pressure and dense-cluster degradation. To test real-world scaling, we ran streaming end-to-end builds on two genuine million-scale public corpora with zero synthetic perturbations and 0 MB of swap usage.

![Million-vector search throughput and zero-byte MIPS on CPU (EN)](../cards/card_vecdb_03_scale_1m_mips_en.png)

*On one million 1536d embeddings (6.14 GB in FP32), the compressed 4-bit graph fits inside 0.88 GB and delivers 14,307 queries per second on a single laptop CPU. For unnormalized inner-product search, vector norms fold directly into the existing 16-bit scale with zero extra bytes per vector.*

Two outcomes stand out at one million vectors. First, on the million-vector OpenAI-1536 corpus, DOT IVF-Paley4 beats FAISS IVF-RaBitQ at every measured `nprobe` from 16 to 128 on memory (781.5 vs. 823.5 MB), recall (+0.2 – 0.6 percentage points), batch throughput (1.6 – 2.7x faster), and single-query latency (2.1 – 4.7x lower). DOT HNSW-Paley4 uses 877.5 MB vs. 908.9 MB for FAISS HNSW-RaBitQ and climbs to 95.6% recall where FAISS caps at 94.0%; at matched ~93.8% recall, DOT HNSW runs 1.88x faster at 14,307 vs. 7,605 QPS.

Second, on the strongly anisotropic Cohere-768 1M corpus, polar-cone unwarping prevents graph collapse: DOT HNSW-Paley4 reaches 94.2% recall against an 85.6% ceiling for FAISS HNSW-RaBitQ (+8.66 percentage points). Under unnormalized maximum inner product search (natural norms 12.3 – 17.5), DOT HNSW-Paley4 sustains 94.4% recall at 15,128 QPS and 94.8% at 10,785 QPS with 0 extra bytes per vector.

| 1M Real Benchmark (8T CPU, 0% GPU) | Memory, MB ↓ | Recall@10, % ↑ | Throughput, QPS ↑ |
| :--- | ---: | ---: | ---: |
| OpenAI-1536 · DOT Flat-Paley4 (full 4-bit) | 771.2 | **97.2** | 353 |
| OpenAI-1536 · FAISS IVF-RaBitQ (nprobe 96) | 823.5 | 95.1 | 1,594 |
| **OpenAI-1536 · DOT IVF-Paley4 (nprobe 96)** | **781.5** | **95.6** | **3,402** |
| OpenAI-1536 · FAISS HNSW-RaBitQ (M 12, ef 240) | 908.9 | 94.0 | 7,605 |
| **OpenAI-1536 · DOT HNSW-Paley4 (M 12, ef 96 / 240)** | **877.5** | **93.6 / 95.6** | **14,307 / 6,064** |
| Cohere-768 · FAISS IVF-RaBitQ (nprobe 64) | 424.5 | 95.2 | 3,004 |
| **Cohere-768 · DOT IVF-Paley4 (nprobe 64)** | **395.1** | **95.4** | **5,608** |
| Cohere-768 · FAISS HNSW-RaBitQ (M 12, ef 240) | 518.7 | 85.6 | 12,080 |
| **Cohere-768 · DOT HNSW-Paley4 (M 12, ef 160 / 240)** | **494.4** | **93.4 / 94.2** | **13,072 / 8,163** |
| **Cohere-768 MIPS (0 B) · DOT HNSW-Paley4 (ef 160)** | **494.4** | **94.4** | **15,128** |

*Protocol: Apple M1 Max CPU (8 threads, ARM64 NEON SDOT, 0% GPU, 0 MB swap); `Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M` (999K DB, 1K Q) and VectorDBBench `cohere_medium_1m` (1M DB, 1K Q) against exact streaming FP32 ground truth; certificate [`bench_leaderboard_head_to_head.json`](../benchmarks/results/bench_leaderboard_head_to_head.json).*

**Direct note on low `nprobe` for Cohere-768 1M:** at `nprobe` 16 and 32 on Cohere-1M IVF, FAISS IVF-RaBitQ holds a 0.3 – 0.5 percentage point recall edge while trailing 1.66 – 1.68x in throughput and using 7% more RAM. From `nprobe` 64 through 128, and across all five points on OpenAI-1536 1M, DOT IVF-Paley4 leads simultaneously in memory, recall, single-query latency, and batch throughput.

---

## 5. Comparison with Related Methods

Each index family is strongest under a specific workload constraint. The table below summarizes structural differences objectively.

| Method / Reference | Core Mechanism | Main Limitation | DOT Spherical VecDB Difference |
| :--- | :--- | :--- | :--- |
| **FAISS RaBitQ** [Gao & Long, 2024; Gao et al., 2024] | Dense random $D \times D$ rotation with bounded-error quantization | Dense rotation increases single-query latency; without polar unwarping, HNSW loses recall on anisotropic corpora | $O(D \log D)$ Paley-II rotation with 0 matrix storage; polar-cone unwarping keeps graph recall high |
| **$2^k$ FWHT / TurboQuant** [Zandieh et al., 2025] | Dyadic Hadamard rotation with scalar quantization and QJL residual | Forces power-of-two padding (+33% RAM on 768/1536/3072d, +60% on 2560d) | Non-power-of-two Paley-II cores ($H_{12}, H_{20}, H_{52}$ and seam) keep 0% padding across all 256 multiples of 32 up to 8192 |
| **FAISS PQ** [Jégou et al., 2011] | Subspace decomposition with trained $k$-means codebooks | Requires codebook training; streaming updates drift as data distribution shifts | Training-free Lloyd-Max spherical grid: streaming batches produce bitwise-identical codes to one-shot builds (0.0% drift) |
| **USearch** | Embeddable C++23 proximity graph with FP16/INT8 and broad language bindings | Unrotated INT8 loses accuracy on outlier dimensions (84.6% on OpenAI-1536); FP16 requires ~6x more RAM | Operates directly in a compressed 4-bit domain (6.2x smaller than FP16) behind a zero-dependency C99 ABI |
| **hnswlib** [Malkov & Yashunin, 2020] | Exact 32-bit HNSW graph | Requires full FP32 RAM (6.14 GB for 1M 1536d) and hits memory bandwidth limits on CPU | Compressed 4-bit graph is 6.9x smaller; adding FP16 reranking matches 99.1% recall at 3.85x higher speed |

---

## 6. Limitations, Reproducibility, and Summary

Explicit operating boundaries help pick the right index tier before deployment:

1. **Raw 4-bit recall ceiling.** Without reranking, pure 4-bit spherical codes plateau around 96.4 – 97.2% recall on real 1536d embeddings. Workloads requiring 98 – 99%+ should enable either the 1-bit $E_8$-240 residual (up to 97.5%) or optional FP16 reranking (98.1 – 99.1%).
2. **`mmap` startup vs. 64-bit FNV-1a verification.** Opening a persisted `SVDB3` index via `mmap` without full checksum verification takes 0.5 – 0.8 ms at 99K vectors and 9.8 – 17.3 ms at 1M vectors due to bounds validation on ID arrays. Enabling full 64-bit FNV-1a verification guards against accidental storage corruption and truncation at a startup cost of 55 – 105 ms (99K) and 0.54 – 1.11 s (1M).
3. **1-bit to 4-bit flat cascade at 1M scale.** On Apple M1 Max (8 threads), full 4-bit flat scanning dropped to 7.05 ms per query on 1M vectors (440 QPS at batch 64), outpacing the 1-bit shortlist cascade with single-thread candidate sorting (10.44 ms vs. 7.05 ms). At million scale, IVF and HNSW are the primary sublinear search tiers.
4. **License scope.** Source code, the `SVDB3` format, and documentation are released under the **DOT Spherical VecDB Non-Commercial Research License v1.0** ([`LICENSE`](../LICENSE)). **No patent license is granted for commercial use.**

### Summary

DOT Spherical VecDB v2.4.0 eliminates power-of-two padding waste without training or external dependencies, fitting one million real 1536d embeddings into 0.77 – 0.88 GB on a standard CPU. Against Meta FAISS 1.16 RaBitQ 4-bit, it accelerates IVF search 2.1 – 3.0x across 1M and 99K benchmarks, nearly doubles HNSW throughput at matched recall, and gains +8.7 percentage points of recall on anisotropic Cohere-768 1M embeddings. Every file and benchmark certificate is checksummed in [`SHA256SUMS.txt`](../SHA256SUMS.txt).

### Integrity Verification and Reproducibility

```bash
shasum -a 256 -c SHA256SUMS.txt
make && make test
```

All charts and tables derive directly from the verified JSON certificates:
- Core 99K, 1M, and `mmap` benchmarks: [`bench_leaderboard_head_to_head.json`](../benchmarks/results/bench_leaderboard_head_to_head.json) and [`bench_svdb3_mmap_v230.json`](../benchmarks/results/bench_svdb3_mmap_v230.json).
- Quantization ablations, streaming insertion, and NEON checks: [`bench_pack25_all4.json`](../benchmarks/results/bench_pack25_all4.json), [`bench_recall_results.json`](../benchmarks/results/bench_recall_results.json), and [`bench_neon_results.json`](../benchmarks/results/bench_neon_results.json).

### References

1. R. E. A. C. Paley (1933). *On orthogonal matrices*. Journal of Mathematics and Physics, 12, 311–320. [DOI: 10.1002/sapm1933121311](https://doi.org/10.1002/sapm1933121311).
2. S. P. Lloyd (1982). *Least squares quantization in PCM*. IEEE Transactions on Information Theory, 28(2), 129–137. [DOI: 10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489).
3. H. Jégou, M. Douze, C. Schmid (2011). *Product Quantization for Nearest Neighbor Search*. IEEE Transactions on Pattern Analysis and Machine Intelligence, 33(1), 117–128. [DOI: 10.1109/TPAMI.2010.57](https://doi.org/10.1109/TPAMI.2010.57).
4. Yu. A. Malkov, D. A. Yashunin (2020). *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs*. IEEE TPAMI, 42(4), 824–836. [DOI: 10.1109/TPAMI.2018.2889473](https://doi.org/10.1109/TPAMI.2018.2889473).
5. M. Douze, A. Guzhva, C. Deng, J. Johnson, G. Szilvasy, P.-E. Mazaré, M. Lomeli, L. Hosseini, H. Jégou (2024). *The Faiss library*. [arXiv:2401.08281](https://arxiv.org/abs/2401.08281).
6. J. Gao, C. Long (2024). *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search*. Proc. ACM Manag. Data (SIGMOD 2024). [DOI: 10.1145/3654970](https://doi.org/10.1145/3654970) · [arXiv:2405.12497](https://arxiv.org/abs/2405.12497).
7. J. Gao, Y. Gou, Y. Xu, Y. Yang, C. Long, R. C.-W. Wong (2024). *Practical and Asymptotically Optimal Quantization of High-Dimensional Vectors in Euclidean Space for Approximate Nearest Neighbor Search*. [arXiv:2409.09913](https://arxiv.org/abs/2409.09913).
8. A. Zandieh, M. Daliri, M. Hadian, V. Mirrokni (2025). *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*. [arXiv:2504.19874](https://arxiv.org/abs/2504.19874).
9. E. Jääsaari, V. Hyvönen, M. Ceccarello, T. Roos, M. Aumüller (2025). *VIBE: Vector Index Benchmark for Embeddings*. [arXiv:2505.17810](https://arxiv.org/abs/2505.17810).
10. I. M. Zhuk (2026). *Dataset-Free Zero-Padding Orthogonal Spherical Quantization and Compressed-Domain Indices for Non-Power-of-Two Vector Databases*. [Hexagon 2612.00749v1](https://hexagonmath.org/2612.00749v1) · [Zenodo DOI: 10.5281/zenodo.25258596](https://doi.org/10.5281/zenodo.25258596).
