# DOT Spherical VecDB

[![Zenodo](https://zenodo.org/badge/DOI/10.5281/zenodo.25182862.svg)](https://doi.org/10.5281/zenodo.25182862) [![Hexagon](https://img.shields.io/badge/Hexagon-2612.00749v1-blue.svg)](https://hexagonmath.org/abs/2612.00749v1) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Russian README](README_RU.md)** · **[Technical Note (EN)](docs/TECHNICAL_NOTE_EN.md)** · **[Техническая записка (RU)](docs/TECHNICAL_NOTE_RU.md)** · **[License](LICENSE)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Preprint:** [Hexagon 2612.00749v1](https://hexagonmath.org/abs/2612.00749v1) · [Zenodo v2.2.0: 10.5281/zenodo.25182862](https://doi.org/10.5281/zenodo.25182862) (Concept [10.5281/zenodo.24958495](https://doi.org/10.5281/zenodo.24958495)) · **Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Related Release:** [Cuckoo v2 (Qwen3.8-27B)](https://github.com/Nondual-Observer/cuckoo-v2)  
> **Patent Pending (FIPS, RU):** Application No. 2026138011 (priority date December 6, 2026). **No patent license is granted for commercial use.**

Data-free, zero-padding orthogonal spherical vector codec and native C++17 search engine with zero external C++ dependencies (ARM64 NEON, x86_64 AVX2, and portable C++17). The engine includes three pure-CPU index layers: flat 4-bit and 1-bit-to-4-bit cascade scan (`SphericalIndex`), multi-probe partitioned inverted file (`SphericalIVFIndex`), and a multi-layer compressed-domain proximity graph built and searched directly on packed 4-bit codes with zero 32-bit vectors in memory (`SphericalHNSWIndex`), plus ready adapters for VIBE, VectorDBBench, ann-benchmarks, and the SISAP Indexing Challenge.

- **Zero padding across all 256 multiples of 32 up to 8192:** self-inverse Paley Type-II matrices ($H_{12}$ over $\mathbb{F}_5$, $H_{20}$ over $\mathbb{F}_9$, $H_{52}$ over $\mathbb{F}_{25}$, and two-block orthogonal seam factorization) cover 384, 512, 768, 1024, 1408, 1536, 1664, 2560, 3072, 3584, 5120, and 8192 without the 33 – 60% memory waste of dyadic $2^k$ Walsh-Hadamard transforms.
- **Anisotropic polar cone and lattice residual:** subtracting the global embedding pole into one 16-bit scalar before Paley-II rotation lifts raw 4-bit top-10 recall on real OpenAI 1536d vectors from 94.7% to 96.8%, while an optional 1-bit-per-dimension $E_8$-240 residual reaches 97.3% at 5.03 bits per dimension (still smaller than $2^k$-padded 4-bit codes at 5.34 bits per dimension).
- **In-register SIMD lookup and zero-byte MIPS:** the 16-level spherical grid fits inside a single 128-bit SIMD register (`vqtbl1q_s8` / `_mm256_shuffle_epi8`), and inner-product norms fold directly into the existing 16-bit scale with 0 extra bytes per vector.

Mathematical derivations, SIMD kernel layouts, and quantization ablations are documented in **[the Technical Note (EN)](docs/TECHNICAL_NOTE_EN.md)**.

## Zero-Padding Memory Footprint

![Index memory footprint across four embedding widths (EN)](cards/card_vecdb_01_ram_padding_en.png)

Standard fast Hadamard quantizers require dimensions of the form $2^k$ and must pad 768d to 1024, 1536d to 2048, and 2560d to 4096. Paley Type-II factorization ($Q_D = H_m \otimes H_{2^k}$) rotates the native dimension in $O(D \log D)$ operations with zero dummy coordinates, saving 25.0% RAM on 768d, 1536d, and 3072d and 37.5% RAM on 2560d and 5120d.

| Embedding Width | Paley-II Structure | 1M Flat 4-Bit, GB | Savings vs $2^k$ FWHT |
| :---: | :---: | :---: | :---: |
| 768 | $H_{12} \otimes H_{64}$ ($\mathbb{F}_5$) | **0.39** | **-25.0%** (vs 0.52) |
| 1536 | $H_{12} \otimes H_{128}$ ($\mathbb{F}_5$) | **0.77** | **-25.0%** (vs 1.03) |
| 2560 | $H_{20} \otimes H_{128}$ ($\mathbb{F}_9$) | **1.28** | **-37.5%** (vs 2.05) |
| 3072 | $H_{12} \otimes H_{256}$ ($\mathbb{F}_5$) | **1.54** | **-25.0%** (vs 2.05) |

## Head-to-Head CPU Benchmarks (OpenAI 1536d, 0 GPU)

![Pareto frontier of query throughput vs top-10 recall on OpenAI 1536d (EN)](cards/card_vecdb_02_pareto_qps_en.png)

On real OpenAI 1536d embeddings (99,000 database vectors and 1,000 test queries on 8 CPU threads), unrotated scalar and 8-bit quantizers lose recall on sharp coordinate spikes (FAISS IVF-SQ4 caps at 77.3%, USearch 8-bit at 84.6%). Compared to $2^k$-padded FWHT HNSW (115 MB) and official Meta FAISS 1.16 rotated RaBitQ 4-bit (93 MB IVF / 102 MB HNSW), DOT Paley-II avoids both power-of-two padding and dense $D \times D$ query matrix multiplications, cutting single-query IVF median latency by 5.5x (0.28 ms vs 1.50 ms) and shifting the compressed Pareto curve upward in speed and memory.

| Engine (99K OpenAI 1536d) | Index RAM, MB ↓ | Recall@10, % ↑ | Throughput (8T), QPS ↑ |
| :--- | :---: | :---: | :---: |
| FAISS IVF-SQ4 (unrotated 4-bit) | 78.4 | 77.3 | 443 |
| FAISS IVF-PQ (4-bit) | 80.0 | 93.9 | 469 |
| FAISS IVF-RaBitQ (4-bit) | 93.0 | 95.3 | 6,177 |
| **DOT IVF-Paley4 (4-bit)** | **78.4** | **95.3** | **8,261** |
| $2^k$ FWHT HNSW-4bit (pad 2048) | 115.4 | 95.4 | 19,151 |
| FAISS HNSW-RaBitQ (4-bit) | 101.7 | 95.5 | 18,650 |
| **DOT HNSW-Paley4 (4-bit)** | **90.0** | **95.3** | **22,133** |
| **DOT HNSW-Paley4 + E8 (5-bit)** | **109.2** | **97.1** | **11,303** |
| **DOT HNSW-Paley4 + 16-bit rerank** | **394.2** | **98.1** | **17,580** |
| hnswlib (32-bit exact baseline) | 622.5 | 99.1 | 2,142 |

## Million-Vector Scaling and Zero-Byte MIPS (100% Real Embeddings)

![Million-vector search throughput and zero-byte MIPS on CPU (EN)](cards/card_vecdb_03_scale_1m_mips_en.png)

Evaluated strictly on genuine million-scale public embeddings with zero synthetic perturbations and 1,000 strictly disjoint real queries per dataset on 8 CPU cores (0% GPU, streamed in 25,000 to 50,000 row chunks):

| 1M Real Benchmark (8T CPU, 0% GPU) | Index RAM, MB ↓ | Recall@10, % ↑ | Throughput (8T), QPS ↑ |
| :--- | :---: | :---: | :---: |
| **OpenAI-1536 (999K DB + 1K Q)** · DOT Flat-Paley4 | **771.2** | **97.2** | 130 |
| OpenAI-1536 (1M) · FAISS IVF-RaBitQ (4-bit, C=1024) | 823.5 | 95.1 | 1,028 |
| **OpenAI-1536 (1M)** · **DOT IVF-Paley4 (4-bit, C=1024)** | **781.5** | **95.4** | **1,185** |
| OpenAI-1536 (1M) · FAISS HNSW-RaBitQ (4-bit, M=12) | 908.9 | 94.0 | 9,519 |
| **OpenAI-1536 (1M)** · **DOT HNSW-Paley4 (4-bit, M=12)** | **895.5** | **95.2** (93.8 / 95.8) | **9,209** (12,927 / 6,607) |
| **Cohere-768 (1M DB + 1K Q)** · DOT Flat-Paley4 | **388.0** | **96.5** | 234 |
| Cohere-768 (1M) · FAISS HNSW-RaBitQ (4-bit, M=12) | 518.7 | 85.6 | 14,623 |
| **Cohere-768 (1M)** · **DOT HNSW-Paley4 (4-bit, M=12)** | **494.3** | **93.9** (94.5) | **15,753** (11,873) |
| **Cohere-768 (1M Raw MIPS, 0 B norm)** · **DOT HNSW-Paley4** | **494.3** | **94.4** (95.0) | **17,114** (11,751) |

On real OpenAI 1536d (999,000 DB and 1,000 held-out queries from `Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M`, 6.14 GB in FP32), DOT IVF-Paley4 beats FAISS IVF-RaBitQ on memory, recall, and speed simultaneously (781.5 MB vs 823.5 MB, 95.4% vs 95.1%, 1,185 vs 1,028 QPS), while DOT HNSW-Paley4 reaches 95.8% where FAISS HNSW-RaBitQ caps at 94.0% (at matched 93.9% recall, DOT runs at 12,927 QPS and 0.44 ms single-thread latency vs 9,519 QPS and 1.05 ms). On real Cohere-768 (`cohere_medium_1m` from VectorDBBench, 1,000,000 DB and 1,000 queries, natural norms 12.3 – 17.5), APL polar-cone unwarping lifts DOT HNSW-Paley4 to 94.5% vs 85.6% for FAISS HNSW-RaBitQ, and raw 1M Zero-Byte MIPS hits 94.4% at 17,114 QPS (95.0% at 11,751 QPS; IVF 94.1% at 2,608 QPS) with 0 extra bytes per vector.

*Protocol: Apple M1 Max CPU (8 threads, ARM64 NEON SDOT, 0% GPU), real `Qdrant/dbpedia-entities-openai3-*` (Hugging Face) and VectorDBBench `cohere_medium_1m` (Cohere Embed v2 Wikipedia) embeddings against exact streaming 32-bit ground truth; raw certificates in [`bench_leaderboard_head_to_head.json`](benchmarks/results/bench_leaderboard_head_to_head.json) and [`bench_pack25_all4.json`](benchmarks/results/bench_pack25_all4.json).*

## Build, Quickstart, and Leaderboard Integrations

The build automatically compiles the bit-exact SIMD backend for the host processor (`arm64_neon_sdot`, `x86_64_avx2_pshufb`, or `portable_cpp17`) under `-Wall -Wextra -Wpedantic -Werror`.

```bash
make          # builds native ARM64 NEON or x86_64 AVX2 shared library
make test     # runs smoke suite + VIBE / VectorDBBench / ann-benchmarks / SISAP adapter tests
make bench    # runs multi-dimension pure-CPU speed benchmark

# Head-to-head CPU benchmark vs 2^k FWHT, FAISS RaBitQ, USearch, and hnswlib:
python3 benchmarks/bench_leaderboard_head_to_head.py

# SISAP Indexing Challenge runner (HDF5 / NPZ -> 1-based knns):
python3 integrations/sisap/run_sisap.py --dataset dataset.h5 --mode hnsw --output result.h5
```

```python
from spherical_index import SphericalHNSWIndex, SphericalIVFIndex, SphericalIndex

# 1. Compressed-domain HNSW graph (0 FP32 vectors in RAM, optional E8-240 residual):
hnsw = SphericalHNSWIndex(dim=1536, M=16, ef_construction=128, build_e8_residual=True)
hnsw.add(vectors_fp32, n_threads=8)
ids, scores = hnsw.search_batch(queries_fp32, top_k=10, ef_search=96, n_threads=8)
hnsw.save("./my_hnsw_index")

# 2. Partitioned IVF-Paley4 index (low single-query latency, 1-bit intra-list prefilter):
ivf = SphericalIVFIndex(dim=1536, nlist=256, metric="mips")
ivf.add(vectors_fp32, n_threads=8)
ids, scores = ivf.search_batch(queries_fp32, top_k=10, nprobe=32, n_threads=8)
```

## Repository Structure

- `paley_core.py`: self-inverse Paley Type-II matrices ($\mathbb{F}_5, \mathbb{F}_9, \mathbb{F}_{25}$), two-block orthogonal seam decomposition, and $E_8$-240 root codebook.
- `include/dot_sph/` & `src/c_api.cpp`: modular C++17 headers (`paley.hpp`, `simd_kernels.hpp`, `codec.hpp`, `io_mmap.hpp`, `flat_index.hpp`, `ivf_index.hpp`, `hnsw_index.hpp`) and stable C99 ABI (`c_api.h`).
- `spherical_index.py` & `benchmark_cli.py`: Python API for flat, IVF, and HNSW indices plus CLI runner.
- `integrations/`: drop-in adapters and container recipes for VIBE, VectorDBBench, ann-benchmarks, and the SISAP Indexing Challenge.
- `cards/`, `benchmarks/`, `docs/`, & `tests/`: bilingual canonical charts, reproducible JSON certificates, [Technical Note](docs/TECHNICAL_NOTE_EN.md), and unit tests.

## Supporting the Research

This is an independent open research project. Support goes toward compute and ongoing work on spherical compression, long-context inference, and open evaluation.

| Currency | Network | Address |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## License & Patent Notice

Code, algorithms, and documentation are released under the **DOT Spherical VecDB Non-Commercial Research License v1.0** ([`LICENSE`](LICENSE)) for non-commercial research and personal evaluation only. **No patent license is granted for commercial use.** Covered by pending Russian Patent Application No. 2026138011 (priority date December 6, 2026, FIPS).
