# DOT Spherical VecDB

[![Zenodo](https://zenodo.org/badge/DOI/10.5281/zenodo.25258596.svg)](https://doi.org/10.5281/zenodo.25258596) [![Hexagon](https://img.shields.io/badge/Hexagon-2612.00749v1-blue.svg)](https://hexagonmath.org/2612.00749v1) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Russian README](README_RU.md)** · **[Release Article (EN)](article/ARTICLE_EN.md)** · **[Статья о релизе (RU)](article/ARTICLE_RU.md)** · **[Technical Note (EN)](docs/TECHNICAL_NOTE_EN.md)** · **[Техническая записка (RU)](docs/TECHNICAL_NOTE_RU.md)** · **[License](LICENSE)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Preprint:** [Hexagon 2612.00749v1](https://hexagonmath.org/2612.00749v1) · [Zenodo: 10.5281/zenodo.25258596](https://doi.org/10.5281/zenodo.25258596) (Concept [10.5281/zenodo.24958495](https://doi.org/10.5281/zenodo.24958495)) · **Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Related Release:** [Cuckoo v2 (Qwen3.8-27B)](https://github.com/Nondual-Observer/cuckoo-v2)  
> **Patent Pending (FIPS, RU):** Application No. 2026138011 (priority date December 6, 2026). **No patent license is granted for commercial use.**

**DOT Spherical VecDB v2.4.0** is a training-free, zero-padding 4-bit spherical vector codec and standalone C++17 search engine with zero external C++ dependencies (runtime CPUID / HWCAP dispatch across ARM64 NEON, x86_64 AVX2, Windows MSVC, and bit-exact portable C++17 behind a 74-symbol C99 ABI). It provides three pure-CPU search tiers (flat, IVF, and HNSW with transactional OOM rollback), Gram-Schmidt orthogonalized 1-bit $E_8$-240 residual reranking, 64-byte aligned zero-copy `mmap` persistence (`SVDB3` with 64-bit FNV-1a integrity verification), and packaged adapters for VIBE, VectorDBBench, ann-benchmarks, and SISAP.

- **Zero padding on 256 widths up to 8192:** Paley Type-II orthogonal matrices ($H_{12}, H_{20}, H_{52}$ and a two-block seam) cover 384, 768, 1536, 2560, 3072, 5120, and 8192 with 0% padding waste (saving 25% to 37.5% RAM over dyadic $2^k$ Hadamard transforms).
- **Compressed-domain speed and polar-cone recall:** all 16 spherical levels sit in one 128-bit SIMD register with zero float unpacking; polar-cone unwarping lifts raw 4-bit recall on real embeddings by 2 – 9 percentage points, and optional 1-bit $E_8$-240 residuals reach 97.3 – 97.5%.
- **Zero-byte MIPS and `SVDB3` zero-copy `mmap`:** inner-product norms fold into the existing 16-bit scale (0 extra bytes per vector), and persisted indices open via `mmap` in 0.5 – 0.8 ms at 99K and 9.8 – 17.3 ms at 1M vectors (`verify_crc=False`).

Full analysis, method comparisons, and limitations live in **[the Release Article (EN)](article/ARTICLE_EN.md)**; mathematical derivations and `SVDB3` layouts live in **[the Technical Note (EN)](docs/TECHNICAL_NOTE_EN.md)**.

## Zero-Padding Memory Footprint

![Index memory footprint across four embedding widths (EN)](cards/card_vecdb_01_ram_padding_en.png)

*Removing power-of-two padding saves 25.0% RAM on 768d, 1536d, and 3072d and 37.5% on 2560d: one million 1536d vectors fit in 0.77 GB instead of 1.03 GB ($2^k$ FWHT) or 6.14 GB (FP32).*

## Head-to-Head CPU Benchmarks (99K OpenAI 1536d)

![Pareto frontier of query throughput vs top-10 recall on OpenAI 1536d (EN)](cards/card_vecdb_02_pareto_qps_en.png)

*Both DOT HNSW and DOT IVF run above both 4-bit Meta FAISS 1.16 RaBitQ curves across 90 – 97.5% recall: at 95.3 – 95.8% R@10, DOT IVF reaches 22,829 QPS (2.96x faster than FAISS IVF-RaBitQ at 7,707 QPS) and DOT HNSW reaches 29,793 QPS (1.78x faster than FAISS HNSW-RaBitQ at 16,698 QPS).*

| Engine (99K OpenAI 1536d, 8T CPU) | Memory, MB ↓ | Recall@10, % ↑ | Throughput, QPS ↑ |
| :--- | ---: | ---: | ---: |
| FAISS IVF-SQ4 (unrotated 4-bit) | 78.4 | 77.3 | 374 |
| USearch HNSW (8-bit) | 286.3 | 84.6 | 9,572 |
| FAISS IVF-RaBitQ (4-bit, nprobe 32) | 93.0 | 95.3 | 7,707 |
| **DOT IVF-Paley4 (4-bit, nprobe 40)** | **78.4** | **95.8** | **22,829** |
| FAISS HNSW-RaBitQ (4-bit, ef 160) | 101.7 | 95.5 | 16,698 |
| $2^k$ FWHT HNSW (4-bit, pad 2048) | 115.5 | 95.1 | 27,417 |
| **DOT HNSW-Paley4 (4-bit, ef 64)** | **90.1** | **95.3** | **29,793** |
| **DOT HNSW-Paley4 + E8 (5-bit, ef 160)** | **109.3** | **97.3** | **12,063** |
| **DOT HNSW-Paley4 + FP16 rerank (ef 48)** | **394.2** | **98.1** | **21,041** |
| hnswlib HNSW (32-bit exact, ef 160) | 622.5 | 99.1 | 2,156 |

## Million-Vector Scaling and Zero-Byte MIPS

![Million-vector search throughput and zero-byte MIPS on CPU (EN)](cards/card_vecdb_03_scale_1m_mips_en.png)

*On genuine million-scale corpora (0 synthetic vectors, 0 MB swap), DOT IVF beats FAISS IVF across all 5 points on OpenAI-1536 (2.1x faster at 95.6% recall) and DOT HNSW lifts Cohere-768 recall from 85.6% to 94.2% via polar-cone unwarping. On Cohere-768 IVF at low nprobe 16 and 32, FAISS leads recall by 0.3 – 0.5 pp while trailing 1.7x in QPS; from nprobe 64 upward, DOT leads on every metric.*

| 1M Real Benchmark (8T CPU, 0% GPU) | Memory, MB ↓ | Recall@10, % ↑ | Throughput, QPS ↑ |
| :--- | ---: | ---: | ---: |
| OpenAI-1536 · DOT Flat-Paley4 | 771.2 | **97.2** | 353 |
| OpenAI-1536 · FAISS IVF-RaBitQ (nprobe 96) | 823.5 | 95.1 | 1,594 |
| **OpenAI-1536 · DOT IVF-Paley4 (nprobe 96)** | **781.5** | **95.6** | **3,402** |
| OpenAI-1536 · FAISS HNSW-RaBitQ (M 12, ef 240) | 908.9 | 94.0 | 7,605 |
| **OpenAI-1536 · DOT HNSW-Paley4 (M 12, ef 96 / 240)** | **877.5** | **93.6 / 95.6** | **14,307 / 6,064** |
| Cohere-768 · FAISS IVF-RaBitQ (nprobe 64) | 424.5 | 95.2 | 3,004 |
| **Cohere-768 · DOT IVF-Paley4 (nprobe 64)** | **395.1** | **95.4** | **5,608** |
| Cohere-768 · FAISS HNSW-RaBitQ (M 12, ef 240) | 518.7 | 85.6 | 12,080 |
| **Cohere-768 · DOT HNSW-Paley4 (M 12, ef 160 / 240)** | **494.4** | **93.4 / 94.2** | **13,072 / 8,163** |
| **Cohere-768 MIPS (0 B) · DOT HNSW-Paley4 (ef 160)** | **494.4** | **94.4** | **15,128** |

*Protocol: Apple M1 Max CPU (8 threads, ARM64 NEON SDOT, 0% GPU), `Qdrant/dbpedia-entities-openai3-*` and VectorDBBench `cohere_medium_1m` against exact streaming FP32 ground truth; certificates in [`bench_leaderboard_head_to_head.json`](benchmarks/results/bench_leaderboard_head_to_head.json) and [`bench_svdb3_mmap_v230.json`](benchmarks/results/bench_svdb3_mmap_v230.json).*

## Install and Quickstart

```bash
pip install .                          # core library + py3-none native runtime-SIMD wheel
pip install -e ".[dev,vectordbbench]"  # full development, adapter, and test dependencies
# Or standalone C++17 + sanitizer / test suite:
make && make test                      # compiles with -Werror + runtime SIMD dispatch and runs C++17 & Python tests
DOT_SPH_FORCE_PORTABLE=1 make test     # forces bit-exact portable C++17 backend at runtime
```

```python
from spherical_index import SphericalHNSWIndex, SphericalIVFIndex

# 1. Compressed-domain HNSW (0 FP32 vectors in RAM + optional E8-240 residual):
hnsw = SphericalHNSWIndex(dim=1536, M=16, ef_construction=128, build_e8_residual=True)
hnsw.add(vectors_fp32, n_threads=8)
ids, scores = hnsw.search_batch(queries_fp32, top_k=10, ef_search=96, n_threads=8)
hnsw.save("./my_hnsw_index")
hnsw_mm = SphericalHNSWIndex.load("./my_hnsw_index", mmap=True)

# 2. List-major IVF-Paley4 with zero-byte MIPS:
ivf = SphericalIVFIndex(dim=1536, nlist=256, metric="mips")
ivf.add(vectors_fp32, n_threads=8)
ids, scores = ivf.search_batch(queries_fp32, top_k=10, nprobe=32, n_threads=8)
```

For C, C++, Rust, or Go embedding, link against the 74-symbol C99 interface in [`include/dot_sph/c_api.h`](include/dot_sph/c_api.h) or include the project directly via CMake `add_subdirectory`.

Memory columns in benchmark tables report logical index payload (`payload_bytes`), while process Peak RSS is printed separately in [`benchmark_cli.py`](benchmark_cli.py). For Python multiprocessing, prefer `spawn` or `forkserver` over POSIX fork during active index operations.

## Repository Structure

- `include/dot_sph/` & `src/`: modular C++17 engine (`paley.hpp`, `simd_kernels.hpp`, `codec.hpp`, `io_mmap.hpp`, `flat_index.hpp`, `ivf_index.hpp`, `hnsw_index.hpp`, `thread_pool.hpp`), isolated runtime-SIMD units (`simd_dispatch.cpp`, `simd_neon.cpp`, `simd_avx2.cpp`), and stable 74-symbol C99 ABI (`c_api.h`, `c_api.cpp`).
- `spherical_index.py`, `paley_core.py`, & `benchmark_cli.py`: Python SDK (SplitMix64-matched with C++), Paley Type-II reference transforms, and CLI benchmark tool.
- `article/` & `docs/`: full release articles ([EN](article/ARTICLE_EN.md), [RU](article/ARTICLE_RU.md)) and mathematical technical specifications ([EN](docs/TECHNICAL_NOTE_EN.md), [RU](docs/TECHNICAL_NOTE_RU.md)).
- `integrations/`: packaged adapters and container specs for VIBE, VectorDBBench, ann-benchmarks, and SISAP.
- `cards/`, `benchmarks/`, `fuzz/`, & `tests/`: canonical charts, reproducible JSON certificates, libFuzzer `SVDB3` loader harness, C++17 OOM/sanitizer suites, and Python regression tests.

## Citation

```bibtex
@software{zhuk2026dotsphericalvecdb,
  author       = {Zhuk, Igor M.},
  title        = {DOT Spherical VecDB: Training-Free Paley Type-II Orthogonal Spherical Vector Codec and Zero-Unpack SIMD Engine},
  version      = {2.4.0},
  year         = {2026},
  doi          = {10.5281/zenodo.25258596},
  url          = {https://github.com/Nondual-Observer/dot-spherical-vecdb}
}
```

## Supporting the Research

This is an independent open research project. Support goes toward compute and ongoing work on spherical compression, long-context inference, and open evaluation.

| Currency | Network | Address |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## License & Patent Notice

Code, algorithms, `SVDB3` format, and documentation are released under the **DOT Spherical VecDB Non-Commercial Research License v1.0** ([`LICENSE`](LICENSE)) for non-commercial research and personal evaluation only. **No patent license is granted for commercial use.** Covered by pending Russian Patent Application No. 2026138011 (priority date December 6, 2026, FIPS).
