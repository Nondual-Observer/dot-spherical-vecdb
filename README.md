# DOT Spherical VecDB

[![Zenodo](https://zenodo.org/badge/DOI/10.5281/zenodo.24958496.svg)](https://doi.org/10.5281/zenodo.24958496) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Russian README](README_RU.md)** · **[Technical Note (EN)](docs/TECHNICAL_NOTE_EN.md)** · **[Техническая записка (RU)](docs/TECHNICAL_NOTE_RU.md)** · **[License](LICENSE)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Preprint (Zenodo):** [10.5281/zenodo.24958496](https://doi.org/10.5281/zenodo.24958496) · **Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Related Release:** [Cuckoo v2 (Qwen3.8-27B)](https://github.com/Nondual-Observer/cuckoo-v2)  
> **Patent Pending (FIPS, RU):** Application No. 2026138011 (priority date December 6, 2026). **No patent license is granted for commercial use.**

Prototype data-free, zero-padding orthogonal spherical vector codec and native C++17 brute-force SIMD search engine (ARM64 NEON, x86_64 AVX2, portable C++17). This repository provides the core codec, reference implementation, and reproducible benchmarks on real OpenAI embeddings (without an HNSW graph layer or distributed server wrapper).

- **Zero padding on dominant dimensions:** non-power-of-two self-inverse Paley Type-II matrices ($H_{12}$ over $\mathbb{F}_5$, $H_{20}$ over $\mathbb{F}_9$) cover 768, 1536, 2560, 3072, and 5120 without the 33..60% RAM waste of dyadic FWHT.
- **Training-free spherical compression:** a single orthogonal rotation reduces kurtosis on real OpenAI 1536d embeddings from 258.6 to 2.65 and compresses vectors by 8x (734 MiB for 1M vectors vs. 5.72 GiB in FP32) with zero streaming drift.
- **Single-register zero-unpack SIMD and zero-byte MIPS:** the 16-level Lloyd-Max grid stays resident in one 128-bit register, a 1-bit -> 4-bit cascade scans 1M vectors in 3.0 ms on CPU, and MIPS norms fold directly into the existing `__fp16` scalar (0 extra bytes).

Mathematical derivations, SIMD kernel layout, and full quantization ablations are documented in **[the Technical Note (EN)](docs/TECHNICAL_NOTE_EN.md)**.

## Zero-Padding Paley Type-II Factorization

| Dimension $D$ | Representative Embedding Models | Factorization $Q_D = H_m \otimes H_{2^k}$ | Our Padding | Standard FWHT Waste |
| :---: | :--- | :---: | :---: | :---: |
| 768 | BERT / BGE / Nomic / E5 | $H_{12} \otimes H_{64}$ ($\mathbb{F}_5$) | **0%** | +33.3% (to 1024) |
| 1536 | OpenAI `text-embedding-3-small` | $H_{12} \otimes H_{128}$ ($\mathbb{F}_5$) | **0%** | +33.3% (to 2048) |
| 2560 | Qwen3-Embedding-4B / MRL-2560 | $H_{20} \otimes H_{128}$ ($\mathbb{F}_9$) | **0%** | +60.0% (to 4096) |
| 3072 | OpenAI `text-embedding-3-large` | $H_{12} \otimes H_{256}$ ($\mathbb{F}_5$) | **0%** | +33.3% (to 4096) |
| 5120 | Large 27B LLM hidden width | $H_{20} \otimes H_{256}$ ($\mathbb{F}_9$) | **0%** | +60.0% (to 8192) |

## Benchmarks on Real OpenAI Embeddings (CPU, 0 GPU)

| OpenAI Suite ($D$) | 4-Bit RAM (vs. $2^k$ / FP32), MiB ↓ | R@10, % ↑ | R@10 (rerank 100), % ↑ | Median (8T), ms ↓ | Speedup vs. $2^k$ / FP32 ↑ |
| :--- | :---: | ---: | ---: | ---: | :---: |
| `3-small` MRL (768, 99K) | **36.4** (48.5 / 290.0) | 91.5 | **100.0** | **0.70** | **1.29x** / 3.96x |
| `3-small` (1536, 99K) | **72.7** (96.9 / 580.1) | 94.7 | **100.0** | **1.04** | **1.75x** / 5.29x |
| `3-large` MRL (2560, 39K) | **47.7** (76.3 / 380.9) | 97.6 | **100.0** | **0.95** | **3.33x** / 4.30x |
| `3-large` (3072, 39K) | **57.2** (76.3 / 457.0) | 97.7 | **100.0** | **1.01** | **3.12x** / 4.29x |

At **1,000,000 vectors (1536d, 8 CPU threads, brute-force scan)**, 4-bit zero-unpack uses **734.3 MiB** (7.98x smaller than FP32) at **7.56 ms** median (132.3 QPS); the 1-bit -> 4-bit cascade ($M = 500$) drops latency to **3.01 ms** (332.5 QPS, 2.51x speedup); 1-bit Popcount uses **185.0 MiB** at **2.78 ms** (360.2 QPS). Streaming ingestion (50K + 49K) runs at 21,800 vec/s and matches one-shot codes bitwise; zero-overhead MIPS reaches R@10 = 94.9% (100.0% after rerank 100) in 1.20 ms.

*Setup: Apple M1 Max CPU (ARM64 NEON, 0 GPU), real `Qdrant/dbpedia-entities-openai3-*` embeddings, exact FP32 ground truth; raw logs in [`bench_pack25_all4.json`](benchmarks/results/bench_pack25_all4.json), [`bench_neon_results.json`](benchmarks/results/bench_neon_results.json), and [`bench_recall_results.json`](benchmarks/results/bench_recall_results.json).*

## Build and Quickstart

The build automatically selects the bit-exact backend for your CPU: `arm64_neon_sdot` (Apple Silicon / ARM64), `x86_64_avx2_pshufb` (Intel / AMD), or `portable_cpp17` (`make portable`).

```bash
make          # auto-detects ARM64 NEON or x86_64 AVX2 (or make portable)
make test     # offline tests: Paley-II (768..5120), Cosine, cascade, streaming, MIPS
make bench    # 5-second CPU benchmark (768, 1536, 2560, 3072)

# Benchmark directly on your own .npy embeddings:
python3 benchmark_cli.py --input my_db.npy --queries-file my_queries.npy --metric mips

# Cross-platform CMake build (Windows / Linux / macOS):
cmake -B build && cmake --build build --config Release
```

```python
from spherical_index import SphericalIndex

index = SphericalIndex(dim=1536)          # zero padding: H_12 x H_128
index.add(vectors_fp32)                   # training-free indexing
ids, scores = index.search(query_fp32, top_k=10, n_threads=8)
index.save("./my_index")
```

## Repository Structure

- `paley_core.py`: self-inverse Paley Type-II matrices ($H_{12}, H_{20}$) and data-free spherical encoders.
- `sph_vecdb_neon.cpp`: native C++17 SIMD engine (ARM64 NEON, x86_64 AVX2, Portable C++17).
- `spherical_index.py` & `benchmark_cli.py`: Python API (`SphericalIndex`) and CLI benchmark tool.
- `docs/`: technical specification ([EN](docs/TECHNICAL_NOTE_EN.md), [RU](docs/TECHNICAL_NOTE_RU.md)).
- `benchmarks/` & `tests/`: reproducible benchmarks, raw JSON certificates, and offline smoke suite `tests/test_smoke.py`.

## Supporting the Research

This is an independent open research project. Support goes toward compute and ongoing work on spherical compression, long-context inference, and open evaluation.

| Currency | Network | Address |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## License & Patent Notice

Code, algorithms, and documentation are released under the **DOT Spherical VecDB Non-Commercial Research License v1.0** ([`LICENSE`](LICENSE)) for non-commercial research and personal evaluation only. **No patent license is granted for commercial use.** Covered by pending Russian Patent Application No. 2026138011 (priority date December 6, 2026, FIPS).
