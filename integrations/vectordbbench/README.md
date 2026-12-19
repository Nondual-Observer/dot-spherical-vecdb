# DOT Spherical VecDB Client for VectorDBBench

Pure-CPU zero-dependency C++17 client integrating **DOT Spherical VecDB** into [zilliztech/VectorDBBench](https://github.com/zilliztech/VectorDBBench) (COSINE and IP/MIPS metrics, single-query search, batch search, and multi-process index persistence).

## Installation

Clone and build the native C++17 shared library (ARM64 NEON, x86_64 AVX2, or portable C++17):

```bash
git clone --branch v2.4.0 https://github.com/Nondual-Observer/dot-spherical-vecdb.git /opt/dot-spherical-vecdb
cd /opt/dot-spherical-vecdb && make
export PYTHONPATH="/opt/dot-spherical-vecdb:${PYTHONPATH}"
```

Or pass a local storage directory via `--db-path` with `/opt/dot-spherical-vecdb` on `PYTHONPATH`:

```bash
vectordbbench dotsphericalvecdb \
  --case-type Performance1536D500K \
  --mode hnsw \
  --M 16 \
  --ef-search 128 \
  --e8-residual \
  --rerank-k 128 \
  --task-label dot_v240 \
  --db-label hnsw_paley4_e8
```

## License and Patent Notice

DOT Spherical VecDB is released under the **DOT Spherical VecDB Non-Commercial Research License v1.0** (`LICENSE`). **No patent license is granted for commercial use.** Covered by Russian Patent Application No. 2026138011 (priority date December 6, 2026).
