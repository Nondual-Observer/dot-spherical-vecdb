# DOT Spherical VecDB

[![Zenodo](https://zenodo.org/badge/DOI/10.5281/zenodo.25258596.svg)](https://doi.org/10.5281/zenodo.25258596) [![Hexagon](https://img.shields.io/badge/Hexagon-2612.00749v1-blue.svg)](https://hexagonmath.org/2612.00749v1) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Статья о релизе (RU)](article/ARTICLE_RU.md)** · **[Release Article (EN)](article/ARTICLE_EN.md)** · **[Техническая записка (RU)](docs/TECHNICAL_NOTE_RU.md)** · **[Technical Note (EN)](docs/TECHNICAL_NOTE_EN.md)** · **[Лицензия](LICENSE)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Препринт:** [Hexagon 2612.00749v1](https://hexagonmath.org/2612.00749v1) · [Zenodo: 10.5281/zenodo.25258596](https://doi.org/10.5281/zenodo.25258596) (Concept [10.5281/zenodo.24958495](https://doi.org/10.5281/zenodo.24958495)) · **Теория (ТНР):** [Том I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Том II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Связанный релиз:** [Cuckoo v2 (Qwen3.8-27B)](https://github.com/Nondual-Observer/cuckoo-v2)  
> **Патентная заявка РФ (ФИПС):** № 2026138011 (приоритет 06.12.2026). **No patent license is granted for commercial use.**

**DOT Spherical VecDB v2.4.0** объединяет бездатасетный сферический 4-битный векторный кодек без дополнения нулями и автономный поисковый движок на чистом C++17 без внешних библиотек (runtime CPUID / HWCAP диспетчеризация между ARM64 NEON, x86_64 AVX2, Windows MSVC и битово-эквивалентным переносимым C++17 за стабильным C99-интерфейсом на 74 функции). В комплекте три уровня чистого CPU-поиска (плоский, кластерный IVF и графовый HNSW с транзакционным откатом при OOM), ортогонализованная по Граму-Шмидту 1-битная дооценка остатка $E_8$-240, бинарный контейнер `SVDB3` с прямым отображением в память (`mmap`) и проверкой целостности 64-битным FNV-1a, а также упакованные в пакет адаптеры для VIBE, VectorDBBench, ann-benchmarks и SISAP.

- **Нулевой паддинг на 256 ширинах до 8192:** ортогональные матрицы Пэли II ($H_{12}, H_{20}, H_{52}$ и двухблочный шов) покрывают 384, 768, 1536, 2560, 3072, 5120 и 8192 без пустых координат, экономя 25 – 37,5% памяти против двоичного $2^k$ FWHT.
- **Поиск на месте и полярный конус:** 16 уровней сетки хранятся в одном 128-битном SIMD-регистре без распаковки во float; вычитание полярного конуса поднимает полноту 4-битного поиска на 2 – 9 п.п., а опциональный 1-битный остаток $E_8$-240 доводит её до 97,3 – 97,5%.
- **MIPS за 0 байт и быстрый старт `SVDB3`:** нормы векторов для скалярного произведения вплавляются в базовый 16-битный масштаб (0 лишних байт), а открытие индекса через `mmap` занимает 0,5 – 0,8 мс на 99K и 9,8 – 17,3 мс на 1M векторов (`verify_crc=False`).

Полный разбор архитектуры, сравнение с близкими методами и ограничения собраны в **[Статье о релизе (RU)](article/ARTICLE_RU.md)**, а формулы и разметка `SVDB3` вынесены в **[Техническую записку (RU)](docs/TECHNICAL_NOTE_RU.md)**.

## Память без дополнения нулями

![Объём памяти на миллион векторов на четырёх размерностях (RU)](cards/card_vecdb_01_ram_padding_ru.png)

*Отказ от двоичного дополнения экономит 25,0% ОЗУ на 768d, 1536d и 3072d и 37,5% на 2560d: миллион векторов 1536d занимает 0,77 ГБ вместо 1,03 ГБ ($2^k$ FWHT) и 6,14 ГБ (FP32).*

## Прямое сравнение на CPU (99K OpenAI 1536d)

![Кривая Парето скорости и полноты R@10 на OpenAI 1536d (RU)](cards/card_vecdb_02_pareto_qps_ru.png)

*Обе ветки нашего движка идут выше обеих 4-битных веток Meta FAISS 1.16 RaBitQ в диапазоне полноты 90 – 97,5%: при 95,3 – 95,8% R@10 индекс DOT IVF выдаёт 22 829 зап/с (в 2,96 раза быстрее FAISS IVF-RaBitQ на 7 707 зап/с), а DOT HNSW выдаёт 29 793 зап/с (в 1,78 раза быстрее FAISS HNSW-RaBitQ на 16 698 зап/с).*

| Движок (99K OpenAI 1536d, 8 потоков CPU) | Память, МБ ↓ | Полнота R@10, % ↑ | Поток, зап/с ↑ |
| :--- | ---: | ---: | ---: |
| FAISS IVF-SQ4 (4-бит без поворота) | 78,4 | 77,3 | 374 |
| USearch HNSW (8-бит) | 286,3 | 84,6 | 9 572 |
| FAISS IVF-RaBitQ (4-бит, nprobe 32) | 93,0 | 95,3 | 7 707 |
| **DOT IVF-Paley4 (4-бит, nprobe 40)** | **78,4** | **95,8** | **22 829** |
| FAISS HNSW-RaBitQ (4-бит, ef 160) | 101,7 | 95,5 | 16 698 |
| $2^k$ FWHT HNSW (4-бит, паддинг 2048) | 115,5 | 95,1 | 27 417 |
| **DOT HNSW-Paley4 (4-бит, ef 64)** | **90,1** | **95,3** | **29 793** |
| **DOT HNSW-Paley4 + E8 (5-бит, ef 160)** | **109,3** | **97,3** | **12 063** |
| **DOT HNSW-Paley4 + FP16 дооценка (ef 48)** | **394,2** | **98,1** | **21 041** |
| hnswlib HNSW (32-бит эталон, ef 160) | 622,5 | 99,1 | 2 156 |

## Масштаб 1 миллиона векторов и нуль-байтовый MIPS

![Скорость поиска на миллионе реальных векторов и в ненормированном MIPS на CPU (RU)](cards/card_vecdb_03_scale_1m_mips_ru.png)

*На чистых миллионных наборах (0 синтетики, 0 МБ свопа) DOT IVF обходит FAISS IVF во всех 5 точках OpenAI-1536 (в 2,1 раза быстрее на 95,6% полноты), а DOT HNSW поднимает полноту на Cohere-768 с 85,6% до 94,2% за счёт полярного конуса. На Cohere-768 IVF при малых nprobe 16 и 32 полнота FAISS выше на 0,3 – 0,5 п.п. при скорости в 1,7 раза ниже; начиная с nprobe 64 наш индекс впереди по всем показателям.*

| Миллионный реальный тест (8 потоков CPU, 0% GPU) | Память, МБ ↓ | Полнота R@10, % ↑ | Поток, зап/с ↑ |
| :--- | ---: | ---: | ---: |
| OpenAI-1536 · DOT Flat-Paley4 | 771,2 | **97,2** | 353 |
| OpenAI-1536 · FAISS IVF-RaBitQ (nprobe 96) | 823,5 | 95,1 | 1 594 |
| **OpenAI-1536 · DOT IVF-Paley4 (nprobe 96)** | **781,5** | **95,6** | **3 402** |
| OpenAI-1536 · FAISS HNSW-RaBitQ (M 12, ef 240) | 908,9 | 94,0 | 7 605 |
| **OpenAI-1536 · DOT HNSW-Paley4 (M 12, ef 96 / 240)** | **877,5** | **93,6 / 95,6** | **14 307 / 6 064** |
| Cohere-768 · FAISS IVF-RaBitQ (nprobe 64) | 424,5 | 95,2 | 3 004 |
| **Cohere-768 · DOT IVF-Paley4 (nprobe 64)** | **395,1** | **95,4** | **5 608** |
| Cohere-768 · FAISS HNSW-RaBitQ (M 12, ef 240) | 518,7 | 85,6 | 12 080 |
| **Cohere-768 · DOT HNSW-Paley4 (M 12, ef 160 / 240)** | **494,4** | **93,4 / 94,2** | **13 072 / 8 163** |
| **Cohere-768 MIPS (0 Б) · DOT HNSW-Paley4 (ef 160)** | **494,4** | **94,4** | **15 128** |

*Протокол: Apple M1 Max CPU (8 потоков, ARM64 NEON SDOT, 0% GPU), `Qdrant/dbpedia-entities-openai3-*` и VectorDBBench `cohere_medium_1m`, точный потоковый эталон FP32; сертификаты в [`bench_leaderboard_head_to_head.json`](benchmarks/results/bench_leaderboard_head_to_head.json) и [`bench_svdb3_mmap_v230.json`](benchmarks/results/bench_svdb3_mmap_v230.json).*

## Установка и быстрый старт

```bash
pip install .                          # базовый пакет и py3-none wheel с runtime SIMD-диспетчеризацией
pip install -e ".[dev,vectordbbench]"  # полное окружение разработки, адаптеров и всех тестов
# Или автономная сборка C++17 и прогон тестов:
make && make test                      # компиляция с -Werror и запуск C++17 и Python тестов
DOT_SPH_FORCE_PORTABLE=1 make test     # принудительный запуск переносимого C++17 ядра в рантайме
```

```python
from spherical_index import SphericalHNSWIndex, SphericalIVFIndex

# 1. Граф HNSW над 4-бит кодами (0 32-битных векторов в ОЗУ + опциональный остаток E8-240):
hnsw = SphericalHNSWIndex(dim=1536, M=16, ef_construction=128, build_e8_residual=True)
hnsw.add(vectors_fp32, n_threads=8)
ids, scores = hnsw.search_batch(queries_fp32, top_k=10, ef_search=96, n_threads=8)
hnsw.save("./my_hnsw_index")
hnsw_mm = SphericalHNSWIndex.load("./my_hnsw_index", mmap=True)

# 2. Кластерный индекс IVF-Paley4 с нуль-байтовым MIPS:
ivf = SphericalIVFIndex(dim=1536, nlist=256, metric="mips")
ivf.add(vectors_fp32, n_threads=8)
ids, scores = ivf.search_batch(queries_fp32, top_k=10, nprobe=32, n_threads=8)
```

Для встраивания в C, C++, Rust или Go доступен стабильный 74-символьный C99-интерфейс в [`include/dot_sph/c_api.h`](include/dot_sph/c_api.h) и подключение через CMake `add_subdirectory`.

Столбцы памяти в таблицах отражают логический объём буферов индекса (`payload_bytes`), а пиковый RSS процесса измеряется отдельно в [`benchmark_cli.py`](benchmark_cli.py). Для многопроцессной работы в Python рекомендуется использовать `spawn` или `forkserver` вместо POSIX fork во время активных операций с индексом.

## Состав репозитория

- `include/dot_sph/` и `src/`: модульное C++17 ядро (`paley.hpp`, `simd_kernels.hpp`, `codec.hpp`, `io_mmap.hpp`, `flat_index.hpp`, `ivf_index.hpp`, `hnsw_index.hpp`, `thread_pool.hpp`), изолированные единицы runtime SIMD (`simd_dispatch.cpp`, `simd_neon.cpp`, `simd_avx2.cpp`) и стабильный 74-символьный C99-интерфейс (`c_api.h`, `c_api.cpp`).
- `spherical_index.py`, `paley_core.py` и `benchmark_cli.py`: Python-оболочка (с побитным совпадением SplitMix64 с C++), эталонные преобразования Пэли II и консольный запуск замеров.
- `article/` и `docs/`: полные релизные статьи ([RU](article/ARTICLE_RU.md), [EN](article/ARTICLE_EN.md)) и математические спецификации ([RU](docs/TECHNICAL_NOTE_RU.md), [EN](docs/TECHNICAL_NOTE_EN.md)).
- `integrations/`: упакованные адаптеры и контейнеры для VIBE, VectorDBBench, ann-benchmarks и SISAP.
- `cards/`, `benchmarks/`, `fuzz/` и `tests/`: канонические графики, JSON-сертификаты замеров, libFuzzer-цель для `SVDB3`, C++17 OOM/санитайзерные и Python тесты.

## Цитирование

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

## Поддержка исследования

Проект развивается как независимое открытое исследование. Поддержка идёт на вычислительные ресурсы и дальнейшую работу по сферическому сжатию, длинноконтекстному инференсу и открытым проверкам.

| Валюта | Сеть | Адрес |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## Лицензия и патентное уведомление

Код, алгоритмы, формат `SVDB3` и документация распространяются по лицензии **DOT Spherical VecDB Non-Commercial Research License v1.0** ([`LICENSE`](LICENSE)) исключительно для некоммерческих исследований и личной оценки. **No patent license is granted for commercial use.** Приоритет защищён заявкой на изобретение РФ № 2026138011 (дата приоритета 06.12.2026, ФИПС).
