# DOT Spherical VecDB

[![Zenodo](https://zenodo.org/badge/DOI/10.5281/zenodo.24958496.svg)](https://doi.org/10.5281/zenodo.24958496) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Техническая записка (RU)](docs/TECHNICAL_NOTE_RU.md)** · **[Technical Note (EN)](docs/TECHNICAL_NOTE_EN.md)** · **[Лицензия](LICENSE)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Препринт (Zenodo):** [10.5281/zenodo.24958496](https://doi.org/10.5281/zenodo.24958496) · **Теория (ТНР):** [Том I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Том II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Связанный релиз:** [Cuckoo v2 (Qwen3.8-27B)](https://github.com/Nondual-Observer/cuckoo-v2)  
> **Патентная заявка РФ (ФИПС):** № 2026138011 (приоритет 06.12.2026). **No patent license is granted for commercial use.**

Прототип бездатасетного ортогонального векторного кодека без нулевого дополнения и нативного C++17 SIMD-движка прямого перебора (ARM64 NEON, x86_64 AVX2, переносимый C++17). Репозиторий фиксирует ядро алгоритма, референсную реализацию и воспроизводимые замеры на реальных эмбеддингах OpenAI (без графовой надстройки HNSW и распределённого сервера).

- **Нулевой паддинг на основных размерностях:** недвоичные самообратные матрицы Пэли второго типа ($H_{12}$ над $\mathbb{F}_5$, $H_{20}$ над $\mathbb{F}_9$) покрывают 768, 1536, 2560, 3072 и 5120 без потерь 33..60% памяти, неизбежных для двоичного FWHT.
- **Сферическое сжатие без обучения:** один ортогональный поворот снижает эксцесс реальных эмбеддингов OpenAI 1536d с 258,6 до 2,65 и сжимает базу в 8 раз (734 МиБ на 1 млн векторов вместо 5,72 ГиБ в FP32) при нулевом дрейфе на потоковой индексации.
- **Однорегистровый SIMD без распаковки и MIPS без доп. памяти:** 16-уровневая сетка Ллойда-Макса целиком лежит в одном 128-битном регистре, каскад 1-бит -> 4-бит сканирует 1 млн векторов за 3,0 мс на CPU, а норма для MIPS вплавлена в существующий `__fp16`-скаляр (0 лишних байт).

Подробная математика, устройство SIMD-ядер и полная таблица абляций вынесены в **[Техническую записку (RU)](docs/TECHNICAL_NOTE_RU.md)**.

## Факторизация Пэли II без дополнения нулями

| Размерность $D$ | Типовые модели эмбеддингов | Разложение $Q_D = H_m \otimes H_{2^k}$ | Наш паддинг | Потери двоичного FWHT |
| :---: | :--- | :---: | :---: | :---: |
| 768 | BERT / BGE / Nomic / E5 | $H_{12} \otimes H_{64}$ ($\mathbb{F}_5$) | **0%** | +33,3% (до 1024) |
| 1536 | OpenAI `text-embedding-3-small` | $H_{12} \otimes H_{128}$ ($\mathbb{F}_5$) | **0%** | +33,3% (до 2048) |
| 2560 | Qwen3-Embedding-4B / MRL-2560 | $H_{20} \otimes H_{128}$ ($\mathbb{F}_9$) | **0%** | +60,0% (до 4096) |
| 3072 | OpenAI `text-embedding-3-large` | $H_{12} \otimes H_{256}$ ($\mathbb{F}_5$) | **0%** | +33,3% (до 4096) |
| 5120 | Скрытые слои 27B LLM | $H_{20} \otimes H_{256}$ ($\mathbb{F}_9$) | **0%** | +60,0% (до 8192) |

## Замеры на реальных эмбеддингах OpenAI (CPU, 0 GPU)

| Набор OpenAI ($D$) | Память 4-bit (vs $2^k$ / FP32), МиБ ↓ | R@10, % ↑ | R@10 (rerank 100), % ↑ | Медиана (8 потоков), мс ↓ | Ускорение к $2^k$ / FP32 ↑ |
| :--- | :---: | ---: | ---: | ---: | :---: |
| `3-small` MRL (768, 99K) | **36,4** (48,5 / 290,0) | 91,5 | **100,0** | **0,70** | **1,29x** / 3,96x |
| `3-small` (1536, 99K) | **72,7** (96,9 / 580,1) | 94,7 | **100,0** | **1,04** | **1,75x** / 5,29x |
| `3-large` MRL (2560, 39K) | **47,7** (76,3 / 380,9) | 97,6 | **100,0** | **0,95** | **3,33x** / 4,30x |
| `3-large` (3072, 39K) | **57,2** (76,3 / 457,0) | 97,7 | **100,0** | **1,01** | **3,12x** / 4,29x |

На масштабе **1 000 000 векторов (1536d, 8 потоков CPU, полный перебор)** 4-битный режим без распаковки занимает **734,3 МиБ** (в 7,98 раза меньше FP32) при медиане **7,56 мс** (132,3 QPS); каскад 1-бит -> 4-бит ($M = 500$) снижает задержку до **3,01 мс** (332,5 QPS, ускорение 2,51x); 1-битный Popcount занимает **185,0 МиБ** при **2,78 мс** (360,2 QPS). Потоковая индексация (50K + 49K) работает со скоростью 21 800 векторов/с и побитово совпадает с разовой сборкой; MIPS без дополнительных байт даёт R@10 = 94,9% (100,0% после rerank 100) за 1,20 мс.

*Условия замеров: Apple M1 Max CPU (ARM64 NEON, 0 GPU), реальные эмбеддинги `Qdrant/dbpedia-entities-openai3-*`, точный эталон FP32; сырые отчёты в [`bench_pack25_all4.json`](benchmarks/results/bench_pack25_all4.json), [`bench_neon_results.json`](benchmarks/results/bench_neon_results.json) и [`bench_recall_results.json`](benchmarks/results/bench_recall_results.json).*

## Сборка и запуск

Компилятор автоматически выбирает побитово-совместимый бэкенд: `arm64_neon_sdot` (Apple Silicon / ARM64), `x86_64_avx2_pshufb` (Intel / AMD) или `portable_cpp17` (`make portable`).

```bash
make          # сборка с автоопределением NEON / AVX2 (или make portable)
make test     # автономные тесты: Пэли II (768..5120), Cosine, каскад, потоковый add, MIPS
make bench    # 5-секундный бенчмарк на вашем CPU (768, 1536, 2560, 3072)

# Проверка на собственных .npy эмбеддингах:
python3 benchmark_cli.py --input my_db.npy --queries-file my_queries.npy --metric mips

# Кроссплатформенная сборка CMake (Windows / Linux / macOS):
cmake -B build && cmake --build build --config Release
```

```python
from spherical_index import SphericalIndex

index = SphericalIndex(dim=1536)          # нулевой паддинг: H_12 x H_128
index.add(vectors_fp32)                   # индексация без обучения
ids, scores = index.search(query_fp32, top_k=10, n_threads=8)
index.save("./my_index")
```

## Состав репозитория

- `paley_core.py`: самообратные матрицы Пэли II ($H_{12}, H_{20}$) и бездатасетные сферические кодировщики.
- `sph_vecdb_neon.cpp`: нативный C++17 SIMD-движок (ARM64 NEON, x86_64 AVX2, Portable C++17).
- `spherical_index.py` и `benchmark_cli.py`: Python API (`SphericalIndex`) и CLI-бенчмарк.
- `docs/`: техническая записка ([RU](docs/TECHNICAL_NOTE_RU.md), [EN](docs/TECHNICAL_NOTE_EN.md)).
- `benchmarks/` и `tests/`: воспроизводимые бенчмарки, сырые JSON-сертификаты и автономный тест `tests/test_smoke.py`.

## Поддержка исследования

Проект развивается как независимое открытое исследование. Поддержка идёт на вычислительные ресурсы и дальнейшую работу по сферическому сжатию, длинноконтекстному инференсу и открытым проверкам.

| Валюта | Сеть | Адрес |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## Лицензия и патентное уведомление

Код, алгоритмы и документация распространяются по лицензии **DOT Spherical VecDB Non-Commercial Research License v1.0** ([`LICENSE`](LICENSE)) исключительно для некоммерческих исследований и личной оценки. **No patent license is granted for commercial use.** Приоритет защищён заявкой на изобретение РФ № 2026138011 (дата приоритета 06.12.2026, ФИПС).
