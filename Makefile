# DOT Spherical VecDB: Universal C++17 Build (ARM64 NEON / x86_64 AVX2 / Portable)
CXX ?= c++
PYTHON ?= python3
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
  LIB := libsph_vecdb_neon.dylib
  SHARED := -dynamiclib
else
  LIB := libsph_vecdb_neon.so
  SHARED := -shared -fPIC
endif

ifeq ($(UNAME_M),arm64)
  ARCH_FLAGS := -march=armv8.2-a+dotprod+fp16
else ifeq ($(UNAME_M),aarch64)
  ARCH_FLAGS := -march=armv8.2-a+dotprod+fp16
else ifeq ($(UNAME_M),x86_64)
  ARCH_FLAGS := -mavx2 -mfma -mf16c -mpopcnt
else ifeq ($(UNAME_M),amd64)
  ARCH_FLAGS := -mavx2 -mfma -mf16c -mpopcnt
else
  ARCH_FLAGS := -DSPH_FORCE_PORTABLE=1
endif

CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror -pthread $(SHARED) $(ARCH_FLAGS)

.PHONY: all portable test bench clean

all: $(LIB)

$(LIB): sph_vecdb_neon.cpp sph_index_ext.hpp
	$(CXX) $(CXXFLAGS) sph_vecdb_neon.cpp -o $(LIB)

portable: sph_vecdb_neon.cpp sph_index_ext.hpp
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror -pthread $(SHARED) -DSPH_FORCE_PORTABLE=1 sph_vecdb_neon.cpp -o $(LIB)

test: $(LIB)
	$(PYTHON) tests/test_smoke.py
	$(PYTHON) tests/test_leaderboard_adapters.py

bench: $(LIB)
	$(PYTHON) benchmark_cli.py

clean:
	rm -f libsph_vecdb_neon.dylib libsph_vecdb_neon.so libsph_vecdb_neon.dll
	rm -rf __pycache__ benchmarks/__pycache__ tests/__pycache__ integrations/*/__pycache__
