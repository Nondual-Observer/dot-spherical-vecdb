# DOT Spherical VecDB (v2.3.0 / SVDB3 Modular C++17 + C99 ABI Engine)
# License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
# No patent license is granted for commercial use.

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

HEADERS := $(wildcard include/dot_sph/*.hpp include/dot_sph/*.h)
BASE_FLAGS := -std=c++17 -Wall -Wextra -Wpedantic -Werror -Iinclude -pthread
CXXFLAGS := -O3 -fvisibility=hidden -DDOT_SPH_BUILDING_DLL=1 $(BASE_FLAGS) $(SHARED) $(ARCH_FLAGS)

.PHONY: all portable cpp-test asan tsan test bench clean

all: $(LIB)

$(LIB): src/c_api.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) src/c_api.cpp -o $(LIB)

portable: src/c_api.cpp $(HEADERS)
	$(CXX) -O3 -fvisibility=hidden -DDOT_SPH_BUILDING_DLL=1 $(BASE_FLAGS) $(SHARED) -DSPH_FORCE_PORTABLE=1 src/c_api.cpp -o $(LIB)

cpp-test: tests/test_cpp_core.cpp src/c_api.cpp $(HEADERS)
	@TMPBASE="$${TMPDIR:-/tmp}"; BIN=$$(mktemp "$${TMPBASE%/}/dot_sph_test_cpp.XXXXXX"); \
	trap 'rm -f "$$BIN"' EXIT; \
	$(CXX) -O3 $(BASE_FLAGS) $(ARCH_FLAGS) -DDOT_SPH_BUILDING_DLL=1 -DSPH_TEST_STAGE2=1 tests/test_cpp_core.cpp src/c_api.cpp -o "$$BIN" && "$$BIN"

asan: tests/test_cpp_core.cpp src/c_api.cpp $(HEADERS)
	@TMPBASE="$${TMPDIR:-/tmp}"; BIN=$$(mktemp "$${TMPBASE%/}/dot_sph_test_asan.XXXXXX"); \
	trap 'rm -f "$$BIN"' EXIT; \
	$(CXX) -O2 -g $(BASE_FLAGS) $(ARCH_FLAGS) -DDOT_SPH_BUILDING_DLL=1 -DSPH_TEST_STAGE2=1 -fsanitize=address,undefined -fno-omit-frame-pointer tests/test_cpp_core.cpp src/c_api.cpp -o "$$BIN" && "$$BIN"

tsan: tests/test_cpp_core.cpp src/c_api.cpp $(HEADERS)
	@TMPBASE="$${TMPDIR:-/tmp}"; BIN=$$(mktemp "$${TMPBASE%/}/dot_sph_test_tsan.XXXXXX"); \
	trap 'rm -f "$$BIN"' EXIT; \
	$(CXX) -O2 -g $(BASE_FLAGS) $(ARCH_FLAGS) -DDOT_SPH_BUILDING_DLL=1 -DSPH_TEST_STAGE2=1 -fsanitize=thread -fno-omit-frame-pointer tests/test_cpp_core.cpp src/c_api.cpp -o "$$BIN" && "$$BIN"

test: $(LIB) cpp-test
	$(PYTHON) tests/test_smoke.py
	$(PYTHON) tests/test_leaderboard_adapters.py

bench: $(LIB)
	$(PYTHON) benchmark_cli.py

clean:
	rm -f libsph_vecdb_neon.dylib libsph_vecdb_neon.so libsph_vecdb_neon.dll
	rm -rf __pycache__ benchmarks/__pycache__ tests/__pycache__ integrations/*/__pycache__ build/ dist/ *.egg-info
