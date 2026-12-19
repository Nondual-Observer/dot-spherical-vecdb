# DOT Spherical VecDB (v2.4.0 / SVDB3 Modular C++17 + C99 ABI Engine)
# Runtime CPUID/HWCAP SIMD Dispatch (Baseline ISA main TUs + isolated NEON/AVX2 TUs)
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

NEON_FLAGS :=
AVX2_FLAGS :=
ifeq ($(UNAME_M),arm64)
  NEON_FLAGS := -march=armv8.2-a+dotprod+fp16
else ifeq ($(UNAME_M),aarch64)
  NEON_FLAGS := -march=armv8.2-a+dotprod+fp16
else ifeq ($(UNAME_M),x86_64)
  AVX2_FLAGS := -mavx2 -mfma -mf16c -mpopcnt
else ifeq ($(UNAME_M),amd64)
  AVX2_FLAGS := -mavx2 -mfma -mf16c -mpopcnt
endif

HEADERS := $(wildcard include/dot_sph/*.hpp include/dot_sph/*.h)
SOURCES := src/c_api.cpp src/simd_dispatch.cpp src/simd_neon.cpp src/simd_avx2.cpp
BASE_FLAGS := -std=c++17 -Wall -Wextra -Wpedantic -Werror -Iinclude -pthread
RT_DEFS := -DDOT_SPH_BUILDING_DLL=1 -DDOT_SPH_RUNTIME_DISPATCH=1

.PHONY: all portable cpp-test asan tsan fuzz test bench clean

all: $(LIB)

$(LIB): $(SOURCES) $(HEADERS)
	@TMPBASE="$${TMPDIR:-/tmp}"; TMPD=$$(mktemp -d "$${TMPBASE%/}/dot_sph_build.XXXXXX"); \
	trap 'rm -rf "$$TMPD"' EXIT; \
	$(CXX) -O3 -fPIC -fvisibility=hidden $(BASE_FLAGS) $(RT_DEFS) -c src/c_api.cpp         -o "$$TMPD/c_api.o" && \
	$(CXX) -O3 -fPIC -fvisibility=hidden $(BASE_FLAGS) $(RT_DEFS) -c src/simd_dispatch.cpp -o "$$TMPD/simd_dispatch.o" && \
	$(CXX) -O3 -fPIC -fvisibility=hidden $(BASE_FLAGS) $(RT_DEFS) $(NEON_FLAGS) -c src/simd_neon.cpp -o "$$TMPD/simd_neon.o" && \
	$(CXX) -O3 -fPIC -fvisibility=hidden $(BASE_FLAGS) $(RT_DEFS) $(AVX2_FLAGS) -c src/simd_avx2.cpp -o "$$TMPD/simd_avx2.o" && \
	$(CXX) $(SHARED) -pthread "$$TMPD/c_api.o" "$$TMPD/simd_dispatch.o" "$$TMPD/simd_neon.o" "$$TMPD/simd_avx2.o" -o $(LIB)

portable: src/c_api.cpp $(HEADERS)
	$(CXX) -O3 -fvisibility=hidden -DDOT_SPH_BUILDING_DLL=1 -DSPH_FORCE_PORTABLE=1 $(BASE_FLAGS) $(SHARED) src/c_api.cpp -o $(LIB)

cpp-test: tests/test_cpp_core.cpp tests/test_oom_allocator.cpp $(SOURCES) $(HEADERS)
	@TMPBASE="$${TMPDIR:-/tmp}"; TMPD=$$(mktemp -d "$${TMPBASE%/}/dot_sph_test_cpp.XXXXXX"); \
	trap 'rm -rf "$$TMPD"' EXIT; \
	$(CXX) -O3 $(BASE_FLAGS) $(RT_DEFS) -DSPH_TEST_STAGE2=1 -c tests/test_cpp_core.cpp -o "$$TMPD/test_cpp_core.o" && \
	$(CXX) -O3 $(BASE_FLAGS) $(RT_DEFS) -c tests/test_oom_allocator.cpp -o "$$TMPD/test_oom_allocator.o" && \
	$(CXX) -O3 $(BASE_FLAGS) $(RT_DEFS) -c src/c_api.cpp         -o "$$TMPD/c_api.o" && \
	$(CXX) -O3 $(BASE_FLAGS) $(RT_DEFS) -c src/simd_dispatch.cpp -o "$$TMPD/simd_dispatch.o" && \
	$(CXX) -O3 $(BASE_FLAGS) $(RT_DEFS) $(NEON_FLAGS) -c src/simd_neon.cpp -o "$$TMPD/simd_neon.o" && \
	$(CXX) -O3 $(BASE_FLAGS) $(RT_DEFS) $(AVX2_FLAGS) -c src/simd_avx2.cpp -o "$$TMPD/simd_avx2.o" && \
	$(CXX) -pthread "$$TMPD/test_cpp_core.o" "$$TMPD/test_oom_allocator.o" "$$TMPD/c_api.o" "$$TMPD/simd_dispatch.o" "$$TMPD/simd_neon.o" "$$TMPD/simd_avx2.o" -o "$$TMPD/test_cpp" && \
	"$$TMPD/test_cpp"

asan: tests/test_cpp_core.cpp tests/test_oom_allocator.cpp $(SOURCES) $(HEADERS)
	@TMPBASE="$${TMPDIR:-/tmp}"; TMPD=$$(mktemp -d "$${TMPBASE%/}/dot_sph_test_asan.XXXXXX"); \
	trap 'rm -rf "$$TMPD"' EXIT; \
	SAN="-O2 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"; \
	$(CXX) $$SAN $(BASE_FLAGS) $(RT_DEFS) -DSPH_TEST_STAGE2=1 -c tests/test_cpp_core.cpp -o "$$TMPD/test_cpp_core.o" && \
	$(CXX) $$SAN $(BASE_FLAGS) $(RT_DEFS) -c tests/test_oom_allocator.cpp -o "$$TMPD/test_oom_allocator.o" && \
	$(CXX) $$SAN $(BASE_FLAGS) $(RT_DEFS) -c src/c_api.cpp         -o "$$TMPD/c_api.o" && \
	$(CXX) $$SAN $(BASE_FLAGS) $(RT_DEFS) -c src/simd_dispatch.cpp -o "$$TMPD/simd_dispatch.o" && \
	$(CXX) $$SAN $(BASE_FLAGS) $(RT_DEFS) $(NEON_FLAGS) -c src/simd_neon.cpp -o "$$TMPD/simd_neon.o" && \
	$(CXX) $$SAN $(BASE_FLAGS) $(RT_DEFS) $(AVX2_FLAGS) -c src/simd_avx2.cpp -o "$$TMPD/simd_avx2.o" && \
	$(CXX) $$SAN -pthread "$$TMPD/test_cpp_core.o" "$$TMPD/test_oom_allocator.o" "$$TMPD/c_api.o" "$$TMPD/simd_dispatch.o" "$$TMPD/simd_neon.o" "$$TMPD/simd_avx2.o" -o "$$TMPD/test_asan" && \
	"$$TMPD/test_asan"

tsan: tests/test_cpp_core.cpp tests/test_oom_allocator.cpp $(SOURCES) $(HEADERS)
	@TMPBASE="$${TMPDIR:-/tmp}"; TMPD=$$(mktemp -d "$${TMPBASE%/}/dot_sph_test_tsan.XXXXXX"); \
	trap 'rm -rf "$$TMPD"' EXIT; \
	SAN="-O2 -g -fsanitize=thread -fno-omit-frame-pointer"; \
	$(CXX) $$SAN $(BASE_FLAGS) $(RT_DEFS) -DSPH_TEST_STAGE2=1 -c tests/test_cpp_core.cpp -o "$$TMPD/test_cpp_core.o" && \
	$(CXX) $$SAN $(BASE_FLAGS) $(RT_DEFS) -c tests/test_oom_allocator.cpp -o "$$TMPD/test_oom_allocator.o" && \
	$(CXX) $$SAN $(BASE_FLAGS) $(RT_DEFS) -c src/c_api.cpp         -o "$$TMPD/c_api.o" && \
	$(CXX) $$SAN $(BASE_FLAGS) $(RT_DEFS) -c src/simd_dispatch.cpp -o "$$TMPD/simd_dispatch.o" && \
	$(CXX) $$SAN $(BASE_FLAGS) $(RT_DEFS) $(NEON_FLAGS) -c src/simd_neon.cpp -o "$$TMPD/simd_neon.o" && \
	$(CXX) $$SAN $(BASE_FLAGS) $(RT_DEFS) $(AVX2_FLAGS) -c src/simd_avx2.cpp -o "$$TMPD/simd_avx2.o" && \
	$(CXX) $$SAN -pthread "$$TMPD/test_cpp_core.o" "$$TMPD/test_oom_allocator.o" "$$TMPD/c_api.o" "$$TMPD/simd_dispatch.o" "$$TMPD/simd_neon.o" "$$TMPD/simd_avx2.o" -o "$$TMPD/test_tsan" && \
	"$$TMPD/test_tsan"

fuzz: fuzz/fuzz_svdb3_loader.cpp $(SOURCES) $(HEADERS)
	@TMPBASE="$${TMPDIR:-/tmp}"; TMPD=$$(mktemp -d "$${TMPBASE%/}/dot_sph_fuzz.XXXXXX"); \
	trap 'rm -rf "$$TMPD"' EXIT; \
	FUZZ="-O2 -g -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer"; \
	$(CXX) $$FUZZ $(BASE_FLAGS) $(RT_DEFS) -c fuzz/fuzz_svdb3_loader.cpp -o "$$TMPD/fuzz.o" && \
	$(CXX) $$FUZZ $(BASE_FLAGS) $(RT_DEFS) -c src/simd_dispatch.cpp -o "$$TMPD/simd_dispatch.o" && \
	$(CXX) $$FUZZ $(BASE_FLAGS) $(RT_DEFS) $(NEON_FLAGS) -c src/simd_neon.cpp -o "$$TMPD/simd_neon.o" && \
	$(CXX) $$FUZZ $(BASE_FLAGS) $(RT_DEFS) $(AVX2_FLAGS) -c src/simd_avx2.cpp -o "$$TMPD/simd_avx2.o" && \
	$(CXX) $$FUZZ -pthread "$$TMPD/fuzz.o" "$$TMPD/simd_dispatch.o" "$$TMPD/simd_neon.o" "$$TMPD/simd_avx2.o" -o "$$TMPD/fuzz_svdb3" && \
	"$$TMPD/fuzz_svdb3" -max_total_time=15 -max_len=65536

test: $(LIB) cpp-test
	$(PYTHON) tests/test_smoke.py
	$(PYTHON) tests/test_leaderboard_adapters.py

bench: $(LIB)
	$(PYTHON) benchmark_cli.py

clean:
	rm -f libsph_vecdb_neon.dylib libsph_vecdb_neon.so libsph_vecdb_neon.dll
	rm -rf __pycache__ benchmarks/__pycache__ tests/__pycache__ integrations/__pycache__ integrations/*/__pycache__ build/ dist/ *.egg-info
