# DOT Spherical VecDB (v2.4.0 / SVDB3 Modular C++17 + C99 ABI Engine)
# Runtime CPUID/HWCAP SIMD Dispatch (Baseline ISA main TUs + isolated NEON/AVX2 TUs)
# License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
# No patent license is granted for commercial use.

cmake_minimum_required(VERSION 3.16)
project(dot_spherical_vecdb VERSION 2.4.0 LANGUAGES CXX C)

option(SPH_PORTABLE "Force compile-time portable C++17 integer kernel without SIMD intrinsics" OFF)
option(SPH_BUILD_TESTS "Build standalone C++17 engine & concurrency test suite" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

if(SPH_PORTABLE)
    set(DOT_SPH_SOURCES src/c_api.cpp)
else()
    set(DOT_SPH_SOURCES
        src/c_api.cpp
        src/simd_dispatch.cpp
        src/simd_neon.cpp
        src/simd_avx2.cpp
    )
    if(MSVC)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
            set_source_files_properties(src/simd_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
        set_source_files_properties(src/simd_neon.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod+fp16")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        set_source_files_properties(src/simd_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mpopcnt")
    endif()
endif()

add_library(sph_vecdb_neon SHARED ${DOT_SPH_SOURCES})
target_include_directories(sph_vecdb_neon PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_definitions(sph_vecdb_neon PRIVATE DOT_SPH_BUILDING_DLL=1)

set_target_properties(sph_vecdb_neon PROPERTIES
    PREFIX "lib"
    OUTPUT_NAME "sph_vecdb_neon"
)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set_target_properties(sph_vecdb_neon PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
        LIBRARY_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}"
        LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_CURRENT_SOURCE_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

if(SPH_PORTABLE)
    target_compile_definitions(sph_vecdb_neon PRIVATE SPH_FORCE_PORTABLE=1)
else()
    target_compile_definitions(sph_vecdb_neon PRIVATE DOT_SPH_RUNTIME_DISPATCH=1)
endif()

if(MSVC)
    target_compile_definitions(sph_vecdb_neon PRIVATE _CRT_SECURE_NO_WARNINGS=1)
    target_compile_options(sph_vecdb_neon PRIVATE /O2 /W4)
else()
    target_compile_options(sph_vecdb_neon PRIVATE -O3 -Wall -Wextra -Wpedantic -Werror)
endif()

find_package(Threads REQUIRED)
target_link_libraries(sph_vecdb_neon PRIVATE Threads::Threads)

if(SPH_BUILD_TESTS)
    enable_testing()
    add_executable(test_cpp_core tests/test_cpp_core.cpp tests/test_oom_allocator.cpp ${DOT_SPH_SOURCES})
    target_include_directories(test_cpp_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_definitions(test_cpp_core PRIVATE SPH_TEST_STAGE2=1 DOT_SPH_BUILDING_DLL=1)
    if(SPH_PORTABLE)
        target_compile_definitions(test_cpp_core PRIVATE SPH_FORCE_PORTABLE=1)
    else()
        target_compile_definitions(test_cpp_core PRIVATE DOT_SPH_RUNTIME_DISPATCH=1)
    endif()
    if(MSVC)
        target_compile_definitions(test_cpp_core PRIVATE _CRT_SECURE_NO_WARNINGS=1)
        target_compile_options(test_cpp_core PRIVATE /O2 /W4)
    else()
        target_compile_options(test_cpp_core PRIVATE -O3 -Wall -Wextra -Wpedantic -Werror)
    endif()
    target_link_libraries(test_cpp_core PRIVATE Threads::Threads)
    add_test(NAME dot_sph_cpp_core COMMAND test_cpp_core)
endif()
