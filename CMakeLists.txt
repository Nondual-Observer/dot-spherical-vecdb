# DOT Spherical VecDB (v2.3.1 / SVDB3 Modular C++17 + C99 ABI Engine)
# License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
# No patent license is granted for commercial use.

cmake_minimum_required(VERSION 3.16)
project(dot_spherical_vecdb VERSION 2.3.1 LANGUAGES CXX C)

option(SPH_PORTABLE "Force portable C++17 integer kernel without SIMD intrinsics" OFF)
option(SPH_BUILD_TESTS "Build standalone C++17 engine & concurrency test suite" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

add_library(sph_vecdb_neon SHARED src/c_api.cpp)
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
    if(MSVC)
        target_compile_options(sph_vecdb_neon PRIVATE /O2 /W4)
    else()
        target_compile_options(sph_vecdb_neon PRIVATE -O3 -Wall -Wextra -Wpedantic -Werror)
    endif()
elseif(MSVC)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        target_compile_options(sph_vecdb_neon PRIVATE /O2 /W4 /arch:AVX2)
    else()
        target_compile_options(sph_vecdb_neon PRIVATE /O2 /W4)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
    target_compile_options(sph_vecdb_neon PRIVATE -O3 -Wall -Wextra -Wpedantic -Werror -march=armv8.2-a+dotprod+fp16)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    target_compile_options(sph_vecdb_neon PRIVATE -O3 -Wall -Wextra -Wpedantic -Werror -mavx2 -mfma -mf16c -mpopcnt)
else()
    target_compile_options(sph_vecdb_neon PRIVATE -O3 -Wall -Wextra -Wpedantic -Werror -DSPH_FORCE_PORTABLE=1)
endif()

find_package(Threads REQUIRED)
target_link_libraries(sph_vecdb_neon PRIVATE Threads::Threads)

if(SPH_BUILD_TESTS)
    enable_testing()
    add_executable(test_cpp_core tests/test_cpp_core.cpp src/c_api.cpp)
    target_include_directories(test_cpp_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_definitions(test_cpp_core PRIVATE SPH_TEST_STAGE2=1 DOT_SPH_BUILDING_DLL=1)
    if(SPH_PORTABLE)
        target_compile_definitions(test_cpp_core PRIVATE SPH_FORCE_PORTABLE=1)
        if(MSVC)
            target_compile_options(test_cpp_core PRIVATE /O2 /W4)
        else()
            target_compile_options(test_cpp_core PRIVATE -O3 -Wall -Wextra -Wpedantic -Werror)
        endif()
    elseif(MSVC)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
            target_compile_options(test_cpp_core PRIVATE /O2 /W4 /arch:AVX2)
        else()
            target_compile_options(test_cpp_core PRIVATE /O2 /W4)
        endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
        target_compile_options(test_cpp_core PRIVATE -O3 -Wall -Wextra -Wpedantic -Werror -march=armv8.2-a+dotprod+fp16)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        target_compile_options(test_cpp_core PRIVATE -O3 -Wall -Wextra -Wpedantic -Werror -mavx2 -mfma -mf16c -mpopcnt)
    else()
        target_compile_options(test_cpp_core PRIVATE -O3 -Wall -Wextra -Wpedantic -Werror -DSPH_FORCE_PORTABLE=1)
    endif()
    target_link_libraries(test_cpp_core PRIVATE Threads::Threads)
    add_test(NAME dot_sph_cpp_core COMMAND test_cpp_core)
endif()
