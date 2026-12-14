cmake_minimum_required(VERSION 3.16)
project(dot_spherical_vecdb LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(sph_vecdb_neon SHARED sph_vecdb_neon.cpp)
set_target_properties(sph_vecdb_neon PROPERTIES
    PREFIX "lib"
    OUTPUT_NAME "sph_vecdb_neon"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${CMAKE_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_SOURCE_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_SOURCE_DIR}"
)

if(MSVC)
    target_compile_options(sph_vecdb_neon PRIVATE /O2 /W4 /arch:AVX2)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
    target_compile_options(sph_vecdb_neon PRIVATE -O3 -Wall -Wextra -Wpedantic -Werror -march=armv8.2-a+dotprod+fp16)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    target_compile_options(sph_vecdb_neon PRIVATE -O3 -Wall -Wextra -Wpedantic -Werror -mavx2 -mfma -mf16c -mpopcnt)
else()
    target_compile_options(sph_vecdb_neon PRIVATE -O3 -Wall -Wextra -Wpedantic -Werror -DSPH_FORCE_PORTABLE=1)
endif()

find_package(Threads REQUIRED)
target_link_libraries(sph_vecdb_neon PRIVATE Threads::Threads)
