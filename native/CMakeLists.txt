cmake_minimum_required(VERSION 3.16)

project(
    FabricLLMNative
    VERSION 0.1.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(
        CMAKE_BUILD_TYPE Release
        CACHE STRING "Build type"
        FORCE
    )
endif()

find_package(Threads REQUIRED)

add_executable(
    memory_benchmark
    memory_benchmark.cpp
)

target_link_libraries(
    memory_benchmark
    PRIVATE Threads::Threads
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(
        memory_benchmark
        PRIVATE
        -O3
        -Wall
        -Wextra
        -Wpedantic
    )
else()
    message(
        FATAL_ERROR
        "This benchmark requires GCC or Clang."
    )
endif()

enable_testing()

add_test(
    NAME native_memory_self_test
    COMMAND memory_benchmark --self-test
)

set_tests_properties(
    native_memory_self_test
    PROPERTIES TIMEOUT 120
)
