cmake_minimum_required(VERSION 3.18)
project(vectorflow VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(VECTORFLOW_ENABLE_CUDA "Enable CUDA acceleration when nvcc is available" ON)
option(VECTORFLOW_BUILD_TESTS "Build C++ unit tests" ON)

set(VECTORFLOW_SOURCES
    src/matrix.cpp
    src/model.cpp
)

set(VECTORFLOW_USE_CUDA OFF)
if(VECTORFLOW_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        find_package(CUDAToolkit REQUIRED)
        list(APPEND VECTORFLOW_SOURCES src/cuda_ops.cu)
        set(VECTORFLOW_USE_CUDA ON)
    else()
        message(STATUS "CUDA compiler not found; building VectorFlow with CPU backend only.")
    endif()
endif()

add_library(vectorflow ${VECTORFLOW_SOURCES})
target_include_directories(vectorflow PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(VECTORFLOW_USE_CUDA)
    target_compile_definitions(vectorflow PUBLIC USE_CUDA)
    target_link_libraries(vectorflow PUBLIC CUDA::cudart)
endif()

if(NOT MSVC)
    target_compile_options(vectorflow PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
endif()

if(VECTORFLOW_BUILD_TESTS)
    enable_testing()
    add_executable(vectorflow_tests tests/test_cpp.cpp)
    target_link_libraries(vectorflow_tests PRIVATE vectorflow)
    add_test(NAME vectorflow_cpp_tests COMMAND vectorflow_tests)
endif()
