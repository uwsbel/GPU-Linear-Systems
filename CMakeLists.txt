cmake_minimum_required(VERSION 3.18)
project(GPU_Linear_Systems LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# NVIDIA CUDA runtime and cuDSS 1.0 or newer (set cudss_DIR if cuDSS is not found)
find_package(CUDAToolkit REQUIRED)
find_package(cudss 1.0 REQUIRED)

# Intel oneMKL with 32-bit integers and Intel OpenMP threading (load the oneAPI environment first)
set(MKL_INTERFACE lp64)
set(MKL_THREADING intel_thread)
find_package(MKL CONFIG REQUIRED)

add_executable(run_pardiso drivers/run_pardiso.cpp)
target_include_directories(run_pardiso PRIVATE common solvers)
target_link_libraries(run_pardiso PRIVATE MKL::MKL)

add_executable(run_cudss drivers/run_cudss.cpp)
target_include_directories(run_cudss PRIVATE common solvers)
target_link_libraries(run_cudss PRIVATE cudss CUDA::cudart)

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "CUDA toolkit: ${CUDAToolkit_VERSION}")
message(STATUS "cuDSS: ${cudss_VERSION}")
