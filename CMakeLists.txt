cmake_minimum_required(VERSION 3.18)
project(trt_infer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

include_directories(/usr/local/cuda/include)
include_directories(/usr/include/x86_64-linux-gnu)
include_directories(${CMAKE_SOURCE_DIR}/include)

link_directories(/usr/local/cuda/lib64)
link_directories(/usr/lib/x86_64-linux-gnu)

find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(build build.cpp)

add_executable(infer
    main.cpp
    src/arena.cpp
    src/trt_engine.cpp
    src/preprocess.cu
    src/postprocess.cpp
)
set_target_properties(infer PROPERTIES CUDA_ARCHITECTURES native)

target_link_libraries(infer
    nvinfer
    cudart
    ${OpenCV_LIBS}
)

add_executable(benchmark
    benchmark.cpp
    src/arena.cpp
    src/trt_engine.cpp
    src/preprocess.cu
    src/postprocess.cpp
)
set_target_properties(benchmark PROPERTIES CUDA_ARCHITECTURES native)

target_link_libraries(benchmark
    nvinfer
    cudart
    ${OpenCV_LIBS}
)

target_link_libraries(build nvinfer nvonnxparser cudart)