cmake_minimum_required(VERSION 3.10)
project(FlutterajiWorker CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/arch:AVX2 /O2)
    add_definitions(-D_CRT_SECURE_NO_WARNINGS)
else()
    add_compile_options(-mavx2 -mfma -O3)
endif()

set(ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../engine")
include_directories("${ENGINE_DIR}")
add_executable(flutteraji_worker
    main.cpp
    "${ENGINE_DIR}/board.cpp"
    "${ENGINE_DIR}/nnue.cpp"
)
