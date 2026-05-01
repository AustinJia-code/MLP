cmake_minimum_required(VERSION 3.20)
project(MLP LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(mlp src/mlp.cpp)
target_include_directories(mlp PUBLIC include)

add_executable(mlp_basic examples/mlp_basic.hpp)
target_link_libraries(mlp_basic PRIVATE mlp)
