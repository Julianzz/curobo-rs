# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.22)
project(curobo_differential_oracle LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

set(CUROBO_ROBOT_RUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../build/robot"
    CACHE PATH "Directory containing libcurobo_robot_runtime.so")
set(CUROBO_ROBOT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../robot/include"
    CACHE PATH "Public C++ runtime headers")

add_executable(curobo_differential_oracle oracle.cpp)
target_include_directories(curobo_differential_oracle PRIVATE
  "${CUROBO_ROBOT_INCLUDE_DIR}")
target_link_libraries(curobo_differential_oracle PRIVATE
  "${CUROBO_ROBOT_RUNTIME_DIR}/libcurobo_robot_runtime.so"
  CUDA::cudart)
set_target_properties(curobo_differential_oracle PROPERTIES
  BUILD_RPATH "${CUROBO_ROBOT_RUNTIME_DIR}"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
