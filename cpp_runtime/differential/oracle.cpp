// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Live C++ runtime oracle for the Rust differential test matrix.
//
// This executable uses only the public C API of `libcurobo_robot_runtime.so`.
// It reads the shared joint configurations written by the Rust harness and
// writes one JSON document to stdout using the tensor wire format declared in
// `rust/crates/curobo-differential/src/native.rs`. No Python is involved at
// runtime: the exported artifact supplies the model and precompiled kernels.
//
//   curobo_differential_oracle --artifact <dir> --ids <comma,list> \
//       --inputs <differential-inputs.json>
//
// An unsupported case id is skipped and named on stderr. The Rust harness
// records such a case as blocked; it never counts it as a pass.

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "curobo_robot_runtime/api.h"

namespace {

std::string read_file(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) {
    throw std::runtime_error("cannot read input file: " + path);
  }
  return std::string(std::istreambuf_iterator<char>(stream),
                     std::istreambuf_iterator<char>());
}

std::vector<float> read_joint_states(const std::string& path) {
  const std::string text = read_file(path);
  const std::size_t key = text.find("\"q\"");
  if (key == std::string::npos) {
    throw std::runtime_error("inputs have no `q` array");
  }
  const std::size_t begin = text.find('[', key);
  const std::size_t end = text.find(']', begin);
  if (begin == std::string::npos || end == std::string::npos) {
    throw std::runtime_error("`q` is not an array");
  }
  std::vector<float> values;
  const std::string body = text.substr(begin + 1, end - begin - 1);
  char* cursor = nullptr;
  for (const char* p = body.c_str(); *p != '\0';) {
    const float value = std::strtof(p, &cursor);
    if (cursor == p) {
      ++p;
      continue;
    }
    values.push_back(value);
    p = cursor;
  }
  return values;
}

std::string f32_tensor(const std::vector<std::size_t>& shape,
                       const std::vector<float>& values) {
  std::ostringstream out;
  out << "{\"dtype\":\"F32\",\"shape\":[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) out << ',';
    out << shape[i];
  }
  out << "],\"data\":[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) out << ',';
    out << values[i];
  }
  out << "]}";
  return out.str();
}

void require_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
  }
}

std::vector<float> download(float* device, std::size_t count) {
  std::vector<float> values(count);
  require_cuda(cudaMemcpy(values.data(), device, count * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "download");
  return values;
}

void check_runtime(int status) {
  if (status != 0) {
    const char* error = curobo_robot_last_error();
    throw std::runtime_error(error == nullptr ? "native runtime failed" : error);
  }
}

std::vector<std::string> requested_ids(const std::string& joined) {
  std::vector<std::string> ids;
  std::size_t begin = 0;
  while (begin <= joined.size()) {
    const std::size_t comma = joined.find(',', begin);
    const std::string id = joined.substr(
        begin, comma == std::string::npos ? std::string::npos : comma - begin);
    if (!id.empty()) ids.push_back(id);
    if (comma == std::string::npos) break;
    begin = comma + 1;
  }
  return ids;
}

void emit_fk(CuroboRobotRuntime* runtime, const std::vector<float>& q,
             const std::vector<std::string>& joint_names) {
  CuroboRobotInfo info{};
  check_runtime(curobo_robot_get_info(runtime, &info));
  if (info.num_dof < 1 || info.num_tool_frames < 1) {
    throw std::runtime_error("artifact has no active joint or tool frame");
  }
  const std::size_t rows = q.size() / static_cast<std::size_t>(info.num_dof);
  if (rows == 0 || rows * static_cast<std::size_t>(info.num_dof) != q.size()) {
    throw std::runtime_error("joint input is not a whole number of configurations");
  }

  const std::size_t q_count = rows * static_cast<std::size_t>(info.num_dof);
  const std::size_t position_count =
      rows * static_cast<std::size_t>(info.num_tool_frames) * 3U;
  const std::size_t quaternion_count =
      rows * static_cast<std::size_t>(info.num_tool_frames) * 4U;
  const std::size_t jacobian_count = rows * static_cast<std::size_t>(info.num_tool_frames) *
                                     6U * static_cast<std::size_t>(info.num_dof);

  float* device_q = nullptr;
  float* positions = nullptr;
  float* quaternions = nullptr;
  float* jacobians = nullptr;
  require_cuda(cudaMalloc(reinterpret_cast<void**>(&device_q), q_count * sizeof(float)),
               "allocate q");
  require_cuda(cudaMalloc(reinterpret_cast<void**>(&positions),
                          position_count * sizeof(float)),
               "allocate positions");
  require_cuda(cudaMalloc(reinterpret_cast<void**>(&quaternions),
                          quaternion_count * sizeof(float)),
               "allocate quaternions");
  require_cuda(cudaMalloc(reinterpret_cast<void**>(&jacobians),
                          jacobian_count * sizeof(float)),
               "allocate jacobians");
  require_cuda(cudaMemcpy(device_q, q.data(), q_count * sizeof(float),
                          cudaMemcpyHostToDevice),
               "upload q");

  const CuroboRobotKinematicsRequest request{
      reinterpret_cast<std::uint64_t>(device_q),
      reinterpret_cast<std::uint64_t>(positions),
      reinterpret_cast<std::uint64_t>(quaternions),
      reinterpret_cast<std::uint64_t>(jacobians),
      0,
      static_cast<int>(rows),
      1,
  };
  check_runtime(curobo_robot_compute_kinematics(runtime, &request));
  require_cuda(cudaDeviceSynchronize(), "synchronize");

  const std::vector<float> position_values = download(positions, position_count);
  const std::vector<float> quaternion_values = download(quaternions, quaternion_count);
  const std::vector<float> jacobian_values = download(jacobians, jacobian_count);

  std::vector<float> tool_pose;
  tool_pose.reserve(rows * 7U);
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      tool_pose.push_back(position_values[row * 3U + axis]);
    }
    for (std::size_t axis = 0; axis < 4U; ++axis) {
      tool_pose.push_back(quaternion_values[row * 4U + axis]);
    }
  }

  std::cout << "{\"id\":\"native_fk_jacobian\",\"tensors\":{"
            << "\"jacobian\":" << f32_tensor({rows, 6U, static_cast<std::size_t>(info.num_dof)},
                                             jacobian_values)
            << ",\"tool_pose\":" << f32_tensor({rows, 7U}, tool_pose)
            << "}}";

  cudaFree(device_q);
  cudaFree(positions);
  cudaFree(quaternions);
  cudaFree(jacobians);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string artifact;
    std::string ids;
    std::string inputs;
    for (int i = 1; i < argc; ++i) {
      const std::string flag = argv[i];
      if (i + 1 >= argc) {
        throw std::runtime_error("missing value for " + flag);
      }
      const std::string value = argv[++i];
      if (flag == "--artifact") artifact = value;
      else if (flag == "--ids") ids = value;
      else if (flag == "--inputs") inputs = value;
      else throw std::runtime_error("unknown flag: " + flag);
    }
    if (artifact.empty() || ids.empty()) {
      throw std::runtime_error("--artifact and --ids are required");
    }

    const std::vector<std::string> wanted = requested_ids(ids);
    bool fk = false;
    for (const std::string& id : wanted) {
      if (id == "native_fk_jacobian") fk = true;
      else std::cerr << "native oracle has no case `" << id << "`\n";
    }
    if (!fk) {
      std::cout << "{\"cases\":[]}\n";
      return 0;
    }
    if (inputs.empty()) {
      throw std::runtime_error("--inputs is required for native_fk_jacobian");
    }

    CuroboRobotRuntime* runtime = nullptr;
    check_runtime(curobo_robot_create(artifact.c_str(), 0, &runtime));
    CuroboRobotInfo info{};
    check_runtime(curobo_robot_get_info(runtime, &info));
    std::vector<std::string> joint_names;
    for (int joint = 0; joint < info.num_dof; ++joint) {
      const char* name = curobo_robot_joint_name(runtime, joint);
      if (name != nullptr) joint_names.emplace_back(name);
    }
    const std::vector<float> q = read_joint_states(inputs);
    std::cout << "{\"cases\":[";
    emit_fk(runtime, q, joint_names);
    std::cout << "]}\n";
    curobo_robot_destroy(runtime);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "curobo differential oracle: " << error.what() << '\n';
    return 1;
  }
}
