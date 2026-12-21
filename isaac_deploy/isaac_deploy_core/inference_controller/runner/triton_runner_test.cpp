// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "isaac_deploy_core/inference_controller/runner/triton_runner.hpp"

#include <gtest/gtest.h>

#include <cstdlib>

#include "isaac_deploy_core/inference_controller/runner/inference_runner.hpp"

namespace isaac_deploy_core
{

TEST(TritonRunnerTest, CreateFailsWithNonexistentFile) {
  TritonRunnerConfig config{.model_path = "/nonexistent/path/model.onnx"};
  auto result = TritonRunner::create(config);
  EXPECT_FALSE(result.has_value());
  EXPECT_EQ(result.error().code, Error::Code::kNotFound);
}

namespace
{

struct TestPaths
{
  std::filesystem::path test_data_dir;
  std::filesystem::path backend_dir;
};

void ResolveTestPaths(TestPaths & paths)
{
#ifdef ISAAC_DEPLOY_TEST_DATA_DIR
  paths.test_data_dir = ISAAC_DEPLOY_TEST_DATA_DIR;
  paths.backend_dir = ISAAC_DEPLOY_TEST_BACKEND_DIR;
#else
  const char * source_dir = std::getenv("TEST_SRCDIR");
  const char * workspace = std::getenv("TEST_WORKSPACE");
  ASSERT_NE(source_dir, nullptr) << "Bazel test runfiles are unavailable";
  ASSERT_NE(workspace, nullptr) << "Bazel test workspace is unavailable";
  const auto pkg = std::filesystem::path(source_dir) / workspace /
    "ros_ws/src/isaac_ros_deploy/isaac_deploy/isaac_deploy_core";
  paths.test_data_dir = pkg / "test_data";
  paths.backend_dir = pkg / "ros_ws/tritonserver/backends";
#endif
  ASSERT_TRUE(std::filesystem::is_directory(paths.test_data_dir)) << paths.test_data_dir;
  ASSERT_TRUE(std::filesystem::is_directory(paths.backend_dir)) << paths.backend_dir;
}

}  // namespace

TEST(TritonRunnerTest, RecreateAfterInference) {
  TestPaths paths;
  ASSERT_NO_FATAL_FAILURE(ResolveTestPaths(paths));
  const TritonRunnerConfig config{
    .model_path = paths.test_data_dir / "test_model.onnx",
    .backend_dir = paths.backend_dir};
  for (int lifetime = 0; lifetime < 2; ++lifetime) {
    auto runner = TritonRunner::create(config);
    ASSERT_TRUE(runner.has_value()) << runner.error().message;
    for (int i = 0; i < 4; ++i) {
      ASSERT_TRUE((*runner)->warmup().has_value());
    }
  }
}

TEST(TritonRunnerTest, RunsOnCpuInstance) {
  TestPaths paths;
  ASSERT_NO_FATAL_FAILURE(ResolveTestPaths(paths));
  const TritonRunnerConfig config{
    .model_path = paths.test_data_dir / "test_model.onnx",
    .backend_dir = paths.backend_dir,
    .use_cpu = true};
  auto runner = TritonRunner::create(config);
  ASSERT_TRUE(runner.has_value()) << runner.error().message;
  EXPECT_EQ((*runner)->instance_kind(), "KIND_CPU");
  EXPECT_TRUE((*runner)->warmup().has_value());
}

TEST(TritonRunnerTest, InferenceRunnerForwardsUseCpu) {
  TestPaths paths;
  ASSERT_NO_FATAL_FAILURE(ResolveTestPaths(paths));
  setenv("TRITON_BACKEND_DIRECTORY", paths.backend_dir.c_str(), 1);
  auto runner = InferenceRunner::create(
    {.model_path = paths.test_data_dir / "test_model.onnx", .runner_type = "triton",
      .use_cpu = true});
  ASSERT_TRUE(runner.has_value()) << runner.error().message;
  const auto * triton_runner = dynamic_cast<const TritonRunner *>(runner->get());
  ASSERT_NE(triton_runner, nullptr);
  EXPECT_EQ(triton_runner->instance_kind(), "KIND_CPU");
}

TEST(TritonRunnerTest, MockRunnerRejectsUseCpu) {
  auto runner = InferenceRunner::create({.runner_type = "mock", .use_cpu = true});
  ASSERT_FALSE(runner.has_value());
  EXPECT_EQ(runner.error().code, Error::Code::kInvalidArgument);
}

}  // namespace isaac_deploy_core
