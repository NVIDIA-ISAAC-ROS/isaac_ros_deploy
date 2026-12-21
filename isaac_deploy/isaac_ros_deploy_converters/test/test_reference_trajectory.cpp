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

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "isaac_ros_deploy_interfaces/msg/reference_motion_trajectory.hpp"
#include "rclcpp/serialization.hpp"

#include "isaac_ros_deploy_converters/converters/converter_plugin_loader.hpp"
#include "isaac_ros_deploy_converters/converters/message_to_tensor_converter.hpp"
#include "isaac_ros_deploy_converters/converters/reference_trajectory_sampler.hpp"

namespace isaac_ros_deploy_converters
{
namespace
{

using isaac_deploy_core::TemporalSampling;
using TrajectoryMsg = isaac_ros_deploy_interfaces::msg::ReferenceMotionTrajectory;

constexpr int64_t kSecond = 1'000'000'000;
constexpr char kTrajectoryType[] = "isaac_ros_deploy_interfaces/msg/ReferenceMotionTrajectory";

/// Two joints and one body, sampled at stamp + {0, 1} s. Joint "a" moves from `start` to
/// `start + 1`; joint "b" stays at -1. The body yaws from 0 to 90 degrees while moving along x.
TrajectoryMsg make_trajectory(int64_t stamp_ns, double start = 0.0)
{
  TrajectoryMsg msg;
  msg.header.stamp.sec = static_cast<int32_t>(stamp_ns / kSecond);
  msg.header.stamp.nanosec = static_cast<uint32_t>(stamp_ns % kSecond);
  msg.header.frame_id = "world";
  msg.time_offsets = {0.0, 1.0};
  msg.joint_names = {"a", "b"};
  msg.joint_positions = {start, -1.0, start + 1.0, -1.0};
  msg.joint_velocities = {1.0, 0.0, 1.0, 0.0};
  msg.body_names = {"pelvis"};
  msg.body_poses.resize(2);
  msg.body_poses[0].orientation.w = 1.0;
  msg.body_poses[1].position.x = 2.0;
  msg.body_poses[1].orientation.z = std::sin(M_PI / 4);
  msg.body_poses[1].orientation.w = std::cos(M_PI / 4);
  return msg;
}

std::shared_ptr<rclcpp::SerializedMessage> serialize(const TrajectoryMsg & msg)
{
  auto serialized = std::make_shared<rclcpp::SerializedMessage>();
  rclcpp::Serialization<TrajectoryMsg>().serialize_message(&msg, serialized.get());
  return serialized;
}

std::shared_ptr<MessageToTensorConverter> make_converter(
  const std::string & kind, const InputTermLayout & layout)
{
  load_converter_plugins(rclcpp::get_logger("reference_trajectory_test"));
  auto converter = MessageToTensorConverterRegistry::instance().create_for_kind(
    kind, "reference", kTrajectoryType);
  EXPECT_NE(converter, nullptr);
  converter->configure(layout);
  return converter;
}

rclcpp::Time at(int64_t time_ns) {return rclcpp::Time(time_ns, RCL_ROS_TIME);}

/// Temporal sampling of a time-series input right after the batch axis.
TemporalSampling every_ms(double period_ms) {return {.axis = 1, .period_ms = period_ms};}

TrajectoryMsg without_bodies(TrajectoryMsg msg)
{
  msg.body_names.clear();
  msg.body_poses.clear();
  msg.body_twists.clear();
  return msg;
}

// --- Sampler ---

TEST(ReferenceTrajectorySamplerTest, InterpolatesAndHoldsEnds)
{
  ReferenceTrajectorySampler sampler(0.0);
  sampler.update(ReferenceTrajectory::from_message(make_trajectory(10 * kSecond)), 10 * kSecond);

  const auto values = sampler.sample(
    ReferenceQuantity::kJointPosition,
    {9 * kSecond, 10 * kSecond + kSecond / 4, 12 * kSecond}, 10 * kSecond);
  EXPECT_EQ(values, (std::vector<double>{0.0, -1.0, 0.25, -1.0, 1.0, -1.0}));
}

TEST(ReferenceTrajectorySamplerTest, SlerpsBodyRotations)
{
  ReferenceTrajectorySampler sampler(0.0);
  sampler.update(ReferenceTrajectory::from_message(make_trajectory(0)), 0);

  const auto rotation = sampler.sample(ReferenceQuantity::kBodyRotation, {kSecond / 2}, 0);
  ASSERT_EQ(rotation.size(), 4u);
  EXPECT_NEAR(rotation[2], std::sin(M_PI / 8), 1e-9);
  EXPECT_NEAR(rotation[3], std::cos(M_PI / 8), 1e-9);
  const auto position = sampler.sample(ReferenceQuantity::kBodyPosition, {kSecond / 2}, 0);
  EXPECT_EQ(position, (std::vector<double>{1.0, 0.0, 0.0}));
}

TEST(ReferenceTrajectorySamplerTest, CrossFadesFromPreviousTrajectory)
{
  ReferenceTrajectorySampler sampler(0.2);
  sampler.update(ReferenceTrajectory::from_message(make_trajectory(0, 0.0)), 0);
  // The replacement trajectory is offset by +4 for joint "a".
  sampler.update(ReferenceTrajectory::from_message(make_trajectory(0, 4.0)), kSecond);

  auto joint_a = [&](int64_t now_ns) {
      return sampler.sample(ReferenceQuantity::kJointPosition, {now_ns}, now_ns)[0];
    };
  // At t=1 s the old trajectory gives 1 and the new one 5.
  EXPECT_DOUBLE_EQ(joint_a(kSecond), 1.0);
  EXPECT_DOUBLE_EQ(joint_a(kSecond + kSecond / 10), 3.0);
  EXPECT_DOUBLE_EQ(joint_a(kSecond + kSecond / 5), 5.0);
}

TEST(ReferenceTrajectorySamplerTest, UpdateDuringFadeContinuesFromBlendedOutput)
{
  ReferenceTrajectorySampler sampler(0.2);
  auto constant = [](double value) {
      auto msg = make_trajectory(0);
      msg.joint_positions = {value, 0.0, value, 0.0};
      return ReferenceTrajectory::from_message(msg);
    };
  auto joint_a = [&](int64_t now_ns) {
      return sampler.sample(ReferenceQuantity::kJointPosition, {now_ns}, now_ns)[0];
    };
  sampler.update(constant(0.0), 0);
  sampler.update(constant(10.0), 0);
  EXPECT_DOUBLE_EQ(joint_a(kSecond / 10), 5.0);
  // A third trajectory halfway through the fade starts from the blended output, not from 10.
  sampler.update(constant(20.0), kSecond / 10);
  EXPECT_DOUBLE_EQ(joint_a(kSecond / 10), 5.0);
  EXPECT_DOUBLE_EQ(joint_a(kSecond / 5), 15.0);
  EXPECT_DOUBLE_EQ(joint_a(3 * kSecond / 10), 20.0);
}

TEST(ReferenceTrajectorySamplerTest, FadesPositionsAndVelocitiesIndependently)
{
  ReferenceTrajectorySampler sampler(0.2);
  auto stationary = [](double value) {
      auto msg = make_trajectory(0);
      msg.joint_positions = {value, 0.0, value, 0.0};
      msg.joint_velocities = {0.0, 0.0, 0.0, 0.0};
      return ReferenceTrajectory::from_message(msg);
    };
  sampler.update(stationary(0.0), 0);
  sampler.update(stationary(1.0), 0);

  const int64_t mid_fade = kSecond / 10;
  EXPECT_DOUBLE_EQ(
    sampler.sample(ReferenceQuantity::kJointPosition, {mid_fade}, mid_fade)[0], 0.5);
  EXPECT_DOUBLE_EQ(
    sampler.sample(ReferenceQuantity::kJointVelocity, {mid_fade}, mid_fade)[0], 0.0);
}

TEST(ReferenceTrajectorySamplerTest, RejectsFrameChanges)
{
  ReferenceTrajectorySampler sampler;
  sampler.update(ReferenceTrajectory::from_message(make_trajectory(0)), 0);
  auto other_frame = make_trajectory(0);
  other_frame.header.frame_id = "odom";
  EXPECT_THROW(
    sampler.update(ReferenceTrajectory::from_message(other_frame), 0), std::runtime_error);
}

TEST(ReferenceTrajectorySamplerTest, DoesNotBlendDifferentJointSets)
{
  ReferenceTrajectorySampler sampler(1.0);
  sampler.update(ReferenceTrajectory::from_message(make_trajectory(0, 0.0)), 0);
  auto other = make_trajectory(0, 4.0);
  other.joint_names = {"a", "c"};
  sampler.update(ReferenceTrajectory::from_message(other), 0);

  EXPECT_DOUBLE_EQ(sampler.sample(ReferenceQuantity::kJointPosition, {0}, 0)[0], 4.0);
}

TEST(ReferenceTrajectorySamplerTest, DifferentJointSetRestartsTheBlend)
{
  ReferenceTrajectorySampler sampler(0.2);
  auto constant = [](double value, std::vector<std::string> names) {
      auto msg = make_trajectory(0);
      msg.joint_names = std::move(names);
      msg.joint_positions = {value, 0.0, value, 0.0};
      return ReferenceTrajectory::from_message(msg);
    };
  sampler.update(constant(0.0, {"a", "b"}), 0);
  sampler.update(constant(4.0, {"a", "c"}), 0);
  sampler.update(constant(10.0, {"a", "b"}), 0);

  // The trajectory before the incompatible one must not fade into the newest one.
  EXPECT_DOUBLE_EQ(
    sampler.sample(ReferenceQuantity::kJointPosition, {kSecond / 10}, kSecond / 10)[0], 10.0);
}

TEST(ReferenceTrajectorySamplerTest, RequiresRequestedQuantity)
{
  auto msg = make_trajectory(0);
  msg.joint_velocities.clear();
  ReferenceTrajectorySampler sampler;
  sampler.update(ReferenceTrajectory::from_message(msg), 0);
  EXPECT_THROW(
    sampler.sample(ReferenceQuantity::kJointVelocity, {0}, 0), std::runtime_error);
  EXPECT_THROW(
    sampler.sample(ReferenceQuantity::kBodyLinearVelocity, {0}, 0), std::runtime_error);
}

TEST(ReferenceTrajectoryTest, RejectsMalformedMessages)
{
  auto unordered = make_trajectory(0);
  unordered.time_offsets = {1.0, 1.0};
  EXPECT_THROW(ReferenceTrajectory::from_message(unordered), std::runtime_error);

  auto short_joints = make_trajectory(0);
  short_joints.joint_positions.pop_back();
  EXPECT_THROW(ReferenceTrajectory::from_message(short_joints), std::runtime_error);

  auto zero_quaternion = make_trajectory(0);
  zero_quaternion.body_poses[0].orientation.w = 0.0;
  EXPECT_THROW(ReferenceTrajectory::from_message(zero_quaternion), std::runtime_error);

  auto non_finite = make_trajectory(0);
  non_finite.joint_positions[0] = std::nan("");
  EXPECT_THROW(ReferenceTrajectory::from_message(non_finite), std::runtime_error);

  EXPECT_THROW(ReferenceTrajectory::from_message(TrajectoryMsg{}), std::runtime_error);
}

// --- Converter ---

TEST(ReferenceTrajectoryConverterTest, ExistingKindsKeepTheirDefaultMessageTypes)
{
  load_converter_plugins(rclcpp::get_logger("reference_trajectory_test"));
  auto & registry = MessageToTensorConverterRegistry::instance();
  EXPECT_EQ(
    registry.create_for_kind("command/joint/position")->get_message_type(),
    "isaac_ros_deploy_interfaces/msg/JointCommand");
  EXPECT_EQ(
    registry.create_for_kind("command/body/rotation")->get_message_type(),
    "isaac_ros_deploy_interfaces/msg/BodyCommand");
  EXPECT_EQ(registry.create_for_kind("command/body/position")->get_message_type(), kTrajectoryType);
}

TEST(ReferenceTrajectoryConverterTest, SingleFrameInputSamplesAtEvaluationTime)
{
  auto converter = make_converter("command/joint/position", {{1, 2}, {}});
  const auto msg = serialize(make_trajectory(0));

  const auto tensor = converter->convert_at(msg, at(kSecond / 2));
  ASSERT_EQ(tensor.sizes(), (std::vector<int64_t>{1, 2}));
  EXPECT_FLOAT_EQ(tensor[0][0].item<float>(), 0.5f);
  EXPECT_FLOAT_EQ(tensor[0][1].item<float>(), -1.0f);
  EXPECT_EQ(
    converter->get_tensor_spec().names,
    (std::vector<std::vector<std::string>>{{}, {"a", "b"}}));
}

TEST(ReferenceTrajectoryConverterTest, TimeSeriesInputSamplesAtPolicyPeriod)
{
  auto converter = make_converter("command/joint/position", {{1, 3, 2}, every_ms(250.0)});
  const auto msg = serialize(make_trajectory(0));

  const auto tensor = converter->convert_at(msg, at(kSecond / 4));
  ASSERT_EQ(tensor.sizes(), (std::vector<int64_t>{1, 3, 2}));
  EXPECT_FLOAT_EQ(tensor[0][0][0].item<float>(), 0.25f);
  EXPECT_FLOAT_EQ(tensor[0][1][0].item<float>(), 0.5f);
  EXPECT_FLOAT_EQ(tensor[0][2][0].item<float>(), 0.75f);
  EXPECT_EQ(
    converter->get_tensor_spec().names,
    (std::vector<std::vector<std::string>>{{}, {}, {"a", "b"}}));
}

TEST(ReferenceTrajectoryConverterTest, BodyRotationsAreXyzw)
{
  auto converter = make_converter("command/body/rotation", {{1, 2, 1, 4}, every_ms(1000.0)});
  const auto tensor = converter->convert_at(serialize(make_trajectory(0)), at(0));

  ASSERT_EQ(tensor.sizes(), (std::vector<int64_t>{1, 2, 1, 4}));
  EXPECT_FLOAT_EQ(tensor[0][0][0][3].item<float>(), 1.0f);
  EXPECT_NEAR(tensor[0][1][0][2].item<float>(), std::sin(M_PI / 4), 1e-6);
  EXPECT_EQ(
    converter->get_tensor_spec().names,
    (std::vector<std::vector<std::string>>{{}, {}, {"pelvis"}, {"x", "y", "z", "w"}}));
}

TEST(ReferenceTrajectoryConverterTest, ReusesTrajectoryUntilANewMessageArrives)
{
  auto converter = make_converter("command/joint/position", {{1, 2}, {}});
  const auto first = serialize(make_trajectory(0, 0.0));
  converter->convert_at(first, at(0));
  // Re-converting the latched message continues the same trajectory without a new blend.
  EXPECT_FLOAT_EQ(converter->convert_at(first, at(kSecond))[0][0].item<float>(), 1.0f);
}

TEST(ReferenceTrajectoryConverterTest, ResetForgetsEarlierTrajectories)
{
  auto converter = make_converter("command/joint/position", {{1, 2}, {}});
  converter->convert_at(serialize(make_trajectory(0)), at(0));
  converter->reset();
  // After a reset, other element names are accepted and used without a fade.
  auto renamed = make_trajectory(0, 4.0);
  renamed.joint_names = {"b", "a"};
  EXPECT_FLOAT_EQ(converter->convert_at(serialize(renamed), at(0))[0][0].item<float>(), 4.0f);
  EXPECT_EQ(
    converter->get_tensor_spec().names,
    (std::vector<std::vector<std::string>>{{}, {"b", "a"}}));
}

TEST(ReferenceTrajectoryConverterTest, RejectsUnusableLayoutsAndNameChanges)
{
  load_converter_plugins(rclcpp::get_logger("reference_trajectory_test"));
  auto converter = MessageToTensorConverterRegistry::instance().create_for_kind(
    "command/joint/position", "reference", kTrajectoryType);
  EXPECT_THROW(
    converter->configure({{1, 2, 3}, TemporalSampling{.axis = 2, .period_ms = 20.0}}),
    std::invalid_argument);
  EXPECT_THROW(converter->configure({{1, 3, 2}, {}}), std::invalid_argument);
  EXPECT_THROW(converter->configure({{1, 0, 2}, every_ms(20.0)}), std::invalid_argument);
  EXPECT_NO_THROW(converter->configure({{1, 1, 2}, {}}));

  converter->configure({{1, 2}, {}});
  converter->convert_at(serialize(make_trajectory(0)), at(0));
  auto renamed = make_trajectory(0);
  renamed.joint_names = {"b", "a"};
  EXPECT_THROW(converter->convert_at(serialize(renamed), at(0)), std::runtime_error);
}

TEST(ReferenceTrajectoryConverterTest, RejectsTrajectoriesWithoutTheRequiredElements)
{
  auto converter = make_converter("command/body/rotation", {{1, 1, 4}, {}});
  // A joint-only trajectory is valid, but cannot feed a body input.
  EXPECT_THROW(
    converter->convert_at(serialize(without_bodies(make_trajectory(0))), at(0)),
    std::runtime_error);
  EXPECT_TRUE(converter->get_tensor_spec().names.empty());

  // The converter recovers on the next usable trajectory.
  const auto tensor = converter->convert_at(serialize(make_trajectory(0)), at(0));
  ASSERT_EQ(tensor.sizes(), (std::vector<int64_t>{1, 1, 4}));
  EXPECT_FLOAT_EQ(tensor[0][0][3].item<float>(), 1.0f);
  EXPECT_EQ(
    converter->get_tensor_spec().names,
    (std::vector<std::vector<std::string>>{{}, {"pelvis"}, {"x", "y", "z", "w"}}));
}

TEST(ReferenceTrajectoryConverterTest, RejectsTrajectoriesWithoutTheRequestedQuantity)
{
  auto converter = make_converter("command/joint/velocity", {{1, 2}, {}});
  auto positions_only = make_trajectory(0);
  positions_only.joint_velocities.clear();
  EXPECT_THROW(converter->convert_at(serialize(positions_only), at(0)), std::runtime_error);
  EXPECT_EQ(converter->convert_at(serialize(make_trajectory(0)), at(0)).sizes(),
    (std::vector<int64_t>{1, 2}));
}

TEST(ReferenceTrajectoryConverterTest, RejectedTrajectoryKeepsTheEarlierOne)
{
  auto converter = make_converter("command/body/position", {{1, 1, 3}, {}});
  auto body_x = [&](const TrajectoryMsg & msg, int64_t now_ns) {
      return converter->convert_at(serialize(msg), at(now_ns))[0][0][0].item<float>();
    };
  EXPECT_FLOAT_EQ(body_x(make_trajectory(0), 0), 0.0f);
  EXPECT_THROW(body_x(without_bodies(make_trajectory(0)), kSecond / 2), std::runtime_error);
  // The next trajectory fades in from the one tracked before the rejected message: at the
  // start of the fade the output still follows the first trajectory (x = 1 at t = 0.5 s).
  auto shifted = make_trajectory(0);
  for (auto & pose : shifted.body_poses) {
    pose.position.x += 10.0;
  }
  EXPECT_FLOAT_EQ(body_x(shifted, kSecond / 2), 1.0f);
}

}  // namespace
}  // namespace isaac_ros_deploy_converters
