// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <stdexcept>

#include "isaac_ros_deploy_converters/converters/converter_plugin.hpp"
#include "isaac_ros_deploy_converters/converters/converter_plugin_loader.hpp"

TEST(ConverterPluginLoading, MultiplePluginsShareKindInBothDirections)
{
  // Also exercise shutdown when clients touched the registries before discovery.
  auto & inputs = isaac_ros_deploy_converters::MessageToTensorConverterRegistry::instance();
  auto & outputs = isaac_ros_deploy_converters::OutputConverterRegistry::instance();
  EXPECT_THROW(isaac_ros_deploy_converters::load_converter_plugins(
      rclcpp::get_logger("test"), "missing_plugin"), std::runtime_error);
  isaac_ros_deploy_converters::load_converter_plugins(
    rclcpp::get_logger("test"), "converter_test_plugins::BDoublePlugin");
  for (const auto * type : {"std_msgs/msg/Float32", "std_msgs/msg/Float64"}) {
    auto input = inputs.create_for_kind("test/plugin_scalar", {}, type);
    auto output = outputs.create_for_kind("test/plugin_scalar", {1}, type);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(input->get_message_type(), type);
    EXPECT_EQ(output->get_message_type(), type);
    auto message = output->create_message();
    output->write(torch::tensor(2.5F), {}, message, 0);
    EXPECT_FLOAT_EQ(input->convert(output->serialize(message)).item<float>(), 2.5F);
  }
  EXPECT_EQ(inputs.create_for_kind("test/rollback"), nullptr);
  EXPECT_EQ(outputs.create_for_kind("test/rollback", {1}), nullptr);
  EXPECT_EQ(inputs.create_for_kind("test/plugin_scalar")->get_message_type(),
    "std_msgs/msg/Float64");
  EXPECT_EQ(outputs.create_for_kind("test/plugin_scalar", {1})->get_message_type(),
    "std_msgs/msg/Float64");
  EXPECT_THROW(outputs.register_converter(
      "test/plugin_scalar", "std_msgs/msg/Float32",
      [](const std::vector<int64_t> &) {
        return std::shared_ptr<isaac_ros_deploy_converters::TensorToMessageConverter>{};
      }), std::invalid_argument);

  // A second builder must see the same factories without registering twice.
  isaac_ros_deploy_converters::load_converter_plugins(rclcpp::get_logger("second_builder"));
  EXPECT_NE(inputs.create_for_kind("state/joint/position"), nullptr);
  EXPECT_NE(outputs.create_for_kind("velocity_command", {1, 3}), nullptr);

  // Later callers must still have their required plugin validated.
  EXPECT_NO_THROW(isaac_ros_deploy_converters::load_converter_plugins(
      rclcpp::get_logger("third_builder"), "converter_test_plugins::AFloatPlugin"));
  EXPECT_THROW(isaac_ros_deploy_converters::load_converter_plugins(
      rclcpp::get_logger("third_builder"), "missing_plugin"), std::runtime_error);
  EXPECT_THROW(isaac_ros_deploy_converters::load_converter_plugins(
      rclcpp::get_logger("third_builder"), "converter_test_plugins::CRejectedPlugin"),
    std::runtime_error);
  // Declared in the plugin XML, but its library does not exist.
  EXPECT_THROW(isaac_ros_deploy_converters::load_converter_plugins(
      rclcpp::get_logger("third_builder"), "converter_test_plugins::DMissingLibraryPlugin"),
    std::runtime_error);
}
