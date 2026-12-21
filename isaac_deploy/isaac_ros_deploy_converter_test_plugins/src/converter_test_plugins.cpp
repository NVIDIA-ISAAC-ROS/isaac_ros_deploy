// SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "isaac_ros_deploy_converters/converters/converter_plugin.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "std_msgs/msg/float32.hpp"
#include "std_msgs/msg/float64.hpp"

namespace converter_test_plugins
{

template<typename MsgT>
std::string message_type();

template<>
std::string message_type<std_msgs::msg::Float32>() {return "std_msgs/msg/Float32";}

template<>
std::string message_type<std_msgs::msg::Float64>() {return "std_msgs/msg/Float64";}

template<typename MsgT>
class InputConverter : public isaac_ros_deploy_converters::MessageToTensorConverter
{
public:
  std::string get_kind() const override {return "test/plugin_scalar";}
  std::string get_message_type() const override {return message_type<MsgT>();}
  torch::Tensor convert(const std::shared_ptr<rclcpp::SerializedMessage> & msg) override
  {
    // Lookup from inside the plugin DSO must see the host's committed registry.
    if (!isaac_ros_deploy_converters::MessageToTensorConverterRegistry::instance().create_for_kind(
        "test/plugin_scalar", {}, message_type<MsgT>()))
    {
      throw std::runtime_error("Plugin and host have separate input registries");
    }
    if (!isaac_ros_deploy_converters::OutputConverterRegistry::instance().create_for_kind(
        "test/plugin_scalar", {1}, message_type<MsgT>()))
    {
      throw std::runtime_error("Plugin and host have separate output registries");
    }
    MsgT typed;
    rclcpp::Serialization<MsgT>().deserialize_message(msg.get(), &typed);
    return torch::tensor({static_cast<float>(typed.data)});
  }
};

template<typename MsgT>
class OutputConverter : public isaac_ros_deploy_converters::TypedOutputConverter<MsgT>
{
public:
  std::string get_kind() const override {return "test/plugin_scalar";}
  std::string get_message_type() const override {return message_type<MsgT>();}
  void write(
    const torch::Tensor & tensor, const std::vector<std::string> &,
    const std::shared_ptr<void> & msg, int64_t) const override
  {
    static_cast<MsgT *>(msg.get())->data = tensor.item<float>();
  }
};

template<typename MsgT>
class ScalarPlugin : public isaac_ros_deploy_converters::ConverterPlugin
{
public:
  void register_converters(
    isaac_ros_deploy_converters::MessageToTensorConverterRegistry & inputs,
    isaac_ros_deploy_converters::OutputConverterRegistry & outputs) override
  {
    inputs.register_converter("test/plugin_scalar", message_type<MsgT>(),
      [](const std::string &) {return std::make_shared<InputConverter<MsgT>>();});
    outputs.register_converter("test/plugin_scalar", message_type<MsgT>(),
      [](const std::vector<int64_t> &) {return std::make_shared<OutputConverter<MsgT>>();});
  }
};

class AFloatPlugin : public ScalarPlugin<std_msgs::msg::Float32> {};
class BDoublePlugin : public ScalarPlugin<std_msgs::msg::Float64> {};

class CRejectedPlugin : public isaac_ros_deploy_converters::ConverterPlugin
{
public:
  void register_converters(
    isaac_ros_deploy_converters::MessageToTensorConverterRegistry & inputs,
    isaac_ros_deploy_converters::OutputConverterRegistry & outputs) override
  {
    inputs.register_converter("test/rollback", message_type<std_msgs::msg::Float32>(),
      [](const std::string &) {
        return std::make_shared<InputConverter<std_msgs::msg::Float32>>();
      });
    outputs.register_converter("test/rollback", message_type<std_msgs::msg::Float32>(),
      [](const std::vector<int64_t> &) {
        return std::make_shared<OutputConverter<std_msgs::msg::Float32>>();
      });
    // A genuine key collision must reject this whole plugin, not its siblings.
    inputs.register_converter("test/plugin_scalar", message_type<std_msgs::msg::Float32>(),
      [](const std::string &) {
        return std::make_shared<InputConverter<std_msgs::msg::Float32>>();
      });
  }
};

}  // namespace converter_test_plugins

PLUGINLIB_EXPORT_CLASS(
  converter_test_plugins::AFloatPlugin, isaac_ros_deploy_converters::ConverterPlugin)
PLUGINLIB_EXPORT_CLASS(
  converter_test_plugins::BDoublePlugin, isaac_ros_deploy_converters::ConverterPlugin)
PLUGINLIB_EXPORT_CLASS(
  converter_test_plugins::CRejectedPlugin, isaac_ros_deploy_converters::ConverterPlugin)
