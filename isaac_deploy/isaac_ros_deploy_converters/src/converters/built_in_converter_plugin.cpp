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
#include <string>

#include "pluginlib/class_list_macros.hpp"

#include "isaac_ros_deploy_converters/converters/converter_plugin.hpp"
#include "isaac_ros_deploy_converters/converters/message_to_tensor_converter_nodes.hpp"

namespace isaac_ros_deploy_converters
{

void register_input_converters(MessageToTensorConverterRegistry & registry);
void register_output_converters(OutputConverterRegistry & registry);

class BuiltInConverterPlugin : public ConverterPlugin
{
public:
  void register_converters(
    MessageToTensorConverterRegistry & input_registry,
    OutputConverterRegistry & output_registry) override
  {
    register_input_converters(input_registry);
    register_output_converters(output_registry);
    input_registry.register_converter(
      "tensor", "isaac_ros_tensor_msgs/msg/TensorList",
      [](const std::string & source) {
        return std::make_shared<TensorListConverter>(source);
      });
  }
};

}  // namespace isaac_ros_deploy_converters

PLUGINLIB_EXPORT_CLASS(
  isaac_ros_deploy_converters::BuiltInConverterPlugin,
  isaac_ros_deploy_converters::ConverterPlugin)
