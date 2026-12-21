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

#pragma once

#include "isaac_ros_deploy_converters/converters/message_to_tensor_converter.hpp"
#include "isaac_ros_deploy_converters/converters/tensor_to_message_converter.hpp"

namespace isaac_ros_deploy_converters
{

/// Extension point for converters supplied by downstream ROS packages.
///
/// Implementations are discovered with pluginlib. A plugin may register input
/// converters, output converters, or both. Registered factories must not
/// capture the plugin instance. The plugin library remains loaded for the
/// lifetime of the process.
/// Register only through the supplied registries, not their global instances,
/// so a failed plugin registration can be discarded atomically.
class ConverterPlugin
{
public:
  virtual ~ConverterPlugin() = default;

  virtual void register_converters(
    MessageToTensorConverterRegistry & input_registry,
    OutputConverterRegistry & output_registry) = 0;
};

}  // namespace isaac_ros_deploy_converters
