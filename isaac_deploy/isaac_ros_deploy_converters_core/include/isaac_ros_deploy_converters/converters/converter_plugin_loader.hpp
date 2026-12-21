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

#include <string>

#include "rclcpp/logger.hpp"

namespace isaac_ros_deploy_converters
{

/// Discover and register all installed converter plugins.
///
/// Loading is process-wide and idempotent. Failures in one plugin are logged
/// without preventing other plugins or built-in converters from being used.
/// A caller may name a required plugin. Every call throws if that plugin is
/// not registered. On the call that performs discovery it is also loaded
/// first, preserving its defaults when external plugins add alternative
/// message types for existing kinds. Discovery failure or failure of that
/// plugin during discovery throws; callers can retry. Other plugins are
/// registered atomically or logged and skipped.
void load_converter_plugins(
  const rclcpp::Logger & logger, const std::string & default_plugin = {});

}  // namespace isaac_ros_deploy_converters
