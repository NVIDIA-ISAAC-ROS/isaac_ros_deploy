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

#include "isaac_ros_deploy_converters/converters/converter_plugin_loader.hpp"

#include <algorithm>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "pluginlib/class_loader.hpp"
#include "pluginlib/exceptions.hpp"
#include "rclcpp/logging.hpp"
#include "rcpputils/shared_library.hpp"

#include "isaac_ros_deploy_converters/converters/converter_plugin.hpp"

namespace isaac_ros_deploy_converters
{
namespace
{
struct PluginRuntime
{
  std::mutex mutex;
  bool discovered = false;
  std::unique_ptr<pluginlib::ClassLoader<ConverterPlugin>> loader;
  std::vector<std::unique_ptr<rcpputils::SharedLibrary>> libraries;
  std::unordered_set<std::string> registered_plugins;
};

void discover_plugins(
  PluginRuntime & runtime, const rclcpp::Logger & logger, const std::string & default_plugin)
{
  std::unique_ptr<pluginlib::ClassLoader<ConverterPlugin>> loader;
  try {
    loader = std::make_unique<pluginlib::ClassLoader<ConverterPlugin>>(
      "isaac_ros_deploy_converters_core",
      "isaac_ros_deploy_converters::ConverterPlugin");
  } catch (const pluginlib::PluginlibException & exception) {
    RCLCPP_ERROR(logger, "Failed to initialize converter plugin discovery: %s",
      exception.what());
    throw;
  }

  std::vector<std::string> declared_classes;
  try {
    declared_classes = loader->getDeclaredClasses();
  } catch (const pluginlib::PluginlibException & exception) {
    RCLCPP_ERROR(logger, "Failed to enumerate converter plugins: %s", exception.what());
    throw;
  }

  std::sort(declared_classes.begin(), declared_classes.end());
  const auto preferred = std::find(
    declared_classes.begin(), declared_classes.end(), default_plugin);
  if (preferred != declared_classes.end()) {
    std::rotate(declared_classes.begin(), preferred, preferred + 1);
  } else if (!default_plugin.empty()) {
    throw std::runtime_error("Required converter plugin not discovered: " + default_plugin);
  }

  for (const auto & class_name : declared_classes) {
    try {
      auto plugin = loader->createSharedInstance(class_name);
      auto library = std::make_unique<rcpputils::SharedLibrary>(
        loader->getClassLibraryPath(class_name));
      auto & inputs = MessageToTensorConverterRegistry::instance();
      auto & outputs = OutputConverterRegistry::instance();
      auto next_inputs = inputs;
      auto next_outputs = outputs;
      // Publish both registries only after successful registration. A bad
      // plugin must not leave partially registered factories behind.
      plugin->register_converters(next_inputs, next_outputs);
      runtime.libraries.push_back(std::move(library));
      inputs = std::move(next_inputs);
      outputs = std::move(next_outputs);
      runtime.registered_plugins.insert(class_name);
      RCLCPP_INFO(logger, "Loaded converter plugin '%s'", class_name.c_str());
    } catch (const pluginlib::PluginlibException & exception) {
      RCLCPP_ERROR(
        logger, "Failed to load converter plugin '%s': %s",
        class_name.c_str(), exception.what());
      if (class_name == default_plugin) {throw;}
    } catch (const std::exception & exception) {
      RCLCPP_ERROR(
        logger, "Converter plugin '%s' failed during registration: %s",
        class_name.c_str(), exception.what());
      if (class_name == default_plugin) {throw;}
    }
  }
  runtime.loader = std::move(loader);
}
}  // namespace

void load_converter_plugins(const rclcpp::Logger & logger, const std::string & default_plugin)
{
  // Factories can outlive class_loader's global state during static teardown.
  // Independent library handles keep their code mapped for the process lifetime.
  static auto * runtime = new PluginRuntime;

  std::lock_guard<std::mutex> lock(runtime->mutex);
  if (!runtime->discovered) {
    discover_plugins(*runtime, logger, default_plugin);
    runtime->discovered = true;
  }
  // Discovery runs once, so every later caller must still verify its own requirement.
  if (!default_plugin.empty() && !runtime->registered_plugins.contains(default_plugin)) {
    throw std::runtime_error("Required converter plugin not loaded: " + default_plugin);
  }
}

}  // namespace isaac_ros_deploy_converters
