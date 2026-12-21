# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Builds converter plugins the same way a downstream package would: only the installed
# isaac_ros_deploy_converters_core exports are used, and pluginlib registers the plugin XML.
cmake_minimum_required(VERSION 3.16)
project(isaac_ros_deploy_converter_test_plugins)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -Werror)
endif()

find_package(ament_cmake REQUIRED)
find_package(isaac_ros_deploy_converters_core REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_library(converter_test_plugins SHARED src/converter_test_plugins.cpp)
ament_target_dependencies(converter_test_plugins pluginlib rclcpp std_msgs)
target_link_libraries(converter_test_plugins
  isaac_ros_deploy_converters_core::converter_interfaces
  ${TORCH_LIBRARIES}
)
set_target_properties(converter_test_plugins PROPERTIES
  INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib"
  BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib"
)

install(
  TARGETS converter_test_plugins
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

# The first argument is the package that owns the ConverterPlugin base class.
pluginlib_export_plugin_description_file(isaac_ros_deploy_converters_core converter_plugins.xml)

ament_package()
