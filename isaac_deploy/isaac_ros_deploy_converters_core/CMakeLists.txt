# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.16)
project(isaac_ros_deploy_converters_core)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -Werror)
endif()

find_package(ament_cmake REQUIRED)
find_package(isaac_deploy_core REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rcpputils REQUIRED)
find_package(rclcpp REQUIRED)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_library(converter_interfaces SHARED src/converter_registries.cpp)
target_include_directories(converter_interfaces PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(converter_interfaces rclcpp)
target_link_libraries(converter_interfaces
  isaac_deploy_core::types
  ${TORCH_LIBRARIES}
)
set_target_properties(converter_interfaces PROPERTIES
  INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib"
  BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib"
)

add_library(converter_plugin_loader SHARED src/converter_plugin_loader.cpp)
target_include_directories(converter_plugin_loader PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(converter_plugin_loader pluginlib rclcpp rcpputils)
target_link_libraries(converter_plugin_loader converter_interfaces)

install(
  TARGETS converter_interfaces converter_plugin_loader
  EXPORT isaac_ros_deploy_converters_core_targets
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)

ament_export_include_directories(include)
ament_export_libraries(converter_interfaces converter_plugin_loader)
ament_export_targets(isaac_ros_deploy_converters_core_targets HAS_LIBRARY_TARGET)
ament_export_dependencies(isaac_deploy_core pluginlib rclcpp rcpputils)

ament_package()
