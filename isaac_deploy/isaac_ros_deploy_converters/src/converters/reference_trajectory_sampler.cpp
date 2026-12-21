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

#include "isaac_ros_deploy_converters/converters/reference_trajectory_sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "rclcpp/time.hpp"

namespace isaac_ros_deploy_converters
{

namespace
{

using Quaternion = std::array<double, 4>;  // xyzw

Quaternion normalized(const Quaternion & q)
{
  const double norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  return {q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm};
}

Quaternion slerp(const Quaternion & from, Quaternion to, double alpha)
{
  double dot = from[0] * to[0] + from[1] * to[1] + from[2] * to[2] + from[3] * to[3];
  if (dot < 0.0) {
    for (auto & value : to) {
      value = -value;
    }
    dot = -dot;
  }
  if (dot > 0.9995) {
    Quaternion result;
    for (std::size_t i = 0; i < 4; ++i) {
      result[i] = from[i] + alpha * (to[i] - from[i]);
    }
    return normalized(result);
  }
  const double theta = std::acos(dot);
  const double from_weight = std::sin((1.0 - alpha) * theta) / std::sin(theta);
  const double to_weight = std::sin(alpha * theta) / std::sin(theta);
  Quaternion result;
  for (std::size_t i = 0; i < 4; ++i) {
    result[i] = from_weight * from[i] + to_weight * to[i];
  }
  return result;
}

/// Move `from` towards `to` by `alpha` in place: linearly, or by slerp of xyzw quaternions.
void blend_into(
  std::vector<double> & from, const std::vector<double> & to, double alpha, bool rotation)
{
  if (!rotation) {
    for (std::size_t i = 0; i < from.size(); ++i) {
      from[i] += alpha * (to[i] - from[i]);
    }
    return;
  }
  for (std::size_t i = 0; i + 3 < from.size(); i += 4) {
    const auto q = slerp(
      {from[i], from[i + 1], from[i + 2], from[i + 3]},
      {to[i], to[i + 1], to[i + 2], to[i + 3]}, alpha);
    std::copy(q.begin(), q.end(), from.begin() + static_cast<std::ptrdiff_t>(i));
  }
}

void require(bool condition, const std::string & message)
{
  if (!condition) {
    throw std::runtime_error("ReferenceMotionTrajectory: " + message);
  }
}

void require_finite(const std::vector<double> & values, const std::string & field)
{
  require(
    std::all_of(values.begin(), values.end(), [](double v) {return std::isfinite(v);}),
    field + " contains non-finite values");
}

/// Sample one trajectory at the relative time `t` into `out` (appended).
void sample_at(
  const ReferenceTrajectory & trajectory, ReferenceQuantity quantity, double t,
  std::vector<double> & out)
{
  const auto & values = trajectory.values(quantity);
  const auto & offsets = trajectory.time_offsets;
  const std::size_t row = values.size() / offsets.size();

  std::size_t index = 0;
  double alpha = 0.0;
  if (t >= offsets.back()) {
    index = offsets.size() - 1;
  } else if (t > offsets.front()) {
    index = static_cast<std::size_t>(
      std::upper_bound(offsets.begin(), offsets.end(), t) - offsets.begin()) - 1;
    alpha = (t - offsets[index]) / (offsets[index + 1] - offsets[index]);
  }

  const auto first = values.begin() + static_cast<std::ptrdiff_t>(index * row);
  std::vector<double> sample(first, first + static_cast<std::ptrdiff_t>(row));
  if (alpha > 0.0) {
    const auto next = first + static_cast<std::ptrdiff_t>(row);
    blend_into(
      sample, std::vector<double>(next, next + static_cast<std::ptrdiff_t>(row)), alpha,
      quantity == ReferenceQuantity::kBodyRotation);
  }
  out.insert(out.end(), sample.begin(), sample.end());
}

}  // namespace

std::size_t reference_quantity_width(ReferenceQuantity quantity)
{
  switch (quantity) {
    case ReferenceQuantity::kJointPosition:
    case ReferenceQuantity::kJointVelocity:
      return 1;
    case ReferenceQuantity::kBodyRotation:
      return 4;
    default:
      return 3;
  }
}

bool is_joint_quantity(ReferenceQuantity quantity)
{
  return quantity == ReferenceQuantity::kJointPosition ||
         quantity == ReferenceQuantity::kJointVelocity;
}

ReferenceTrajectory ReferenceTrajectory::from_message(
  const isaac_ros_deploy_interfaces::msg::ReferenceMotionTrajectory & msg)
{
  ReferenceTrajectory trajectory;
  trajectory.stamp_ns = rclcpp::Time(msg.header.stamp).nanoseconds();
  trajectory.frame_id = msg.header.frame_id;
  trajectory.time_offsets = msg.time_offsets;
  trajectory.joint_names = msg.joint_names;
  trajectory.body_names = msg.body_names;

  const std::size_t samples = msg.time_offsets.size();
  require(samples > 0, "time_offsets must not be empty");
  require_finite(msg.time_offsets, "time_offsets");
  for (std::size_t i = 1; i < samples; ++i) {
    require(msg.time_offsets[i] > msg.time_offsets[i - 1], "time_offsets must increase strictly");
  }

  const std::size_t joints = msg.joint_names.size();
  require(
    msg.joint_positions.size() == samples * joints,
    "joint_positions must have len(time_offsets) * len(joint_names) values");
  require(
    msg.joint_velocities.empty() || msg.joint_velocities.size() == samples * joints,
    "joint_velocities must be empty or match joint_positions");
  require_finite(msg.joint_positions, "joint_positions");
  require_finite(msg.joint_velocities, "joint_velocities");
  trajectory.joint_positions = msg.joint_positions;
  trajectory.joint_velocities = msg.joint_velocities;

  const std::size_t bodies = msg.body_names.size();
  require(
    msg.body_poses.size() == samples * bodies,
    "body_poses must have len(time_offsets) * len(body_names) entries");
  require(
    msg.body_twists.empty() || msg.body_twists.size() == samples * bodies,
    "body_twists must be empty or match body_poses");
  for (const auto & pose : msg.body_poses) {
    const auto & p = pose.position;
    const auto & q = pose.orientation;
    trajectory.body_positions.insert(trajectory.body_positions.end(), {p.x, p.y, p.z});
    trajectory.body_rotations.insert(trajectory.body_rotations.end(), {q.x, q.y, q.z, q.w});
  }
  for (const auto & twist : msg.body_twists) {
    const auto & v = twist.linear;
    const auto & w = twist.angular;
    trajectory.body_linear_velocities.insert(
      trajectory.body_linear_velocities.end(), {v.x, v.y, v.z});
    trajectory.body_angular_velocities.insert(
      trajectory.body_angular_velocities.end(), {w.x, w.y, w.z});
  }
  require_finite(trajectory.body_positions, "body_poses");
  require_finite(trajectory.body_rotations, "body_poses");
  require_finite(trajectory.body_linear_velocities, "body_twists");
  require_finite(trajectory.body_angular_velocities, "body_twists");
  for (std::size_t i = 0; i < trajectory.body_rotations.size(); i += 4) {
    Quaternion q;
    std::copy_n(trajectory.body_rotations.begin() + static_cast<std::ptrdiff_t>(i), 4, q.begin());
    require(
      q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] > 1e-12,
      "body_poses contains a zero quaternion");
    q = normalized(q);
    const auto destination = trajectory.body_rotations.begin() + static_cast<std::ptrdiff_t>(i);
    std::copy(q.begin(), q.end(), destination);
  }
  return trajectory;
}

const std::vector<std::string> & ReferenceTrajectory::names(ReferenceQuantity quantity) const
{
  return is_joint_quantity(quantity) ? joint_names : body_names;
}

const std::vector<double> & ReferenceTrajectory::values(ReferenceQuantity quantity) const
{
  switch (quantity) {
    case ReferenceQuantity::kJointPosition:
      return joint_positions;
    case ReferenceQuantity::kJointVelocity:
      return joint_velocities;
    case ReferenceQuantity::kBodyPosition:
      return body_positions;
    case ReferenceQuantity::kBodyRotation:
      return body_rotations;
    case ReferenceQuantity::kBodyLinearVelocity:
      return body_linear_velocities;
    case ReferenceQuantity::kBodyAngularVelocity:
      return body_angular_velocities;
  }
  throw std::logic_error("unknown reference quantity");
}

ReferenceTrajectorySampler::ReferenceTrajectorySampler(double blend_duration)
: blend_duration_(blend_duration) {}

double ReferenceTrajectorySampler::blend_weight(const Layer & layer, int64_t now_ns) const
{
  if (blend_duration_ <= 0.0) {
    return 1.0;
  }
  const double elapsed = 1e-9 * static_cast<double>(now_ns - layer.blend_start_ns);
  return std::clamp(elapsed / blend_duration_, 0.0, 1.0);
}

void ReferenceTrajectorySampler::update(
  std::shared_ptr<const ReferenceTrajectory> trajectory, int64_t now_ns)
{
  if (!layers_.empty() && current().frame_id != trajectory->frame_id) {
    throw std::runtime_error(
            "ReferenceMotionTrajectory: frame changed from '" + current().frame_id + "' to '" +
            trajectory->frame_id + "'");
  }
  layers_.push_back({std::move(trajectory), now_ns});
  // Layers before the newest fully blended-in layer no longer affect the output.
  for (std::size_t i = layers_.size() - 1; i > 0; --i) {
    if (blend_weight(layers_[i], now_ns) >= 1.0) {
      layers_.erase(layers_.begin(), layers_.begin() + static_cast<std::ptrdiff_t>(i));
      break;
    }
  }
}

std::vector<double> ReferenceTrajectorySampler::sample(
  ReferenceQuantity quantity, const std::vector<int64_t> & times_ns, int64_t now_ns) const
{
  if (layers_.empty()) {
    throw std::runtime_error("ReferenceTrajectorySampler: no trajectory received yet");
  }
  const auto & names = current().names(quantity);
  if (current().values(quantity).empty() && !names.empty()) {
    throw std::runtime_error("ReferenceMotionTrajectory: missing values for requested quantity");
  }

  auto sample_all = [&](const ReferenceTrajectory & trajectory) {
      std::vector<double> out;
      out.reserve(times_ns.size() * names.size() * reference_quantity_width(quantity));
      if (names.empty()) {
        return out;
      }
      for (const auto time_ns : times_ns) {
        sample_at(trajectory, quantity, 1e-9 * static_cast<double>(time_ns - trajectory.stamp_ns),
          out);
      }
      return out;
    };

  // Fold the layers oldest first: each one fades in over the output of the ones before it.
  // Layers that cannot be blended (other elements or no values) restart the output.
  std::vector<double> output;
  bool has_output = false;
  for (const auto & layer : layers_) {
    const auto & trajectory = *layer.trajectory;
    if (trajectory.names(quantity) != names ||
      trajectory.values(quantity).empty() != names.empty())
    {
      output.clear();
      has_output = false;
      continue;
    }
    auto samples = sample_all(trajectory);
    const double weight = has_output ? blend_weight(layer, now_ns) : 1.0;
    if (weight >= 1.0) {
      output = std::move(samples);
    } else {
      blend_into(output, samples, weight, quantity == ReferenceQuantity::kBodyRotation);
    }
    has_output = true;
  }
  return output;
}

}  // namespace isaac_ros_deploy_converters
