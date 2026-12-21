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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "isaac_ros_deploy_interfaces/msg/reference_motion_trajectory.hpp"

namespace isaac_ros_deploy_converters
{

/// Quantities that can be sampled from a reference motion trajectory.
enum class ReferenceQuantity
{
  kJointPosition,
  kJointVelocity,
  kBodyPosition,
  kBodyRotation,  // Quaternion, xyzw.
  kBodyLinearVelocity,
  kBodyAngularVelocity,
};

/// Number of values per element (joint or body) of a quantity, e.g. 3 for body positions.
std::size_t reference_quantity_width(ReferenceQuantity quantity);

/// Whether a quantity is per joint (as opposed to per body).
bool is_joint_quantity(ReferenceQuantity quantity);

/// A validated ReferenceMotionTrajectory with its samples unpacked into flat arrays.
struct ReferenceTrajectory
{
  int64_t stamp_ns = 0;
  std::string frame_id;
  std::vector<double> time_offsets;
  std::vector<std::string> joint_names;
  std::vector<std::string> body_names;
  /// Row-major [T, J * width] (joints) or [T, B * width] (bodies) arrays. Velocities are
  /// empty when the trajectory does not provide them.
  std::vector<double> joint_positions;
  std::vector<double> joint_velocities;
  std::vector<double> body_positions;
  std::vector<double> body_rotations;
  std::vector<double> body_linear_velocities;
  std::vector<double> body_angular_velocities;

  /// Unpack and validate a message. Throws std::runtime_error if it is malformed.
  static ReferenceTrajectory from_message(
    const isaac_ros_deploy_interfaces::msg::ReferenceMotionTrajectory & msg);

  const std::vector<std::string> & names(ReferenceQuantity quantity) const;
  const std::vector<double> & values(ReferenceQuantity quantity) const;
};

/// Samples the most recent reference trajectory at arbitrary times.
///
/// When a new trajectory arrives, samples cross-fade from the reference output so far to
/// the new trajectory over `blend_duration` seconds of evaluation time, so that producers
/// can publish overlapping trajectories (e.g. a motion generator replanning) without the
/// consumer seeing a jump. Trajectories that arrive during a fade continue from the blended
/// output. Each quantity fades on its own: during a fade, velocities blend the trajectories'
/// velocities and are not the derivative of the blended positions. Fading between two
/// stationary trajectories thus moves the position while the velocity stays zero.
/// Outside a trajectory's time window its first or last sample is held. All trajectories
/// must share one frame.
class ReferenceTrajectorySampler
{
public:
  explicit ReferenceTrajectorySampler(double blend_duration = 0.1);

  /// Track `trajectory` from evaluation time `now_ns` on. Throws std::runtime_error if its
  /// frame differs from the frame of the trajectories received before.
  void update(std::shared_ptr<const ReferenceTrajectory> trajectory, int64_t now_ns);
  void update(ReferenceTrajectory trajectory, int64_t now_ns)
  {
    update(std::make_shared<const ReferenceTrajectory>(std::move(trajectory)), now_ns);
  }

  /// Forget all trajectories.
  void reset() {layers_.clear();}

  bool has_trajectory() const {return !layers_.empty();}
  const ReferenceTrajectory & current() const {return *layers_.back().trajectory;}

  /// Sample `quantity` at the absolute times `times_ns` for an evaluation at `now_ns`.
  /// Returns a row-major [times, elements, width] array, elements in the order of
  /// current().names(quantity). Throws std::runtime_error if the trajectory lacks the
  /// quantity.
  std::vector<double> sample(
    ReferenceQuantity quantity, const std::vector<int64_t> & times_ns, int64_t now_ns) const;

private:
  struct Layer
  {
    std::shared_ptr<const ReferenceTrajectory> trajectory;
    int64_t blend_start_ns;
  };

  /// Weight of `layer` over the layers before it at evaluation time `now_ns`.
  double blend_weight(const Layer & layer, int64_t now_ns) const;

  double blend_duration_;
  /// Trajectories that still contribute to the output, oldest first. The first layer is
  /// fully blended in; each later one fades in over the output of the layers before it.
  std::vector<Layer> layers_;
};

}  // namespace isaac_ros_deploy_converters
