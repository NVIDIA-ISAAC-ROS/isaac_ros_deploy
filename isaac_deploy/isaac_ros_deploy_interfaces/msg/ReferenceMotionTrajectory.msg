# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Reference motion over a time window. Any reference producer (motion file player,
# online motion generator, planner) publishes this message; consumers track the most
# recent trajectory, sample it at their own evaluation times and interpolate between
# samples. Sample i is the reference at header.stamp + time_offsets[i].

# frame_id is the frame of all poses and twists, typically the world frame in which the
# robot state is estimated.
std_msgs/Header header

# Sample times relative to header.stamp in seconds: at least one, finite and strictly
# increasing. Consumers hold the first and last samples outside this window.
float64[] time_offsets

# Joint names, length J. Defines the column order of the joint arrays.
string[] joint_names

# Row-major [T, J] arrays where T == len(time_offsets). joint_velocities MAY be empty.
float64[] joint_positions
float64[] joint_velocities

# Body names, length B. Defines the column order of the body arrays. MAY be empty.
string[] body_names

# Row-major [T, B] arrays in header.frame_id. body_twists MAY be empty.
geometry_msgs/Pose[] body_poses
geometry_msgs/Twist[] body_twists
