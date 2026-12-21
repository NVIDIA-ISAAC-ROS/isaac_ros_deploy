# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
"""Exercise actuator bridge setup, gain processing, and teardown without Kit."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

from isaac_ros_deploy_isaac_sim_extension.extension import IsaacsimActuatorBridgeExtension
import pytest


@pytest.fixture
def runtime(monkeypatch):
    """Provide the Kit, simulation, and ROS interfaces used by bridge setup."""
    def module(name, **attributes):
        stub = ModuleType(name)
        stub.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, stub)
        parent, _, child = name.rpartition('.')
        if parent:
            monkeypatch.setattr(sys.modules[parent], child, stub, raising=False)
        return stub

    settings = {
        '/exts/isaac_ros_deploy_isaac_sim_extension/usd': 'deploy.usd',
        '/exts/isaac_ros_deploy_isaac_sim_extension/robot_path': '/Robot',
        '/exts/isaac_ros_deploy_isaac_sim_extension/physics_hz': 200.0,
    }
    module(
        'carb', settings=SimpleNamespace(get_settings=lambda: settings),
        log_info=Mock(), log_warn=Mock(), log_error=Mock(),
    )
    stage = Mock()
    context = SimpleNamespace(open_stage=Mock(), get_stage=lambda: stage)
    module('omni')
    module('omni.usd', get_context=lambda: context)
    module('omni.kit')
    update_stream = SimpleNamespace(create_subscription_to_pop=Mock())
    module(
        'omni.kit.app', get_app=lambda: SimpleNamespace(
            get_update_event_stream=lambda: update_stream),
    )

    module('isaacsim')
    module('isaacsim.core')
    simulation = SimpleNamespace(
        set_physics_dt=Mock(), initialize_physics=Mock(),
        register_callback=Mock(return_value=42), deregister_callback=Mock(),
    )
    module(
        'isaacsim.core.simulation_manager', SimulationManager=simulation,
        SimulationEvent=SimpleNamespace(PHYSICS_PRE_STEP='pre_step'),
    )
    module('isaacsim.core.experimental')
    articulation = SimpleNamespace(dof_names=['hip', 'knee'])
    module('isaacsim.core.experimental.prims', Articulation=Mock(return_value=articulation))
    actuator = SimpleNamespace(indices=SimpleNamespace(numpy=lambda: [0, 1]))
    actuated = SimpleNamespace(actuators=[actuator])
    module(
        'isaacsim.core.experimental.actuators',
        ArticulationActuators=Mock(return_value=actuated),
    )
    node = SimpleNamespace(destroy_node=Mock())
    ros = module(
        'rclpy', ok=Mock(return_value=False), init=Mock(),
        create_node=Mock(return_value=node), spin_once=Mock(), shutdown=Mock(),
    )
    injector = Mock(return_value=SimpleNamespace(topic='/isaac_sim_drive_gains'))
    module('isaac_ros_deploy_isaac_sim_extension.gain_injector', GainInjector=injector)
    bridge = IsaacsimActuatorBridgeExtension()
    monkeypatch.setattr(bridge, '_ensure_ground_and_light', Mock())
    monkeypatch.setattr(bridge, '_place_robot_on_ground', Mock())
    return SimpleNamespace(
        bridge=bridge, settings=settings, context=context, stage=stage,
        simulation=simulation, actuator=actuator, injector=injector,
        ros=ros, node=node, update_stream=update_stream,
    )


def test_setup_processes_gains_at_physics_and_render_rates(runtime):
    """Process ROS gains before physics steps as well as during render updates."""
    runtime.bridge._do_setup()

    runtime.context.open_stage.assert_called_once_with('deploy.usd')
    runtime.simulation.set_physics_dt.assert_called_once_with(1.0 / 200.0)
    runtime.simulation.initialize_physics.assert_called_once_with()
    runtime.ros.init.assert_called_once_with(args=None)
    runtime.injector.assert_called_once_with(
        runtime.node, [(runtime.actuator, 'hip'), (runtime.actuator, 'knee')],
    )

    callback = runtime.simulation.register_callback.call_args.args[0]
    assert runtime.simulation.register_callback.call_args.kwargs == {'event': 'pre_step'}
    callback(0.005)
    runtime.ros.spin_once.assert_called_once_with(runtime.node, timeout_sec=0.0)

    runtime.ros.ok.return_value = True
    update = runtime.update_stream.create_subscription_to_pop.call_args.args[0]
    update(None)
    assert runtime.ros.spin_once.call_count == 2


def test_shutdown_releases_physics_callback_and_ros_node(runtime):
    """Disabling the bridge removes its remaining callbacks and ROS resources."""
    runtime.bridge._do_setup()
    runtime.ros.ok.return_value = True

    runtime.bridge.on_shutdown()

    runtime.simulation.deregister_callback.assert_called_once_with(42)
    runtime.node.destroy_node.assert_called_once_with()
    runtime.ros.shutdown.assert_called_once_with()
    assert not runtime.bridge._state

    runtime.bridge.on_shutdown()
    runtime.simulation.deregister_callback.assert_called_once_with(42)
    runtime.node.destroy_node.assert_called_once_with()
