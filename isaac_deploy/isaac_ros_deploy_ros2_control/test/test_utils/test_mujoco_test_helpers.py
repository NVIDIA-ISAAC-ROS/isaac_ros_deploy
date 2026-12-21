# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for controller readiness polling under continuous callbacks."""

from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco_test_helpers as helpers


class TestControllerReadinessPolling(unittest.TestCase):
    """Keep service traffic bounded even when spin_once never waits."""

    def setUp(self):
        """Simulate a fast clock callback and immediate service responses."""
        self.now = 0.0
        self.request_times = []
        self.states = {'safety': 'inactive', 'inference': 'inactive'}
        self.node = Mock()
        self.client = self.node.create_client.return_value
        self.client.service_is_ready.return_value = True
        self.client.call_async.side_effect = self._respond
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        for name in ('time', 'monotonic'):
            self.patches.enter_context(
                patch.object(helpers.time, name, side_effect=lambda: self.now))
        self.patches.enter_context(
            patch.object(helpers.rclpy, 'spin_once', side_effect=self._ready_callback))
        self.patches.enter_context(
            patch.object(helpers.rclpy, 'spin_until_future_complete'))

    def _ready_callback(self, node, timeout_sec):
        # A busy /clock subscription returns long before the 0.1 s timeout.
        self.now += 0.001

    def _respond(self, request):
        self.request_times.append(self.now)
        response = SimpleNamespace(controller=[
            SimpleNamespace(name=name, state=state)
            for name, state in self.states.items()
        ])
        return Mock(result=Mock(return_value=response))

    def test_busy_callbacks_do_not_flood_service_or_extend_timeout(self):
        """Limit polling to 10 Hz within the original readiness deadline."""
        with self.assertRaisesRegex(AssertionError, 'within 0.5s'):
            helpers.wait_for_controllers(
                self, self.node, ['safety', 'inference'], timeout_s=0.5)

        self.assertGreaterEqual(len(self.request_times), 4)
        self.assertLessEqual(len(self.request_times), 6)
        self.assertTrue(all(
            later - earlier >= 0.099
            for earlier, later in zip(self.request_times, self.request_times[1:])
        ))
        self.assertLess(self.now, 0.502)

    def test_every_required_controller_must_be_active(self):
        """Keep the readiness gate closed until all controllers are active."""
        self.states['safety'] = 'active'
        with self.assertRaisesRegex(AssertionError, 'within 0.5s'):
            helpers.wait_for_controllers(
                self, self.node, ['safety', 'inference'], timeout_s=0.5)

        self.states['inference'] = 'active'
        helpers.wait_for_controllers(
            self, self.node, ['safety', 'inference'], timeout_s=0.5)


if __name__ == '__main__':
    unittest.main()
