#!/usr/bin/env python3

# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for inference_graph.launch.py helper and wiring logic."""

import ast
from pathlib import Path

import pytest


BRINGUP_ROOT = Path(__file__).parents[1]


def _launch_tree():
    return ast.parse((BRINGUP_ROOT / 'launch' / 'inference_graph.launch.py').read_text())


def _load_launch_function(function_name):
    launch_file = BRINGUP_ROOT / 'launch' / 'inference_graph.launch.py'
    tree = ast.parse(launch_file.read_text())
    function_def = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )
    module = ast.Module(body=[function_def], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {}
    exec(compile(module, str(launch_file), 'exec'), namespace)
    return namespace[function_name]


def test_csv_string_to_list_strips_empty_and_whitespace_entries():
    csv_string_to_list = _load_launch_function('csv_string_to_list')

    assert csv_string_to_list('') == []
    assert csv_string_to_list(' ') == []
    assert csv_string_to_list('policy') == ['policy']
    assert csv_string_to_list(' policy , critic , ') == ['policy', 'critic']


def test_output_message_type_is_parsed_and_forwarded_to_output_builder():
    tree = _launch_tree()
    launch_function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == '_launch'
    )
    assignments = {
        node.targets[0].id: node.value
        for node in ast.walk(launch_function)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    }

    parser_call = assignments['output_message_type_params']
    assert isinstance(parser_call, ast.Call)
    assert parser_call.func.id == 'csv_string_to_dict'
    assert parser_call.args[1].value == 'output_message_type'

    output_builder_params = assignments['output_builder_params']
    expanded_names = {
        value.id
        for key, value in zip(output_builder_params.keys, output_builder_params.values)
        if key is None and isinstance(value, ast.Name)
    }
    assert 'output_message_type_params' in expanded_names

    declared_arguments = {
        call.args[0].value
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == 'DeclareLaunchArgument'
        and call.args
        and isinstance(call.args[0], ast.Constant)
    }
    assert 'output_message_type' in declared_arguments


def test_triton_cpu_models_are_forwarded_to_model_repo_creation():
    tree = _launch_tree()

    for call in [node for node in ast.walk(tree) if isinstance(node, ast.Call)]:
        if getattr(call.func, 'id', '') != 'create_triton_model_repo':
            continue
        keyword_names = {keyword.arg for keyword in call.keywords}
        assert 'cpu_models' in keyword_names
        return

    raise AssertionError('create_triton_model_repo call not found')


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))
