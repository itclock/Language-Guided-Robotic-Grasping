"""Closed startup stays real; only a confirmed fixed plan may open it."""
import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import rclpy
from builtin_interfaces.msg import Time
from robot_grasp_orchestrator.tool0_motion_calibration_cli import Tool0MotionCalibration
from robot_grasp_orchestrator.fixed_contact_diagnostic import FixedContactDiagnostic
from robot_grasp_orchestrator.wsg_tool_geometry import validate_planning_status,validate_stationary_status
from robot_control_server.wsg_joint_state import measured_jaw_m
from test_fixed_contact_policy import fixture
from wsg_status_fixture import status


class WsgStartupContractTests(unittest.TestCase):
    def test_closed_jaws_can_be_stationary_but_cannot_pass_model_open_gate(self):
        closed=status(position=0.,jaw_positions_m=[0.,0.])
        self.assertEqual(validate_stationary_status(closed),'wsg_50_110_tool0_axes_v1')
        with self.assertRaisesRegex(ValueError,'measured jaws are not open'):
            validate_planning_status(closed)
        with self.assertRaisesRegex(ValueError,'gripper open'):
            validate_planning_status(status(position=1.))

    def test_calibration_validity_includes_two_actual_asymmetric_jaws(self):
        node=object.__new__(Tool0MotionCalibration)
        node._calibration_jaws=None
        node.options=SimpleNamespace(state_validity_timeout=1.)
        node.state_validity=object()
        node._robot_call=Mock(return_value=status(position=.6,jaw_positions_m=[.034,.012]))
        node._call_service=Mock(return_value=SimpleNamespace(valid=True))
        node.get_clock=Mock(return_value=SimpleNamespace(now=lambda:SimpleNamespace(to_msg=lambda:Time())))
        node._require_gripper_safe()
        node._check_state([.1]*6,'test only')
        request=node._call_service.call_args.args[1]
        self.assertEqual(request.group_name,'')
        self.assertFalse(request.robot_state.is_diff)
        self.assertEqual(list(request.robot_state.joint_state.position[:6]),[.1]*6)
        self.assertEqual(list(request.robot_state.joint_state.name[-2:]),['wsg_finger_joint','wsg_left_finger_joint'])
        self.assertEqual(list(request.robot_state.joint_state.position[-2:]),[measured_jaw_m(.034),measured_jaw_m(.012)])
        self.assertEqual([call.args[0] for call in node._robot_call.call_args_list],['gripper/get_status'])

    def test_calibration_without_real_jaws_or_with_attached_target_refuses(self):
        node=object.__new__(Tool0MotionCalibration);node._calibration_jaws=None
        node._call_service=Mock()
        with self.assertRaisesRegex(RuntimeError,'both real'):
            node._check_state([0.]*6,'missing')
        node._call_service.assert_not_called()
        node._robot_call=Mock(return_value=status(attached=True))
        with self.assertRaisesRegex(RuntimeError,'attached'):
            node._require_gripper_safe()

    def test_fixed_tool_constructs_real_ROS_clients_without_issuing_requests(self):
        initialized=not rclpy.ok()
        if initialized:rclpy.init()
        node=None
        try:
            with tempfile.TemporaryDirectory(prefix='wsg-fixture-constructor-') as directory:
                path=Path(directory)/'fixture.json';path.write_text(json.dumps(fixture()),encoding='utf-8')
                with patch.object(FixedContactDiagnostic,'_robot_call',side_effect=AssertionError('Constructor must not call Unity')):
                    node=FixedContactDiagnostic(SimpleNamespace(fixture=str(path),execute=False))
                self.assertEqual(node.get_name(),'robot_fixed_contact_diagnostic')
                self.assertIsNone(node.monitor)
                self.assertFalse(node.moved)
        finally:
            if node is not None:node.destroy_node()
            if initialized:rclpy.shutdown()

    def test_initial_opening_is_frozen_before_confirmation_and_actual_arm_motion(self):
        source=(Path(__file__).parents[1]/'robot_grasp_orchestrator/fixed_contact_diagnostic.py').read_text(encoding='utf-8')
        owner=next(node for node in ast.parse(source).body if isinstance(node,ast.ClassDef) and node.name=='FixedContactDiagnostic')
        source=ast.get_source_segment(source,next(node for node in owner.body if isinstance(node,ast.FunctionDef) and node.name=='run'))
        self.assertLess(source.index('opening_sha=self._check_open_state(self.guard_start)'),source.index('self._planning_jaws=(measured_jaw_m(.055)'))
        self.assertIn('initial_open_state_sha256=opening_sha',source)
        self.assertNotIn('_closure_sweep',source)
        self.assertIn('closure_collision_precheck=False',source)
        self.assertLess(source.index('self._checkpoint(arm=True)'),source.index('        self._gripper(0.)'))
        opened=source.index("validate_planning_status(self._robot_call('gripper/get_status', {}))")
        self.assertLess(opened,source.index("self._execute_fixed(segments[0][1], 'pregrasp')"))


if __name__=='__main__':unittest.main()
