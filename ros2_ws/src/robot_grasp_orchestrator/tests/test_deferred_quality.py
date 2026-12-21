"""No-motion quality/retreat orchestration tests; use installed ROS on Linux.

Windows executes the same method ASTs with transport stubs, not a fake ROS
success. Linux imports the real message classes and owning node directly.
"""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import time
import types
import unittest
from unittest.mock import Mock, patch

SCOPE = Path(__file__).resolve().parents[1]
STUDY = SCOPE.parents[1]


if sys.platform == 'win32':
    sys.path.insert(0, str(STUDY / 'production_adapter'))
    import wsg_jaw_state
    import wsg_joint_state
    with patch.dict(sys.modules, {'robot_control_server.wsg_jaw_state': wsg_jaw_state,
                                 'robot_control_server.wsg_joint_state': wsg_joint_state}):
        spec = importlib.util.spec_from_file_location('quality_contact', SCOPE / 'candidate/ros/gripper_contact.py')
        contact = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(contact)
    source = (SCOPE / 'candidate/ros/fixed_contact_diagnostic.py').read_text(encoding='utf-8-sig')
    tree = ast.parse(source)
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'FixedContactDiagnostic')
    selected = {'_gripper', '_confirmation_text', '_finish_empty_retreat', '_scene_boxes', '_set_empty_target_box',
                '_prepare_empty_retreat', '_execute_fixed'}
    methods = [node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name in selected]
    test_class = ast.ClassDef(name='FixedContactDiagnostic', bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[test_class], type_ignores=[]))
    namespace = dict(time=time, json=json, hashlib=hashlib,
                     **{name: getattr(contact, name) for name in (
                         'require_contact_configuration', 'contact_wait_timeout', 'position_wait_timeout',
                         'raise_if_gripper_fault', 'grasp_attempt_result')})
    policy_tree=ast.parse((SCOPE/'candidate/ros/fixed_contact_policy.py').read_text(encoding='utf-8-sig'))
    policy_funcs=[node for node in policy_tree.body if isinstance(node,ast.FunctionDef) and
                  node.name in ('finite_vector','empty_retreat_target_box','trajectory_payload','trajectory_digest')]
    namespace.update(math=math,measured_jaw_m=wsg_joint_state.measured_jaw_m)
    exec(compile(ast.fix_missing_locations(ast.Module(body=policy_funcs,type_ignores=[])),
                 str(SCOPE/'candidate/ros/fixed_contact_policy.py'),'exec'),namespace)
    empty_retreat_target_box=namespace['empty_retreat_target_box']
    trajectory_digest=namespace['trajectory_digest']
    exec(compile(module, str(SCOPE / 'candidate/ros/fixed_contact_diagnostic.py'), 'exec'), namespace)
    FixedContactDiagnostic = namespace['FixedContactDiagnostic']
else:
    from robot_grasp_orchestrator import gripper_contact as contact
    from robot_grasp_orchestrator.fixed_contact_diagnostic import FixedContactDiagnostic
    from robot_grasp_orchestrator.fixed_contact_policy import empty_retreat_target_box,trajectory_digest


def status(**changes):
    f32 = lambda value: struct.unpack('<f', struct.pack('<f', value))[0]
    value = dict(ready=True, moving=False, runtime_session_id='a'*32,
        gripper_model='WSG-50-110-flat-pad', jaw_state_schema=1,
        jaw_measurement_sequence=90, jaw_joint_names=['wsg_finger_joint', 'wsg_left_finger_joint'],
        jaw_positions_m=[.024, .024], contact_policy=contact.CONTACT_POLICY,
        maximum_pad_penetration_m=f32(.0008), closure_speed_m_sec=f32(.0009),
        contact_command_timeout_sec=f32(f32(f32(.055)/f32(.0009))+2.5),
        last_command_id=10, contact_execution_supported=True, attached=False,
        attached_object_handle='', message='WSG_NO_GRASP: CONTACT_NOT_STABLE')
    value.update(changes)
    return value


def diagnostic():
    node = object.__new__(FixedContactDiagnostic)
    node.association = types.SimpleNamespace(object_handle='obj-'+'b'*32)
    node.plan_id, node.plan_sha = 'fresh', 'c'*64
    node.plan_consumed = True
    node.confirmation_binding = node._confirmation_text()
    node.contact_config = contact.contact_configuration(status())
    node.phase, node.evaluation_trials = 'approach', ['trial-closed']
    node.close_command_id = 10
    return node


def trajectory():
    return types.SimpleNamespace(joint_names=['joint'],points=[types.SimpleNamespace(
        positions=[.1],velocities=[.1],accelerations=[0.],effort=[],
        time_from_start=types.SimpleNamespace(sec=1,nanosec=0))])


class QualityResultTests(unittest.TestCase):
    def test_no_grasp_is_a_stopped_unattached_outcome_not_attachment(self):
        self.assertEqual(contact.grasp_attempt_result(status(), 10, 'obj-'+'b'*32), 'no_grasp')
        self.assertTrue(contact.command_complete(status(), 10, True, 'obj-'+'b'*32))

    def test_each_known_quality_reason_is_explicit(self):
        for reason in contact.NO_GRASP_REASONS:
            self.assertEqual(contact.grasp_attempt_result(status(message=contact.NO_GRASP_PREFIX+reason),
                                                         10, 'obj-'+'b'*32), 'no_grasp')

    def test_unknown_empty_state_is_not_inferred_as_no_grasp(self):
        for message in ('', 'stopped', 'closing', 'CONTACT_NOT_STABLE'):
            self.assertIsNone(contact.grasp_attempt_result(status(message=message), 10, 'obj-'+'b'*32))

    def test_moving_not_ready_wrong_or_boolean_command_cannot_complete(self):
        for changes in (dict(moving=True), dict(ready=False), dict(last_command_id=9),
                        dict(last_command_id=True)):
            self.assertIsNone(contact.grasp_attempt_result(status(**changes), 10, 'obj-'+'b'*32))

    def test_safety_fault_still_raises_immediately(self):
        for message in ('WSG_FAULT: collision', 'CONTACT_LOST: lost after carry', 'CONTACT_REJECTED: identity'):
            with self.assertRaises(RuntimeError):
                contact.grasp_attempt_result(status(message=message), 10, 'obj-'+'b'*32)

    def test_unknown_reason_or_leftover_handle_never_authorizes_empty_retreat(self):
        for changes in (dict(message='WSG_NO_GRASP: arbitrary'), dict(attached_object_handle='obj-'+'c'*32),
                        dict(contact_execution_supported=False), dict(attached=None)):
            with self.assertRaisesRegex(RuntimeError, 'INVALID_NO_GRASP'):
                contact.grasp_attempt_result(status(**changes), 10, 'obj-'+'b'*32)

    def test_no_grasp_and_attachment_are_mutually_exclusive(self):
        with self.assertRaisesRegex(RuntimeError, 'CONTRADICTORY'):
            contact.grasp_attempt_result(status(attached=True, attached_object_handle='obj-'+'b'*32),
                                         10, 'obj-'+'b'*32)

    def test_wrong_attached_body_still_refused(self):
        with self.assertRaisesRegex(RuntimeError, 'ATTACHMENT_MISMATCH'):
            contact.grasp_attempt_result(status(attached=True, attached_object_handle='obj-'+'c'*32,
                                                 message='held'), 10, 'obj-'+'b'*32)

    def test_held_result_requires_stopped_current_command(self):
        self.assertEqual(contact.grasp_attempt_result(status(attached=True,
            attached_object_handle='obj-'+'b'*32, message='held'), 10, 'obj-'+'b'*32), 'held')


class QualityOrchestrationTests(unittest.TestCase):
    def test_empty_retreat_is_checked_with_target_solid_and_both_jaws_open(self):
        node=diagnostic();node.frozen_trajectory_hashes={};events=[]
        node._set_empty_target_box=lambda present:events.append(('solid',present))
        def check(path,start,jaws):
            self.assertEqual(events,[('solid',True)])
            self.assertAlmostEqual(jaws[0][0],.055,places=7)
            self.assertEqual(jaws[0][0],jaws[0][1])
            events.append('checked');return types.SimpleNamespace(sha256='proof')
        node._sweep=check
        path=trajectory()
        self.assertEqual(node._prepare_empty_retreat(path,[0.]).sha256,'proof')
        self.assertEqual(events,[('solid',True),'checked',('solid',False)])
        self.assertEqual(node.frozen_trajectory_hashes,dict(empty_retreat=trajectory_digest(path)))

    def test_colliding_empty_retreat_is_not_frozen(self):
        node=diagnostic();node.frozen_trajectory_hashes={}
        node._set_empty_target_box=Mock()
        node._sweep=Mock(side_effect=RuntimeError('whole-robot collision'))
        with self.assertRaisesRegex(RuntimeError,'whole-robot collision'):
            node._prepare_empty_retreat(trajectory(),[0.])
        self.assertEqual(node.frozen_trajectory_hashes,{})
        self.assertEqual([call.args for call in node._set_empty_target_box.call_args_list],[(True,),(False,)])

    def test_changed_empty_trajectory_rejected_before_any_checkpoint(self):
        node=diagnostic();path=trajectory()
        node.frozen_trajectory_hashes={'empty_retreat':trajectory_digest(path)}
        node._checkpoint=Mock();path.points[0].positions[0]+=.001
        with self.assertRaisesRegex(RuntimeError,'changed after plan confirmation'):
            node._execute_fixed(path,'empty_retreat')
        node._checkpoint.assert_not_called()

    def test_old_handoff_without_solid_target_geometry_cannot_prepare_empty_branch(self):
        with self.assertRaisesRegex(ValueError,'newly exported solid target box'):
            empty_retreat_target_box({})

    def test_poll_returns_quality_result_without_sending_a_second_close(self):
        node = diagnostic()
        node.close_command_id = None
        node._robot_call = Mock(side_effect=[status(message='ready'), {}, status(moving=True), status()])
        with patch.object(time, 'time_ns', return_value=10), patch.object(time, 'sleep'):
            result = node._gripper(1., attach=True)
        self.assertEqual(result['message'], 'WSG_NO_GRASP: CONTACT_NOT_STABLE')
        self.assertEqual(sum(call.args[0]=='gripper/set_position' for call in node._robot_call.call_args_list), 1)

    def test_one_confirmation_cannot_send_another_close(self):
        node = diagnostic()
        node._robot_call = Mock(return_value=status())
        with self.assertRaisesRegex(RuntimeError, 'cannot repeat closing'):
            node._gripper(1., attach=True)
        self.assertFalse(any(call.args[0]=='gripper/set_position' for call in node._robot_call.call_args_list))

    def test_old_quality_result_cannot_select_empty_retreat(self):
        node = diagnostic()
        node.close_command_id = 11
        node._checkpoint = Mock()
        with self.assertRaisesRegex(RuntimeError, 'empty retreat requires'):
            node._finish_empty_retreat('frozen-empty', status())
        node._checkpoint.assert_not_called()

    def test_unconfirmed_plan_cannot_even_open(self):
        node = diagnostic()
        node.confirmation_binding = 'old plan'
        node._robot_call = Mock()
        with self.assertRaisesRegex(RuntimeError, 'confirmation'):
            node._gripper(0.)
        node._robot_call.assert_not_called()

    def test_safe_empty_branch_opens_retracts_ends_then_reports_failure(self):
        node = diagnostic()
        events = []
        node._checkpoint = lambda: events.append('checkpoint')
        node._set_empty_target_box = lambda present: events.append(('solid_target', present))
        node._gripper = lambda position: events.append(('open', position))
        node._execute_fixed = lambda trajectory, label: events.append(('trajectory', trajectory, label))
        node._end_monitor = lambda require_success, expected_phase: events.append(('end_monitor', require_success, node.phase, expected_phase))
        node._wait_stationary = lambda: events.append('stationary')
        def score(service, payload):
            events.append(('post_score', service))
            return dict(valid=True, trial_id=payload['trial_id'], object_lift_m=0.)
        node._robot_call = score
        with self.assertRaisesRegex(RuntimeError, 'GRASP_NOT_ESTABLISHED_AFTER_SAFE_RETREAT'):
            node._finish_empty_retreat('frozen-empty', status())
        self.assertEqual(events, ['checkpoint', ('solid_target', True), ('open', 0.),
            ('trajectory', 'frozen-empty', 'empty_retreat'), ('end_monitor', True, 'approach', 'approach'),
            'stationary', ('post_score', 'evaluation/score_trial')])
        self.assertEqual(node.phase, 'approach')
        self.assertEqual(node.evaluation_trials, [])

    def test_rejected_scene_prevents_even_empty_opening(self):
        node = diagnostic()
        node._checkpoint = Mock(side_effect=RuntimeError('scene changed'))
        node._gripper = Mock()
        node._set_empty_target_box = Mock()
        with self.assertRaisesRegex(RuntimeError, 'scene changed'):
            node._finish_empty_retreat('frozen-empty', status())
        node._gripper.assert_not_called()
        node._set_empty_target_box.assert_not_called()

    def test_no_retreat_after_failed_opening(self):
        node = diagnostic()
        node._checkpoint = Mock()
        node._set_empty_target_box = Mock()
        node._gripper = Mock(side_effect=RuntimeError('open collision'))
        node._execute_fixed = Mock()
        with self.assertRaisesRegex(RuntimeError, 'open collision'):
            node._finish_empty_retreat('frozen-empty', status())
        node._execute_fixed.assert_not_called()

    def test_attached_phase_or_unclassified_result_cannot_take_empty_branch(self):
        for phase, state in (('attached_lift', status()), ('approach', status(message='stopped'))):
            node = diagnostic()
            node.phase = phase
            node._checkpoint = Mock()
            with self.assertRaisesRegex(RuntimeError, 'empty retreat requires'):
                node._finish_empty_retreat('frozen-empty', state)
            node._checkpoint.assert_not_called()


if __name__ == '__main__':
    unittest.main()
