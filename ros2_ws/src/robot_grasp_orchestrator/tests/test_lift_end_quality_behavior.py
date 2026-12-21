"""Exercise WSG status, real guard and orchestration without ROS motion.

Only transport/message objects are doubles. The guard and both backend method
bodies are the runtime implementation, not copies of its decision logic.
"""
import ast
import dataclasses
import hashlib
import importlib.util
import math
from pathlib import Path
import struct
import sys
import threading
import time
import types
import unittest
from unittest.mock import patch


PACKAGE = Path(__file__).resolve().parents[1]
STUDY = next((p for p in Path(__file__).resolve().parents if p.name == 'wsg_runtime_candidate'), PACKAGE)
ROS = PACKAGE / 'robot_grasp_orchestrator'
WORKSPACE = STUDY.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if sys.platform == 'win32':
    contract = load('lift_quality_contract', ROS / 'execution_scene_contract.py')
    with patch.object(sys, 'path', [str(STUDY / 'production_adapter')] + sys.path):
        import wsg_jaw_state
        import wsg_joint_state
        with patch.dict(sys.modules, {
            'robot_control_server.wsg_jaw_state': wsg_jaw_state,
            'robot_control_server.wsg_joint_state': wsg_joint_state,
        }):
            contact = load('lift_quality_contact', ROS / 'gripper_contact.py')
else:
    from robot_grasp_orchestrator import execution_scene_contract as contract, gripper_contact as contact


def fixtures():
    if sys.platform != 'win32':
        import test_execution_scene_contract
        return test_execution_scene_contract
    path = WORKSPACE / 'current/source/ros2_ws/src/robot_grasp_orchestrator/tests/test_execution_scene_contract.py'
    names = {'_association', '_occupancy', '_contract', '_lease', '_checkpoint', '_completion'}
    functions = [node for node in ast.parse(path.read_text(encoding='utf-8-sig')).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {name: getattr(contract, name) for name in dir(contract)}
    namespace.update(dataclasses=dataclasses, hashlib=hashlib)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), namespace)
    return types.SimpleNamespace(**{name: namespace[name] for name in names})


F = fixtures()
HANDLE = 'obj-0123456789abcdef0123456789abcdef'


def status(**changes):
    value = dict(ready=True, moving=False, runtime_session_id='a' * 32,
        gripper_model='WSG-50-110-flat-pad', jaw_state_schema=1,
        jaw_measurement_sequence=90, jaw_joint_names=['wsg_finger_joint', 'wsg_left_finger_joint'],
        jaw_positions_m=[.024, .024], last_command_id=10,
        contact_execution_supported=True, attached=False, attached_object_handle='',
        message='WSG_NO_GRASP: CONTACT_NOT_STABLE')
    value.update(changes)
    return value


class CloseStatusTests(unittest.TestCase):
    def test_all_quality_outcomes_complete_close_without_attachment(self):
        for reason in contact.NO_GRASP_REASONS:
            with self.subTest(reason=reason):
                value = status(message=contact.NO_GRASP_PREFIX + reason)
                self.assertTrue(contact.command_complete(value, 10, True, HANDLE))
                self.assertEqual(contact.grasp_attempt_result(value, 10, HANDLE), 'no_grasp')
                self.assertIs(value['attached'], False)

    def test_proven_hold_keeps_existing_motion_semantics_and_checks_command(self):
        value = status(attached=True, attached_object_handle=HANDLE, message='held')
        self.assertTrue(contact.command_complete(value, 10, True, HANDLE))
        self.assertTrue(contact.command_complete(dict(value, moving=True), 10, True, HANDLE))
        self.assertIsNone(contact.grasp_attempt_result(dict(value, moving=True), 10, HANDLE))
        for changes in ({'last_command_id': 9}, {'last_command_id': True}):
            self.assertFalse(contact.command_complete(dict(value, **changes), 10, True, HANDLE))

    def test_unclassified_empty_status_does_not_finish(self):
        self.assertFalse(contact.command_complete(status(message='stopped'), 10, True, HANDLE))

    def test_safety_errors_are_not_quality_outcomes(self):
        for error in ('WSG_FAULT: collision', 'CONTACT_LOST: invalid geometry'):
            with self.assertRaises(RuntimeError):
                contact.command_complete(status(message=error), 10, True, HANDLE)


class MonitorPolicyTests(unittest.TestCase):
    def setUp(self):
        self.plan = F._contract()
        self.guard = contract.ExecutionSceneGuard(self.plan, F._lease(self.plan))
        self.guard.accept(F._checkpoint(self.plan, self.guard))

    def pending_lift(self, **changes):
        values = dict(phase='attached_lift', time_sec=10.1, current_scene_revision=8,
            target_geometry_unchanged=False, attached_target_present=False,
            attached_target_matches_association=False, attached_target_motion_exempted=True)
        values.update(changes)
        return F._checkpoint(self.plan, self.guard, **values)

    def completion(self, **changes):
        # Construct the same hidden-check/end chain as the Unity provider.
        value = dataclasses.replace(F._completion(self.plan, self.guard), **changes)
        shared = {name: getattr(value, name) for name in contract.SceneMonitorCheckpoint.__dataclass_fields__
                  if name in contract.SceneMonitorCompletion.__dataclass_fields__}
        check = contract.SceneMonitorCheckpoint(**shared, sequence=value.final_sequence,
            receipt_sha256='0'*64, previous_receipt_sha256=self.guard.previous_receipt_sha256,
            arm_motion_requested=False, active=value.valid, bound_scene_revision=self.plan.scene_revision,
            remaining_ttl_sec=0., observed_at_unity_sec=0.)
        digest = contract.monitor_checkpoint_receipt_sha256(monitor_id=self.plan.monitor_id,
            monitor_receipt_sha256=self.plan.monitor_begin_receipt_sha256,
            previous_receipt_sha256=self.guard.previous_receipt_sha256, checkpoint=check)
        return dataclasses.replace(value, final_receipt_sha256=contract.monitor_end_receipt_sha256(value, digest))

    def test_closure_push_and_pending_lift_keep_same_binding(self):
        self.guard.accept(F._checkpoint(self.plan, self.guard, time_sec=10.075,
            target_geometry_unchanged=False, current_scene_revision=8,
            attached_target_motion_exempted=True,
            comparison_baseline_fingerprint_sha256='b'*64, current_scene_fingerprint_sha256='b'*64))
        self.guard.accept(self.pending_lift())
        self.guard.finish(self.completion(attached_target_present=False,
            attached_target_matches_association=False))
        self.assertTrue(self.guard.complete)
        self.assertFalse(self.guard.cleanup_only)

    def test_normal_attachment_still_completes(self):
        self.guard.accept(F._checkpoint(self.plan, self.guard, phase='attached_lift', time_sec=10.1))
        self.guard.finish(F._completion(self.plan, self.guard))
        self.assertTrue(self.guard.complete)

    def test_unexempted_target_motion_before_closure_is_refused(self):
        with self.assertRaises(contract.ExecutionSceneContractError):
            self.guard.accept(F._checkpoint(self.plan, self.guard, time_sec=10.075,
                target_geometry_unchanged=False))

    def test_pending_without_server_exemption_is_refused(self):
        with self.assertRaises(contract.ExecutionSceneContractError):
            self.guard.accept(self.pending_lift(attached_target_motion_exempted=False))

    def test_camera_base_environment_and_occupancy_still_refused(self):
        for changes in ({'camera_unchanged': False}, {'base_unchanged': False},
                        {'environment_geometry_unchanged': False},
                        {'current_target_excluded_occupancy_sha256': 'c'*64}):
            self.setUp()
            with self.subTest(changes=changes), self.assertRaises(contract.ExecutionSceneContractError):
                self.guard.accept(self.pending_lift(**changes))

    def test_forged_receipt_or_sequence_does_not_advance(self):
        for changes in ({'receipt_sha256': '0'*64}, {'sequence': 99}):
            before = self.guard.next_sequence, self.guard.previous_receipt_sha256
            with self.assertRaises(contract.ExecutionSceneContractError):
                self.guard.accept(dataclasses.replace(self.pending_lift(), **changes))
            self.assertEqual(before, (self.guard.next_sequence, self.guard.previous_receipt_sha256))

    def test_unsafe_occupancy_can_cleanup_after_stop_but_not_succeed(self):
        with self.assertRaises(contract.ExecutionSceneContractError):
            self.guard.accept(self.pending_lift(valid=False, active=False,
                reason='environment_occupancy_changed', current_scene_revision=9))
        end = self.completion(valid=False, reason='environment_occupancy_changed',
            current_scene_revision=9, current_target_excluded_occupancy_sha256='c'*64)
        with self.assertRaises(contract.ExecutionSceneContractError):
            self.guard.finish(end)
        self.guard.finish_cleanup(end)
        self.assertTrue(self.guard.cleanup_only)

    def test_cleanup_cannot_regress_past_authenticated_failure_revision(self):
        with self.assertRaises(contract.ExecutionSceneContractError):
            self.guard.accept(self.pending_lift(valid=False, active=False, current_scene_revision=12))
        with self.assertRaisesRegex(contract.ExecutionSceneContractError, 'precedes'):
            self.guard.finish_cleanup(self.completion(valid=False, current_scene_revision=11))
        self.assertFalse(self.guard.complete)

    def test_cleanup_preserves_authenticated_armed_state_on_rejected_first_check(self):
        self.guard = contract.ExecutionSceneGuard(self.plan, F._lease(self.plan))
        with self.assertRaises(contract.ExecutionSceneContractError):
            self.guard.accept(F._checkpoint(self.plan, self.guard, valid=False, active=False,
                reason='camera_changed', camera_unchanged=False))
        with self.assertRaisesRegex(contract.ExecutionSceneContractError, 'armed'):
            self.guard.finish_cleanup(self.completion(valid=False, motion_interlock_armed=False))

    def test_pending_cleanup_and_lost_end_ack_are_authenticated(self):
        self.guard.accept(self.pending_lift())
        end = self.completion(attached_target_present=False, attached_target_matches_association=False,
            already_ended=True)
        self.guard.finish_cleanup(end)
        self.assertTrue(self.guard.cleanup_only)


class OperationCanceled(RuntimeError):
    pass


class RetiredEntryTests(unittest.TestCase):
    def test_old_readiness_module_is_absent(self):
        self.assertFalse((ROS / 'grasp_ready_cli.py').exists())

    def test_setup_exposes_only_the_current_grasp_workflow(self):
        tree = ast.parse((PACKAGE / 'setup.py').read_text(encoding='utf-8-sig'))
        setup = next(n.value for n in tree.body if isinstance(n, ast.Expr)
                     and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                     and n.value.func.id == 'setup')
        entries = ast.literal_eval(next(k.value for k in setup.keywords if k.arg == 'entry_points'))
        self.assertFalse(any(e.startswith('grasp_ready_cli =') for e in entries['console_scripts']))
        self.assertTrue(any(e.startswith('grasp_cli =') for e in entries['console_scripts']))


def orchestrator_methods():
    if sys.platform != 'win32':
        from robot_grasp_orchestrator.orchestrator_node import RobotGraspOrchestrator
        return RobotGraspOrchestrator
    source = ROS / 'orchestrator_node.py'
    owner = next(n for n in ast.parse(source.read_text(encoding='utf-8-sig')).body
                 if isinstance(n, ast.ClassDef) and n.name == 'RobotGraspOrchestrator')
    names = {'_classify_close_result', '_finish_grasp_quality_failure',
             '_execute_vlg_prepared_grasp', 'execute_prepared_grasp'}
    methods = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in names]
    tree = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='Node', bases=[],
        keywords=[], body=methods, decorator_list=[])], type_ignores=[]))
    namespace = dict(time=time, math=math, OperationCanceled=OperationCanceled,
        wsg_grasp_attempt_result=contact.grasp_attempt_result, handles_match=lambda a,b: a == b,
        wsg_command_complete=contact.command_complete,
        require_contact_execution=lambda s: None,
        ExecutePreparedGrasp=types.SimpleNamespace(Result=types.SimpleNamespace),
        VLG_EXECUTION_BLOCK_REASON='blocked')
    exec(compile(tree, str(source), 'exec'), namespace)
    return namespace['Node']


Node = orchestrator_methods()


class FixedFixtureFlowTests(unittest.TestCase):
    def run_cycle(self, *, held=False, collision=False):
        path = ROS / 'fixed_contact_diagnostic.py'
        if sys.platform == 'win32':
            owner = next(n for n in ast.parse(path.read_text(encoding='utf-8-sig')).body
                         if isinstance(n, ast.ClassDef) and n.name == 'FixedContactDiagnostic')
            method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == '_complete_contact_cycle')
            namespace = dict(math=math, json=__import__('json'), grasp_attempt_result=contact.grasp_attempt_result)
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
            complete_cycle = namespace['_complete_contact_cycle']
        else:
            from robot_grasp_orchestrator.fixed_contact_diagnostic import FixedContactDiagnostic
            complete_cycle = FixedContactDiagnostic._complete_contact_cycle
        events = []
        node = types.SimpleNamespace(close_command_id=10, association=types.SimpleNamespace(object_handle=HANDLE),
            evaluation_trials=['trial-fresh'], _checkpoint=lambda: events.append('check'),
            _execute_fixed=lambda trajectory, label: events.append(label),
            _end_monitor=lambda **kwargs: events.append('end'), _wait_stationary=lambda: None)
        def gripper(position, **kwargs):
            events.append('close' if position else 'open')
            if position and collision:
                raise RuntimeError('WSG_FAULT: nonfinger_collision')
            return status(attached=held, attached_object_handle=HANDLE if held else '',
                message='held' if held else 'WSG_NO_GRASP: CONTACT_NOT_STABLE')
        node._gripper = gripper
        def call(service, payload):
            if service == 'evaluation/score_trial':
                events.append('score')
                return dict(valid=True, trial_id='trial-fresh', object_attached=held,
                    attached_object_handle=HANDLE if held else '', object_lift_m=.08 if held else 0.)
            return status(attached=held, attached_object_handle=HANDLE if held else '', message='held')
        node._robot_call = call
        try:
            complete_cycle(node, [(name, name) for name in ('pregrasp','descend','lift','place')])
            error = None
        except RuntimeError as exc:
            error = str(exc)
        return error, events

    def test_no_grasp_releases_without_submitting_lift_or_place(self):
        error, events = self.run_cycle()
        self.assertEqual(error, 'GRASP_NOT_ESTABLISHED_BEFORE_LIFT')
        self.assertNotIn('lift', events)
        self.assertLess(events.index('open'), events.index('score'))
        self.assertNotIn('place', events)
        self.assertEqual(events.count('close'), 1)
        self.assertIn('open', events)
        self.assertIn('end', events)

    def test_real_held_result_completes_return_release(self):
        error, events = self.run_cycle(held=True)
        self.assertIsNone(error)
        self.assertIn('place', events)
        self.assertIn('open', events)

    def test_nonfinger_collision_never_reaches_lift(self):
        error, events = self.run_cycle(collision=True)
        self.assertIn('nonfinger_collision', error)
        self.assertNotIn('lift', events)
        self.assertNotIn('score', events)

    def test_diagnostic_monitor_accepts_close_push_but_checks_environment(self):
        path = ROS / 'fixed_contact_policy.py'
        if sys.platform == 'win32':
            owner = next(n for n in ast.parse(path.read_text(encoding='utf-8-sig')).body
                         if isinstance(n, ast.ClassDef) and n.name == 'DiagnosticMonitor')
            method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == '_geometry_safe')
            namespace = {}
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
            check_geometry = namespace['_geometry_safe']
        else:
            from robot_grasp_orchestrator.fixed_contact_policy import DiagnosticMonitor
            check_geometry = DiagnosticMonitor._geometry_safe
        plan = F._contract()
        guard = contract.ExecutionSceneGuard(plan, F._lease(plan))
        node = types.SimpleNamespace(revision=7, lease=guard.lease, occupancy=plan.occupancy)
        checkpoint = F._checkpoint(plan, guard, current_scene_revision=8, target_geometry_unchanged=False,
            attached_target_motion_exempted=True, comparison_baseline_fingerprint_sha256='b'*64,
            current_scene_fingerprint_sha256='b'*64)
        check_geometry(node, checkpoint)
        with self.assertRaises(ValueError):
            check_geometry(node, dataclasses.replace(checkpoint, environment_geometry_unchanged=False))


class BackendFlowTests(unittest.TestCase):
    def run_backend(self, backend, *, held=False, collision=False,
                    lost_after_close=False, opening_error=False, monitor_valid=True,
                    environment_error=False):
        node = types.SimpleNamespace(_classify_close_result=Node._classify_close_result)
        node._finish_grasp_quality_failure = types.MethodType(Node._finish_grasp_quality_failure, node)
        node._execute_vlg_prepared_grasp = types.MethodType(Node._execute_vlg_prepared_grasp, node)
        events = []
        plan = types.SimpleNamespace(backend=backend, plan_id='fresh', execution_ready=True,
            consumed=False, object_handle=HANDLE, evaluation_trial_id='trial-fresh',
            pregrasp_trajectory='pregrasp', descend_trajectory='descend', lift_trajectory='lift',
            execution_scene_contract=types.SimpleNamespace(sha256='a'*64, monitor_id='mon-fresh'),
            execution_scene_guard=object())
        node._plans, node._plans_lock = {'fresh': plan}, threading.Lock()
        node._release_operation = lambda: events.append('release_operation')
        node.get_parameter = lambda name: types.SimpleNamespace(value=0. if name=='hold_after_lift_sec' else .05)
        node.get_logger = lambda: types.SimpleNamespace(error=lambda message: events.append('error'))
        node._feedback_execute = lambda *args: None
        node._check_cancel = lambda *args: None
        node._validate_prepared_plan = lambda *args: None
        def replay(*args):
            events.append('environment_replay')
            if environment_error:
                raise RuntimeError('CROG environment receipt mismatch')
        node._replay_planning_occupancy_and_sweep = replay
        def validate(*args):
            plan.consumed = True
            return plan.execution_scene_contract, plan.execution_scene_guard
        node._validate_vlg_execution_plan = validate
        node._wait_robot_endpoint = lambda trajectory: events.append('endpoint_' + trajectory)
        def move(goal, trajectory, stage):
            events.append(stage)
            return types.SimpleNamespace(final_command_id=len(events))
        node._execute_trajectory = move
        def gripper(position, attach_target, **kwargs):
            events.append('close' if attach_target else 'open')
            if not attach_target and opening_error and events.count('open') == 2:
                raise RuntimeError('recovery opening failed')
            if attach_target and collision:
                raise RuntimeError('WSG_FAULT: nonfinger_collision')
            return status(attached=held and attach_target,
                attached_object_handle=HANDLE if held and attach_target else '',
                message='held' if held and attach_target else 'WSG_NO_GRASP: CONTACT_NOT_STABLE')
        node._set_gripper = gripper
        def call(service, payload):
            if service == 'evaluation/begin_trial':
                return dict(accepted=True, trial_id='trial-fresh')
            if service == 'evaluation/score_trial':
                events.append('score')
                attached = held and not lost_after_close
                return dict(valid=True, object_attached=attached, attached_object_handle=HANDLE if attached else '',
                    object_lift_m=.08 if attached else 0.)
            if service == 'gripper/get_status':
                attached = held and not lost_after_close
                return status(attached=attached, attached_object_handle=HANDLE if attached else '', message='held' if attached else 'stopped')
            raise AssertionError(service)
        node._robot_call = call
        node._check_vlg_execution_monitor = lambda *args, **kwargs: events.append('check')
        node._end_vlg_execution_monitor = lambda *args, **kwargs: events.append('end_monitor') or {'valid': monitor_valid}
        node._best_effort_stop_and_invalidate = lambda *args: events.append('stop') or True
        goal = types.SimpleNamespace(request=types.SimpleNamespace(plan_id='fresh'),
            succeed=lambda: events.append('success'), abort=lambda: events.append('abort'),
            canceled=lambda: events.append('cancel'))
        result = Node.execute_prepared_grasp(node, goal)
        return result, events, plan

    def test_crog_replays_its_frozen_cloud_before_any_motion(self):
        result, events, plan = self.run_backend('crog', held=True)
        self.assertTrue(result.success)
        self.assertEqual(events.count('environment_replay'), 1)
        self.assertLess(events.index('environment_replay'), events.index('open'))

    def test_crog_environment_failure_does_not_consume_or_move(self):
        result, events, plan = self.run_backend('crog', environment_error=True)
        self.assertFalse(result.success)
        self.assertEqual(result.failed_stage, 'REPLAY_CROG_ENVIRONMENT_AND_SWEEP')
        self.assertFalse(plan.consumed)
        self.assertNotIn('open', events)
        self.assertNotIn('pregrasp', events)
        self.assertNotIn('stop', events)

    def test_both_backends_do_not_lift_after_no_grasp(self):
        for backend in ('crog', 'vlg'):
            with self.subTest(backend=backend):
                result, events, plan = self.run_backend(backend)
                self.assertEqual(result.message, 'GRASP_NOT_ESTABLISHED_BEFORE_LIFT')
                self.assertFalse(result.success)
                self.assertTrue(plan.consumed)
                self.assertEqual(events.count('close'), 1)
                self.assertNotIn('lift', events)
                self.assertNotIn('endpoint_lift', events)
                self.assertNotIn('stop', events)
                self.assertEqual(events.count('open'), 2)
                self.assertLess(events.index('endpoint_descend'), events.index('score'))
                if backend == 'vlg':
                    self.assertLess(events.index('end_monitor'), events.index('score'))

    def test_both_backends_succeed_only_after_lift_and_score(self):
        for backend in ('crog', 'vlg'):
            result, events, _ = self.run_backend(backend, held=True)
            self.assertTrue(result.success)
            self.assertEqual(result.object_lift_m, .08)
            self.assertLess(events.index('endpoint_lift'), events.index('score'))
            self.assertNotIn('stop', events)

    def test_dropped_grasp_finishes_lift_and_opens_without_duplicate_score(self):
        for backend in ('crog', 'vlg'):
            with self.subTest(backend=backend):
                result, events, _ = self.run_backend(backend, held=True, lost_after_close=True)
                self.assertFalse(result.success)
                self.assertEqual(result.message, 'GRASP_LOST_AFTER_LIFT')
                self.assertEqual(events.count('lift'), 1)
                self.assertEqual(events.count('score'), 1)
                self.assertEqual(events.count('open'), 2)
                self.assertNotIn('stop', events)

    def test_no_grasp_recovery_open_error_takes_real_stop_path(self):
        for backend in ('crog', 'vlg'):
            result, events, _ = self.run_backend(backend, opening_error=True)
            self.assertFalse(result.success)
            self.assertEqual(result.message, 'recovery opening failed')
            self.assertIn('stop', events)
            self.assertNotIn('lift', events)

    def test_invalid_monitor_end_cannot_authorize_recovery_opening(self):
        result, events, _ = self.run_backend('vlg', monitor_valid=False)
        self.assertFalse(result.success)
        self.assertIn('SCENE_MONITOR_REJECTED', result.message)
        self.assertEqual(events.count('open'), 1)
        self.assertEqual(events.count('end_monitor'), 1)
        self.assertNotIn('lift', events)
        self.assertIn('stop', events)

    def test_both_backends_collision_stops_before_lift_or_score(self):
        for backend in ('crog', 'vlg'):
            result, events, _ = self.run_backend(backend, collision=True)
            self.assertFalse(result.success)
            self.assertIn('stop', events)
            self.assertNotIn('lift', events)
            self.assertNotIn('score', events)


if __name__ == '__main__':
    unittest.main()
