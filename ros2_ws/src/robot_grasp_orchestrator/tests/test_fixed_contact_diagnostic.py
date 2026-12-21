'''Exercise the diagnostic orchestration boundaries without running ROS nodes.'''
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock, patch
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive

from robot_grasp_orchestrator.fixed_contact_diagnostic import FixedContactDiagnostic, FIXED_PREGRASP_IK_SEED
from robot_grasp_orchestrator.fixed_contact_policy import trajectory_digest
from robot_grasp_orchestrator.gripper_contact import contact_configuration, CONTACT_POLICY
from wsg_status_fixture import status as wsg_status
from robot_control_server.wsg_joint_state import measured_jaw_m

CONTACT_STATUS = wsg_status()


def diagnostic():
    node = object.__new__(FixedContactDiagnostic)
    node.options = SimpleNamespace(execute=True)
    node.association = SimpleNamespace(object_handle='obj-' + 'a' * 32)
    node.evaluation_trials = []
    node.plan_id = 'new-plan'
    node.plan_sha = 'a' * 64
    node.plan_consumed = True
    node.confirmation_binding = node._confirmation_text()
    node.contact_config = contact_configuration(CONTACT_STATUS)
    node._planning_jaws = (.055, .055)
    node.monitor = None
    return node


class FixedDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=Path(__file__).resolve().parents[2]/'robot_openloop_description/urdf/ur3_gripper.urdf.xacro'
        cls.model_xml=subprocess.run(['xacro',str(path)],check=True,capture_output=True,text=True).stdout

    def test_open_endpoint_is_checked_once_without_closure_sweep(self):
        node=diagnostic()
        node.options.state_validity_timeout=5.
        node._model_binding=SimpleNamespace(model_sha256='a'*64)
        node._verify_boxes=Mock()
        node._lease_valid=Mock()
        node._check_complete_state=Mock()
        endpoint=(.1,)*6
        digest=node._check_open_state(endpoint)
        self.assertEqual(len(digest),64)
        node._check_complete_state.assert_called_once_with(endpoint,(measured_jaw_m(.055),)*2)
        self.assertEqual(node._verify_boxes.call_count,1)
        self.assertEqual(node._lease_valid.call_count,1)

    def test_open_endpoint_collision_is_still_rejected(self):
        node=diagnostic()
        node.options.state_validity_timeout=5.
        node._verify_boxes=Mock()
        node._lease_valid=Mock()
        node._check_complete_state=Mock(side_effect=RuntimeError('open arm collision'))
        with self.assertRaisesRegex(RuntimeError,'open arm collision'):
            node._check_open_state((0.,)*6)
        node._check_complete_state.assert_called_once()

    def test_monitor_end_waits_for_gripper_settling(self):
        node = diagnostic()
        node.monitor = SimpleNamespace(ended=False, end_request=Mock(return_value={'cleanup': True}), accept_end=Mock())
        node.phase = 'approach'
        node._wait_stationary = Mock()
        response = {'ended': True}
        node._robot_call = Mock(side_effect=[dict(ready=True,moving=True),dict(ready=True,moving=False),response])
        with patch('robot_grasp_orchestrator.fixed_contact_diagnostic.time.sleep'):
            node._end_monitor(require_success=False)
        node.monitor.accept_end.assert_called_once_with(response, 'approach', False)

    def test_stationary_wait_polls_through_moving_then_confirms_stability(self):
        node = diagnostic()
        node._robot_call = Mock(side_effect=[dict(ready=True,error=False,moving=True)]*2 +
            [dict(ready=True,error=False,moving=False)]*3)
        node._joint_state = Mock(return_value=(0.,)*6)
        with patch('robot_grasp_orchestrator.tool0_motion_calibration_cli.time.sleep'):
            self.assertEqual(node._wait_stationary(), (0.,)*6)
        self.assertEqual(node._joint_state.call_count, 3)

    def test_stationary_wait_does_not_ignore_real_faults(self):
        node = diagnostic()
        node._robot_call = Mock(return_value=dict(ready=True,error=True,moving=True,error_message='fault'))
        with self.assertRaisesRegex(RuntimeError, 'fault'):
            node._wait_stationary()

    def test_stationary_wait_does_not_clear_a_persistently_moving_robot(self):
        node = diagnostic()
        node._robot_call = Mock(return_value=dict(ready=True,error=False,moving=True))
        with patch('robot_grasp_orchestrator.tool0_motion_calibration_cli.time.monotonic', side_effect=[0.,0.,1.]), \
                patch('robot_grasp_orchestrator.tool0_motion_calibration_cli.time.sleep'):
            with self.assertRaises(TimeoutError):
                node._wait_stationary(timeout_sec=.5)

    def test_measured_ik_seed_still_solves_fresh_and_verifies_fk(self):
        node = diagnostic()
        node.fixture_ik, node.fixture_fk = object(), object()
        pose = PoseStamped()
        pose.header.frame_id = 'base_link'
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = .2, .1, .3
        pose.pose.orientation.w = 1.
        from robot_grasp_orchestrator.tool0_motion_profile import CANONICAL_JOINT_NAMES
        ik = SimpleNamespace(error_code=SimpleNamespace(val=1), solution=SimpleNamespace(
            joint_state=SimpleNamespace(name=list(CANONICAL_JOINT_NAMES), position=list(FIXED_PREGRASP_IK_SEED))))
        fk = SimpleNamespace(error_code=SimpleNamespace(val=1), pose_stamped=[deepcopy(pose)])
        node._call_service = Mock(side_effect=[ik, fk])
        start = (0., -1.55, .04, .017, -.002, -.017)
        goal = node._fixed_pregrasp_joint_goal(start, pose)
        self.assertLess(max(abs(a-b) for a,b in zip(start, goal)), 3.)
        request = node._call_service.call_args_list[0].args[1]
        self.assertTrue(request.ik_request.avoid_collisions)
        self.assertEqual(tuple(request.ik_request.robot_state.joint_state.position[:6]), start)
        self.assertFalse(request.ik_request.robot_state.is_diff)
        self.assertEqual(list(request.ik_request.robot_state.joint_state.name[-2:]),
                         ['wsg_finger_joint', 'wsg_left_finger_joint'])
        self.assertEqual(list(request.ik_request.robot_state.joint_state.position[-2:]), [measured_jaw_m(.055)]*2)
        fk.pose_stamped[0].pose.position.z += .001
        node._call_service = Mock(side_effect=[ik, fk])
        with self.assertRaisesRegex(RuntimeError, 'FK pose mismatch'):
            node._fixed_pregrasp_joint_goal(start, pose)

    def test_authored_seed_cannot_bypass_ik_collision_rejection(self):
        node = diagnostic()
        node.fixture_ik, node.fixture_fk = object(), object()
        node._call_service = Mock(return_value=SimpleNamespace(error_code=SimpleNamespace(val=-31)))
        with self.assertRaisesRegex(RuntimeError, 'collision-free'):
            node._fixed_pregrasp_joint_goal((0.,)*6, PoseStamped())
        self.assertEqual(node._call_service.call_count, 2)  # both bounded initializations reject; no FK or motion

    def test_recovery_ik_seed_uses_current_branch_when_authored_seed_is_far(self):
        node = diagnostic()
        node.fixture_ik, node.fixture_fk = object(), object()
        start = (2.2, -1.4, -2.2, -1., 1.5708, -2.5)
        pose = PoseStamped()
        pose.header.frame_id = 'base_link'
        pose.pose.orientation.w = 1.
        from robot_grasp_orchestrator.tool0_motion_profile import CANONICAL_JOINT_NAMES
        ik = SimpleNamespace(error_code=SimpleNamespace(val=1), solution=SimpleNamespace(
            joint_state=SimpleNamespace(name=list(CANONICAL_JOINT_NAMES), position=list(start))))
        fk = SimpleNamespace(error_code=SimpleNamespace(val=1), pose_stamped=[deepcopy(pose)])
        node._call_service = Mock(side_effect=[ik, fk])
        self.assertEqual(node._fixed_pregrasp_joint_goal(start, pose), start)
        request = node._call_service.call_args_list[0].args[1]
        self.assertEqual(tuple(request.ik_request.robot_state.joint_state.position[:6]), start)
        self.assertTrue(request.ik_request.avoid_collisions)
        self.assertEqual(request.ik_request.timeout.sec, 2)
        self.assertEqual(node._call_service.call_count, 2)  # one IK and one FK, not a retry loop

    def test_recovery_ik_seed_still_rejects_jump_over_three_radians(self):
        node = diagnostic()
        node.fixture_ik, node.fixture_fk = object(), object()
        start = (2.2, -1.4, -2.2, -1., 1.5708, -2.5)
        raw = list(start)
        raw[0] += 3.05
        from robot_grasp_orchestrator.tool0_motion_profile import CANONICAL_JOINT_NAMES
        ik = SimpleNamespace(error_code=SimpleNamespace(val=1), solution=SimpleNamespace(
            joint_state=SimpleNamespace(name=list(CANONICAL_JOINT_NAMES), position=raw)))
        node._call_service = Mock(return_value=ik)
        with self.assertRaisesRegex(RuntimeError, '3 rad joint-jump'):
            node._fixed_pregrasp_joint_goal(start, PoseStamped())
        self.assertEqual(node._call_service.call_count, 2)  # both results still obey the same 3 rad bound

    def test_recovery_ik_seed_does_not_ignore_collision_rejection(self):
        node = diagnostic()
        node.fixture_ik, node.fixture_fk = object(), object()
        node._call_service = Mock(return_value=SimpleNamespace(error_code=SimpleNamespace(val=-31)))
        with self.assertRaisesRegex(RuntimeError, 'collision-free'):
            node._fixed_pregrasp_joint_goal((2.2, -1.4, -2.2, -1., 1.5708, -2.5), PoseStamped())
        self.assertEqual(node._call_service.call_count, 2)  # no collision rejection is accepted

    def test_only_editor_simulation_contract_allowed(self):
        info = dict(protocol_version='1.0', robot_type='UR3_Unity', command_unit='rad',
            tool0_runtime_observation_available=True,
            tool0_runtime_observation_service='calibration/sample_tool0',
            tool0_runtime_geometry_source='unity_articulation_runtime_transforms',
            runtime_environment='unity_editor_simulation')
        FixedContactDiagnostic._validate_simulation_contract(info)
        for runtime in ('unity_player_simulation', 'hardware', '', None):
            with self.assertRaisesRegex(RuntimeError, 'Editor'):
                FixedContactDiagnostic._validate_simulation_contract(dict(info, runtime_environment=runtime))

    def test_tool0_recheck_keeps_existing_finalized_id_without_refinalizing(self):
        node = diagnostic()
        node.data = dict(runtime_session_id='current-play')
        result = SimpleNamespace(success=True, fk_match=True, motion_commands_sent=0,
            coverage_ok=True, tool0_calibration_ok=True, runtime_calibration_id='existing-calibration', message='ok')
        handle = SimpleNamespace(accepted=True, get_result_async=lambda: SimpleNamespace(result=result))
        node.inspector = SimpleNamespace(wait_for_server=Mock(return_value=True),
                                         send_goal_async=Mock(return_value=handle))
        node._wait_future = lambda future, *args: future
        node._robot_call = Mock(return_value=dict(runtime_session_id='current-play'))
        self.assertEqual(node._verify_tool0(), 'existing-calibration')
        goal = node.inspector.send_goal_async.call_args.args[0]
        self.assertFalse(goal.finalize_session)
        self.assertFalse(goal.reset_session)
        result.tool0_calibration_ok = False
        with self.assertRaisesRegex(RuntimeError, 'multi-pose'):
            node._verify_tool0()

    def test_moveit_world_object_pose_is_verified_in_base_frame(self):
        node = diagnostic()
        node.prefix = 'owned-'
        node.data = dict(collision_boxes=[dict(center_base_m=[.3, .3, .4], size_m=[1., 2., 3.])])
        node.scene_get = object()
        item = CollisionObject()
        item.id = 'owned-0'
        item.header.frame_id = 'world'
        item.pose.position.x, item.pose.position.y, item.pose.position.z = .2, .3, .4
        item.pose.orientation.w = 1.
        primitive = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[1., 2., 3.])
        local = Pose()
        local.orientation.w = 1.
        item.primitives, item.primitive_poses = [primitive], [local]
        node._call_service = Mock(return_value=SimpleNamespace(scene=SimpleNamespace(
            world=SimpleNamespace(collision_objects=[item]))))
        transform = SimpleNamespace(translation=SimpleNamespace(x=.1, y=0., z=0.),
                                    rotation=SimpleNamespace(x=0., y=0., z=0., w=1.))
        node.scene_tf = SimpleNamespace(can_transform=Mock(return_value=True),
                                        lookup_transform=Mock(return_value=SimpleNamespace(transform=transform)))
        node._verify_boxes()
        item.primitive_poses[0].position.x = .1
        with self.assertRaisesRegex(RuntimeError, 'geometry changed'):
            node._verify_boxes()

    def test_gripper_rejection_does_not_count_as_attached(self):
        node = diagnostic()
        node._robot_call = Mock(side_effect=[CONTACT_STATUS, {}, dict(CONTACT_STATUS, last_command_id=10, ready=True,
            attached=True, attached_object_handle=node.association.object_handle,
            moving=False, message='CONTACT_LOST: separated')])
        with patch('robot_grasp_orchestrator.fixed_contact_diagnostic.time.time_ns', return_value=10):
            with self.assertRaisesRegex(RuntimeError, 'CONTACT_LOST'):
                node._gripper(1., attach=True)

    def test_attachment_waits_for_fingers_to_stop(self):
        node = diagnostic()
        status = dict(CONTACT_STATUS, last_command_id=10, ready=True, attached=True,
                      attached_object_handle=node.association.object_handle, moving=True, message='attached')
        node._robot_call = Mock(side_effect=[CONTACT_STATUS, {}, status, dict(status, moving=False)])
        with patch('robot_grasp_orchestrator.fixed_contact_diagnostic.time.time_ns', return_value=10), \
                patch('robot_grasp_orchestrator.fixed_contact_diagnostic.time.sleep'):
            node._gripper(1., attach=True)
        self.assertEqual(node._robot_call.call_count, 4)

    def test_foreign_attachment_rejected(self):
        node = diagnostic()
        node._robot_call = Mock(side_effect=[CONTACT_STATUS, {}, dict(CONTACT_STATUS, last_command_id=10, ready=True, moving=False,
            attached=True, attached_object_handle='obj-' + 'b' * 32, message='attached')])
        with patch('robot_grasp_orchestrator.fixed_contact_diagnostic.time.time_ns', return_value=10):
            with self.assertRaisesRegex(RuntimeError, 'identity'):
                node._gripper(1., attach=True)

    def test_changed_speed_cannot_send_gripper_motion(self):
        node = diagnostic()
        node._robot_call = Mock(return_value=dict(CONTACT_STATUS, closure_speed_m_sec=.001))
        with self.assertRaisesRegex(ValueError, 'CHANGED'):
            node._gripper(1., attach=True)
        self.assertEqual(node._robot_call.call_count, 1)

    def test_gripper_also_requires_current_exact_confirmation(self):
        node = diagnostic()
        node.confirmation_binding = 'old confirmation'
        node._robot_call = Mock()
        with self.assertRaisesRegex(RuntimeError, 'current plan'):
            node._gripper(0.)
        node._robot_call.assert_not_called()

    def test_slow_closure_not_cut_off_by_old_eight_second_wait(self):
        node = diagnostic()
        final = dict(CONTACT_STATUS, last_command_id=10, ready=True, attached=True,
            attached_object_handle=node.association.object_handle, moving=False, message='attached')
        pending = dict(CONTACT_STATUS, last_command_id=10, moving=True, attached=False, message='attachment pending')
        node._robot_call = Mock(side_effect=[CONTACT_STATUS, {}, pending, final])
        with patch('robot_grasp_orchestrator.fixed_contact_diagnostic.time.time_ns', return_value=10), \
                patch('robot_grasp_orchestrator.fixed_contact_diagnostic.time.sleep'), \
                patch('robot_grasp_orchestrator.fixed_contact_diagnostic.time.monotonic', side_effect=[0., 9., 10.]):
            node._gripper(1., attach=True)
        self.assertEqual(node._robot_call.call_count, 4)

    def test_changed_trajectory_rejected_before_checkpoint_or_motion(self):
        node = diagnostic()
        point = SimpleNamespace(positions=[0.], velocities=[.1], accelerations=[.2], effort=[],
                                time_from_start=SimpleNamespace(sec=1, nanosec=0))
        trajectory = SimpleNamespace(joint_names=['joint'], points=[point])
        node.confirmation_binding = node._confirmation_text()
        node.frozen_trajectory_hashes = {'pregrasp': trajectory_digest(trajectory)}
        node._checkpoint = Mock()
        changed = deepcopy(trajectory)
        changed.points[0].time_from_start.sec = 2
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            node._execute_fixed(changed, 'pregrasp')
        node._checkpoint.assert_not_called()

    def test_missing_confirmation_rejected(self):
        node = diagnostic()
        node.confirmation_binding = None
        node._checkpoint = Mock()
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            node._execute_fixed(None, 'pregrasp')
        node._checkpoint.assert_not_called()

    def test_stale_exact_confirmation_rejected(self):
        node = diagnostic()
        node.confirmation_binding = 'EXECUTE FIXED DIAGNOSTIC old-plan ' + 'b' * 64
        node._checkpoint = Mock()
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            node._execute_fixed(None, 'pregrasp')
        node._checkpoint.assert_not_called()

    def test_unconsumed_authorization_cannot_send_motion(self):
        node = diagnostic()
        node.plan_consumed = False
        node.confirmation_binding = node._confirmation_text()
        node._checkpoint = Mock()
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            node._execute_fixed(None, 'pregrasp')
        node._checkpoint.assert_not_called()

    def test_peak_lift_measured_only_from_two_consumed_postcycle_scores(self):
        node = diagnostic()
        node.evaluation_trials = ['trial-start', 'trial-peak']
        node._robot_call = Mock(side_effect=[dict(valid=True, trial_id='trial-start', object_lift_m=.0001),
                                             dict(valid=True, trial_id='trial-peak', object_lift_m=-.0799)])
        node._score_finished_cycle()
        self.assertEqual(node.evaluation_trials, [])

    def test_planned_lift_without_actual_lift_is_not_success(self):
        node = diagnostic()
        node.evaluation_trials = ['trial-start', 'trial-peak']
        node._robot_call = Mock(side_effect=[dict(valid=True, trial_id='trial-start', object_lift_m=0.),
                                             dict(valid=True, trial_id='trial-peak', object_lift_m=0.)])
        with self.assertRaisesRegex(RuntimeError, 'below'):
            node._score_finished_cycle()

    def test_unconfirmed_stop_keeps_monitor_and_obstacles(self):
        node = diagnostic()
        node.moved = True
        node.box_ids = ['owned-box']
        node.active_execution_handle = None
        node._robot_call = Mock(side_effect=RuntimeError('stop timeout'))
        node._end_monitor = Mock()
        node._apply_boxes = Mock()
        with self.assertRaisesRegex(RuntimeError, 'cleanup incomplete'):
            node.cleanup()
        node._end_monitor.assert_not_called()
        node._apply_boxes.assert_not_called()

    def test_only_owned_obstacles_removed_after_stop_and_monitor_end(self):
        node = diagnostic()
        node.moved = True
        node.box_ids = ['owned-box']
        node.active_execution_handle = None
        events = []
        node._robot_call = lambda *args: events.append('stop')
        node._wait_stationary = lambda: events.append('stationary')
        node._invalidate_commanded_state = lambda reason: events.append('invalidate')
        node._end_monitor = lambda **kwargs: events.append('end')
        node._apply_boxes = lambda **kwargs: events.append('remove')
        node.cleanup()
        self.assertEqual(events, ['stop', 'stationary', 'invalidate', 'end', 'remove'])

    def test_signed_occupancy_not_covered_by_boxes_rejected(self):
        node = diagnostic()
        node.data = dict(collision_boxes=[dict(center_base_m=[0., 0., 0.], size_m=[.1, .1, .1])])
        with patch('robot_grasp_orchestrator.fixed_contact_diagnostic.occupied_voxel_centers',
                   return_value=((.4, .4, .4),)):
            with self.assertRaisesRegex(RuntimeError, 'cover'):
                node._verify_voxel_coverage(None)

    def test_voxel_coverage_matches_unity_half_diagonal_not_half_edge(self):
        node = diagnostic()
        node.data = dict(collision_boxes=[dict(center_base_m=[0., 0., 0.], size_m=[.1, .1, .1])])
        with patch('robot_grasp_orchestrator.fixed_contact_diagnostic.occupied_voxel_centers',
                   return_value=((.065, 0., 0.),)):
            node._verify_voxel_coverage(None)
        for point in ((.07, 0., 0.), (.065, .065, .065)):
            with patch('robot_grasp_orchestrator.fixed_contact_diagnostic.occupied_voxel_centers',
                       return_value=(point,)):
                with self.assertRaisesRegex(RuntimeError, 'cover'):
                    node._verify_voxel_coverage(None)


if __name__ == '__main__':
    unittest.main()
