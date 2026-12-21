'''Model-free fixed-fixture contact diagnostic; not a CROG/VLG backend.

Consumes an Editor-authored, same-frame fixture handoff. Collision geometry is
the conservative base-frame AABB of every non-robot, non-target collider,
explicitly labelled diagnostic geometry. Normal model flows never read it.
'''
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import uuid
from types import SimpleNamespace
import numpy as np

import rclpy
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import CollisionObject, PlanningScene, PlanningSceneComponents
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene, GetStateValidity, GetPositionIK, GetPositionFK
from shape_msgs.msg import SolidPrimitive
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters

from .fixed_contact_policy import (
    DiagnosticMonitor, finite_vector, load_fixture_bytes, trajectory_payload, trajectory_digest,
    same_float32_configuration, compose_pose_chain, empty_retreat_target_box,
)
from .execution_scene_exchange import (
    make_begin_monitor_request, validate_association_exchange, validate_begin_monitor_exchange,
    occupied_voxel_centers, RESOLUTION_M,
)
from .geometry import top_down_quaternion_from_grasp_axis, tool_origin_for_contact, normalize_quaternion
from .grasp_cli import confirm_exact_simulation_plan
from .gripper_contact import (contact_configuration, require_contact_configuration, contact_wait_timeout,
                             position_wait_timeout, command_complete, raise_if_gripper_fault, CONTACT_POLICY,
                             grasp_attempt_result)
from .wsg_tool_geometry import CENTER_REFERENCE, MODEL_ID, validate_stationary_status, validate_planning_status
from .wsg_model_geometry import bind_description
from robot_control_server.wsg_joint_state import planning_joint_state, measured_jaw_m
from robot_control_server.wsg_jaw_state import decode_jaw_status
from .scene_lease import validate_begin_exchange, make_validate_request, validate_lease_exchange
from .scene_occupancy import validate_capture_exchange
from .tool0_motion_calibration_cli import Tool0MotionCalibration, FINISH_TOLERANCE_RAD
from .tool0_motion_profile import CANONICAL_JOINT_NAMES
from .trajectory_sweep import build_trajectory_sweep
from robot_control_interfaces.srv import PlanMotion
from robot_control_interfaces.action import InspectTool0Calibration

# Authored elbow-up seed for this independent fixture, observed in its first
# successful no-motion plan. NOT a trajectory/plan ID or a model candidate. IK
# is solved afresh for the exported pose, with collision checks and FK proof.
FIXED_PREGRASP_IK_SEED = (-0.918963, -1.505689, 1.358873, -1.423980, -1.570796, -2.489760)


class FixedContactDiagnostic(Tool0MotionCalibration):
    @staticmethod
    def _validate_simulation_contract(info):
        Tool0MotionCalibration._validate_simulation_contract(info)
        if info.get('runtime_environment') != 'unity_editor_simulation':
            raise RuntimeError('Fixed contact diagnostic requires Unity Editor simulation')

    def __init__(self, options):
        fixture_path = Path(options.fixture)
        data, fixture_sha = load_fixture_bytes(fixture_path.read_bytes())
        super().__init__(options, node_name='robot_fixed_contact_diagnostic')
        self.fixture_path = fixture_path
        self.data, self.fixture_sha = data, fixture_sha
        self.plan_id = uuid.uuid4().hex[:12]
        self.prefix = 'contact-diag-' + self.plan_id + '-'
        self.scene_apply = self.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self.scene_get = self.create_client(GetPlanningScene, '/get_planning_scene')
        self.fixture_ik = self.create_client(GetPositionIK, '/compute_ik')
        self.fixture_fk = self.create_client(GetPositionFK, '/compute_fk')
        self.model_parameters = self.create_client(GetParameters, '/move_group/get_parameters')
        self.scene_tf = Buffer()
        self.scene_tf_listener = TransformListener(self.scene_tf, self)
        self.box_ids = []
        self.monitor = None
        self.phase = 'approach'
        self.moved = False
        self.active_execution_handle = None
        self.guard_start = None
        self.frozen_trajectory_hashes = {}
        self.confirmation_binding = None
        self.evaluation_trials = []
        self.run_started = False
        self.plan_consumed = False
        self.contact_config = None
        self._planning_jaws = None
        self._model_binding = None
        self.empty_target_active = False
        self.empty_target_sha = None
        self.close_command_id = None
        self.stage_started_at = time.perf_counter()
        self.last_stage = 'INITIALIZE'

    def _stage(self, name):
        # Separate observation clock from the existing deadline clock. Timing
        # never creates a new wait, deadline, RPC, or motion decision.
        now = time.perf_counter()
        print('FIXED_CONTACT_TIMING: ' + json.dumps(dict(
            previous=getattr(self, 'last_stage', 'INITIALIZE'),
            wall_sec=round(now - getattr(self, 'stage_started_at', now), 6),
            next=name), sort_keys=True), flush=True)
        self.last_stage, self.stage_started_at = name, now
        print('FIXED_CONTACT_STAGE: ' + name, flush=True)

    def _read_model_binding(self):
        result = self._call_service(self.model_parameters,
            GetParameters.Request(names=['robot_description']), '/move_group/get_parameters')
        if len(result.values) != 1 or result.values[0].type != ParameterType.PARAMETER_STRING:
            raise RuntimeError('Fixed diagnostic requires the actual MoveIt robot_description')
        self._model_xml = result.values[0].string_value
        return bind_description(self._model_xml)

    def _complete_state(self, arm, jaws=None):
        # Never infer live jaws from normalized position. Future open samples
        # are set only after an independently checked initial opening stroke.
        values = self._planning_jaws if jaws is None else jaws
        if values is None:
            raise RuntimeError('Fixed diagnostic has no measured WSG jaw state')
        return planning_joint_state(CANONICAL_JOINT_NAMES, arm, left_m=values[0], right_m=values[1])

    def _check_complete_state(self, arm, jaws):
        state = self._complete_state(arm, jaws)
        request = GetStateValidity.Request()
        request.group_name = ''
        request.robot_state.is_diff = False
        request.robot_state.joint_state.name = list(state['joint_names'])
        request.robot_state.joint_state.position = list(state['positions'])
        response = self._call_service(self.state_validity, request, '/check_state_validity', self.options.state_validity_timeout)
        if not response.valid:
            raise RuntimeError('Fixed diagnostic WSG whole-robot collision')

    def _verify_tool0(self):
        # No-motion FK inspection in the orchestrator's current calibration
        # session; require an ALREADY finalized multi-pose gate for execution.
        # Re-finalizing here would change its ID as tiny new pose samples are
        # recorded, invalidating the very binding we are trying to verify.
        if not self.inspector.wait_for_server(timeout_sec=5.):
            raise RuntimeError('Runtime tool0 inspector unavailable')
        goal = InspectTool0Calibration.Goal()
        goal.reset_session = False
        goal.finalize_session = False
        handle = self._wait_future(self.inspector.send_goal_async(goal), 5., 'tool0 inspection acceptance')
        if not handle.accepted:
            raise RuntimeError('Tool0 inspection rejected')
        result = self._wait_future(handle.get_result_async(), 15., 'tool0 inspection').result
        if not result.success or not result.fk_match or result.motion_commands_sent != 0:
            raise RuntimeError('Current Unity tool0/MoveIt FK inspection failed: ' + result.message)
        if self.options.execute and not (result.coverage_ok and result.tool0_calibration_ok and result.runtime_calibration_id):
            raise RuntimeError('Complete current-session multi-pose tool0 calibration before executing')
        current = self._robot_call('calibration/sample_tool0', {'schema_version': 1})
        if current.get('runtime_session_id') != self.data['runtime_session_id']:
            raise RuntimeError('Fixture belongs to a previous Unity Play session')
        return result.runtime_calibration_id

    def _begin_evaluation(self):
        baseline = self._robot_call('evaluation/begin_trial', {'object_handle': self.association.object_handle})
        if baseline.get('accepted') is not True or not str(baseline.get('trial_id', '')).startswith('trial-'):
            raise RuntimeError('Diagnostic evaluation baseline could not be sealed')
        self.evaluation_trials.append(baseline['trial_id'])

    def _score_finished_cycle(self):
        # Neither seal exposes coordinates. Read scores only AFTER all planned
        # motion and release, never to select or modify a trajectory. Two seals
        # allow peak-minus-start measurement even though the fixture is returned.
        scores = []
        for trial in list(self.evaluation_trials):
            result = self._robot_call('evaluation/score_trial', {'trial_id': trial})
            self.evaluation_trials.remove(trial)
            if result.get('valid') is not True or result.get('trial_id') != trial:
                raise RuntimeError('Diagnostic post-cycle score invalid')
            lift = result.get('object_lift_m')
            if isinstance(lift, bool) or not isinstance(lift, (int, float)) or not math.isfinite(lift):
                raise RuntimeError('Diagnostic post-cycle lift invalid')
            scores.append(float(lift))
        if len(scores) != 2:
            raise RuntimeError('Diagnostic peak/start evaluation seals incomplete')
        actual_lift = scores[0] - scores[1]
        print(f'FIXED_CONTACT_MEASURED_LIFT_M={actual_lift:.6f}; post-cycle only; model-free')
        if actual_lift < 0.05:
            raise RuntimeError('Actual diagnostic lift is below 0.05 m')

    def _lease_valid(self):
        request = make_validate_request(self.scene_lease)
        response = self._robot_call('perception/validate_scene_lease', request)
        status = validate_lease_exchange(request, response, self.scene_lease)
        if not status.valid:
            raise RuntimeError(f'Diagnostic scene lease rejected: {status.reason}')

    def _scene_boxes(self, include_target=None):
        boxes = list(self.data['collision_boxes'])
        include = getattr(self, 'empty_target_active', False) if include_target is None else include_target
        if include:
            boxes.append(empty_retreat_target_box(self.data))
        return boxes

    def _set_empty_target_box(self, present):
        box = empty_retreat_target_box(self.data)
        digest = hashlib.sha256(json.dumps(box, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if digest != self.empty_target_sha:
            raise RuntimeError('Fixed empty-retreat target geometry changed after freezing')
        item = CollisionObject()
        item.id = self.prefix + str(len(self.data['collision_boxes']))
        item.header.frame_id = 'base_link'
        item.pose.orientation.w = 1.
        item.operation = CollisionObject.ADD if present else CollisionObject.REMOVE
        if present:
            item.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(box['size_m']))]
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = box['center_base_m']
            pose.orientation.w = 1.
            item.primitive_poses = [pose]
            self.empty_target_active = True
            if item.id not in self.box_ids:
                self.box_ids.append(item.id)  # Track even an uncertain ADD ACK.
        request = ApplyPlanningScene.Request()
        request.scene.is_diff = True
        request.scene.world.collision_objects = [item]
        response = self._call_service(self.scene_apply, request, '/apply_planning_scene')
        if not response.success:
            raise RuntimeError('MoveIt rejected the fixed empty-retreat target geometry')
        self._verify_boxes(empty_target_expected=present)
        if not present:
            self.empty_target_active = False
            if item.id in self.box_ids:
                self.box_ids.remove(item.id)

    def _apply_boxes(self, remove=False):
        request = ApplyPlanningScene.Request()
        request.scene = PlanningScene()
        request.scene.is_diff = True
        for index, box in enumerate(self._scene_boxes()):
            item = CollisionObject()
            item.id = self.prefix + str(index)
            item.header.frame_id = 'base_link'
            item.pose.orientation.w = 1.
            if remove:
                item.operation = CollisionObject.REMOVE
            else:
                item.operation = CollisionObject.ADD
                shape = SolidPrimitive()
                shape.type = SolidPrimitive.BOX
                shape.dimensions = list(box['size_m'])
                pose = Pose()
                pose.position.x, pose.position.y, pose.position.z = box['center_base_m']
                pose.orientation.w = 1.
                item.primitives = [shape]
                item.primitive_poses = [pose]
            request.scene.world.collision_objects.append(item)
        if not remove:
            # Track IDs before the RPC: cleanup must also handle a timed-out ACK.
            self.box_ids = [item.id for item in request.scene.world.collision_objects]
        response = self._call_service(self.scene_apply, request, '/apply_planning_scene')
        if not response.success:
            raise RuntimeError('MoveIt rejected diagnostic collision objects')
        self._verify_boxes(removed=remove)

    def _verify_boxes(self, removed=False, empty_target_expected=None):
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        result = self._call_service(self.scene_get, request, '/get_planning_scene')
        by_id = {item.id: item for item in result.scene.world.collision_objects}
        frames = {'base_link': ((0., 0., 0.), (0., 0., 0., 1.))}
        for index, box in enumerate(self._scene_boxes(empty_target_expected)):
            item_id = self.prefix + str(index)
            item = by_id.get(item_id)
            if removed:
                if item is not None:
                    raise RuntimeError('Diagnostic collision object cleanup not confirmed')
                continue
            if (item is None or item.header.frame_id not in ('base_link', 'world') or
                    len(item.primitives) != 1 or len(item.primitive_poses) != 1 or item.meshes or item.planes):
                raise RuntimeError(f'Diagnostic collision readback mismatch: {item_id}, missing/extra geometry or unsupported frame')
            frame = item.header.frame_id
            if frame not in frames:
                deadline = time.monotonic() + 2.
                while not self.scene_tf.can_transform('base_link', frame, Time()):
                    if time.monotonic() >= deadline:
                        raise RuntimeError('Diagnostic collision readback transform unavailable')
                    rclpy.spin_once(self, timeout_sec=0.05)
                transform = self.scene_tf.lookup_transform('base_link', frame, Time()).transform
                frames[frame] = ((transform.translation.x, transform.translation.y, transform.translation.z),
                                (transform.rotation.x, transform.rotation.y, transform.rotation.z, transform.rotation.w))
            def pose_values(pose):
                return ((pose.position.x, pose.position.y, pose.position.z),
                        (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w))
            position, orientation = compose_pose_chain(frames[frame], pose_values(item.pose),
                                                       pose_values(item.primitive_poses[0]))
            actual = tuple(item.primitives[0].dimensions) + position
            expected = tuple(box['size_m']) + tuple(box['center_base_m'])
            if (len(actual) != len(expected) or item.primitives[0].type != SolidPrimitive.BOX or
                    any(abs(a-b) > 1e-7 for a, b in zip(actual, expected)) or
                    max(abs(value) for value in orientation[:3]) > 1e-7 or abs(abs(orientation[3]) - 1.) > 1e-7):
                raise RuntimeError(f'Diagnostic collision geometry changed: {item_id}')
        target_included = (getattr(self, 'empty_target_active', False) if empty_target_expected is None
                           else empty_target_expected)
        if not target_included and self.prefix + str(len(self.data['collision_boxes'])) in by_id:
            raise RuntimeError('Fixed empty-retreat target geometry was not removed')

    def _verify_voxel_coverage(self, occupancy):
        points = np.asarray(occupied_voxel_centers(occupancy), dtype=np.float64)
        covered = np.zeros(len(points), dtype=bool)
        for box in self.data['collision_boxes']:
            # Match SceneOccupancyProvider's existing Euclidean half-diagonal
            # rasterization rule, not a half-edge cube. It may mark nearby cells
            # that do not intersect the collider. This is NOT a contact epsilon
            # and does not change installed AABBs or pad penetration limits.
            half = np.asarray(box['size_m'], dtype=np.float64) * 0.5
            delta = np.maximum(np.abs(points - np.asarray(box['center_base_m'])) - half, 0.)
            radius = math.sqrt(3.) * 0.5 * RESOLUTION_M + 0.00001
            covered |= np.sum(delta * delta, axis=1) <= radius * radius
        if not bool(np.all(covered)):
            raise RuntimeError('Diagnostic boxes do not cover authenticated target-excluded occupancy')

    def _checkpoint(self, arm=False):
        request = self.monitor.request(self.phase, arm_motion=arm)
        result = self._robot_call('execution/check_scene_monitor', request)
        self.monitor.accept(result, request)

    def _end_monitor(self, require_success, *, expected_phase='attached_lift'):
        if self.monitor is None or self.monitor.ended:
            return
        self._wait_stationary()
        deadline = time.monotonic() + 8.
        while time.monotonic() < deadline:
            grip = self._robot_call('gripper/get_status', {})
            if grip.get('ready') is not True:
                raise RuntimeError('Monitor cleanup deferred: gripper not ready')
            if grip.get('moving') is False:
                break
            time.sleep(0.15)
        else:
            raise RuntimeError('Monitor cleanup deferred: gripper stop not confirmed')
        result = self._robot_call('execution/end_scene_monitor', self.monitor.end_request(self.phase))
        if require_success:
            self.monitor.accept_end(result, self.phase, True, expected_phase=expected_phase)
        else:
            # Abort cleanup has no successful grasp/empty-retreat claim.
            self.monitor.accept_end(result, self.phase, False)
        # Persist only the already authenticated final response. This makes
        # actual audit gaps/cleanup distinguishable without another RPC.
        print('DIAGNOSTIC_MONITOR_END: ' + json.dumps(result, sort_keys=True), flush=True)

    def _plan_pose(self, start, xyz, orientation, cartesian):
        request = PlanMotion.Request()
        request.target_pose = PoseStamped()
        request.target_pose.header.frame_id = 'base_link'
        request.target_pose.pose.position.x, request.target_pose.pose.position.y, request.target_pose.pose.position.z = xyz
        (request.target_pose.pose.orientation.x, request.target_pose.pose.orientation.y,
         request.target_pose.pose.orientation.z, request.target_pose.pose.orientation.w) = orientation
        request.start_joint_names = list(CANONICAL_JOINT_NAMES)
        request.start_joint_positions = list(start)
        request.planning_time = self.options.planning_time
        request.velocity_scaling = self.options.velocity_scaling
        request.acceleration_scaling = self.options.acceleration_scaling
        request.planning_mode = request.PLANNING_MODE_CARTESIAN if cartesian else request.PLANNING_MODE_OMPL
        request.cartesian_eef_step = 0.003
        request.cartesian_min_fraction = 0.98
        request.cartesian_avoid_collisions = True
        if not cartesian:
            request.use_joint_target = True
            request.target_joint_names = list(CANONICAL_JOINT_NAMES)
            request.target_joint_positions = list(self._fixed_pregrasp_joint_goal(start, request.target_pose))
        result = self._call_service(self.planner, request, '/robot_plan_motion', self.options.planning_time + 10.)
        if not result.success or not result.trajectory.points:
            raise RuntimeError(f'Fixed diagnostic planning failed: {result.message}')
        return result.trajectory

    def _fixed_pregrasp_joint_goal(self, start, target_pose):
        request = GetPositionIK.Request()
        request.ik_request.group_name = 'ur_manipulator'
        request.ik_request.ik_link_name = 'tool0'
        request.ik_request.pose_stamped = target_pose
        request.ik_request.avoid_collisions = True
        request.ik_request.timeout.sec = 2
        # Prefer the actual measured branch even when the authored seed is
        # less than 3 rad away: that distance does not predict the branch to
        # which IK will converge. At most one existing authored initialization
        # is retained as fallback. The target pose/rank and 3 rad gate do not change.
        initializations = [('measured', tuple(start))]
        if tuple(start) != tuple(FIXED_PREGRASP_IK_SEED):
            initializations.append(('authored', FIXED_PREGRASP_IK_SEED))
        errors, target = [], None
        for label, ik_seed in initializations:
            seed = self._complete_state(ik_seed)
            request.ik_request.robot_state.is_diff = False
            request.ik_request.robot_state.joint_state.name = list(seed['joint_names'])
            request.ik_request.robot_state.joint_state.position = list(seed['positions'])
            result = self._call_service(self.fixture_ik, request, '/compute_ik')
            if result.error_code.val != 1:
                errors.append(f'{label}: no collision-free IK, code={result.error_code.val}')
                continue
            state = result.solution.joint_state
            by_name = dict(zip(state.name, state.position))
            raw = finite_vector([by_name[name] for name in CANONICAL_JOINT_NAMES], 6, 'fixed IK solution')
            candidate = tuple(a + math.atan2(math.sin(b-a), math.cos(b-a)) for a, b in zip(start, raw))
            jump = max(abs(a-b) for a,b in zip(start, candidate))
            if jump > 3.:
                errors.append(f'{label}: joint_jump={jump:.6f}rad exceeds unchanged 3rad')
                continue
            target = candidate
            print(f'FIXED_CONTACT_IK_INITIALIZATION: {label}; maximum_joint_delta_rad={jump:.6f}', flush=True)
            break
        if target is None:
            raise RuntimeError('Fixed fixture IK exceeds the unchanged 3 rad joint-jump limit '
                               'or has no collision-free solution: ' + '; '.join(errors))
        fk_request = GetPositionFK.Request()
        fk_request.header.frame_id = 'base_link'
        fk_request.fk_link_names = ['tool0']
        complete = self._complete_state(target)
        fk_request.robot_state.is_diff = False
        fk_request.robot_state.joint_state.name = list(complete['joint_names'])
        fk_request.robot_state.joint_state.position = list(complete['positions'])
        fk = self._call_service(self.fixture_fk, fk_request, '/compute_fk')
        if fk.error_code.val != 1 or len(fk.pose_stamped) != 1 or fk.pose_stamped[0].header.frame_id != 'base_link':
            raise RuntimeError('Fixed fixture IK could not be independently checked with MoveIt FK')
        actual, expected = fk.pose_stamped[0].pose, target_pose.pose
        error = math.sqrt(sum((getattr(actual.position, axis) - getattr(expected.position, axis))**2 for axis in 'xyz'))
        q_actual = normalize_quaternion([getattr(actual.orientation, axis) for axis in 'xyzw'])
        q_expected = normalize_quaternion([getattr(expected.orientation, axis) for axis in 'xyzw'])
        angle = math.degrees(2. * math.acos(min(1., abs(sum(a*b for a,b in zip(q_actual, q_expected))))))
        if not math.isfinite(error) or error > 0.0001 or angle > 0.05:
            raise RuntimeError('Fixed fixture IK/FK pose mismatch')
        return target

    @staticmethod
    def _endpoint(trajectory):
        by_name = dict(zip(trajectory.joint_names, trajectory.points[-1].positions))
        return tuple(float(by_name[name]) for name in CANONICAL_JOINT_NAMES)

    def _sweep(self, trajectory, start, jaw_samples):
        sweep = build_trajectory_sweep(CANONICAL_JOINT_NAMES, start, (trajectory,),
                                       maximum_joint_step_rad=0.05, maximum_samples=512)
        for state in sweep.states:
            for jaws in jaw_samples:
                self._check_complete_state(state, jaws)
        payload = dict(arm_sweep_sha256=sweep.sha256, jaw_samples_m=jaw_samples,
                       model_sha256=self._model_binding.model_sha256)
        return SimpleNamespace(sha256=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest())

    def _check_open_state(self, endpoint):
        """One open-jaw arm state, not an offline closing/opening sweep."""
        self._verify_boxes()
        self._lease_valid()
        jaws = (measured_jaw_m(.055), measured_jaw_m(.055))
        self._check_complete_state(endpoint, jaws)
        payload = dict(policy='open_arm_runtime_contact_close', arm=list(endpoint),
                       jaws_m=jaws, model_sha256=self._model_binding.model_sha256)
        return hashlib.sha256(json.dumps(payload, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()

    def _gripper(self, position, attach=False):
        if not self.plan_consumed or self.confirmation_binding != self._confirmation_text():
            raise RuntimeError('Fixed gripper command requires the exact current plan confirmation')
        self._stage('CLOSE_AND_ATTACH' if attach else 'OPEN_AND_RELEASE')
        initial = self._robot_call('gripper/get_status', {})
        require_contact_configuration(initial, self.contact_config)
        timeout = contact_wait_timeout(self.contact_config) if attach else position_wait_timeout(initial,self.contact_config,position,minimum_sec=8.)
        command_id = time.time_ns() % 9007199254740991
        if attach:
            if getattr(self, 'close_command_id', None) is not None:
                raise RuntimeError('Fixed diagnostic cannot repeat closing under one plan confirmation')
            self.close_command_id = command_id
        self.moved = True  # Gripper motion/uncertain ACK also needs stop on failure.
        self._robot_call('gripper/set_position', dict(position=position, attach_target=attach,
            command_id=command_id, expected_object_handle=self.association.object_handle if attach else ''))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self._robot_call('gripper/get_status', {})
            raise_if_gripper_fault(status)
            if status.get('last_command_id') != command_id:
                time.sleep(0.05)
                continue
            if status.get('ready') is not True or str(status.get('message', '')).startswith(('CONTACT_REJECTED:', 'CONTACT_LOST:')):
                raise RuntimeError(str(status.get('message', 'gripper not ready')))
            require_contact_configuration(status, self.contact_config)
            if attach:
                if status.get('attached') is True and status.get('attached_object_handle') != self.association.object_handle:
                    raise RuntimeError('Fixed fixture attachment identity/contact mismatch')
                if grasp_attempt_result(status, command_id, self.association.object_handle) is not None:
                    return status
            if not attach and status.get('moving') is False and status.get('attached') is False:
                return status
            time.sleep(0.05)
        raise TimeoutError('Fixed fixture gripper command timed out')

    def _execute_fixed(self, trajectory, label):
        if (not self.plan_consumed or self.confirmation_binding != self._confirmation_text() or
                trajectory_digest(trajectory) != self.frozen_trajectory_hashes.get(label)):
            raise RuntimeError('Fixed trajectory changed after plan confirmation')
        self._stage('EXECUTE_' + label.upper())
        self._checkpoint()
        expected = dict(zip(trajectory.joint_names, trajectory.points[0].positions))
        actual = self._wait_stationary()
        if max(abs(expected[name] - value) for name, value in zip(CANONICAL_JOINT_NAMES, actual)) > FINISH_TOLERANCE_RAD:
            raise RuntimeError('Fixed trajectory start changed')
        if not self.trajectory_executor.wait_for_server(timeout_sec=10.):
            raise RuntimeError('Executor unavailable')
        from robot_control_interfaces.action import ExecuteTrajectory
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory
        handle = self._wait_future(self.trajectory_executor.send_goal_async(goal), 10., label + ' acceptance')
        if not handle.accepted:
            raise RuntimeError('Fixed trajectory rejected')
        self.active_execution_handle = handle
        self.moved = True
        future = handle.get_result_async()
        try:
            wrapped = self._wait_future(future, max(self.options.execution_timeout,
                                                  self._trajectory_duration(trajectory) + 15.), label)
        except BaseException:
            self._wait_future(handle.cancel_goal_async(), 5., label + ' cancel')
            raise
        finally:
            if future.done():
                self.active_execution_handle = None
        result = wrapped.result
        if not result.success or not result.commanded_state_safe_to_reuse:
            raise RuntimeError(result.message or 'Fixed trajectory failed')
        self.active_execution_handle = None
        measured = self._wait_stationary()
        if max(abs(a-b) for a, b in zip(self._endpoint(trajectory), measured)) > FINISH_TOLERANCE_RAD:
            raise RuntimeError('Fixed diagnostic endpoint not reached')
        self._set_commanded_state(measured, 'fixed_contact_diagnostic_endpoint')
        self._checkpoint()
        print(f'FIXED_CONTACT_SEGMENT_DONE: {label}; command_id={result.final_command_id}', flush=True)

    def _confirmation_text(self):
        return f'EXECUTE FIXED DIAGNOSTIC {self.plan_id} {self.plan_sha}'

    def _prepare_empty_retreat(self, trajectory, descend_endpoint):
        self._set_empty_target_box(True)
        try:
            proof = self._sweep(trajectory, descend_endpoint,
                                ((measured_jaw_m(.055), measured_jaw_m(.055)),))
        finally:
            self._set_empty_target_box(False)
        self.frozen_trajectory_hashes['empty_retreat'] = trajectory_digest(trajectory)
        return proof

    def _finish_empty_retreat(self, trajectory, close_status):
        if grasp_attempt_result(close_status, self.close_command_id,
                                self.association.object_handle) != 'no_grasp' or self.phase != 'approach':
            raise RuntimeError('Fixed empty retreat requires a stopped, unattached current closing result')
        self._stage('NO_GRASP_OPEN_AND_EMPTY_RETREAT')
        self._checkpoint()
        self._set_empty_target_box(True)
        self._gripper(0.)  # Frozen full-stroke opening; never carry a loose target.
        self._execute_fixed(trajectory, 'empty_retreat')
        # This branch proved an empty opening/retreat, not a loaded lift.
        # Keep all receipt, armed, scene and stationary checks; explicitly
        # require the unchanged-target approach phase, with no attachment.
        self._end_monitor(require_success=True, expected_phase='approach')
        self._wait_stationary()
        for trial in list(self.evaluation_trials):
            score = self._robot_call('evaluation/score_trial', {'trial_id': trial})
            if score.get('valid') is not True or score.get('trial_id') != trial:
                raise RuntimeError('Empty-retreat post-action score invalid')
            self.evaluation_trials.remove(trial)
            print('FIXED_CONTACT_EMPTY_POST_TRIAL: ' + json.dumps(score, sort_keys=True), flush=True)
        raise RuntimeError('GRASP_NOT_ESTABLISHED_AFTER_SAFE_RETREAT: ' + close_status['message'])

    def _complete_contact_cycle(self, segments):
        """No bilateral grasp means no lift; otherwise finish the frozen cycle."""
        self._checkpoint()
        closed = self._gripper(1., attach=True)
        outcome = grasp_attempt_result(closed, self.close_command_id, self.association.object_handle)
        if outcome not in ('held', 'no_grasp'):
            raise RuntimeError('Fixed close result is not complete')
        if outcome == 'no_grasp':
            self._wait_stationary()
            # Authenticate cleanup in approach; do not claim loaded-lift
            # coverage or manufacture an attached_lift checkpoint.
            self._end_monitor(require_success=False)
            self._gripper(0.)
            self._wait_stationary()
            for trial in list(self.evaluation_trials):
                score = self._robot_call('evaluation/score_trial', {'trial_id': trial})
                if score.get('valid') is not True or score.get('trial_id') != trial:
                    raise RuntimeError('No-grasp post-action score invalid')
                self.evaluation_trials.remove(trial)
            raise RuntimeError('GRASP_NOT_ESTABLISHED_BEFORE_LIFT')
        self.phase = 'attached_lift'
        self._checkpoint()
        self._execute_fixed(segments[2][1], 'lift')
        if len(self.evaluation_trials) != 1:
            raise RuntimeError('Diagnostic lift evaluation binding incomplete')
        trial = self.evaluation_trials[0]
        score = self._robot_call('evaluation/score_trial', {'trial_id': trial})
        self.evaluation_trials.remove(trial)
        if score.get('valid') is not True or score.get('trial_id') != trial:
            raise RuntimeError('Diagnostic lift score invalid')
        measured = score.get('object_lift_m')
        if isinstance(measured, bool) or not isinstance(measured, (int, float)) or not math.isfinite(measured):
            raise RuntimeError('Diagnostic lift measurement invalid')
        grip = self._robot_call('gripper/get_status', {})
        held = (score.get('object_attached') is True and grip.get('attached') is True and
                score.get('attached_object_handle') == self.association.object_handle and
                grip.get('attached_object_handle') == self.association.object_handle and measured >= .05)
        print('FIXED_CONTACT_LIFT_RESULT: ' + json.dumps(dict(attached=held, object_lift_m=measured)), flush=True)
        # Close already established bilateral attachment. Only a still-held,
        # successfully lifted object is returned; a dropped object must not
        # cause an empty closed-jaw descent through the original target.
        if held:
            self._execute_fixed(segments[3][1], 'place')
        self._end_monitor(require_success=True)
        self._gripper(0.)
        self._wait_stationary()
        if not held:
            raise RuntimeError('GRASP_NOT_ESTABLISHED_AFTER_LIFT')
        print('FIXED_CONTACT_CYCLE_PASS: verified lift, returned and released; not a model result')

    def run(self):
        if self.run_started:
            raise RuntimeError('A diagnostic instance cannot reuse a prepared plan')
        self.run_started = True
        source_label = ('model_free_scene_cube_authored_pose' if
            self.data.get('diagnostic_target_source') == 'scene_cube_authored_pose' else 'model_free_fixed_fixture')
        target_box = empty_retreat_target_box(self.data)
        self.empty_target_sha = hashlib.sha256(json.dumps(target_box, sort_keys=True,
                                                         separators=(',', ':')).encode()).hexdigest()
        self._stage('CHECK_SIMULATION_AND_TOOL0')
        self._validate_simulation_contract(self._robot_call('robot/get_info', {}))
        self.calibration_id = self._verify_tool0()
        self.scene_lease = validate_begin_exchange(self.data['lease_request'], self.data['lease'])
        validate_capture_exchange(self.data['occupancy_request'], self.data['occupancy'], self.scene_lease)
        self.association = validate_association_exchange(self.data['association_request'], self.data['association'],
                                                        plan_id=self.plan_id, candidate_frozen=True)
        if self.association.candidate_id != self.data['fixture_id']:
            raise RuntimeError('Diagnostic candidate/fixture mismatch')
        self._lease_valid()
        grip = self._robot_call('gripper/get_status', {})
        self._require_gripper_safe()
        self.contact_config = contact_configuration(grip)
        validate_stationary_status(grip)
        reading = decode_jaw_status(grip)
        self._planning_jaws = (reading.left_m,reading.right_m)
        self._model_binding = self._read_model_binding()
        for field in ('closure_speed_m_sec', 'contact_command_timeout_sec'):
            if not same_float32_configuration(grip.get(field), self.data.get(field)):
                raise RuntimeError(f'Diagnostic contact timing changed after fixture export: {field}')
        if grip.get('grasp_center_reference') != CENTER_REFERENCE:
            raise RuntimeError('Diagnostic requires the physical-pad reference')
        if grip.get('contact_policy') != CONTACT_POLICY or self.data.get('gripper_model') != MODEL_ID:
            raise RuntimeError('Diagnostic requires the strict bilateral contact policy')
        limit = self.data['maximum_pad_penetration_m']
        if isinstance(limit, bool) or not isinstance(limit, (float, int)) or not math.isfinite(limit):
            raise RuntimeError('Invalid fixture penetration setting')
        if not 0. <= limit <= .0008:
            raise RuntimeError('WSG diagnostic requires 0..0.8mm penetration per side')
        if not same_float32_configuration(grip.get('maximum_pad_penetration_m'), limit):
            raise RuntimeError('Diagnostic contact configuration changed after fixture export')
        self.guard_start = self._wait_stationary()
        offset = finite_vector(grip['grasp_center_from_tool0_flu_m'], 3, 'tool offset')
        orientation = top_down_quaternion_from_grasp_axis(self.data['closing_base'])
        contact = tool_origin_for_contact(self.data['grasp_center_base_m'], orientation, offset)
        pregrasp = [contact[0], contact[1], contact[2] + 0.10]
        lift = [contact[0], contact[1], contact[2] + 0.08]
        self._apply_boxes()
        self._stage('BEGIN_MONITOR_AND_VERIFY_ENVIRONMENT')
        monitor_request = make_begin_monitor_request(self.association)
        monitor_response = self._robot_call('execution/begin_scene_monitor', monitor_request)
        lease, occupancy = validate_begin_monitor_exchange(monitor_request, monitor_response, self.association)
        self.monitor = DiagnosticMonitor(lease, occupancy)
        self._verify_voxel_coverage(occupancy)
        initial_jaws=self._planning_jaws
        self._stage('VALIDATE_INITIAL_OPEN_STATE')
        opening_sha=self._check_open_state(self.guard_start)
        self._planning_jaws=(measured_jaw_m(.055),measured_jaw_m(.055))
        segments = []
        start = self.guard_start
        for name, xyz, cartesian in [('pregrasp', pregrasp, False), ('descend', contact, True),
                                      ('lift', lift, True), ('place', contact, True)]:
            self._stage('PLAN_AND_SWEEP_' + name.upper())
            trajectory = self._plan_pose(start, xyz, orientation, cartesian)
            # Preserve the existing carrying-arm eleven-position check, now
            # in actual WSG metres and with both independent axes explicit.
            # It is discrete planning evidence, not a continuous all-jaw
            # envelope certificate; native environment/payload guards remain.
            jaws = tuple((measured_jaw_m(.055*i/10.),)*2 for i in range(11)) if name in ('lift','place') else (self._planning_jaws,)
            sweep = self._sweep(trajectory, start, jaws)
            segments.append((name, trajectory, sweep.sha256))
            self.frozen_trajectory_hashes[name] = trajectory_digest(trajectory)
            start = self._endpoint(trajectory)
        open_endpoint_sha = self._check_open_state(self._endpoint(segments[1][1]))
        if self._read_model_binding().model_sha256 != self._model_binding.model_sha256:
            raise RuntimeError('MoveIt robot_description changed during fixed planning')
        self._verify_boxes()
        self._lease_valid()
        self._checkpoint()
        serial = dict(plan_id=self.plan_id, source=source_label, fixture_sha256=self.fixture_sha,
                      preset_id=self.data.get('preset_id', ''),
                      authored_pose_sha256=self.data.get('authored_pose_sha256', ''),
                      initial_open_state_sha256=opening_sha,initial_measured_jaws_m=initial_jaws,
                      open_endpoint_state_sha256=open_endpoint_sha,model_sha256=self._model_binding.model_sha256,
                      closure_collision_precheck=False,
                      grasp_quality_policy='bilateral_before_lift_then_score_at_lift_end',
                      no_grasp_finish='end_monitor_then_open_at_descend_endpoint_without_lift',
                      post_attachment_loss_finish='revoke_hold_finish_frozen_lift_then_open',
                      runtime_session_id=self.data['runtime_session_id'], maximum_pad_penetration_m=limit,
                      gripper_contact_configuration=self.contact_config,
                      tool0_runtime_calibration_id=self.calibration_id,
                      start=list(self.guard_start), trajectories=[dict(name=name, sweep_sha256=sha,
                          trajectory=trajectory_payload(t))
                          for name, t, sha in segments])
        self.plan_sha = hashlib.sha256(json.dumps(serial, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        print(json.dumps(dict(plan_id=self.plan_id, plan_sha256=self.plan_sha,
                              fixture_sha256=self.fixture_sha, source=source_label,
                              preset_id=self.data.get('preset_id', ''),
                              runtime_session_id=self.data['runtime_session_id'],
                              tool0_runtime_calibration_id=self.calibration_id,
                              start_joint_names=list(CANONICAL_JOINT_NAMES),
                              start_joint_positions_rad=list(self.guard_start),
                              maximum_pad_penetration_m=limit,
                              gripper_contact_configuration=self.contact_config,
                              grasp_quality_policy=serial['grasp_quality_policy'],
                              no_grasp_finish=serial['no_grasp_finish'],
                              post_attachment_loss_finish=serial['post_attachment_loss_finish'],
                              trajectories=[dict(name=n, points=len(t.points), sweep_sha256=s) for n,t,s in segments]), indent=2))
        if not self.options.execute:
            print('FIXED_CONTACT_PLAN_ONLY_PASS: no motion sent; not a model result')
            return
        confirmed_at = time.monotonic()
        if not confirm_exact_simulation_plan():
            return
        if time.monotonic() - confirmed_at > 30.:
            raise RuntimeError('Fixed plan confirmation expired')
        if hashlib.sha256(self.fixture_path.read_bytes()).hexdigest() != self.fixture_sha:
            raise RuntimeError('Fixture handoff changed after preparation')
        if self._verify_tool0() != self.calibration_id:
            raise RuntimeError('Tool0 calibration changed after preparation')
        self.confirmation_binding = self._confirmation_text()
        self.plan_consumed = True  # One-time authorization, before the arming edge.
        print(f'DIAGNOSTIC_CONFIRMATION_BOUND: plan={self.plan_id} sha256={self.plan_sha}')
        self._lease_valid()
        self._verify_boxes()
        current = self._wait_stationary()
        if max(abs(a-b) for a,b in zip(current, self.guard_start)) > 0.001:
            raise RuntimeError('Fixed diagnostic initial state changed')
        self._begin_evaluation()
        if time.monotonic() - confirmed_at > 30.:
            raise RuntimeError('Fixed plan authorization expired before arming')
        self._lease_valid()
        require_contact_configuration(self._robot_call('gripper/get_status', {}), self.contact_config)
        self._checkpoint(arm=True)
        self._gripper(0.)
        validate_planning_status(self._robot_call('gripper/get_status', {}))
        self._execute_fixed(segments[0][1], 'pregrasp')
        self._execute_fixed(segments[1][1], 'descend')
        self._complete_contact_cycle(segments)

    def cleanup(self):
        self._stage('CLEANUP')
        safe = True
        if self.active_execution_handle is not None:
            try:
                self._wait_future(self.active_execution_handle.cancel_goal_async(), 5., 'diagnostic cancel')
                # Do not assume accepted cancellation means executor quiescence.
                self._wait_future(self.active_execution_handle.get_result_async(), 10., 'diagnostic canceled result')
                self.active_execution_handle = None
            except Exception as exc:
                safe = False
                print(f'EXECUTOR_STOP_UNCONFIRMED: {exc}', file=sys.stderr)
        if self.moved:
            try:
                self._robot_call('robot/stop', {})
                self._wait_stationary()
                self._invalidate_commanded_state('fixed_contact_diagnostic_finished')
            except Exception as exc:
                safe = False
                print(f'STOP_UNCONFIRMED: {exc}', file=sys.stderr)
        if safe:
            try:
                self._end_monitor(require_success=False)
            except Exception as exc:
                safe = False
                print(f'MONITOR_CLEANUP_DEFERRED: {exc}', file=sys.stderr)
        if safe and self.box_ids:
            self._apply_boxes(remove=True)
        if safe:
            for trial in list(self.evaluation_trials):
                self._robot_call('evaluation/score_trial', {'trial_id': trial})
                self.evaluation_trials.remove(trial)
        if not safe:
            if self.monitor is not None and not self.monitor.ended:
                print('DIAGNOSTIC_MONITOR_RECOVERY_BINDING: ' + json.dumps(self.monitor.end_request(self.phase),
                      sort_keys=True, separators=(',', ':')), file=sys.stderr)
            raise RuntimeError('Diagnostic cleanup incomplete; keep scene and inspect before retry')


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--planning-time', type=float, default=5.)
    parser.add_argument('--velocity-scaling', type=float, default=0.05)
    parser.add_argument('--acceleration-scaling', type=float, default=0.05)
    parser.add_argument('--state-validity-timeout', type=float, default=5.)
    parser.add_argument('--execution-timeout', type=float, default=45.)
    options = parser.parse_args(args)
    for name in ('planning_time', 'state_validity_timeout', 'execution_timeout'):
        if not math.isfinite(getattr(options, name)) or not 0. < getattr(options, name) <= 60.:
            parser.error(f'Invalid {name}')
    for name in ('velocity_scaling', 'acceleration_scaling'):
        if not math.isfinite(getattr(options, name)) or not 0. < getattr(options, name) <= 0.1:
            parser.error(f'{name} must be in (0, 0.1]')
    rclpy.init()
    node = None
    result = 0
    try:
        node = FixedContactDiagnostic(options)
        node.run()
    except (Exception, KeyboardInterrupt) as exc:
        print(f'FIXED_CONTACT_FAILED: {exc}', file=sys.stderr)
        result = 1
    finally:
        if node is not None:
            try:
                node.cleanup()
            except Exception as exc:
                print(f'FIXED_CONTACT_CLEANUP_FAILED: {exc}', file=sys.stderr)
                result = 1
            node.destroy_node()
        rclpy.shutdown()
    return result


if __name__ == '__main__':
    raise SystemExit(main())
