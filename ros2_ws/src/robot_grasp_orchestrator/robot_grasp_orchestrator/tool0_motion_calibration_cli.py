'''Controlled Unity-simulation motion for runtime tool0 calibration.

This command is deliberately separate from VLG Prepare/Execute.  It moves only
the three wrist joints through a small, fixed profile, compares Unity tool0 with
MoveIt FK after every settled pose, and returns to the measured start.  The
default mode plans and collision-checks without moving.  Motion requires both
``--execute`` and ``--confirm-unity-simulation``.

The tool never calls perception, object, evaluation, attachment, or gripper
commands.  It does not enable VLG execution; it can only satisfy the independent
runtime tool0 calibration gate for the current Unity and ROS processes.
'''

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from typing import Sequence

import rclpy
from moveit_msgs.srv import GetStateValidity
from rclpy.action import ActionClient
from rclpy.node import Node

from robot_control_interfaces.action import ExecuteTrajectory, InspectTool0Calibration
from robot_control_interfaces.srv import (
    InvalidateCommandedState,
    PlanMotion,
    RobotPlatformCall,
    SetCommandedState,
)

from .tool0_motion_profile import (
    CANONICAL_JOINT_NAMES,
    ENDPOINT_TOLERANCE_RAD,
    build_calibration_targets,
    canonical_positions,
    validate_trajectory_envelope,
)
from .trajectory_sweep import build_trajectory_sweep
from .wsg_tool_geometry import validate_stationary_status
from robot_control_server.wsg_jaw_state import decode_jaw_status
from robot_control_server.wsg_joint_state import planning_joint_state


SIMULATION_ROBOT_TYPE = 'UR3_Unity'
# The calibration gate must match the Unity execution-scene runtime.  Protocol
# 1.0 adds the sticky scene monitor/interlock used by controlled VLG execution;
# accepting the older 0.9 runtime here would calibrate against a process that
# cannot enforce the v1.14 execution contract.
SIMULATION_PROTOCOL = '1.0'
CALIBRATION_ACTION = '/robot_inspect_tool0_calibration'
EXECUTION_ACTION = '/robot_execute_trajectory'
STATE_VALIDITY_SERVICE = '/check_state_validity'
PLANNER_SERVICE = '/robot_plan_motion'
FINISH_TOLERANCE_RAD = 0.01
STATIONARY_TOLERANCE_RAD = 1.0e-4


def _maximum_named_error(
    expected: Sequence[float], actual: Sequence[float]
) -> float:
    if len(expected) != len(actual) or not expected:
        raise ValueError('joint vectors must have equal non-zero length')
    return max(abs(float(left) - float(right)) for left, right in zip(expected, actual))


class Tool0MotionCalibration(Node):
    def __init__(self, options, node_name='robot_tool0_motion_calibration_cli') -> None:
        super().__init__(node_name)
        self.options = options
        self._calibration_jaws = None
        self.bridge = self.create_client(RobotPlatformCall, '/robotplatform/call')
        self.planner = self.create_client(PlanMotion, PLANNER_SERVICE)
        self.state_validity = self.create_client(
            GetStateValidity, STATE_VALIDITY_SERVICE
        )
        self.set_commanded = self.create_client(
            SetCommandedState, '/robot_set_commanded_state'
        )
        self.invalidate_commanded = self.create_client(
            InvalidateCommandedState, '/robot_invalidate_commanded_state'
        )
        # ``Node.executor`` is an rclpy-owned property.  Keep the action client
        # under an unambiguous name so node construction cannot replace or
        # invoke the ROS executor setter.
        self.trajectory_executor = ActionClient(
            self, ExecuteTrajectory, EXECUTION_ACTION
        )
        self.inspector = ActionClient(
            self, InspectTool0Calibration, CALIBRATION_ACTION
        )

    def _wait_future(self, future, timeout_sec: float, label: str):
        rclpy.spin_until_future_complete(self, future, timeout_sec=float(timeout_sec))
        if not future.done() or future.result() is None:
            raise TimeoutError(f'{label} timed out')
        return future.result()

    def _call_service(self, client, request, label: str, timeout_sec: float = 15.0):
        if not client.wait_for_service(timeout_sec=float(timeout_sec)):
            raise TimeoutError(f'{label} is unavailable')
        return self._wait_future(client.call_async(request), timeout_sec, label)

    def _robot_call(self, service: str, payload: dict, timeout_sec: float = 8.0) -> dict:
        request = RobotPlatformCall.Request()
        request.service = service
        request.payload_json = json.dumps(
            payload, separators=(',', ':'), ensure_ascii=False, allow_nan=False
        )
        request.timeout_sec = float(timeout_sec)
        response = self._call_service(
            self.bridge, request, '/robotplatform/call', timeout_sec + 2.0
        )
        if not response.success:
            raise RuntimeError(f'{service}: {response.error}')
        decoded = json.loads(response.payload_json or '{}')
        if not isinstance(decoded, dict):
            raise RuntimeError(f'{service} returned a non-object payload')
        return decoded

    @staticmethod
    def _require_robot_ready(status: dict) -> None:
        if status.get('ready') is not True:
            raise RuntimeError('Unity robot is not ready')
        if status.get('error') is True:
            raise RuntimeError(
                f"Unity robot error {status.get('error_code', '')}: "
                f"{status.get('error_message', '')}"
            )
        if status.get('moving') is True:
            raise RuntimeError('Unity robot is moving')

    @staticmethod
    def _validate_simulation_contract(info: dict) -> None:
        required = {
            'protocol_version': SIMULATION_PROTOCOL,
            'robot_type': SIMULATION_ROBOT_TYPE,
            'command_unit': 'rad',
            'tool0_runtime_observation_available': True,
            'tool0_runtime_observation_service': 'calibration/sample_tool0',
            'tool0_runtime_geometry_source': 'unity_articulation_runtime_transforms',
        }
        mismatches = [
            f'{key}={info.get(key)!r}'
            for key, expected in required.items()
            if info.get(key) != expected
        ]
        if mismatches:
            raise RuntimeError(
                'tool0 motion is restricted to the expected Unity simulation: '
                + ', '.join(mismatches)
            )

    def _joint_state(self) -> tuple[float, ...]:
        state = self._robot_call('robot/get_joint_state', {})
        return canonical_positions(
            state.get('joint_names', ()), state.get('position_rad', ())
        )

    def _wait_stationary(self, timeout_sec: float = 8.0) -> tuple[float, ...]:
        deadline = time.monotonic() + timeout_sec
        previous = None
        stable_pairs = 0
        while time.monotonic() < deadline:
            status = self._robot_call('robot/get_status', {})
            # A wait must actually wait through the bounded settling interval
            # after stop. Readiness/fault failures still reject immediately.
            if status.get('ready') is not True or status.get('error') is True:
                self._require_robot_ready(status)
            if status.get('moving') is True:
                previous = None
                stable_pairs = 0
                time.sleep(0.15)
                continue
            current = self._joint_state()
            if previous is not None and _maximum_named_error(previous, current) <= (
                STATIONARY_TOLERANCE_RAD
            ):
                stable_pairs += 1
                if stable_pairs >= 2:
                    return current
            else:
                stable_pairs = 0
            previous = current
            time.sleep(0.15)
        raise TimeoutError('Unity joints did not settle within the calibration timeout')

    def _require_gripper_safe(self) -> None:
        status = self._robot_call('gripper/get_status', {})
        validate_stationary_status(status)
        if status.get('attached') is True:
            raise RuntimeError('gripper is attached; calibration motion is forbidden')
        if status.get('moving') is True:
            raise RuntimeError('gripper is moving; calibration motion is forbidden')
        reading = decode_jaw_status(status)
        self._calibration_jaws = (reading.left_m, reading.right_m)

    def _set_commanded_state(self, positions: Sequence[float], source: str) -> None:
        request = SetCommandedState.Request()
        request.joint_names = list(CANONICAL_JOINT_NAMES)
        request.positions = [float(value) for value in positions]
        request.source = source
        response = self._call_service(
            self.set_commanded, request, '/robot_set_commanded_state'
        )
        if not response.success:
            raise RuntimeError(response.message)

    def _invalidate_commanded_state(self, reason: str) -> None:
        try:
            request = InvalidateCommandedState.Request()
            request.source = reason
            self._call_service(
                self.invalidate_commanded,
                request,
                '/robot_invalidate_commanded_state',
                5.0,
            )
        except Exception as exc:
            self.get_logger().error(f'Failed to invalidate CommandedState: {exc}')

    def _check_state(self, positions: Sequence[float], label: str) -> None:
        if self._calibration_jaws is None:
            raise RuntimeError('Calibration requires both real stationary WSG jaw readings')
        state = planning_joint_state(CANONICAL_JOINT_NAMES, positions,
            left_m=self._calibration_jaws[0],right_m=self._calibration_jaws[1])
        request = GetStateValidity.Request()
        request.group_name = ''
        request.robot_state.is_diff = False
        request.robot_state.joint_state.header.stamp = self.get_clock().now().to_msg()
        request.robot_state.joint_state.name = list(state['joint_names'])
        request.robot_state.joint_state.position = list(state['positions'])
        response = self._call_service(
            self.state_validity,
            request,
            STATE_VALIDITY_SERVICE,
            self.options.state_validity_timeout,
        )
        if not response.valid:
            contacts = [
                f'{contact.contact_body_1}<->{contact.contact_body_2}'
                for contact in response.contacts[:3]
            ]
            detail = ', '.join(contacts) if contacts else 'collision or bounds violation'
            raise RuntimeError(f'{label} is invalid: {detail}')

    def _plan(self, start: Sequence[float], target: Sequence[float]):
        request = PlanMotion.Request()
        request.use_joint_target = True
        request.target_joint_names = list(CANONICAL_JOINT_NAMES)
        request.target_joint_positions = [float(value) for value in target]
        request.start_joint_names = list(CANONICAL_JOINT_NAMES)
        request.start_joint_positions = [float(value) for value in start]
        request.planning_time = self.options.planning_time
        request.velocity_scaling = self.options.velocity_scaling
        request.acceleration_scaling = self.options.acceleration_scaling
        request.planning_mode = PlanMotion.Request.PLANNING_MODE_OMPL
        request.cartesian_eef_step = 0.005
        request.cartesian_jump_threshold = 0.0
        request.cartesian_min_fraction = 0.98
        request.cartesian_avoid_collisions = True
        response = self._call_service(
            self.planner,
            request,
            PLANNER_SERVICE,
            self.options.planning_time + 10.0,
        )
        if not response.success or not response.trajectory.points:
            raise RuntimeError(
                response.message or 'MoveIt returned an empty calibration trajectory'
            )
        return response.trajectory

    def _validate_trajectory(
        self,
        trajectory,
        baseline: Sequence[float],
        start: Sequence[float],
        target: Sequence[float],
        label: str,
    ):
        maximum = validate_trajectory_envelope(
            trajectory,
            baseline,
            target,
            delta_rad=self.options.delta_rad,
        )
        sweep = build_trajectory_sweep(
            CANONICAL_JOINT_NAMES,
            start,
            (trajectory,),
            maximum_joint_step_rad=self.options.sweep_step_rad,
            maximum_samples=512,
        )
        for index, state in enumerate(sweep.states):
            self._check_state(state, f'{label} sweep state {index}/{sweep.sample_count - 1}')
        return maximum, sweep

    @staticmethod
    def _trajectory_duration(trajectory) -> float:
        stamp = trajectory.points[-1].time_from_start
        return float(stamp.sec) + float(stamp.nanosec) * 1.0e-9

    def _execute_trajectory(self, trajectory, label: str):
        if not self.trajectory_executor.wait_for_server(timeout_sec=10.0):
            raise TimeoutError(f'{EXECUTION_ACTION} is unavailable')
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory
        handle = self._wait_future(
            self.trajectory_executor.send_goal_async(goal),
            10.0,
            f'{label} goal acceptance',
        )
        if not handle.accepted:
            raise RuntimeError(f'{label} trajectory was rejected')
        duration = self._trajectory_duration(trajectory)
        wrapped = self._wait_future(
            handle.get_result_async(),
            max(self.options.execution_timeout, duration + 15.0),
            f'{label} execution',
        )
        result = wrapped.result
        if not result.success or not result.commanded_state_safe_to_reuse:
            raise RuntimeError(result.message or f'{label} execution failed')
        return result

    def _inspect_tool0(self, *, reset: bool, finalize: bool):
        if not self.inspector.wait_for_server(timeout_sec=10.0):
            raise TimeoutError(f'{CALIBRATION_ACTION} is unavailable')
        goal = InspectTool0Calibration.Goal()
        goal.reset_session = reset
        goal.finalize_session = finalize
        handle = self._wait_future(
            self.inspector.send_goal_async(goal), 10.0, 'tool0 sample acceptance'
        )
        if not handle.accepted:
            raise RuntimeError('tool0 sample was rejected')
        wrapped = self._wait_future(
            handle.get_result_async(), 15.0, 'tool0 sample result'
        )
        result = wrapped.result
        if not result.success:
            raise RuntimeError(
                f'tool0 sample failed at {result.failed_stage}: {result.message}'
            )
        if not result.sample_accepted or not result.fk_match:
            raise RuntimeError('tool0 sample was duplicate or failed the FK gate')
        if result.motion_commands_sent != 0:
            raise RuntimeError('tool0 inspection action unexpectedly reported motion')
        if finalize and (
            not result.coverage_ok
            or not result.tool0_calibration_ok
            or not result.runtime_calibration_id
        ):
            raise RuntimeError('tool0 finalization did not satisfy every gate')
        print(
            f'[sample] count={result.sample_count}/{result.required_sample_count} '
            f'position_error={result.position_error_m:.9f}m '
            f'orientation_error={result.orientation_error_deg:.9f}deg '
            f'coverage={list(result.coverage_joint_spans_rad)} '
            f'finalized={result.tool0_calibration_ok}'
        )
        return result

    def _plan_validate_execute(
        self,
        label: str,
        baseline: Sequence[float],
        expected_start: Sequence[float],
        target: Sequence[float],
        *,
        execute: bool,
    ) -> tuple[float, ...]:
        start = self._wait_stationary() if execute else tuple(expected_start)
        start_error = _maximum_named_error(expected_start, start)
        if start_error > FINISH_TOLERANCE_RAD:
            raise RuntimeError(
                f'{label} start changed by {start_error:.6f} rad from the expected pose'
            )
        if execute:
            self._set_commanded_state(start, f'tool0_calibration_{label}_start')
        self._check_state(target, f'{label} target')
        trajectory = self._plan(start, target)
        maximum, sweep = self._validate_trajectory(
            trajectory, baseline, start, target, label
        )
        print(
            f'[plan] {label}: points={len(trajectory.points)} '
            f'duration={self._trajectory_duration(trajectory):.3f}s '
            f'envelope={maximum:.6f}rad sweep={sweep.sample_count} '
            f'sha256={sweep.sha256}'
        )
        if not execute:
            return tuple(target)
        self._require_robot_ready(self._robot_call('robot/get_status', {}))
        self._require_gripper_safe()
        result = self._execute_trajectory(trajectory, label)
        settled = self._wait_stationary()
        endpoint_error = _maximum_named_error(target, settled)
        if endpoint_error > FINISH_TOLERANCE_RAD:
            raise RuntimeError(
                f'{label} endpoint error {endpoint_error:.6f} exceeds '
                f'{FINISH_TOLERANCE_RAD:.6f} rad'
            )
        self._set_commanded_state(settled, f'tool0_calibration_{label}_verified')
        print(
            f'[execute] {label}: command_id={result.final_command_id} '
            f'endpoint_error={endpoint_error:.9f}rad'
        )
        return settled

    def run(self) -> int:
        info = self._robot_call('robot/get_info', {})
        self._validate_simulation_contract(info)
        self._require_robot_ready(self._robot_call('robot/get_status', {}))
        self._require_gripper_safe()
        baseline = self._wait_stationary()
        self._set_commanded_state(baseline, 'tool0_calibration_baseline_sync')
        targets = build_calibration_targets(
            baseline, delta_rad=self.options.delta_rad
        )
        self._check_state(baseline, 'baseline')

        mode = 'AUTHORIZED UNITY MOTION' if self.options.execute else 'PLAN ONLY'
        print(f'RobotPlatform tool0 motion calibration ({mode})')
        print(f'baseline={list(baseline)}')
        for target in targets:
            print(f'target {target.label}={list(target.positions)}')
        print('return_target=baseline')

        if not self.options.execute:
            virtual_start = baseline
            for target in targets:
                virtual_start = self._plan_validate_execute(
                    target.label,
                    baseline,
                    virtual_start,
                    target.positions,
                    execute=False,
                )
            self._plan_validate_execute(
                'return_to_baseline',
                baseline,
                virtual_start,
                baseline,
                execute=False,
            )
            print('DRY_RUN_PASS: four trajectories planned and state-checked; no motion sent')
            return 0

        motion_count = 0
        final_calibration = None
        expected_start = baseline
        try:
            self._inspect_tool0(reset=True, finalize=False)
            for index, target in enumerate(targets):
                expected_start = self._plan_validate_execute(
                    target.label,
                    baseline,
                    expected_start,
                    target.positions,
                    execute=True,
                )
                motion_count += 1
                final_calibration = self._inspect_tool0(
                    reset=False,
                    finalize=(index == len(targets) - 1),
                )

            expected_start = self._plan_validate_execute(
                'return_to_baseline',
                baseline,
                expected_start,
                baseline,
                execute=True,
            )
            motion_count += 1
            self._require_robot_ready(self._robot_call('robot/get_status', {}))
            self._require_gripper_safe()
            return_error = _maximum_named_error(baseline, expected_start)
            if return_error > FINISH_TOLERANCE_RAD:
                raise RuntimeError(
                    f'final return error {return_error:.6f} exceeds tolerance'
                )
            print(
                'CALIBRATION_PASS: '
                f'id={final_calibration.runtime_calibration_id} '
                f'motions={motion_count} return_error={return_error:.9f}rad '
                'vlg_execution_remains_disabled=true'
            )
            return 0
        except Exception:
            # A stop is appropriate only after the user-authorized motion phase
            # has begun.  Never attempt an automatic recovery trajectory from an
            # unknown state; invalidate the planning start and report the error.
            if motion_count:
                try:
                    self._robot_call(
                        'robot/stop',
                        {'command_id': int(time.time_ns() & 0x7FFFFFFFFFFFFFFF)},
                        timeout_sec=3.0,
                    )
                except Exception as stop_error:
                    self.get_logger().error(f'Best-effort Unity stop failed: {stop_error}')
                self._invalidate_commanded_state('tool0_calibration_motion_failed')
            raise


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            'Plan or execute a tightly bounded wrist-only tool0 calibration '
            'profile in the Unity UR3 simulation.'
        )
    )
    parser.add_argument(
        '--execute',
        action='store_true',
        help='execute the four checked trajectories; default is plan-only',
    )
    parser.add_argument(
        '--confirm-unity-simulation',
        action='store_true',
        help='required with --execute; confirms this is the Unity UR3 simulation',
    )
    parser.add_argument('--delta-rad', type=float, default=0.06)
    parser.add_argument('--planning-time', type=float, default=5.0)
    parser.add_argument('--velocity-scaling', type=float, default=0.03)
    parser.add_argument('--acceleration-scaling', type=float, default=0.03)
    parser.add_argument('--sweep-step-rad', type=float, default=0.01)
    parser.add_argument('--state-validity-timeout', type=float, default=5.0)
    parser.add_argument('--execution-timeout', type=float, default=45.0)
    options = parser.parse_args(arguments)
    if options.execute != options.confirm_unity_simulation:
        parser.error(
            '--execute and --confirm-unity-simulation must be supplied together'
        )
    if not 0.01 <= options.sweep_step_rad <= 0.02:
        parser.error('--sweep-step-rad must be in [0.01,0.02]')
    if not 0.01 <= options.velocity_scaling <= 0.05:
        parser.error('--velocity-scaling must be in [0.01,0.05]')
    if not 0.01 <= options.acceleration_scaling <= 0.05:
        parser.error('--acceleration-scaling must be in [0.01,0.05]')
    if options.planning_time < 1.0 or options.planning_time > 10.0:
        parser.error('--planning-time must be in [1,10]')

    rclpy.init()
    node = Tool0MotionCalibration(options)
    try:
        return node.run()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
