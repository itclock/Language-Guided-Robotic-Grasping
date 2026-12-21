#!/usr/bin/env python3

'''MoveIt 位姿规划诊断工具（只规划、不执行）。

它先读取 CommandedState 作为明确起点，再调用 /robot_plan_motion。适合验证 IK、
碰撞模型和规划参数；无论规划成功与否都不会向 Unity 发送运动命令。
'''

import argparse
import math
import sys
import time

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped

from robot_control_interfaces.srv import (
    GetCommandedState,
    PlanMotion,
)


STATE_SERVICE = '/robot_get_commanded_state'
PLAN_SERVICE = '/robot_plan_motion'


def rpy_to_quaternion(roll: float, pitch: float, yaw: float):
    """
    Convert roll-pitch-yaw (rad) to quaternion (x, y, z, w).

    Rotation convention:
        roll  -> X
        pitch -> Y
        yaw   -> Z
    """

    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)

    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    return x, y, z, w


def normalize_quaternion(x: float, y: float, z: float, w: float):
    norm = math.sqrt(
        x * x +
        y * y +
        z * z +
        w * w
    )

    if norm < 1e-12:
        raise ValueError(
            'Quaternion norm is zero.'
        )

    return (
        x / norm,
        y / norm,
        z / norm,
        w / norm,
    )


def wait_for_service(
    node: Node,
    client,
    service_name: str,
    timeout_sec: float,
) -> bool:
    """
    Wait for a ROS 2 service with periodic progress output.

    Returns:
        True  - service discovered
        False - timeout
    """

    print(
        f'[WAIT] waiting for {service_name} '
        f'(timeout={timeout_sec:.1f}s) ...',
        flush=True,
    )

    start_time = time.monotonic()

    while rclpy.ok():

        if client.wait_for_service(timeout_sec=1.0):
            elapsed = time.monotonic() - start_time

            print(
                f'[ OK ] {service_name} available '
                f'after {elapsed:.2f}s',
                flush=True,
            )

            return True

        elapsed = time.monotonic() - start_time

        if elapsed >= timeout_sec:
            print(
                f'[FAIL] {service_name} unavailable '
                f'after {elapsed:.2f}s',
                flush=True,
            )

            return False

        print(
            f'       still waiting for {service_name} '
            f'({elapsed:.1f}s)',
            flush=True,
        )

    return False


def call_service(
    node: Node,
    client,
    request,
    service_name: str,
    timeout_sec: float,
):
    """
    Send a ROS 2 service request and wait for response.
    """

    print(
        f'[CALL] {service_name}',
        flush=True,
    )

    future = client.call_async(request)

    rclpy.spin_until_future_complete(
        node,
        future,
        timeout_sec=timeout_sec,
    )

    if not future.done():
        raise RuntimeError(
            f'{service_name} call timed out '
            f'after {timeout_sec:.1f}s'
        )

    exception = future.exception()

    if exception is not None:
        raise RuntimeError(
            f'{service_name} call failed: '
            f'{exception}'
        )

    response = future.result()

    if response is None:
        raise RuntimeError(
            f'{service_name} returned no response'
        )

    return response


def print_commanded_state(response):
    print()
    print('========== CommandedState ==========')
    print(f'valid   : {response.valid}')
    print(f'source  : {response.source}')
    print(f'message : {response.message}')

    print('joints:')

    for name, position in zip(
        response.joint_names,
        response.positions,
    ):
        print(
            f'  {name:24s} '
            f'{position: .6f} rad'
        )

    print('====================================')
    print()


def print_trajectory(trajectory):
    print()
    print('========== Planned Trajectory ==========')

    if not trajectory.joint_names:
        print('No joint names in trajectory.')
        print('========================================')
        return

    print('joint_names:')

    for i, name in enumerate(
        trajectory.joint_names
    ):
        print(f'  [{i}] {name}')

    print()
    print(
        f'number of points: '
        f'{len(trajectory.points)}'
    )
    print()

    for index, point in enumerate(
        trajectory.points
    ):
        t = (
            float(point.time_from_start.sec)
            +
            float(point.time_from_start.nanosec)
            * 1e-9
        )

        print(
            f'Point {index:04d}  '
            f't={t:.6f} s'
        )

        if point.positions:
            positions = ', '.join(
                f'{value:.6f}'
                for value in point.positions
            )

            print(
                f'  positions     = '
                f'[{positions}]'
            )

        if point.velocities:
            velocities = ', '.join(
                f'{value:.6f}'
                for value in point.velocities
            )

            print(
                f'  velocities    = '
                f'[{velocities}]'
            )

        if point.accelerations:
            accelerations = ', '.join(
                f'{value:.6f}'
                for value in point.accelerations
            )

            print(
                f'  accelerations = '
                f'[{accelerations}]'
            )

    print('========================================')
    print()


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            'Plan a Cartesian pose using the '
            'configured CommandedState as '
            'the explicit MoveIt start state.'
        )
    )

    parser.add_argument(
        '--frame',
        type=str,
        default='base_link',
        help='Target pose reference frame.',
    )

    parser.add_argument(
        '--x',
        type=float,
        required=True,
        help='Target X position in metres.',
    )

    parser.add_argument(
        '--y',
        type=float,
        required=True,
        help='Target Y position in metres.',
    )

    parser.add_argument(
        '--z',
        type=float,
        required=True,
        help='Target Z position in metres.',
    )

    orientation_group = (
        parser.add_mutually_exclusive_group(
            required=True
        )
    )

    orientation_group.add_argument(
        '--rpy',
        type=float,
        nargs=3,
        metavar=('ROLL', 'PITCH', 'YAW'),
        help='Target RPY orientation in radians.',
    )

    orientation_group.add_argument(
        '--quat',
        type=float,
        nargs=4,
        metavar=('X', 'Y', 'Z', 'W'),
        help='Target quaternion.',
    )

    parser.add_argument(
        '--planning-time',
        type=float,
        default=5.0,
        help='MoveIt planning time in seconds.',
    )

    parser.add_argument(
        '--velocity-scaling',
        type=float,
        default=0.15,
        help='Velocity scaling factor (0, 1].',
    )

    parser.add_argument(
        '--acceleration-scaling',
        type=float,
        default=0.15,
        help='Acceleration scaling factor (0, 1].',
    )

    parser.add_argument(
        '--state-service-timeout',
        type=float,
        default=15.0,
        help=(
            'Timeout waiting for '
            '/robot_get_commanded_state.'
        ),
    )

    parser.add_argument(
        '--planner-service-timeout',
        type=float,
        default=60.0,
        help=(
            'Timeout waiting for '
            '/robot_plan_motion.'
        ),
    )

    parser.add_argument(
        '--call-timeout',
        type=float,
        default=60.0,
        help='Timeout for service responses.',
    )

    return parser.parse_args()


def validate_arguments(args):
    if args.planning_time <= 0.0:
        raise ValueError(
            '--planning-time must be > 0'
        )

    if not (
        0.0 < args.velocity_scaling <= 1.0
    ):
        raise ValueError(
            '--velocity-scaling must be in '
            '(0, 1]'
        )

    if not (
        0.0 < args.acceleration_scaling <= 1.0
    ):
        raise ValueError(
            '--acceleration-scaling must be in '
            '(0, 1]'
        )

    if args.state_service_timeout <= 0.0:
        raise ValueError(
            '--state-service-timeout must be > 0'
        )

    if args.planner_service_timeout <= 0.0:
        raise ValueError(
            '--planner-service-timeout must be > 0'
        )

    if args.call_timeout <= 0.0:
        raise ValueError(
            '--call-timeout must be > 0'
        )


def main(args=None):
    cli_args = parse_arguments()

    try:
        validate_arguments(cli_args)

    except ValueError as exc:
        print(
            f'Argument error: {exc}',
            file=sys.stderr,
        )
        return 2

    rclpy.init(args=args)

    node = rclpy.create_node(
        'plan_pose_cli'
    )

    try:
        print()
        print('========================================')
        print(' RobotPlatform Plan-Only CLI')
        print('========================================')
        print(
            f'target frame : {cli_args.frame}'
        )
        print(
            'target xyz   : '
            f'[{cli_args.x:.6f}, '
            f'{cli_args.y:.6f}, '
            f'{cli_args.z:.6f}]'
        )

        #
        # -------------------------------------------------
        # Create service clients
        # -------------------------------------------------
        #

        state_client = node.create_client(
            GetCommandedState,
            STATE_SERVICE,
        )

        plan_client = node.create_client(
            PlanMotion,
            PLAN_SERVICE,
        )

        #
        # -------------------------------------------------
        # Wait for CommandedState service
        # -------------------------------------------------
        #

        state_available = wait_for_service(
            node=node,
            client=state_client,
            service_name=STATE_SERVICE,
            timeout_sec=(
                cli_args.state_service_timeout
            ),
        )

        if not state_available:
            raise RuntimeError(
                f'{STATE_SERVICE} unavailable'
            )

        #
        # -------------------------------------------------
        # Wait for planning backend
        # -------------------------------------------------
        #

        plan_available = wait_for_service(
            node=node,
            client=plan_client,
            service_name=PLAN_SERVICE,
            timeout_sec=(
                cli_args.planner_service_timeout
            ),
        )

        if not plan_available:
            raise RuntimeError(
                f'{PLAN_SERVICE} unavailable'
            )

        #
        # -------------------------------------------------
        # Get explicit open-loop commanded start state
        # -------------------------------------------------
        #

        state_request = (
            GetCommandedState.Request()
        )

        state_response = call_service(
            node=node,
            client=state_client,
            request=state_request,
            service_name=STATE_SERVICE,
            timeout_sec=cli_args.call_timeout,
        )

        print_commanded_state(
            state_response
        )

        if not state_response.valid:
            raise RuntimeError(
                'CommandedState is invalid: '
                f'{state_response.message}'
            )

        if not state_response.joint_names:
            raise RuntimeError(
                'CommandedState joint_names is empty'
            )

        if not state_response.positions:
            raise RuntimeError(
                'CommandedState positions is empty'
            )

        if (
            len(state_response.joint_names)
            !=
            len(state_response.positions)
        ):
            raise RuntimeError(
                'CommandedState joint_names / '
                'positions length mismatch'
            )

        #
        # -------------------------------------------------
        # Build target PoseStamped
        # -------------------------------------------------
        #

        target_pose = PoseStamped()

        target_pose.header.frame_id = (
            cli_args.frame
        )

        target_pose.header.stamp = (
            node.get_clock().now().to_msg()
        )

        target_pose.pose.position.x = (
            cli_args.x
        )

        target_pose.pose.position.y = (
            cli_args.y
        )

        target_pose.pose.position.z = (
            cli_args.z
        )

        if cli_args.rpy is not None:
            roll, pitch, yaw = cli_args.rpy

            qx, qy, qz, qw = (
                rpy_to_quaternion(
                    roll,
                    pitch,
                    yaw,
                )
            )

            print(
                'orientation  : '
                f'RPY [{roll:.6f}, '
                f'{pitch:.6f}, '
                f'{yaw:.6f}] rad'
            )

        else:
            qx, qy, qz, qw = (
                normalize_quaternion(
                    *cli_args.quat
                )
            )

            print(
                'orientation  : '
                'Quaternion '
                f'[{qx:.6f}, '
                f'{qy:.6f}, '
                f'{qz:.6f}, '
                f'{qw:.6f}]'
            )

        target_pose.pose.orientation.x = qx
        target_pose.pose.orientation.y = qy
        target_pose.pose.orientation.z = qz
        target_pose.pose.orientation.w = qw

        #
        # -------------------------------------------------
        # Build PlanMotion request
        # -------------------------------------------------
        #

        plan_request = PlanMotion.Request()

        plan_request.target_pose = target_pose
        plan_request.use_joint_target = False

        plan_request.start_joint_names = list(
            state_response.joint_names
        )

        plan_request.start_joint_positions = list(
            state_response.positions
        )

        plan_request.planning_time = (
            cli_args.planning_time
        )

        plan_request.velocity_scaling = (
            cli_args.velocity_scaling
        )

        plan_request.acceleration_scaling = (
            cli_args.acceleration_scaling
        )

        print()
        print('========== Planning Request ==========')
        print(
            f'planning_time        : '
            f'{plan_request.planning_time}'
        )
        print(
            f'velocity_scaling      : '
            f'{plan_request.velocity_scaling}'
        )
        print(
            f'acceleration_scaling  : '
            f'{plan_request.acceleration_scaling}'
        )
        print('======================================')
        print()

        #
        # -------------------------------------------------
        # Call MoveIt planning backend
        # -------------------------------------------------
        #

        plan_response = call_service(
            node=node,
            client=plan_client,
            request=plan_request,
            service_name=PLAN_SERVICE,
            timeout_sec=(
                cli_args.call_timeout
                +
                cli_args.planning_time
            ),
        )

        #
        # -------------------------------------------------
        # Print result
        # -------------------------------------------------
        #

        print()
        print('========== Planning Result ==========')
        print(
            f'success           : '
            f'{plan_response.success}'
        )
        print(
            f'moveit_error_code : '
            f'{plan_response.moveit_error_code}'
        )
        print(
            f'planning_time     : '
            f'{plan_response.planning_time:.6f}'
        )
        print(
            f'message           : '
            f'{plan_response.message}'
        )
        print('=====================================')

        if not plan_response.success:
            print()
            print(
                '[FAIL] MoveIt planning failed.',
                file=sys.stderr,
            )

            return 1

        print_trajectory(
            plan_response.trajectory
        )

        print(
            '[ OK ] Plan-only completed. '
            'No TCP motion command was sent.'
        )

        return 0

    except KeyboardInterrupt:
        print()
        print(
            '[STOP] interrupted by user.',
            file=sys.stderr,
        )

        return 130

    except Exception as exc:
        print()
        print(
            f'[ERROR] {exc}',
            file=sys.stderr,
        )

        return 1

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
