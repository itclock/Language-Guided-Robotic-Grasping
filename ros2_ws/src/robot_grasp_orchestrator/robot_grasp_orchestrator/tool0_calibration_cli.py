'''CLI for the observation-only runtime tool0 calibration session.'''

import argparse

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from robot_control_interfaces.action import InspectTool0Calibration


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            'Record one stationary Unity tool0 sample and compare it with MoveIt FK. '
            'This command never moves the arm or gripper.'
        )
    )
    parser.add_argument('--reset', action='store_true', help='start a new in-memory session')
    parser.add_argument(
        '--finalize', action='store_true',
        help='require all multi-pose coverage gates and finalize the runtime calibration',
    )
    args = parser.parse_args(arguments)

    rclpy.init()
    node = Node('robot_tool0_calibration_cli')
    client = ActionClient(
        node, InspectTool0Calibration, '/robot_inspect_tool0_calibration'
    )
    try:
        print('RobotPlatform tool0 runtime calibration (READ ONLY / NO MOTION)')
        if not client.wait_for_server(timeout_sec=10.0):
            raise TimeoutError('/robot_inspect_tool0_calibration is unavailable')
        goal = InspectTool0Calibration.Goal()
        goal.reset_session = bool(args.reset)
        goal.finalize_session = bool(args.finalize)

        def feedback(message):
            value = message.feedback
            print(f'[tool0] {value.stage:<28} {value.progress * 100:5.1f}%')

        future = client.send_goal_async(goal, feedback_callback=feedback)
        rclpy.spin_until_future_complete(node, future)
        handle = future.result()
        if handle is None or not handle.accepted:
            raise RuntimeError('tool0 calibration goal was rejected')
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(node, result_future)
        result = result_future.result().result
        print(f'success={result.success} stage={result.failed_stage or "-"}')
        print(f'message={result.message}')
        print(
            f'session={result.session_id} sample={result.sample_id} '
            f'accepted={result.sample_accepted} count={result.sample_count}/'
            f'{result.required_sample_count}'
        )
        print(
            f'position_error={result.position_error_m:.6f} m '
            f'orientation_error={result.orientation_error_deg:.6f} deg '
            f'fk_match={result.fk_match}'
        )
        spans = ', '.join(
            f'{name}={span:.6f}'
            for name, span in zip(
                result.coverage_joint_names, result.coverage_joint_spans_rad
            )
        )
        print(f'coverage: {spans or "(none)"}; ok={result.coverage_ok}')
        print(
            f'tool0_calibration_ok={result.tool0_calibration_ok} '
            f'motion_commands_sent={result.motion_commands_sent}'
        )
        if result.runtime_calibration_id:
            print(f'runtime_calibration_id={result.runtime_calibration_id}')
        return 0 if result.success else 2
    except (RuntimeError, TimeoutError) as exc:
        print(f'error: {exc}')
        return 2
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
