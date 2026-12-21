'''Command-line client for the read-only VLG prepared-plan preflight action.'''

import argparse
import sys

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from robot_control_interfaces.action import PreflightPreparedGrasp


def _wait(node: Node, future, timeout: float):
    rclpy.spin_until_future_complete(node, future, timeout_sec=float(timeout))
    if not future.done():
        raise TimeoutError('ROS action operation timed out')
    return future.result()


def main(args=None):
    parser = argparse.ArgumentParser(
        description=(
            'Revalidate one VLG plan and replay its anonymous environment cloud. '
            'This command cannot execute robot or gripper motion.'
        )
    )
    parser.add_argument('--plan-id', required=True)
    parser.add_argument('--timeout', type=float, default=30.0)
    parsed = parser.parse_args(args=args)

    rclpy.init()
    node = Node('robot_grasp_preflight_cli')
    client = ActionClient(
        node,
        PreflightPreparedGrasp,
        '/robot_preflight_prepared_grasp',
    )
    try:
        print('RobotPlatform VLG prepared-plan preflight (READ ONLY / NO MOTION)')
        print(f'plan_id: {parsed.plan_id}')
        if not client.wait_for_server(timeout_sec=15.0):
            raise TimeoutError('/robot_preflight_prepared_grasp is unavailable')
        goal = PreflightPreparedGrasp.Goal()
        goal.plan_id = parsed.plan_id

        def feedback_callback(message):
            feedback = message.feedback
            print(f'[preflight] {feedback.stage:<28} {feedback.progress * 100:5.1f}%')

        handle = _wait(
            node,
            client.send_goal_async(goal, feedback_callback=feedback_callback),
            15.0,
        )
        if handle is None or not handle.accepted:
            raise RuntimeError('Preflight action goal was rejected')
        wrapped = _wait(node, handle.get_result_async(), parsed.timeout)
        result = wrapped.result

        print(f'backend             : {result.perception_backend or "(unknown)"}')
        print(
            'plan lease         : '
            f'fresh={result.plan_fresh}, age={result.plan_age_sec:.3f}s, '
            f'ttl={result.plan_ttl_sec:.3f}s'
        )
        print(
            'scene lease        : '
            f'valid={result.scene_lease_valid}, '
            f'reason={result.scene_lease_reason or "(none)"}, '
            f'age={result.scene_lease_age_sec:.3f}s, '
            f'remaining={result.scene_lease_remaining_ttl_sec:.3f}s'
        )
        print(f'scene lease id     : {result.scene_lease_id or "(none)"}')
        print(
            'scene lease receipt: '
            f'{result.scene_lease_receipt_sha256 or "(none)"}'
        )
        print(
            'scene coverage     : '
            f'unchanged={result.scene_unchanged}, '
            f'change_tracking={result.full_scene_change_tracking_ok}, '
            f'full_occupancy={result.full_scene_occupancy_coverage_ok}'
        )
        print(f'occupancy snapshot : {result.scene_occupancy_snapshot_id or "(none)"}')
        print(
            'occupancy content  : '
            f'{result.scene_occupancy_occupied_voxel_count}/'
            f'{result.scene_occupancy_total_voxel_count} occupied, '
            f'declared_volume_complete='
            f'{result.scene_occupancy_declared_volume_complete}'
        )
        print(
            'occupancy receipt  : '
            f'{result.original_scene_occupancy_receipt_sha256 or "(none)"} -> '
            f'{result.replay_scene_occupancy_receipt_sha256 or "(none)"}'
        )
        print(
            'occupancy data hash: '
            f'{result.original_scene_occupancy_data_sha256 or "(none)"} -> '
            f'{result.replay_scene_occupancy_data_sha256 or "(none)"}'
        )
        print(
            'target exclusion    : '
            f'verified={result.predicted_target_exclusion_verified}, '
            f'id={result.predicted_target_exclusion_id or "(none)"}, '
            f'excluded={result.predicted_target_excluded_voxel_count}, '
            f'retained={result.predicted_target_retained_voxel_count}, '
            f'full_object={result.full_object_exclusion_coverage_ok}'
        )
        print(
            'planning occupancy  : '
            f'verified={result.planning_occupancy_replay_verified}, '
            f'receipt={result.original_planning_occupancy_receipt_sha256 or "(none)"} -> '
            f'{result.replay_planning_occupancy_receipt_sha256 or "(none)"}'
        )
        print(
            'planning OctoMap    : '
            f'{result.original_planning_occupancy_octomap_sha256 or "(none)"} -> '
            f'{result.replay_planning_occupancy_octomap_sha256 or "(none)"}'
        )
        print(
            'trajectory sweep    : '
            f'verified={result.frozen_trajectory_sweep_verified}, '
            f'samples={result.frozen_trajectory_sweep_sample_count}, '
            f'sha256={result.frozen_trajectory_sweep_sha256 or "(none)"}'
        )
        print(
            'live read-only checks: '
            f'frame={result.sensor_frame_valid}, robot={result.robot_ready}, '
            f'start_state={result.robot_start_state_valid}, '
            f'tool_contract={result.tool_contract_valid}, '
            f'max_joint_error={result.max_start_joint_error_rad:.6f}rad'
        )
        print(f'environment id      : {result.environment_id or "(none)"}')
        print(f'original receipt    : {result.original_receipt_sha256 or "(none)"}')
        print(f'replay receipt      : {result.replay_receipt_sha256 or "(none)"}')
        print(
            'filtered content   : '
            f'{result.original_filtered_content_sha256 or "(none)"} -> '
            f'{result.replay_filtered_content_sha256 or "(none)"}'
        )
        print(
            'MoveIt OctoMap     : '
            f'{result.original_octomap_sha256 or "(none)"} -> '
            f'{result.replay_octomap_sha256 or "(none)"}'
        )
        print(
            'verification       : '
            f'original_receipt={result.environment_receipt_verified}, '
            f'replay={result.environment_replay_verified}, '
            f'occupancy_snapshot={result.scene_occupancy_snapshot_verified}, '
            f'occupancy_replay={result.scene_occupancy_replay_verified}'
        )
        print(
            'execution coverage  : '
            f'{result.execution_scene_coverage_ok} '
            '(must remain false in v1.11)'
        )
        print(
            'execution gates    : '
            f'scene_collision_sync_ok={result.scene_collision_sync_ok}, '
            f'tool0_calibration_ok={result.tool0_calibration_ok}, '
            f'execution_ready={result.execution_ready}'
        )
        if not result.success:
            raise RuntimeError(
                f'Preflight failed at {result.failed_stage}: {result.message}'
            )
        print(f'PASS: {result.message}')
        return 0
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
