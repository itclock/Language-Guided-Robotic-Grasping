'''正式抓取流程的人工确认命令行入口。

``crog`` 保持既有 Prepare→人工确认→Execute 链路。``vlg`` 默认仍只规划；只有
执行级场景契约、当前会话 tool0 标定和只读 preflight 全部通过，并且调用者显式
传入 Unity 仿真开关、再在真实交互终端确认 y 时才提交 Execute。CLI 仍在内存中
生成绑定本次 plan/hash 的完整口令，服务端授权条件不变。
'''

import argparse
import math
import sys
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from robot_control_interfaces.action import (
    ExecutePreparedGrasp,
    PreflightPreparedGrasp,
    PrepareGrasp,
)
from .vlg_execution_policy import confirmation_phrase as vlg_confirmation_phrase


def pose_text(pose) -> str:
    p = pose.pose.position
    q = pose.pose.orientation
    return (
        f'xyz=({p.x:.6f}, {p.y:.6f}, {p.z:.6f}) '
        f'quat=({q.x:.6f}, {q.y:.6f}, {q.z:.6f}, {q.w:.6f})'
    )


def wait_future(node: Node, future, timeout: float):
    '''在指定时限内推动 ROS 回调，避免 CLI 永久卡在一个 Future 上。'''
    deadline = time.monotonic() + float(timeout)
    while not future.done():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('ROS action operation timed out')
        # With ROS signal shutdown disabled, a long native DDS wait can delay
        # Python's Ctrl+C until the Action is already over. Short spins make
        # interruption responsive while keeping the same total wait budget.
        rclpy.spin_until_future_complete(node, future, timeout_sec=min(remaining, 0.1))
    return future.result()


def wait_preflight_result(node, goal_handle, timeout):
    """Wait for computation, not the separate post-Preflight authorization TTL.

    A timeout/interrupt must request Action cancellation before destroying the
    ROS client. Cancellation is cooperative; an acknowledgement alone is not
    proof that the server has finished its map/monitor cleanup.
    """
    result_future = goal_handle.get_result_async()
    try:
        return wait_future(node, result_future, timeout)
    except (TimeoutError, KeyboardInterrupt):
        try:
            response = wait_future(node, goal_handle.cancel_goal_async(), 3.0)
            if not response.goals_canceling:
                raise RuntimeError('cancel was not accepted (the Action may have already ended)')
            wait_future(node, result_future, 5.0)
            print('Preflight Action ended after cancellation; no Execute was submitted.')
        except Exception as cleanup_error:
            print(
                'PREFLIGHT_CANCEL_UNCONFIRMED: '
                f'{cleanup_error}. No Execute was submitted; check the ROS '
                'terminal before starting another operation.',
                file=sys.stderr,
            )
        raise


def positive_timeout(value):
    """Reject non-finite waits instead of silently creating an unbounded spin."""
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError('timeout must be a finite positive number of seconds')
    return seconds


def confirm_exact_simulation_plan(input_stream=None, output_stream=None) -> bool:
    '''Require an explicit y/n answer from a real interactive terminal.

    The short answer is only the operator-facing gesture.  The caller must
    still submit the exact plan-bound confirmation phrase produced in memory.
    Piped or redirected input is rejected so ``echo y | ...`` cannot authorize
    motion.
    '''

    source = sys.stdin if input_stream is None else input_stream
    sink = sys.stdout if output_stream is None else output_stream
    if not hasattr(source, 'isatty') or not source.isatty():
        print(
            'Canceled: execution confirmation requires an interactive terminal.',
            file=sink,
        )
        return False

    while True:
        try:
            sink.write('Execute this exact prepared Unity simulation plan? [y/N]: ')
            sink.flush()
            line = source.readline()
        except KeyboardInterrupt:
            sink.write('\nCanceled: operator declined execution.\n')
            sink.flush()
            return False
        if line == '':
            print('Canceled: no interactive confirmation was received.', file=sink)
            return False
        answer = line.strip().lower()
        if answer == 'y':
            return True
        if answer in ('', 'n'):
            print('Canceled: operator declined execution.', file=sink)
            return False
        print('Please enter y or n.', file=sink)


def main(args=None):
    parser = argparse.ArgumentParser(
        description=(
            'Prepare a CROG or VL-Grasp plan. Motion always requires an '
            'interactive y/n confirmation; VLG additionally requires the '
            'explicit Unity-simulation execution switch and keeps the exact '
            'plan/contract phrase as a server-side binding.'
        )
    )
    parser.add_argument('--prompt', required=True, help='English referring expression, e.g. "the colorful cube"')
    parser.add_argument(
        '--backend',
        choices=('crog', 'vlg'),
        default='crog',
        help='Perception backend. The default remains crog.',
    )
    parser.add_argument('--prepare-timeout', type=positive_timeout, default=120.0,
                        help='Wait budget for each Prepare/Preflight operation; does not extend a scene or authorization TTL.')
    parser.add_argument('--execute-timeout', type=positive_timeout, default=180.0)
    parser.add_argument(
        '--preflight',
        action='store_true',
        help=(
            'For a VLG plan, immediately run the read-only preflight against '
            'its active execution-scene monitor and immutable contract.'
        ),
    )
    parser.add_argument(
        '--execute-vlg-unity',
        action='store_true',
        help=(
            'Allow the CLI to offer VLG execution only when the server returns '
            'a complete execution contract. This flag is rejected for CROG and '
            'does not bypass the interactive confirmation or exact server binding.'
        ),
    )
    parsed = parser.parse_args(args=args)
    if parsed.preflight and parsed.backend != 'vlg':
        parser.error('--preflight is available only with --backend vlg')
    if parsed.execute_vlg_unity and parsed.backend != 'vlg':
        parser.error('--execute-vlg-unity is available only with --backend vlg')
    if parsed.execute_vlg_unity and not parsed.preflight:
        parser.error('--execute-vlg-unity requires --preflight')

    # Keep the context alive during Python's KeyboardInterrupt so the bounded
    # Preflight cancellation RPC can be sent before finally destroys the node.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('robot_grasp_cli')
    prepare_client = ActionClient(node, PrepareGrasp, '/robot_prepare_grasp')
    execute_client = ActionClient(node, ExecutePreparedGrasp, '/robot_execute_prepared_grasp')
    preflight_client = ActionClient(
        node,
        PreflightPreparedGrasp,
        '/robot_preflight_prepared_grasp',
    )
    try:
        print('RobotPlatform grasp preparation (PLAN ONLY)')
        print(f'backend: {parsed.backend}')
        print(f'prompt: {parsed.prompt!r}')
        if not prepare_client.wait_for_server(timeout_sec=15.0):
            raise TimeoutError('/robot_prepare_grasp is unavailable')
        goal = PrepareGrasp.Goal()
        goal.prompt = parsed.prompt
        goal.backend = parsed.backend

        def prepare_feedback(message):
            feedback = message.feedback
            print(f'[prepare] {feedback.stage:<28} {feedback.progress * 100:5.1f}%')

        goal_handle = wait_future(
            node,
            prepare_client.send_goal_async(goal, feedback_callback=prepare_feedback),
            15.0,
        )
        if goal_handle is None or not goal_handle.accepted:
            raise RuntimeError('Prepare action goal was rejected')
        wrapped = wait_future(node, goal_handle.get_result_async(), parsed.prepare_timeout)
        result = wrapped.result
        if not result.success:
            raise RuntimeError(f'Prepare failed: {result.message}')

        print('\nPrepared safely; Unity received no arm or gripper command.')
        print(f'plan_id           : {result.plan_id}')
        print(f'perception backend: {result.perception_backend}')
        print(f'sensor frame      : {result.sensor_frame_id}')
        print(f'scene revision    : {result.scene_revision}')
        print(f'candidate id      : {result.candidate_id}')
        if result.perception_backend == 'crog':
            print(f'environment id    : {result.environment_id or "(not applied)"}')
            print('environment scope : registered single-view depth, model-mask exclusion; not full-volume coverage')
            print(f'environment receipt: verified={result.environment_receipt_verified}, sha256={result.environment_receipt_sha256 or "(none)"}')
        if result.perception_backend == 'vlg':
            print(f'environment id    : {result.environment_id or "(not applied)"}')
            print(
                'environment cloud : '
                f'{result.environment_voxel_count} voxels, '
                f'sha256={result.environment_cloud_sha256 or "(none)"}'
            )
            print(
                'self-filter cloud : '
                f'{result.environment_filtered_point_count} points, '
                f'{result.environment_filtered_serialized_bytes} bytes, '
                f'sha256={result.environment_filtered_cloud_sha256 or "(none)"}'
            )
            print(
                'replay content hash: '
                f'{result.environment_filtered_content_sha256 or "(none)"}'
            )
            print(
                'environment receipt: '
                f'verified={result.environment_receipt_verified}, '
                f'sha256={result.environment_receipt_sha256 or "(none)"}'
            )
            print(
                'scene lease        : '
                f'verified={result.scene_observation_lease_verified}, '
                f'id={result.scene_lease_id or "(none)"}, '
                f'receipt={result.scene_lease_receipt_sha256 or "(none)"}'
            )
            print(
                'scene tracking     : '
                f'geometry_count={result.scene_tracked_collision_geometry_count}, '
                f'change_tracking={result.full_scene_change_tracking_ok}, '
                f'full_occupancy={result.full_scene_occupancy_coverage_ok}'
            )
            print(f'change scope       : {result.scene_change_tracking_scope or "(none)"}')
            print(f'occupancy scope    : {result.scene_occupancy_scope or "(none)"}')
            print(
                'collider grid      : '
                f'verified={result.scene_occupancy_snapshot_verified}, '
                f'id={result.scene_occupancy_snapshot_id or "(none)"}, '
                f'profile={result.scene_occupancy_profile_id or "(none)"}'
            )
            print(
                'grid content       : '
                f'{result.scene_occupancy_occupied_voxel_count}/'
                f'{result.scene_occupancy_total_voxel_count} occupied, '
                f'declared_volume_complete='
                f'{result.scene_occupancy_declared_volume_complete}, '
                f'sha256={result.scene_occupancy_data_sha256 or "(none)"}'
            )
            print(
                'grid receipt       : '
                f'{result.scene_occupancy_receipt_sha256 or "(none)"}'
            )
            print(
                'target exclusion   : '
                f'verified={result.predicted_target_exclusion_verified}, '
                f'id={result.predicted_target_exclusion_id or "(none)"}, '
                f'profile={result.predicted_target_exclusion_profile_id or "(none)"}'
            )
            print(
                'exclusion content  : '
                f'surface={result.predicted_target_surface_point_count}, '
                f'seeds={result.predicted_target_seed_voxel_count}, '
                f'excluded={result.predicted_target_excluded_voxel_count}, '
                f'retained={result.predicted_target_retained_voxel_count}, '
                f'full_object={result.full_object_exclusion_coverage_ok}'
            )
            print(
                'planning occupancy : '
                f'applied={result.planning_occupancy_applied}, '
                f'environment={result.planning_occupancy_environment_id or "(none)"}, '
                f'octomap={result.planning_occupancy_octomap_sha256 or "(none)"}'
            )
            print(
                'trajectory sweep   : '
                f'verified={result.frozen_trajectory_sweep_verified}, '
                f'samples={result.frozen_trajectory_sweep_sample_count}, '
                f'max_step={result.frozen_trajectory_sweep_max_joint_step_rad:.6f}rad, '
                f'sha256={result.frozen_trajectory_sweep_sha256 or "(none)"}'
            )
            print(
                'environment gates : '
                f'observation_applied={result.environment_observation_applied}, '
                f'snapshot_verified={result.environment_snapshot_verified}, '
                f'execution_scene_coverage={result.execution_scene_coverage_ok}, '
                f'scene_collision_sync_ok={result.scene_collision_sync_ok}'
            )
            print(
                'MoveIt OctoMap    : '
                f'{result.environment_octomap_serialized_bytes} serialized bytes, '
                f'sha256={result.environment_octomap_sha256 or "(none)"}'
            )
            print(
                'tool0 gate        : '
                f'calibration_id={result.tool_axis_calibration_id or "(none)"}, '
                f'calibration_ok={result.tool0_calibration_ok}'
            )
            print(
                'execution contract: '
                f'{result.execution_scene_contract_sha256 or "(not issued)"}'
            )
            print(
                'execution monitor : '
                f'{result.execution_monitor_id or "(not issued)"}'
            )
            print(
                'runtime calibration: '
                f'{result.tool0_runtime_calibration_id or "(not issued)"}'
            )
        print(
            'model candidate    : '
            f'rank={result.candidate_rank} score={result.candidate_quality:.4f} '
            f'gripper_width={result.gripper_width_m:.4f}m'
        )
        if result.has_image_plane_candidate:
            print(
                'image-plane grasp : '
                f'pixel=({result.candidate_u:.1f}, {result.candidate_v:.1f}) '
                f'width={result.candidate_width_px:.1f}px '
                f'angle={result.candidate_angle_rad:.4f}rad'
            )
        print(f'Anonymous object  : {result.object_handle or "(not used)"}')
        print(f'pregrasp tool0    : {pose_text(result.pregrasp_pose)}')
        print(f'contact tool0     : {pose_text(result.contact_pose)}')
        print(f'lift tool0        : {pose_text(result.lift_pose)}')
        print(
            'trajectory summary : '
            f'pregrasp={len(result.pregrasp_trajectory.points)}pts/{result.pregrasp_duration_sec:.3f}s, '
            f'descend={len(result.descend_trajectory.points)}pts/{result.descend_duration_sec:.3f}s, '
            f'lift={len(result.lift_trajectory.points)}pts/{result.lift_duration_sec:.3f}s'
        )
        print(f'max joint delta   : {result.max_joint_delta:.6f} rad')
        print(f'debug image       : {result.debug_image_path or "(not returned)"}')

        preflight_result = None
        if parsed.preflight:
            if result.perception_backend != 'vlg':
                raise RuntimeError('--preflight currently accepts VLG plans only')
            if not preflight_client.wait_for_server(timeout_sec=15.0):
                raise TimeoutError('/robot_preflight_prepared_grasp is unavailable')
            preflight_goal = PreflightPreparedGrasp.Goal()
            preflight_goal.plan_id = result.plan_id

            def preflight_feedback(message):
                feedback = message.feedback
                print(
                    f'[preflight] {feedback.stage:<28} '
                    f'{feedback.progress * 100:5.1f}%'
                )

            preflight_handle = wait_future(
                node,
                preflight_client.send_goal_async(
                    preflight_goal,
                    feedback_callback=preflight_feedback,
                ),
                15.0,
            )
            if preflight_handle is None or not preflight_handle.accepted:
                raise RuntimeError('Preflight action goal was rejected')
            preflight_wrapped = wait_preflight_result(
                node,
                preflight_handle,
                parsed.prepare_timeout,
            )
            preflight_result = preflight_wrapped.result
            if not preflight_result.success:
                raise RuntimeError(
                    'Preflight failed at '
                    f'{preflight_result.failed_stage}: {preflight_result.message}'
                )
            print(
                'PREFLIGHT PASS: '
                f'lease={preflight_result.scene_lease_reason}, '
                f'unchanged={preflight_result.scene_unchanged}, '
                f'occupancy_replay={preflight_result.scene_occupancy_replay_verified}, '
                f'target_exclusion={preflight_result.predicted_target_exclusion_verified}, '
                f'planning_occupancy={preflight_result.planning_occupancy_replay_verified}, '
                f'trajectory_sweep={preflight_result.frozen_trajectory_sweep_verified}, '
                f'full_occupancy={preflight_result.full_scene_occupancy_coverage_ok}, '
                f'execution_ready={preflight_result.execution_ready}'
            )
            print(preflight_result.message)

        if not result.execution_ready:
            print('\nPLAN-ONLY: execution is disabled for this prepared plan.')
            print(f'reason: {result.execution_block_reason or result.message}')
            return 0

        is_vlg = result.perception_backend == 'vlg'
        if is_vlg:
            if not parsed.execute_vlg_unity:
                print(
                    '\nCONTROLLED VLG PLAN READY: no motion requested. Re-run with '
                    '--preflight --execute-vlg-unity to enter the explicit Unity-only gate.'
                )
                return 0
            if preflight_result is None or not preflight_result.execution_ready:
                raise RuntimeError(
                    'VLG execution requires a successful execution-ready preflight in this CLI run'
                )
            contract_sha256 = result.execution_scene_contract_sha256
            calibration_id = result.tool0_runtime_calibration_id
            if not contract_sha256 or not calibration_id:
                raise RuntimeError('VLG Prepare did not return complete execution authorization IDs')
            required = vlg_confirmation_phrase(result.plan_id, contract_sha256)
        elif result.perception_backend == 'crog':
            # plan_id 同时是 CROG 确认口令和服务端缓存键。
            required = f'EXECUTE {result.plan_id}'
        else:
            raise RuntimeError(
                f'Execution refused for unexpected backend {result.perception_backend!r}'
            )

        print('\nNo motion has happened.')
        print('The plan identifiers shown above remain bound to this one execution.')
        print('Quality recovery in this plan: no bilateral grasp after close -> NO LIFT; '
              'confirm stationary/finish monitor, open at the descend endpoint and report no grasp.')
        print('If attachment is lost after close: revoke auxiliary hold, finish the valid frozen lift, '
              'open at its endpoint and report a dropped grasp. Control/identity faults still stop.')
        if not confirm_exact_simulation_plan():
            print('The prepared plan was not executed.')
            return 0
        # The operator confirms with y/n, but the Action still receives the
        # exact one-time plan/contract phrase validated by the server.
        confirmation = required

        if not execute_client.wait_for_server(timeout_sec=15.0):
            raise TimeoutError('/robot_execute_prepared_grasp is unavailable')
        execute_goal = ExecutePreparedGrasp.Goal()
        execute_goal.plan_id = result.plan_id
        if is_vlg:
            execute_goal.confirm_unity_simulation = True
            execute_goal.confirmation_phrase = confirmation
            execute_goal.execution_scene_contract_sha256 = contract_sha256
            execute_goal.tool0_runtime_calibration_id = calibration_id

        def execute_feedback(message):
            feedback = message.feedback
            print(f'[execute] {feedback.stage:<28} {feedback.progress * 100:5.1f}%')

        execute_handle = wait_future(
            node,
            execute_client.send_goal_async(execute_goal, feedback_callback=execute_feedback),
            15.0,
        )
        if execute_handle is None or not execute_handle.accepted:
            raise RuntimeError('Execute action goal was rejected')
        execute_wrapped = wait_future(node, execute_handle.get_result_async(), parsed.execute_timeout)
        execute_result = execute_wrapped.result
        if not execute_result.success:
            raise RuntimeError(
                f'Execution failed at {execute_result.failed_stage}: {execute_result.message}'
            )
        print(
            f'SUCCESS: selected object lifted {execute_result.object_lift_m:.4f} m; '
            f'attached={execute_result.object_attached}; '
            f'handle={execute_result.attached_object_handle}; '
            f'command_id={execute_result.final_command_id}'
        )
        return 0
    except KeyboardInterrupt:
        print('Canceled by operator.', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
