'''ROS 控制状态中枢和兼容的 MoveToPose/Home 入口。

本节点维护唯一 ``CommandedStateStore``，只在 Unity 同步或 executor 确认轨迹收敛
后推进状态，并把有效状态发布为带当前 ROS 时间戳的 ``/joint_states``，供 MoveIt
和 robot_state_publisher 使用。此独立 WSG 候选从现有桥读取双指米制实测状态；它们
不进入 CommandedState、规划请求的六轴起点或执行轨迹。失败后状态失效，下一次
规划必须重新同步 Unity。
'''

import threading
import time
from typing import List

import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState

from robot_control_interfaces.action import ExecuteTrajectory, MoveToPose
from robot_control_interfaces.srv import (
    GetCommandedState,
    InvalidateCommandedState,
    PlanMotion,
    RobotHome,
    SetCommandedState,
)

from .wsg_state_publisher import WsgPlanningPublisher

from .commanded_state import (
    CommandedStateStore,
    require_commanded_trajectory_joints,
)


class RobotControlServer(Node):
    # 这是状态/编排适配层，不直接连接 Unity；实际运动统一交给 executor Action。
    def __init__(self) -> None:
        super().__init__('robot_control_server')
        self.declare_parameter('move_action_name', '/robot_move_to_pose')
        self.declare_parameter('planner_service_name', '/robot_plan_motion')
        self.declare_parameter('executor_action_name', '/robot_execute_trajectory')
        self.declare_parameter('service_wait_timeout_sec', 10.0)
        self.declare_parameter('home_service_name', '/robot_home')
        self.declare_parameter('home_planning_time', 5.0)
        self.declare_parameter('home_velocity_scaling', 0.15)
        self.declare_parameter('home_acceleration_scaling', 0.15)
        self.declare_parameter('home_tolerance_rad', 1.0e-4)
        self.declare_parameter('initial_state_valid', True)
        self.declare_parameter('initial_state_source', 'configured_startup_state')
        self.declare_parameter('joint_state_topic', '/joint_states')
        self.declare_parameter('joint_state_publish_rate_hz', 20.0)
        self.declare_parameter('unity_bridge_service_name', '/robotplatform/call')
        self.declare_parameter('joints', [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
        ])
        self.declare_parameter('initial_joint_positions', [0.0, -1.57, 1.57, -1.57, -1.57, 0.0])

        self.joints: List[str] = list(self.get_parameter('joints').value)
        initial_positions = list(self.get_parameter('initial_joint_positions').value)
        self.home_positions = [float(x) for x in initial_positions]
        if len(self.home_positions) != len(self.joints):
            raise ValueError('initial_joint_positions length must match joints')
        self.state = CommandedStateStore(
            self.joints,
            initial_positions,
            bool(self.get_parameter('initial_state_valid').value),
            str(self.get_parameter('initial_state_source').value),
        )
        self.wait_timeout = float(self.get_parameter('service_wait_timeout_sec').value)
        cb_group = ReentrantCallbackGroup()
        self._wsg_planning = WsgPlanningPublisher(
            self, self.state, callback_group=cb_group,
            bridge_service=str(self.get_parameter('unity_bridge_service_name').value))
        self.planner = self.create_client(
            PlanMotion, str(self.get_parameter('planner_service_name').value), callback_group=cb_group
        )
        self.executor_client = ActionClient(
            self, ExecuteTrajectory, str(self.get_parameter('executor_action_name').value), callback_group=cb_group
        )
        self._move_server = ActionServer(
            self,
            MoveToPose,
            str(self.get_parameter('move_action_name').value),
            execute_callback=self.execute_move,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=cb_group,
        )
        self._set_state_srv = self.create_service(
            SetCommandedState, '/robot_set_commanded_state', self.set_state_callback, callback_group=cb_group
        )
        self._get_state_srv = self.create_service(
            GetCommandedState, '/robot_get_commanded_state', self.get_state_callback, callback_group=cb_group
        )
        self._invalidate_state_srv = self.create_service(
            InvalidateCommandedState,
            '/robot_invalidate_commanded_state',
            self.invalidate_state_callback,
            callback_group=cb_group,
        )
        self._home_srv = self.create_service(
            RobotHome, str(self.get_parameter('home_service_name').value), self.home_callback, callback_group=cb_group
        )
        joint_state_topic = str(self.get_parameter('joint_state_topic').value)
        joint_state_rate_hz = float(self.get_parameter('joint_state_publish_rate_hz').value)
        if joint_state_rate_hz <= 0.0:
            raise ValueError('joint_state_publish_rate_hz must be > 0')
        self._joint_state_pub = self.create_publisher(JointState, joint_state_topic, 10)
        self._joint_state_timer = self.create_timer(
            1.0 / joint_state_rate_hz,
            self._publish_commanded_joint_state,
            callback_group=cb_group,
        )
        self._busy_lock = threading.Lock()
        self._busy = False
        self.get_logger().info('Robot control server ready: /robot_move_to_pose')
        self.get_logger().info(
            f"Robot home service ready: {self.get_parameter('home_service_name').value}"
        )
        self.get_logger().info(
            f'Publishing valid CommandedState on {joint_state_topic} at '
            f'{joint_state_rate_hz:.1f} Hz'
        )
        self.get_logger().info('WSG planning state uses measured independent metre-valued jaws; '
                               'unavailable/stale readings withhold joint_states')

    def destroy_node(self):
        self._joint_state_timer.cancel()
        self._wsg_planning.close()
        return super().destroy_node()

    def _publish_commanded_joint_state(self) -> None:
        self._wsg_planning.tick(self._joint_state_pub)

    def goal_callback(self, _goal_request: MoveToPose.Goal) -> GoalResponse:
        # 兼容 MoveToPose 同样遵守互斥和 CommandedState 有效性。
        with self._busy_lock:
            if self._busy:
                return GoalResponse.REJECT
            if not self.state.snapshot().valid:
                self.get_logger().error('Rejecting move: commanded state is invalid; reset it first')
                return GoalResponse.REJECT
            self._busy = True
            return GoalResponse.ACCEPT

    def cancel_callback(self, _goal_handle) -> CancelResponse:
        return CancelResponse.ACCEPT

    def set_state_callback(self, request, response):
        # 运动期间禁止外部重置状态，否则规划起点可能在执行中被悄悄改写。
        with self._busy_lock:
            if self._busy:
                response.success = False
                response.message = 'Cannot reset commanded state while a move is active'
                return response
            try:
                self.state.set_named(request.joint_names, request.positions, request.source)
                response.success = True
                response.message = 'Commanded state reset successfully'
            except ValueError as exc:
                response.success = False
                response.message = str(exc)
        return response

    def get_state_callback(self, _request, response):
        snapshot = self.state.snapshot()
        response.valid = snapshot.valid
        response.joint_names = snapshot.joint_names
        response.positions = snapshot.positions
        response.source = snapshot.source
        response.message = 'valid' if snapshot.valid else 'invalid: reset required before next move'
        return response

    def invalidate_state_callback(self, request, response):
        self.state.invalidate(request.source or 'external_invalidation')
        response.success = True
        response.message = 'Commanded state invalidated; Unity resynchronization is required'
        return response

    def home_callback(self, _request, response):
        # Home 仍是“显式起点规划 -> executor 执行 -> 安全结果推进状态”，
        # 不是直接向 Unity 发送一个未经规划的 home 命令。
        with self._busy_lock:
            if self._busy:
                response.success = False
                response.message = 'Robot is busy; cannot start home motion'
                return response
            snapshot = self.state.snapshot()
            if not snapshot.valid:
                response.success = False
                response.message = 'Commanded state is invalid; resync it before robot_home'
                return response
            self._busy = True

        execution_started = False
        exec_goal_handle = None
        try:
            tolerance = float(self.get_parameter('home_tolerance_rad').value)
            current = dict(zip(snapshot.joint_names, snapshot.positions))
            # 已在容差内时不生成零长度轨迹，直接把状态规范为 home 目标。
            if all(
                name in current and abs(float(current[name]) - target) <= tolerance
                for name, target in zip(self.joints, self.home_positions)
            ):
                self.state.set_named(self.joints, self.home_positions, 'home_already_reached_commanded_state')
                response.success = True
                response.message = 'Commanded state is already at home; no trajectory was sent'
                return response

            if not self.planner.wait_for_service(timeout_sec=self.wait_timeout):
                raise TimeoutError('Planner service is unavailable')

            # 用当前可信 CommandedState 作为显式起点，避免隐式 current state 超时。
            plan_request = PlanMotion.Request()
            plan_request.use_joint_target = True
            plan_request.target_joint_names = list(self.joints)
            plan_request.target_joint_positions = list(self.home_positions)
            plan_request.start_joint_names = list(snapshot.joint_names)
            plan_request.start_joint_positions = list(snapshot.positions)
            plan_request.planning_time = float(self.get_parameter('home_planning_time').value)
            plan_request.velocity_scaling = float(self.get_parameter('home_velocity_scaling').value)
            plan_request.acceleration_scaling = float(self.get_parameter('home_acceleration_scaling').value)

            plan_timeout = max(self.wait_timeout, plan_request.planning_time + 5.0)
            plan_response = self._wait_future(self.planner.call_async(plan_request), timeout=plan_timeout)
            if plan_response is None or not plan_response.success:
                raise RuntimeError(plan_response.message if plan_response else 'planner returned no response')

            if not self.executor_client.wait_for_server(timeout_sec=self.wait_timeout):
                raise TimeoutError('Executor action server is unavailable')

            require_commanded_trajectory_joints(
                plan_response.trajectory.joint_names, self.joints
            )
            exec_goal = ExecuteTrajectory.Goal()
            exec_goal.trajectory = plan_response.trajectory
            exec_goal_handle = self._wait_future(
                self.executor_client.send_goal_async(exec_goal),
                timeout=self.wait_timeout,
            )
            if exec_goal_handle is None or not exec_goal_handle.accepted:
                raise RuntimeError('Executor rejected the home trajectory')
            execution_started = True

            last_point = plan_response.trajectory.points[-1]
            trajectory_duration = (
                float(last_point.time_from_start.sec)
                + float(last_point.time_from_start.nanosec) * 1.0e-9
            )
            wrapped_result = self._wait_future(
                exec_goal_handle.get_result_async(),
                timeout=max(self.wait_timeout, trajectory_duration + self.wait_timeout),
            )
            exec_result = wrapped_result.result
            if not exec_result.success or not exec_result.commanded_state_safe_to_reuse:
                self.state.invalidate('home_execution_failed')
                response.success = False
                response.message = exec_result.message
                return response

            self.state.set_named(
                exec_result.last_commanded_joint_names,
                exec_result.last_commanded_positions,
                'home_trajectory_endpoint',
            )
            response.success = True
            response.message = (
                'Home command sequence completed. CommandedState was advanced to the home trajectory endpoint; '
                'physical convergence is not measured in open-loop V0.1.'
            )
            return response
        except Exception as exc:
            self.get_logger().error(f'RobotHome failed: {exc}')
            if execution_started:
                if exec_goal_handle is not None:
                    try:
                        self._wait_future(exec_goal_handle.cancel_goal_async(), timeout=self.wait_timeout)
                    except Exception as cancel_exc:
                        self.get_logger().error(f'RobotHome cancel failed: {cancel_exc}')
                self.state.invalidate('home_execution_state_unknown')
            response.success = False
            response.message = str(exc)
            return response
        finally:
            with self._busy_lock:
                self._busy = False


    @staticmethod
    def _wait_future(future, timeout: float):
        # MultiThreadedExecutor 继续处理 future；当前回调用 Event 带超时等待结果。
        event = threading.Event()
        future.add_done_callback(lambda _f: event.set())
        if not event.wait(timeout=timeout):
            raise TimeoutError('ROS asynchronous operation timed out')
        return future.result()

    def _publish_feedback(self, goal_handle, phase: str, progress: float) -> None:
        feedback = MoveToPose.Feedback()
        feedback.phase = phase
        feedback.progress = max(0.0, min(1.0, float(progress)))
        goal_handle.publish_feedback(feedback)

    def execute_move(self, goal_handle):
        # 兼容高层 Action 的固定流程：读取可信起点、plan-only、允许取消、发送给
        # executor、根据 executor 的 safe_to_reuse 决定是否推进或失效状态。
        result = MoveToPose.Result()
        plan_trajectory = None
        execution_started = False
        try:
            snapshot = self.state.snapshot()
            if not snapshot.valid:
                raise RuntimeError('Commanded state became invalid before planning')

            self._publish_feedback(goal_handle, 'WAIT_PLANNER', 0.02)
            if not self.planner.wait_for_service(timeout_sec=self.wait_timeout):
                raise TimeoutError('Planner service is unavailable')

            request = PlanMotion.Request()
            request.target_pose = goal_handle.request.target_pose
            request.use_joint_target = False
            request.start_joint_names = snapshot.joint_names
            request.start_joint_positions = snapshot.positions
            request.planning_time = goal_handle.request.planning_time
            request.velocity_scaling = goal_handle.request.velocity_scaling
            request.acceleration_scaling = goal_handle.request.acceleration_scaling
            self._publish_feedback(goal_handle, 'PLANNING', 0.08)
            plan_response = self._wait_future(self.planner.call_async(request), timeout=max(self.wait_timeout, request.planning_time + 5.0))
            if plan_response is None or not plan_response.success:
                raise RuntimeError(plan_response.message if plan_response else 'planner returned no response')
            plan_trajectory = plan_response.trajectory
            result.trajectory = plan_trajectory
            self._publish_feedback(goal_handle, 'PLANNED', 0.25)

            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                result.success = False
                result.message = 'Canceled after planning; no execution was started'
                return result

            if not self.executor_client.wait_for_server(timeout_sec=self.wait_timeout):
                raise TimeoutError('Executor action server is unavailable')

            require_commanded_trajectory_joints(
                plan_trajectory.joint_names, self.joints
            )
            exec_goal = ExecuteTrajectory.Goal()
            exec_goal.trajectory = plan_trajectory

            # 将 executor 0..1 的执行进度映射到本 Action 的 25%..95%。
            def on_exec_feedback(feedback_msg):
                feedback = feedback_msg.feedback
                if feedback.duration_sec > 0.0:
                    ratio = feedback.elapsed_sec / feedback.duration_sec
                else:
                    ratio = 0.0
                self._publish_feedback(goal_handle, 'EXECUTING', 0.25 + 0.70 * max(0.0, min(1.0, ratio)))

            goal_future = self.executor_client.send_goal_async(exec_goal, feedback_callback=on_exec_feedback)
            exec_goal_handle = self._wait_future(goal_future, timeout=self.wait_timeout)
            if exec_goal_handle is None or not exec_goal_handle.accepted:
                raise RuntimeError('Executor rejected the trajectory')
            execution_started = True

            result_future = exec_goal_handle.get_result_async()
            while not result_future.done():
                if goal_handle.is_cancel_requested:
                    self._wait_future(exec_goal_handle.cancel_goal_async(), timeout=self.wait_timeout)
                time.sleep(0.02)
            wrapped_result = result_future.result()
            exec_result = wrapped_result.result

            if not exec_result.success or not exec_result.commanded_state_safe_to_reuse:
                self.state.invalidate('execution_failed_or_canceled')
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                else:
                    goal_handle.abort()
                result.success = False
                result.message = exec_result.message
                return result

            self.state.set_named(
                exec_result.last_commanded_joint_names,
                exec_result.last_commanded_positions,
                'trajectory_endpoint',
            )
            self._publish_feedback(goal_handle, 'COMPLETED', 1.0)
            goal_handle.succeed()
            result.success = True
            result.message = (
                'Open-loop command sequence completed; commanded state advanced to the trajectory endpoint. '
                'Physical goal convergence was not measured.'
            )
            return result
        except Exception as exc:
            # 纯规划失败没有运动，旧 CommandedState 仍有效；一旦执行已开始而状态
            # 未知，则在下面失效。拿到 executor 明确失败结果的路径已在上面失效。
            self.get_logger().error(f'MoveToPose failed: {exc}')
            goal_handle.abort()
            result.success = False
            result.message = str(exc)
            if execution_started:
                self.state.invalidate('execution_state_unknown')
            return result
        finally:
            with self._busy_lock:
                self._busy = False


def main(args=None):
    rclpy.init(args=args)
    node = RobotControlServer()
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
