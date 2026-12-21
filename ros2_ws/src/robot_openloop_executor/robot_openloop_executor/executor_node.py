# Showcase copy: local network defaults replaced by loopback.
'''Unity 5005 的唯一 ROS 所有者和关节轨迹执行器。

本节点同时提供两个边界：

* ``/robot_execute_trajectory``：把 MoveIt 轨迹按 50 Hz 插值下发，并读取实际关节
  状态验收最终收敛；“命令发出”不等于成功。
* ``/robotplatform/call``：让其他 ROS 节点通过白名单共享同一 TCP 客户端，避免
  多客户端抢读 response/stream。运动期间只允许 ping/status/joint_state/stop。
'''

import json
import threading
import time
from typing import List, Sequence

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from robot_control_interfaces.action import ExecuteTrajectory
from robot_control_interfaces.srv import RobotPlatformCall
from robotplatform_tcp.client import RobotPlatformTcpClient

from .trajectory_sampling import interpolate_linear, validate_and_reorder


class OpenLoopExecutor(Node):
    # 持有进程内唯一 RobotPlatformTcpClient 的 ROS 2 Action/Service 节点。
    def __init__(self) -> None:
        super().__init__('robot_openloop_executor')
        self.declare_parameter('unity_host', '127.0.0.1')
        self.declare_parameter('unity_port', 5005)
        self.declare_parameter('action_name', '/robot_execute_trajectory')
        self.declare_parameter('bridge_service_name', '/robotplatform/call')
        self.declare_parameter('command_rate_hz', 50.0)
        self.declare_parameter('connect_timeout_sec', 3.0)
        self.declare_parameter('response_timeout_sec', 2.0)
        self.declare_parameter('async_ack_timeout_sec', 2.0)
        self.declare_parameter('max_pending_commands', 50)
        self.declare_parameter('verify_robot_info', True)
        self.declare_parameter('goal_tolerance_rad', 0.02)
        self.declare_parameter('settle_timeout_sec', 5.0)
        self.declare_parameter('settle_poll_interval_sec', 0.1)
        self.declare_parameter('settle_stable_samples', 3)
        self.declare_parameter('joints', [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
        ])

        self.host = str(self.get_parameter('unity_host').value)
        self.port = int(self.get_parameter('unity_port').value)
        self.action_name = str(self.get_parameter('action_name').value)
        self.bridge_service_name = str(self.get_parameter('bridge_service_name').value)
        self.command_rate_hz = float(self.get_parameter('command_rate_hz').value)
        self.response_timeout = float(self.get_parameter('response_timeout_sec').value)
        self.async_ack_timeout = float(self.get_parameter('async_ack_timeout_sec').value)
        self.max_pending = int(self.get_parameter('max_pending_commands').value)
        self.verify_robot_info = bool(self.get_parameter('verify_robot_info').value)
        self.goal_tolerance_rad = float(self.get_parameter('goal_tolerance_rad').value)
        self.settle_timeout_sec = float(self.get_parameter('settle_timeout_sec').value)
        self.settle_poll_interval_sec = float(
            self.get_parameter('settle_poll_interval_sec').value
        )
        self.settle_stable_samples = int(self.get_parameter('settle_stable_samples').value)
        self.expected_joints: List[str] = list(self.get_parameter('joints').value)

        if self.command_rate_hz <= 0.0:
            raise ValueError('command_rate_hz must be > 0')
        if self.max_pending <= 0:
            raise ValueError('max_pending_commands must be > 0')
        if self.goal_tolerance_rad <= 0.0:
            raise ValueError('goal_tolerance_rad must be > 0')
        if self.settle_timeout_sec <= 0.0 or self.settle_poll_interval_sec <= 0.0:
            raise ValueError('settle timeout and poll interval must be > 0')
        if self.settle_stable_samples <= 0:
            raise ValueError('settle_stable_samples must be > 0')
        if not self.expected_joints or len(set(self.expected_joints)) != len(self.expected_joints):
            raise ValueError('joints must be non-empty and unique')

        self.client = RobotPlatformTcpClient(
            self.host,
            self.port,
            connect_timeout=float(self.get_parameter('connect_timeout_sec').value),
        )
        self._command_id_lock = threading.Lock()
        self._command_id = 1
        self._busy_lock = threading.Lock()
        self._busy = False
        self._cb_group = ReentrantCallbackGroup()
        self._server = ActionServer(
            self,
            ExecuteTrajectory,
            self.action_name,
            execute_callback=self.execute_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self._cb_group,
        )
        # 白名单刻意不含 set_joint_command/targets：其他节点不能借桥接服务绕过
        # ExecuteTrajectory 的互斥、取消、ACK 和收敛检查。
        self._bridge_whitelist = {
            'system/ping', 'robot/get_info', 'robot/get_status',
            'robot/get_joint_state', 'robot/stop',
            'perception/capture_rgb', 'perception/project_grasp',
            # VLG 的 RGB-D、帧校验和场景租约仍经本节点独占的 5005
            # 连接；全部在运动期间禁用。
            'perception/capture_rgbd', 'perception/validate_frame',
            'perception/begin_scene_lease', 'perception/validate_scene_lease',
            'perception/capture_scene_occupancy',
            # VLG execution services carry only frozen candidate geometry,
            # anonymous receipts and scene hashes. They remain blocked while
            # ExecuteTrajectory owns the robot so checks form strict segment
            # boundaries rather than racing the TCP command stream.
            'execution/associate_frozen_grasp',
            'execution/begin_scene_monitor', 'execution/check_scene_monitor',
            'execution/end_scene_monitor',
            # Robot-only, read-only geometry sample. It is intentionally blocked
            # while a trajectory is active so every calibration sample is stable.
            'calibration/sample_tool0',
            'gripper/set_position', 'gripper/get_status',
            # evaluation/begin_trial 不返回真值；score_trial 仅由编排器在全部动作后调用。
            'evaluation/begin_trial', 'evaluation/score_trial',
        }
        self._allowed_while_moving = {
            'system/ping', 'robot/get_status', 'robot/get_joint_state', 'robot/stop',
        }
        self._bridge_service = self.create_service(
            RobotPlatformCall,
            self.bridge_service_name,
            self._handle_robotplatform_call,
            callback_group=self._cb_group,
        )
        self.get_logger().info(f'Open-loop executor ready: {self.action_name}')
        self.get_logger().info(
            f'Exclusive RobotPlatform bridge ready: {self.bridge_service_name}'
        )
        self.get_logger().info(f'RobotPlatform TCP target: {self.host}:{self.port}')

        try:
            self._connect_and_verify()
        except Exception as exc:
            self.get_logger().warning(f'Initial TCP handshake failed; will retry on execution: {exc}')

    def destroy_node(self):
        try:
            self.client.close()
        finally:
            return super().destroy_node()

    def _next_command_id(self) -> int:
        with self._command_id_lock:
            value = self._command_id
            self._command_id += 1
            return value

    def _handle_robotplatform_call(self, request, response):
        # 先检查服务白名单和运动期白名单，再解析 JSON；感知捕获/投影在运动时
        # 被拒绝，避免相机/场景状态与正在执行的轨迹发生竞态。
        service = str(request.service).strip()
        if service not in self._bridge_whitelist:
            response.success = False
            response.error = f'RobotPlatform service is not allowed by the executor bridge: {service}'
            response.payload_json = '{}'
            return response

        with self._busy_lock:
            busy = self._busy
        if busy and service not in self._allowed_while_moving:
            response.success = False
            response.error = (
                f'RobotPlatform service is disabled while a trajectory is running: {service}'
            )
            response.payload_json = '{}'
            return response

        try:
            payload = json.loads(request.payload_json or '{}')
            if not isinstance(payload, dict):
                raise ValueError('payload_json must encode a JSON object')
            timeout = float(request.timeout_sec)
            if not 0.0 < timeout <= 30.0:
                timeout = self.response_timeout
            result = self.client.request(service, payload, timeout=timeout)
            response.success = True
            response.payload_json = json.dumps(
                result['payload'], separators=(',', ':'), ensure_ascii=False
            )
            response.error = ''
        except Exception as exc:
            response.success = False
            response.payload_json = '{}'
            response.error = str(exc)
        return response

    def _connect_and_verify(self) -> None:
        # 不只检查端口能连，还核对 pong、关节集合和弧度单位，防止连错服务实例。
        pong = self.client.ping(timeout=self.response_timeout)
        if pong['payload'].get('message') != 'pong':
            raise RuntimeError(f"unexpected ping response: {pong['payload']}")
        if not self.verify_robot_info:
            return
        info = self.client.get_info(timeout=self.response_timeout)['payload']
        remote_joints = list(info.get('ros_joint_names', []))
        if remote_joints and set(remote_joints) != set(self.expected_joints):
            raise RuntimeError(f'joint-name mismatch: remote={remote_joints}, local={self.expected_joints}')
        if info.get('command_unit') not in (None, '', 'rad'):
            raise RuntimeError(f"unsupported command unit: {info.get('command_unit')}")
        self.client.clear_error()

    def goal_callback(self, goal_request: ExecuteTrajectory.Goal) -> GoalResponse:
        # busy 标志和轨迹完整验证在接受 goal 前完成，因此同一时刻只执行一条轨迹。
        with self._busy_lock:
            if self._busy:
                return GoalResponse.REJECT
            try:
                validate_and_reorder(
                    goal_request.trajectory.joint_names,
                    goal_request.trajectory.points,
                    self.expected_joints,
                )
            except ValueError as exc:
                self.get_logger().warning(f'Reject trajectory: {exc}')
                return GoalResponse.REJECT
            self._busy = True
        return GoalResponse.ACCEPT

    def cancel_callback(self, _goal_handle) -> CancelResponse:
        return CancelResponse.ACCEPT

    def _feedback(self, goal_handle, state: str, elapsed: float, duration: float, sent: int) -> None:
        msg = ExecuteTrajectory.Feedback()
        msg.state = state
        msg.elapsed_sec = float(elapsed)
        msg.duration_sec = float(duration)
        msg.sent_commands = int(sent)
        goal_handle.publish_feedback(msg)

    def _soft_stop_best_effort(self) -> None:
        # 失败恢复不能遮蔽原始异常；stop 自身失败只记录日志。
        try:
            self.client.soft_stop(self._next_command_id(), timeout=self.response_timeout)
        except Exception as exc:
            self.get_logger().error(f'robot/stop failed: {exc}')

    def _make_result(self, success: bool, message: str, final_command_id: int,
                     last_positions: Sequence[float], safe: bool) -> ExecuteTrajectory.Result:
        result = ExecuteTrajectory.Result()
        result.success = bool(success)
        result.message = message
        result.final_command_id = int(final_command_id)
        result.last_commanded_joint_names = list(self.expected_joints)
        result.last_commanded_positions = [float(x) for x in last_positions]
        result.commanded_state_safe_to_reuse = bool(safe)
        return result

    def _wait_for_goal_convergence(self, final_positions: Sequence[float],
                                   goal_handle, duration: float, sent: int) -> float:
        deadline = time.monotonic() + self.settle_timeout_sec
        stable_samples = 0
        last_error = float('inf')
        last_moving = True

        while time.monotonic() < deadline:
            if goal_handle.is_cancel_requested:
                raise RuntimeError('trajectory was canceled during convergence verification')

            state = self.client.request(
                'robot/get_joint_state', {}, timeout=self.response_timeout
            )['payload']
            names = list(state.get('joint_names', []))
            measured = list(state.get('position_rad', []))
            if len(names) != len(measured) or set(names) != set(self.expected_joints):
                raise RuntimeError(f'invalid Unity joint state during verification: {state}')
            by_name = dict(zip(names, measured))
            actual = [float(by_name[name]) for name in self.expected_joints]
            last_error = max(
                abs(actual[i] - float(final_positions[i]))
                for i in range(len(self.expected_joints))
            )

            status = self.client.get_status(timeout=self.response_timeout)['payload']
            if bool(status.get('error', False)):
                raise RuntimeError(
                    'Unity reported an error during convergence verification: '
                    f"{status.get('error_code', '')} {status.get('error_message', '')}"
                )
            last_moving = bool(status.get('moving', True))

            # 同时满足位置容差和 moving=false，并连续稳定若干样本，才能避免
            # 恰好穿过目标时的一次瞬时读数被误判为完成。
            if last_error <= self.goal_tolerance_rad and not last_moving:
                stable_samples += 1
                if stable_samples >= self.settle_stable_samples:
                    return last_error
            else:
                stable_samples = 0

            elapsed = duration + max(
                0.0, self.settle_timeout_sec - (deadline - time.monotonic())
            )
            self._feedback(goal_handle, 'VERIFYING', elapsed, duration, sent)
            time.sleep(self.settle_poll_interval_sec)

        raise RuntimeError(
            'Unity did not converge to the final trajectory point: '
            f'max_error={last_error:.6f} rad, moving={last_moving}, '
            f'tolerance={self.goal_tolerance_rad:.6f} rad'
        )

    def execute_callback(self, goal_handle):
        # 整体异常边界保证任意网络/ACK/取消/收敛失败都 soft-stop、abort，并返回
        # commanded_state_safe_to_reuse=false，让上层强制重新同步。
        last_positions: List[float] = []
        final_command_id = 0
        try:
            self._connect_and_verify()
            trajectory = goal_handle.request.trajectory
            times, positions = validate_and_reorder(
                trajectory.joint_names, trajectory.points, self.expected_joints
            )
            duration = times[-1]
            period = 1.0 / self.command_rate_hz
            start = time.monotonic()
            next_tick = start
            sent = 0
            self._feedback(goal_handle, 'RUNNING', 0.0, duration, sent)

            # 使用 monotonic 时钟避免系统时间调整影响轨迹；每个周期计算当前期望点。
            while True:
                if goal_handle.is_cancel_requested:
                    self._soft_stop_best_effort()
                    goal_handle.canceled()
                    return self._make_result(
                        False,
                        'Canceled. A soft stop was requested; open-loop commanded state is now invalid.',
                        final_command_id,
                        last_positions,
                        False,
                    )

                now = time.monotonic()
                elapsed = now - start
                if elapsed >= duration:
                    break

                self.client.check_async_health(self.async_ack_timeout)
                desired = interpolate_linear(elapsed, times, positions)
                command_id = self._next_command_id()
                self.client.send_joint_command_async(
                    self.expected_joints,
                    desired,
                    command_id,
                    max_pending=self.max_pending,
                )
                final_command_id = command_id
                last_positions = desired
                sent += 1
                self._feedback(goal_handle, 'RUNNING', elapsed, duration, sent)

                next_tick += period
                sleep_time = next_tick - time.monotonic()
                if sleep_time > 0.0:
                    time.sleep(sleep_time)
                elif -sleep_time > period:
                    # 调度严重落后时跳到“现在”，绝不突发补发一串已经过期的目标。
                    next_tick = time.monotonic()

            # 最终验收前先排空异步 ACK，再同步发送精确末点，建立明确的协议顺序屏障。
            self.client.wait_for_all_async(timeout=self.async_ack_timeout)
            final_positions = positions[-1]
            final_command_id = self._next_command_id()
            ack = self.client.set_joint_command(
                self.expected_joints,
                final_positions,
                final_command_id,
                timeout=self.response_timeout,
            )
            if ack['payload'].get('accepted') is not True:
                raise RuntimeError(f"final joint command was not accepted: {ack['payload']}")

            last_positions = list(final_positions)
            sent += 1
            final_error = self._wait_for_goal_convergence(
                final_positions, goal_handle, duration, sent
            )
            self._feedback(goal_handle, 'COMPLETED', duration, duration, sent)
            goal_handle.succeed()
            return self._make_result(
                True,
                'Command sequence completed and Unity convergence was verified '
                f'(max_error={final_error:.6f} rad).',
                final_command_id,
                last_positions,
                True,
            )
        except Exception as exc:
            self.get_logger().error(f'Open-loop execution failed: {exc}')
            self._soft_stop_best_effort()
            goal_handle.abort()
            return self._make_result(
                False,
                f'Execution failed: {exc}. Commanded state must be reset before planning again.',
                final_command_id,
                last_positions,
                False,
            )
        finally:
            with self._busy_lock:
                self._busy = False


def main(args=None):
    rclpy.init(args=args)
    node = OpenLoopExecutor()
    executor = MultiThreadedExecutor(num_threads=4)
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
