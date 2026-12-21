'''向 /robot_move_to_pose Action 发送单个位姿目标的命令行工具。

这是通用手动运动入口：control_server 负责规划和状态管理，executor 才负责
把轨迹发给 Unity。位置单位为米，RPY/四元数遵循 ROS base_link 坐标系。
'''

import argparse
import math
import threading

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from robot_control_interfaces.action import MoveToPose


def quaternion_from_rpy(roll: float, pitch: float, yaw: float):
    '''把弧度制 roll/pitch/yaw 转为 ROS 使用的 xyzw 四元数。'''
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


class Cli(Node):
    def __init__(self):
        super().__init__('move_to_pose_cli')
        self.client = ActionClient(self, MoveToPose, '/robot_move_to_pose')


def main():
    parser = argparse.ArgumentParser(description='Send XYZ + orientation to the open-loop robot control stack')
    parser.add_argument('--frame', default='base_link')
    parser.add_argument('--x', type=float, required=True)
    parser.add_argument('--y', type=float, required=True)
    parser.add_argument('--z', type=float, required=True)
    orient = parser.add_mutually_exclusive_group(required=True)
    orient.add_argument('--rpy', nargs=3, type=float, metavar=('R', 'P', 'Y'))
    orient.add_argument('--quat', nargs=4, type=float, metavar=('QX', 'QY', 'QZ', 'QW'))
    parser.add_argument('--planning-time', type=float, default=5.0)
    parser.add_argument('--velocity-scaling', type=float, default=0.2)
    parser.add_argument('--acceleration-scaling', type=float, default=0.2)
    args = parser.parse_args()

    q = quaternion_from_rpy(*args.rpy) if args.rpy else tuple(args.quat)
    norm = math.sqrt(sum(v * v for v in q))
    if norm <= 1e-12:
        raise SystemExit('Quaternion norm is zero')
    q = tuple(v / norm for v in q)

    rclpy.init()
    node = Cli()
    try:
        if not node.client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError('/robot_move_to_pose is unavailable')
        goal = MoveToPose.Goal()
        goal.target_pose.header.frame_id = args.frame
        goal.target_pose.pose.position.x = args.x
        goal.target_pose.pose.position.y = args.y
        goal.target_pose.pose.position.z = args.z
        goal.target_pose.pose.orientation.x = q[0]
        goal.target_pose.pose.orientation.y = q[1]
        goal.target_pose.pose.orientation.z = q[2]
        goal.target_pose.pose.orientation.w = q[3]
        goal.planning_time = args.planning_time
        goal.velocity_scaling = args.velocity_scaling
        goal.acceleration_scaling = args.acceleration_scaling

        # Action 的发送、接收结果都是异步 Future；CLI 用 Event 配合 spin_once
        # 等待，期间仍让 ROS 处理反馈和网络回调。
        done = threading.Event()
        outcome = {}
        def feedback_cb(msg):
            print(f"[{msg.feedback.phase}] {msg.feedback.progress * 100.0:.1f}%")
        send_future = node.client.send_goal_async(goal, feedback_callback=feedback_cb)
        send_future.add_done_callback(lambda _f: done.set())
        while not done.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
        gh = send_future.result()
        if not gh.accepted:
            raise RuntimeError('goal rejected')
        done.clear()
        result_future = gh.get_result_async()
        result_future.add_done_callback(lambda _f: done.set())
        while not done.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
        result = result_future.result().result
        print(f'success={result.success}')
        print(result.message)
        print(f'trajectory_points={len(result.trajectory.points)}')
    finally:
        node.destroy_node()
        rclpy.shutdown()
