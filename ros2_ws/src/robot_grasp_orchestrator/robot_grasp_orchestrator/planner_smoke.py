'''MoveIt 后端的无运动冒烟测试。

先规划 0.01 rad 的关节目标，再以 FK 当前位姿向上 5 mm 规划 Cartesian 路径。
成功只表示两类规划接口可用；本脚本不会调用轨迹执行 Action。
'''

import copy
import sys

import rclpy
from moveit_msgs.msg import MoveItErrorCodes, RobotState
from moveit_msgs.srv import GetPositionFK
from rclpy.node import Node
from sensor_msgs.msg import JointState

from robot_control_interfaces.srv import GetCommandedState, PlanMotion


def call(node, client, request, timeout, name):
    if not client.wait_for_service(timeout_sec=timeout):
        raise TimeoutError(f'{name} is unavailable')
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    if not future.done() or future.result() is None:
        raise TimeoutError(f'{name} timed out')
    return future.result()


def duration(trajectory):
    if not trajectory.points:
        return 0.0
    value = trajectory.points[-1].time_from_start
    return float(value.sec) + float(value.nanosec) * 1e-9


def main(args=None):
    rclpy.init(args=args)
    node = Node('robot_planner_smoke')
    state_client = node.create_client(GetCommandedState, '/robot_get_commanded_state')
    planner = node.create_client(PlanMotion, '/robot_plan_motion')
    fk_client = node.create_client(GetPositionFK, '/compute_fk')
    try:
        state = call(node, state_client, GetCommandedState.Request(), 10.0, '/robot_get_commanded_state')
        if not state.valid or not state.joint_names:
            raise RuntimeError('CommandedState is invalid')

        # 第一关：关节空间 OMPL，目标刻意非常接近当前状态。
        ompl = PlanMotion.Request()
        ompl.use_joint_target = True
        ompl.target_joint_names = list(state.joint_names)
        ompl.target_joint_positions = list(state.positions)
        ompl.target_joint_positions[0] += 0.01
        ompl.start_joint_names = list(state.joint_names)
        ompl.start_joint_positions = list(state.positions)
        ompl.planning_time = 5.0
        ompl.velocity_scaling = 0.05
        ompl.acceleration_scaling = 0.05
        ompl.planning_mode = PlanMotion.Request.PLANNING_MODE_OMPL
        ompl_result = call(node, planner, ompl, 15.0, '/robot_plan_motion (OMPL)')
        if not ompl_result.success:
            raise RuntimeError(f'OMPL smoke failed: {ompl_result.message}')
        print(
            f'OMPL_PLAN_ONLY_OK points={len(ompl_result.trajectory.points)} '
            f'duration={duration(ompl_result.trajectory):.4f}s'
        )

        # 先用相同起点求 tool0 的真实 FK，再构造 5 mm 的局部测试位移，
        # 避免在冒烟测试中硬编码一个可能不可达的笛卡尔坐标。
        fk = GetPositionFK.Request()
        fk.header.frame_id = 'base_link'
        fk.fk_link_names = ['tool0']
        fk.robot_state = RobotState()
        fk.robot_state.joint_state = JointState()
        fk.robot_state.joint_state.name = list(state.joint_names)
        fk.robot_state.joint_state.position = list(state.positions)
        fk_result = call(node, fk_client, fk, 10.0, '/compute_fk')
        if fk_result.error_code.val != MoveItErrorCodes.SUCCESS or not fk_result.pose_stamped:
            raise RuntimeError(f'FK failed with MoveIt code {fk_result.error_code.val}')

        # 第二关：Cartesian 路径必须至少覆盖 98%，仍然只返回轨迹。
        cartesian = PlanMotion.Request()
        cartesian.target_pose = copy.deepcopy(fk_result.pose_stamped[0])
        cartesian.target_pose.pose.position.z += 0.005
        cartesian.use_joint_target = False
        cartesian.start_joint_names = list(state.joint_names)
        cartesian.start_joint_positions = list(state.positions)
        cartesian.planning_time = 5.0
        cartesian.velocity_scaling = 0.05
        cartesian.acceleration_scaling = 0.05
        cartesian.planning_mode = PlanMotion.Request.PLANNING_MODE_CARTESIAN
        cartesian.cartesian_eef_step = 0.005
        cartesian.cartesian_jump_threshold = 0.0
        cartesian.cartesian_min_fraction = 0.98
        cartesian.cartesian_avoid_collisions = True
        cartesian_result = call(node, planner, cartesian, 15.0, '/robot_plan_motion (Cartesian)')
        if not cartesian_result.success:
            raise RuntimeError(f'Cartesian smoke failed: {cartesian_result.message}')
        print(
            f'CARTESIAN_PLAN_ONLY_OK fraction={cartesian_result.cartesian_fraction:.4f} '
            f'points={len(cartesian_result.trajectory.points)} '
            f'duration={duration(cartesian_result.trajectory):.4f}s'
        )
        print('NO_MOTION_COMMAND_SENT')
        return 0
    except Exception as exc:
        print(f'PLANNER_SMOKE_FAILED: {exc}', file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
