# Showcase copy: local network defaults replaced by loopback.
'''一键启动完整 ROS 侧链路。

启动顺序写在同一个 LaunchDescription 中，由 ROS 自动发现服务：状态发布器和
move_group 提供模型/规划能力，plan backend 封装规划，executor 独占 Unity，
control_server 管理可信起点，orchestrator 串联感知抓取。
'''

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    unity_host = LaunchConfiguration('unity_host')
    unity_port = LaunchConfiguration('unity_port')
    default_backend = LaunchConfiguration('default_backend')
    crog_host = LaunchConfiguration('crog_host')
    crog_port = LaunchConfiguration('crog_port')
    vlg_host = LaunchConfiguration('vlg_host')
    vlg_port = LaunchConfiguration('vlg_port')

    # 由同一份 URDF/SRDF/kinematics/joint_limits 生成 move_group 与规划后端参数，
    # 避免两个节点看到不一致的机器人模型。
    moveit_config = (
        MoveItConfigsBuilder('ur3_gripper', package_name='robot_openloop_moveit_config')
        .robot_description(file_path='urdf/ur3_gripper.urdf.xacro')
        .robot_description_semantic(file_path='srdf/ur3_gripper.srdf.xacro')
        .robot_description_kinematics(file_path='config/kinematics.yaml')
        .joint_limits(file_path='config/joint_limits.yaml')
        .sensors_3d(file_path='config/sensors_3d.yaml')
        .planning_pipelines(pipelines=['ompl'])
        .planning_scene_monitor(
            publish_planning_scene=True,
            publish_geometry_updates=True,
            publish_state_updates=False,
            publish_transforms_updates=True,
            publish_robot_description=True,
            publish_robot_description_semantic=True,
        )
        .to_moveit_configs()
    )

    planner_yaml = os.path.join(get_package_share_directory('robot_moveit_backend'), 'config', 'planner.yaml')
    executor_yaml = os.path.join(get_package_share_directory('robot_openloop_executor'), 'config', 'executor.yaml')
    control_yaml = os.path.join(get_package_share_directory('robot_control_server'), 'config', 'control_server.yaml')
    grasp_yaml = os.path.join(
        get_package_share_directory('robot_grasp_orchestrator'), 'config', 'orchestrator.yaml'
    )

    # 三个 TCP 端点都可在 ros2 launch 命令行覆盖，不必修改源码或 YAML。
    return LaunchDescription([
        DeclareLaunchArgument('unity_host', default_value='127.0.0.1'),
        DeclareLaunchArgument('unity_port', default_value='5005'),
        DeclareLaunchArgument('default_backend', default_value='crog'),
        DeclareLaunchArgument('crog_host', default_value='127.0.0.1'),
        DeclareLaunchArgument('crog_port', default_value='5007'),
        DeclareLaunchArgument('vlg_host', default_value='127.0.0.1'),
        DeclareLaunchArgument('vlg_port', default_value='5009'),
        Node(
            package='robot_state_publisher', executable='robot_state_publisher',
            output='screen', parameters=[moveit_config.robot_description],
        ),
        Node(
            package='moveit_ros_move_group', executable='move_group', name='move_group',
            output='screen', parameters=[
                moveit_config.to_dict(),
                {
                    'octomap_frame': 'base_link',
                    'octomap_resolution': 0.01,
                    # Joint states are published at 20 Hz.  MoveIt's default
                    # 50 ms ShapeMask lookup window is therefore exactly one
                    # nominal period and can expire on ordinary scheduler
                    # jitter.  Keep the cloud's exact capture timestamp, but
                    # allow five periods for robot collision-link TF to arrive.
                    'robot_description_planning.shape_transform_cache_lookup_wait_time': 0.25,
                },
            ],
        ),
        Node(
            package='robot_moveit_backend', executable='moveit_plan_server', name='robot_moveit_backend',
            output='screen', parameters=[
                planner_yaml,
                moveit_config.robot_description,
                moveit_config.robot_description_semantic,
                moveit_config.robot_description_kinematics,
                moveit_config.joint_limits,
            ],
        ),
        Node(
            package='robot_openloop_executor', executable='open_loop_executor', name='robot_openloop_executor',
            output='screen', parameters=[
                executor_yaml,
                {'unity_host': unity_host},
                {'unity_port': unity_port},
            ],
        ),
        Node(
            package='robot_control_server', executable='control_server', name='robot_control_server',
            output='screen', parameters=[control_yaml],
        ),
        Node(
            package='robot_grasp_orchestrator', executable='grasp_orchestrator',
            name='robot_grasp_orchestrator', output='screen', parameters=[
                grasp_yaml,
                {'default_backend': default_backend},
                {'crog_host': crog_host},
                {'crog_port': crog_port},
                {'vlg_host': vlg_host},
                {'vlg_port': vlg_port},
            ],
        ),
    ])
