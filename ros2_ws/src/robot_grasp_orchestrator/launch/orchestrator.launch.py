# Showcase copy: local network defaults replaced by loopback.
'''单独启动抓取编排器；桥接、MoveIt 及所选 CROG/VLG 服务需已就绪。'''

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_backend = LaunchConfiguration('default_backend')
    vlg_host = LaunchConfiguration('vlg_host')
    vlg_port = LaunchConfiguration('vlg_port')
    config = os.path.join(
        get_package_share_directory('robot_grasp_orchestrator'),
        'config',
        'orchestrator.yaml',
    )
    return LaunchDescription([
        DeclareLaunchArgument('default_backend', default_value='crog'),
        DeclareLaunchArgument('vlg_host', default_value='127.0.0.1'),
        DeclareLaunchArgument('vlg_port', default_value='5009'),
        Node(
            package='robot_grasp_orchestrator',
            executable='grasp_orchestrator',
            name='robot_grasp_orchestrator',
            output='screen',
            parameters=[
                config,
                {'default_backend': default_backend},
                {'vlg_host': vlg_host},
                {'vlg_port': vlg_port},
            ],
        ),
    ])
