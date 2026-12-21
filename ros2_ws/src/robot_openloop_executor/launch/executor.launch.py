# Showcase copy: local network defaults replaced by loopback.
'''单独启动 Unity TCP 唯一连接所有者，并允许覆盖 Windows 地址。'''

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('unity_host', default_value='127.0.0.1'),
        DeclareLaunchArgument('unity_port', default_value='5005'),
        Node(
            package='robot_openloop_executor',
            executable='open_loop_executor',
            name='robot_openloop_executor',
            output='screen',
            parameters=[
                {'unity_host': LaunchConfiguration('unity_host')},
                {'unity_port': LaunchConfiguration('unity_port')},
            ],
        ),
    ])
