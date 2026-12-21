'''单独启动控制/CommandedState 层，主要用于分层调试。'''

from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    config = os.path.join(get_package_share_directory('robot_control_server'), 'config', 'control_server.yaml')
    return LaunchDescription([
        Node(package='robot_control_server', executable='control_server', name='robot_control_server', output='screen', parameters=[config])
    ])
