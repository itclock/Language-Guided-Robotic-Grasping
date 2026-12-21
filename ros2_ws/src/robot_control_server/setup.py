from setuptools import find_packages, setup
package_name = 'robot_control_server'
setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/control_server.yaml']),
        ('share/' + package_name + '/launch', ['launch/control_server.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='RobotPlatform User',
    maintainer_email='user@example.com',
    description='RobotPlatform open-loop control orchestrator',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'control_server = robot_control_server.control_server:main',
        'move_to_pose_cli = robot_control_server.move_to_pose_cli:main',
        'plan_pose_cli = robot_control_server.plan_pose_cli:main',
        'robot_home = robot_control_server.robot_home_cli:main',
    ]},
)
