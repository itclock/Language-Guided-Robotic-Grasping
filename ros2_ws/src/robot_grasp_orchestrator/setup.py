from glob import glob
from setuptools import find_packages, setup

package_name = 'robot_grasp_orchestrator'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='RobotPlatform User',
    maintainer_email='user@example.com',
    description='Safety-gated Unity, CROG/VL-Grasp and MoveIt grasp orchestration',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'grasp_orchestrator = robot_grasp_orchestrator.orchestrator_node:main',
        'grasp_cli = robot_grasp_orchestrator.grasp_cli:main',
        'grasp_preflight = robot_grasp_orchestrator.preflight_cli:main',
        'fixed_contact_diagnostic = robot_grasp_orchestrator.fixed_contact_diagnostic:main',
        'tool0_calibration = robot_grasp_orchestrator.tool0_calibration_cli:main',
        'tool0_motion_calibration = robot_grasp_orchestrator.tool0_motion_calibration_cli:main',
        'crog_ping = robot_grasp_orchestrator.crog_ping:main',
        'vlg_ping = robot_grasp_orchestrator.vlg_ping:main',
        'planner_smoke = robot_grasp_orchestrator.planner_smoke:main',
    ]},
)
