from setuptools import find_packages, setup
package_name = 'robot_openloop_executor'
setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/executor.yaml']),
        ('share/' + package_name + '/launch', ['launch/executor.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='RobotPlatform User',
    maintainer_email='user@example.com',
    description='RobotPlatform open-loop trajectory executor',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'open_loop_executor = robot_openloop_executor.executor_node:main',
    ]},
)
