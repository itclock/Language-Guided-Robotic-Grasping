from setuptools import find_packages, setup

package_name = 'robotplatform_tcp'
setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/tcp.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='RobotPlatform User',
    maintainer_email='user@example.com',
    description='Reusable RobotPlatform TCP client',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'robotplatform_tcp_cli = robotplatform_tcp.cli:main',
        ],
    },
)
