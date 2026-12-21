'''请求 /robot_home 的简洁命令行入口。

Home 并非直接写六个关节角：服务端会从当前 CommandedState 规划一条避障轨迹，
再交给唯一执行器发送，因此仍受同一套超时、停止和状态失效规则保护。
'''

import argparse
import sys

import rclpy
from rclpy.node import Node

from robot_control_interfaces.srv import RobotHome


def main():
    parser = argparse.ArgumentParser(
        description='Plan and execute a collision-aware joint-space motion to the configured robot home pose.'
    )
    parser.add_argument('--service', default='/robot_home')
    parser.add_argument('--wait-timeout', type=float, default=10.0)
    args = parser.parse_args()

    rclpy.init()
    node = Node('robot_home_cli')
    try:
        client = node.create_client(RobotHome, args.service)
        if not client.wait_for_service(timeout_sec=args.wait_timeout):
            raise RuntimeError(f'{args.service} service unavailable')

        future = client.call_async(RobotHome.Request())
        rclpy.spin_until_future_complete(node, future)
        response = future.result()
        if response is None:
            raise RuntimeError(f'{args.service} returned no response')

        print(f'success={response.success}')
        print(response.message)
        if not response.success:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise SystemExit(2)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
