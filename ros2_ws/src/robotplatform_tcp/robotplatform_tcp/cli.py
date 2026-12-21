'''直接连接 Unity 的底层诊断命令。

正常运行整套 ROS 链路时不要使用 joint/stop 子命令，因为执行器必须是 5005
端口的唯一连接所有者；本工具主要用于执行器未启动时做 ping/info/status 排障。
'''

import argparse
import json
import sys

from .client import RobotPlatformTcpClient


def main() -> None:
    '''解析子命令、执行一次请求，并把完整协议响应打印成便于检查的 JSON。'''
    parser = argparse.ArgumentParser(description="RobotPlatform TCP diagnostic client")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=5005)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ping")
    sub.add_parser("info")
    sub.add_parser("status")
    joint = sub.add_parser("joint")
    joint.add_argument("positions", nargs="+", type=float)
    joint.add_argument("--names", nargs="*", default=[])
    joint.add_argument("--command-id", type=int, default=1)
    stop = sub.add_parser("stop")
    stop.add_argument("--command-id", type=int, default=1)
    args = parser.parse_args()

    client = RobotPlatformTcpClient(args.host, args.port)
    try:
        if args.command == "ping":
            result = client.ping()
        elif args.command == "info":
            result = client.get_info()
        elif args.command == "status":
            result = client.get_status()
        elif args.command == "joint":
            result = client.set_joint_command(args.names, args.positions, args.command_id)
        elif args.command == "stop":
            result = client.soft_stop(args.command_id)
        else:
            raise RuntimeError("unsupported command")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
    finally:
        client.close()
