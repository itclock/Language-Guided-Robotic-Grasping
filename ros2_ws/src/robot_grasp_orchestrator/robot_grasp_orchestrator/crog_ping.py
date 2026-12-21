# Showcase copy: local network defaults replaced by loopback.
'''从 ROS/VMware 检查 Windows CROG 服务的连通性和模型信息。'''

import argparse
import json
import sys

from .crog_client import CrogTcpClient


def main(args=None):
    parser = argparse.ArgumentParser(description='Check the Windows CROG TCP service from ROS Linux')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=5007)
    parser.add_argument('--timeout', type=float, default=5.0)
    parsed = parser.parse_args(args=args)
    try:
        client = CrogTcpClient(parsed.host, parsed.port)
        result = {
            'ping': client.ping(timeout=parsed.timeout),
            'info': client.request('crog/get_info', {}, timeout=parsed.timeout),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f'CROG check failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
