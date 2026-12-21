# Showcase copy: local network defaults replaced by loopback.
'''Check the Windows VLG service without running model inference.'''

import argparse
import json
import sys

from .vlg_client import VlgTcpClient


def main(args=None):
    parser = argparse.ArgumentParser(
        description='Check the Windows VL-Grasp TCP service from ROS Linux'
    )
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=5009)
    parser.add_argument('--timeout', type=float, default=5.0)
    parsed = parser.parse_args(args=args)
    try:
        client = VlgTcpClient(parsed.host, parsed.port)
        result = {
            'ping': client.ping(timeout=parsed.timeout),
            'info': client.get_info(timeout=parsed.timeout),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f'VLG check failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
