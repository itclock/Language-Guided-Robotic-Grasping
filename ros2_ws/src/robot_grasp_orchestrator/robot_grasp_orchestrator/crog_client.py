'''CROG 推理服务的轻量 TCP 客户端。

协议与 Unity RobotPlatform 保持一致：每个 JSON 包前放 4 字节大端长度，
这样 ROS 编排器不需要额外引入 HTTP 框架。当前服务端一次只处理一个 GPU
推理请求；本类也用锁保护 request_id，避免多个 ROS 回调产生重复编号。
'''

import json
import socket
import struct
import threading
from typing import Dict


class CrogTcpClient:
    """One-request-at-a-time client for the CROG length-prefixed JSON service."""

    def __init__(self, host: str, port: int = 5007, max_packet_size: int = 8 * 1024 * 1024):
        self.host = str(host)
        self.port = int(port)
        self.max_packet_size = int(max_packet_size)
        self._request_id = 1
        self._lock = threading.Lock()

    @staticmethod
    def _recv_exact(sock: socket.socket, count: int) -> bytes:
        '''循环读取指定字节数；TCP 的一次 recv 不保证返回完整消息。'''
        data = bytearray()
        while len(data) < count:
            block = sock.recv(count - len(data))
            if not block:
                raise ConnectionError('CROG server closed the TCP connection')
            data.extend(block)
        return bytes(data)

    def request(self, service: str, payload: Dict[str, object], timeout: float = 30.0) -> dict:
        '''发送一个服务请求并验证响应编号、成功标志和 JSON 负载类型。'''
        with self._lock:
            request_id = self._request_id
            self._request_id += 1
        envelope = {
            'version': 1,
            'type': 'request',
            'service': str(service),
            'request_id': request_id,
            'payload_json': json.dumps(payload, separators=(',', ':'), ensure_ascii=False),
        }
        raw = json.dumps(envelope, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
        if len(raw) > self.max_packet_size:
            raise ValueError('CROG request exceeds packet-size limit')
        # CROG 请求不像 Unity 机器人控制那样需要持续流，因此每次请求使用短连接，
        # 可让服务端异常重启后下一次调用自然恢复。
        with socket.create_connection((self.host, self.port), timeout=float(timeout)) as sock:
            sock.settimeout(float(timeout))
            sock.sendall(struct.pack('!I', len(raw)) + raw)
            length = struct.unpack('!I', self._recv_exact(sock, 4))[0]
            if length <= 0 or length > self.max_packet_size:
                raise ValueError(f'Invalid CROG response length: {length}')
            response = json.loads(self._recv_exact(sock, length).decode('utf-8'))
        if int(response.get('request_id', -1)) != request_id:
            raise RuntimeError('CROG response request_id mismatch')
        if not response.get('success', False):
            raise RuntimeError(response.get('error', 'CROG inference failed'))
        payload_json = response.get('payload_json', '{}') or '{}'
        decoded = json.loads(payload_json)
        if not isinstance(decoded, dict):
            raise RuntimeError('CROG response payload is not a JSON object')
        return decoded

    def ping(self, timeout: float = 3.0) -> dict:
        '''只检查 Windows CROG 进程与 TCP 协议是否可达，不触发模型推理。'''
        return self.request('system/ping', {}, timeout=timeout)

    def infer(self, image_jpeg_base64: str, prompt: str, top_k: int = 5,
              quality_threshold: float = 0.4, timeout: float = 60.0) -> dict:
        '''提交 Unity JPEG 和英文目标描述，返回按质量排序的二维抓取候选。'''
        return self.request(
            'crog/infer',
            {
                'image_jpeg_base64': image_jpeg_base64,
                'prompt': prompt,
                'top_k': int(top_k),
                'quality_threshold': float(quality_threshold),
            },
            timeout=timeout,
        )
