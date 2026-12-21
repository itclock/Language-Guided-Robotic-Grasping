'''RobotPlatform 长度前缀 JSON 协议的纯函数实现。

TCP 只保证有序字节流，不保留消息边界；每条 UTF-8 JSON 前使用 4 字节大端长度。
业务 payload 再放入 ``payload_json``，使 Unity JsonUtility 和 Python 共用固定 envelope。
'''

import json
import struct
import time
from typing import Any, Dict

PROTOCOL_VERSION = 1
DEFAULT_MAX_PACKET_SIZE = 4 * 1024 * 1024


def encode_envelope(envelope: Dict[str, Any]) -> bytes:
    '''把 envelope 编码为 ``长度头 + 紧凑 UTF-8 JSON``。'''
    body = json.dumps(envelope, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return struct.pack("!I", len(body)) + body


def encode_request(service: str, payload: Dict[str, Any], request_id: int) -> bytes:
    '''构造带唯一 request_id 和发送时间的请求帧。'''
    return encode_envelope({
        "version": PROTOCOL_VERSION,
        "type": "request",
        "service": service,
        "request_id": int(request_id),
        "timestamp": time.time(),
        "payload_json": json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
    })


def decode_payload_json(envelope: Dict[str, Any]) -> Dict[str, Any]:
    '''解析内层 payload；诊断时保留非对象或损坏原文，避免信息丢失。'''
    payload_json = envelope.get("payload_json", "{}")
    if not payload_json:
        return {}
    try:
        value = json.loads(payload_json)
        return value if isinstance(value, dict) else {"value": value}
    except json.JSONDecodeError:
        return {"raw_payload_json": payload_json}
