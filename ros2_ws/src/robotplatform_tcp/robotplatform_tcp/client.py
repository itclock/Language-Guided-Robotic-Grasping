'''ROS 端持久 RobotPlatform TCP 客户端。

同一 Socket 同时承载同步 service response、50 Hz 关节命令 ACK 和异步状态 stream。
唯一接收线程持续排空 Socket，再按 type/request_id 分流；任何调用线程都不能自己
直接 recv，否则响应和 stream 会被抢读错配。
'''

import json
import queue
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from .protocol import DEFAULT_MAX_PACKET_SIZE, decode_payload_json, encode_request


@dataclass
class AsyncCommand:
    # 尚未收到 ACK 的轨迹采样命令，用于背压和超时检查。
    request_id: int
    command_id: int
    sent_monotonic: float


class RobotPlatformTcpClient:
    """Persistent client for RobotPlatform's length-prefixed JSON protocol.

    Responses and streams share one socket. A dedicated receiver thread drains
    the connection and dispatches response messages by request_id. Stream data
    is intentionally not part of the V0.1 control loop, but is still consumed
    and optionally exposed to callbacks so it cannot corrupt response matching.
    """

    def __init__(
        self,
        host: str,
        port: int = 5005,
        connect_timeout: float = 3.0,
        max_packet_size: int = DEFAULT_MAX_PACKET_SIZE,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.connect_timeout = float(connect_timeout)
        self.max_packet_size = int(max_packet_size)

        self._sock: Optional[socket.socket] = None
        self._sock_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._request_id_lock = threading.Lock()
        self._request_id = 1

        self._pending_sync_lock = threading.Lock()
        # 同步请求：request_id -> 容量为 1 的等待队列。
        self._pending_sync: Dict[int, queue.Queue] = {}

        self._pending_async_cv = threading.Condition()
        # 轨迹采样命令不逐条阻塞等待 ACK；通过条件变量统一限流/收尾。
        self._pending_async: Dict[int, AsyncCommand] = {}

        self._last_error_lock = threading.Lock()
        self._last_error: Optional[BaseException] = None
        self._stream_callbacks_lock = threading.Lock()
        self._stream_callbacks: Dict[str, List[Callable[[dict, dict], None]]] = {}

    @property
    def is_connected(self) -> bool:
        with self._sock_lock:
            return self._sock is not None

    @property
    def last_error(self) -> Optional[BaseException]:
        with self._last_error_lock:
            return self._last_error

    @property
    def pending_async_count(self) -> int:
        with self._pending_async_cv:
            return len(self._pending_async)

    def _set_last_error(self, exc: Optional[BaseException]) -> None:
        with self._last_error_lock:
            self._last_error = exc

    def clear_error(self) -> None:
        self._set_last_error(None)

    def _next_request_id(self) -> int:
        with self._request_id_lock:
            rid = self._request_id
            self._request_id += 1
            return rid

    def register_stream_callback(self, topic: str, callback: Callable[[dict, dict], None]) -> None:
        with self._stream_callbacks_lock:
            self._stream_callbacks.setdefault(topic, []).append(callback)

    def connect(self) -> None:
        '''建立连接并启动唯一接收线程；并发重复 connect 只保留一个 Socket。'''
        if self.is_connected:
            return
        sock = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
        sock.settimeout(None)
        with self._sock_lock:
            if self._sock is not None:
                sock.close()
                return
            self._sock = sock
        self._set_last_error(None)
        threading.Thread(target=self._reader_loop, args=(sock,), daemon=True).start()

    def ensure_connected(self) -> None:
        if not self.is_connected:
            self.connect()

    def close(self) -> None:
        '''关闭 Socket，并立即唤醒所有正在等待的同步/异步调用。'''
        with self._sock_lock:
            sock = self._sock
            self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        self._fail_all_pending(RuntimeError("TCP connection closed"))

    @staticmethod
    def _recv_exact(sock: socket.socket, count: int) -> bytes:
        data = bytearray()
        while len(data) < count:
            chunk = sock.recv(count - len(data))
            if not chunk:
                raise ConnectionError("TCP peer closed the connection")
            data.extend(chunk)
        return bytes(data)

    def _reader_loop(self, sock: socket.socket) -> None:
        # 此函数是唯一 recv 位置：先读 4 字节头，再完整读取一条 envelope。
        try:
            while True:
                header = self._recv_exact(sock, 4)
                payload_len = struct.unpack("!I", header)[0]
                if payload_len <= 0 or payload_len > self.max_packet_size:
                    raise ValueError(f"Invalid RobotPlatform payload length: {payload_len}")
                raw = self._recv_exact(sock, payload_len)
                envelope = json.loads(raw.decode("utf-8"))
                msg_type = envelope.get("type", "")
                if msg_type == "response":
                    self._dispatch_response(envelope)
                elif msg_type == "stream":
                    self._dispatch_stream(envelope)
        except BaseException as exc:
            self._set_last_error(exc)
            with self._sock_lock:
                if self._sock is sock:
                    self._sock = None
            try:
                sock.close()
            except OSError:
                pass
            self._fail_all_pending(exc)

    def _dispatch_response(self, envelope: dict) -> None:
        # 同一个 response 只能命中同步 waiter 或异步 ACK 表中的一个。
        request_id = int(envelope.get("request_id", -1))
        with self._pending_sync_lock:
            waiter = self._pending_sync.get(request_id)
        if waiter is not None:
            waiter.put(envelope)
            return

        with self._pending_async_cv:
            async_item = self._pending_async.pop(request_id, None)
            self._pending_async_cv.notify_all()

        if async_item is None:
            return

        payload = decode_payload_json(envelope)
        if not envelope.get("success", False):
            self._set_last_error(RuntimeError(
                "Asynchronous RobotPlatform request failed: "
                f"request_id={request_id}, command_id={async_item.command_id}, "
                f"error={envelope.get('error', '')}"
            ))
        elif envelope.get("service") == "robot/set_joint_command" and payload.get("accepted") is False:
            self._set_last_error(RuntimeError(
                f"RobotPlatform rejected command_id={async_item.command_id}"
            ))

    def _dispatch_stream(self, envelope: dict) -> None:
        topic = str(envelope.get("topic", ""))
        payload = decode_payload_json(envelope)
        with self._stream_callbacks_lock:
            callbacks = list(self._stream_callbacks.get(topic, []))
        for callback in callbacks:
            try:
                callback(envelope, payload)
            except Exception:
                # 诊断 stream 回调失败不能杀死唯一 TCP 接收线程。
                pass

    def _fail_all_pending(self, exc: BaseException) -> None:
        # 断线时所有 waiter 必须得到同一异常，否则调用线程会一直等到各自超时。
        with self._pending_sync_lock:
            pending_sync = list(self._pending_sync.values())
            self._pending_sync.clear()
        for waiter in pending_sync:
            waiter.put(exc)
        with self._pending_async_cv:
            self._pending_async.clear()
            self._pending_async_cv.notify_all()

    def _send_frame(self, frame: bytes) -> None:
        with self._sock_lock:
            sock = self._sock
        if sock is None:
            raise ConnectionError("TCP is not connected")
        try:
            # 多线程 sendall 必须串行，否则两个长度头/JSON 可能在字节层交错。
            with self._send_lock:
                sock.sendall(frame)
        except BaseException:
            self.close()
            raise

    def request(self, service: str, payload: dict, timeout: float = 2.0) -> dict:
        '''发送同步请求并只等待相同 request_id 的 response。'''
        self.ensure_connected()
        request_id = self._next_request_id()
        waiter: queue.Queue = queue.Queue(maxsize=1)
        with self._pending_sync_lock:
            self._pending_sync[request_id] = waiter
        try:
            self._send_frame(encode_request(service, payload, request_id))
            item = waiter.get(timeout=timeout)
            if isinstance(item, BaseException):
                raise item
            envelope = item
            if not envelope.get("success", False):
                raise RuntimeError(
                    f"RobotPlatform service {service} failed: {envelope.get('error', '')}"
                )
            return {"envelope": envelope, "payload": decode_payload_json(envelope)}
        except queue.Empty as exc:
            raise TimeoutError(
                f"Timeout waiting for RobotPlatform response: service={service}, request_id={request_id}"
            ) from exc
        finally:
            with self._pending_sync_lock:
                self._pending_sync.pop(request_id, None)

    def send_joint_command_async(
        self,
        joint_names: Sequence[str],
        positions_rad: Sequence[float],
        command_id: int,
        max_pending: int,
    ) -> int:
        '''异步发送轨迹采样点；达到 max_pending 时拒绝继续堆积。'''
        self.ensure_connected()
        with self._pending_async_cv:
            if len(self._pending_async) >= max_pending:
                raise RuntimeError(
                    f"Too many unacknowledged joint commands: {len(self._pending_async)} >= {max_pending}"
                )
            request_id = self._next_request_id()
            self._pending_async[request_id] = AsyncCommand(
                request_id=request_id,
                command_id=int(command_id),
                sent_monotonic=time.monotonic(),
            )
        payload = {
            "joint_names": list(joint_names),
            "positions_rad": [float(x) for x in positions_rad],
            "command_id": int(command_id),
        }
        try:
            self._send_frame(encode_request("robot/set_joint_command", payload, request_id))
        except BaseException:
            with self._pending_async_cv:
                self._pending_async.pop(request_id, None)
                self._pending_async_cv.notify_all()
            raise
        return request_id

    def check_async_health(self, max_ack_age_sec: float) -> None:
        '''检查接收线程错误和最老 ACK 年龄，在轨迹循环中快速失败。'''
        err = self.last_error
        if err is not None:
            raise RuntimeError(f"RobotPlatform TCP asynchronous error: {err}")
        now = time.monotonic()
        with self._pending_async_cv:
            if not self._pending_async:
                return
            oldest = min(x.sent_monotonic for x in self._pending_async.values())
        age = now - oldest
        if age > max_ack_age_sec:
            raise TimeoutError(
                f"Oldest joint-command ACK is {age:.3f}s old (limit {max_ack_age_sec:.3f}s)"
            )

    def wait_for_all_async(self, timeout: float) -> None:
        '''等待已发采样点全部确认，用于发送最终同步目标前建立顺序屏障。'''
        deadline = time.monotonic() + timeout
        with self._pending_async_cv:
            while self._pending_async:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError(
                        f"Timed out waiting for {len(self._pending_async)} asynchronous command ACK(s)"
                    )
                self._pending_async_cv.wait(timeout=remaining)
        self.check_async_health(max_ack_age_sec=max(timeout, 0.001))

    def ping(self, timeout: float = 2.0) -> dict:
        return self.request("system/ping", {}, timeout=timeout)

    def get_info(self, timeout: float = 2.0) -> dict:
        return self.request("robot/get_info", {}, timeout=timeout)

    def get_status(self, timeout: float = 2.0) -> dict:
        return self.request("robot/get_status", {}, timeout=timeout)

    def soft_stop(self, command_id: int, timeout: float = 2.0) -> dict:
        return self.request("robot/stop", {"command_id": int(command_id)}, timeout=timeout)

    def set_joint_command(
        self,
        joint_names: Sequence[str],
        positions_rad: Sequence[float],
        command_id: int,
        timeout: float = 2.0,
    ) -> dict:
        return self.request(
            "robot/set_joint_command",
            {
                "joint_names": list(joint_names),
                "positions_rad": [float(x) for x in positions_rad],
                "command_id": int(command_id),
            },
            timeout=timeout,
        )
