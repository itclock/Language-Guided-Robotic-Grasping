"""Measured jaw-state publisher using the existing ROS bridge.

No TCP, robot command, action goal, model inference, or cached-state fallback.
The control server owns the ordinary /joint_states publisher; this
class just replaces its fixed-open planning-only gripper fields.
"""

import json
import threading
import time

from sensor_msgs.msg import JointState
from robot_control_interfaces.srv import RobotPlatformCall

from .wsg_jaw_state import JawStateStream, MAX_STATUS_AGE_SEC


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('WSG_DUPLICATE_STATUS_FIELD')
        result[key] = value
    return result


class WsgPlanningPublisher:
    def __init__(self, node, state_store, *, bridge_service, callback_group,
                 monotonic=time.monotonic):
        self.node, self.state = node, state_store
        self.clock = monotonic
        self.client = node.create_client(RobotPlatformCall, bridge_service,
                                         callback_group=callback_group)
        self.stream = JawStateStream()
        self.pending = None
        self.lock = threading.Lock()
        self.last_error = None
        self.published_count = 0

    def _warn(self, code):
        # Log state transitions, not a new warning on every 20 Hz tick.
        if code != self.last_error:
            self.node.get_logger().warning('WSG planning state withheld: ' + code)
        self.last_error = code

    def _retire(self):
        if self.pending is not None:
            future = self.pending[0]
            self.client.remove_pending_request(future)
            if not future.done():
                future.cancel()
            self.pending = None

    def tick(self, publisher):
        # Reentrant ROS timers must not create parallel status requests.
        if not self.lock.acquire(blocking=False):
            return
        try:
            snapshot = self.state.snapshot()
            if not snapshot.valid:
                self._retire()
                self._warn('COMMANDED_STATE_INVALID')
                return
            now = self.clock()
            if self.pending is not None:
                future, sent_at, stamp, arm_at_send = self.pending
                if future.done():
                    self.pending = None
                    try:
                        response = future.result()
                        if response is None or response.success is not True:
                            raise ValueError('WSG_BRIDGE_READ_FAILED')
                        status = json.loads(response.payload_json, object_pairs_hook=_unique_object)
                        if (snapshot.joint_names != arm_at_send.joint_names
                                or snapshot.positions != arm_at_send.positions):
                            raise ValueError('COMMANDED_STATE_CHANGED_DURING_READ')
                        fields = self.stream.accept(
                            status, snapshot.joint_names, snapshot.positions,
                            sent_at=sent_at, received_at=now)
                        message = JointState()
                        # Earliest local observation time, never a fresh stamp
                        # for an old cached Unity jaw reading.
                        message.header.stamp = stamp
                        message.name = list(fields['joint_names'])
                        message.position = list(fields['positions'])
                        publisher.publish(message)
                        self.published_count += 1
                        self.last_error = None
                    except Exception as exc:
                        code = str(exc) if isinstance(exc, ValueError) else 'WSG_BRIDGE_EXCEPTION'
                        self._warn(code)
                        if self.stream.session_changed:
                            self.state.invalidate('wsg_runtime_session_changed')
                            return
                elif now - sent_at > MAX_STATUS_AGE_SEC:
                    self._retire()
                    self._warn('WSG_STATUS_TIMEOUT')
                else:
                    return
            if not self.client.service_is_ready():
                self._warn('WSG_BRIDGE_NOT_READY')
                return
            if self.stream.session_changed:
                self._warn('WSG_SESSION_CHANGED_RESYNC_REQUIRED')
                return
            request = RobotPlatformCall.Request()
            request.service = 'gripper/get_status'
            request.payload_json = '{}'
            request.timeout_sec = MAX_STATUS_AGE_SEC
            sent_at = self.clock()
            stamp = self.node.get_clock().now().to_msg()
            self.pending = (self.client.call_async(request), sent_at, stamp, snapshot)
        finally:
            self.lock.release()

    def close(self):
        with self.lock:
            self._retire()
