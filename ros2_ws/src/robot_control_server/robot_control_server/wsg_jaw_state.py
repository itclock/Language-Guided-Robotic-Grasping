"""Measured WSG state at the installed ROS bridge boundary.

The existing degree-valued 2F status is deliberately not convertible here.
The jaw_* fields and runtime_session_id come from the live Unity WSG controller;
commanded width alone is never accepted as a measured jaw position.
"""

from dataclasses import dataclass
import math

from .tool_profile import ToolProfile
from .wsg_joint_state import measured_jaw_m, planning_joint_state


MAX_STATUS_AGE_SEC = .25


def finite_time(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('finite monotonic time required')
    return float(value)


@dataclass(frozen=True)
class JawMeasurement:
    session: str
    sequence: int
    left_m: float
    right_m: float


def decode_jaw_status(status):
    """Validate both readings before changing any stream cursor."""
    if not isinstance(status, dict) or status.get('ready') is not True:
        raise ValueError('WSG_NOT_READY')
    if status.get('gripper_model') != ToolProfile().model_id:
        raise ValueError('WSG_MODEL_MISMATCH')
    if type(status.get('jaw_state_schema')) is not int or status.get('jaw_state_schema') != 1:
        raise ValueError('WSG_MEASURED_METRE_FIELDS_REQUIRED')
    session = status.get('runtime_session_id')
    if not isinstance(session, str) or not session.strip() or len(session) > 128:
        raise ValueError('WSG_RUNTIME_SESSION_REQUIRED')
    sequence = status.get('jaw_measurement_sequence')
    if type(sequence) is not int or not 0 <= sequence < 2**63:
        raise ValueError('WSG_MEASUREMENT_SEQUENCE_REQUIRED')
    names, values = status.get('jaw_joint_names'), status.get('jaw_positions_m')
    profile = ToolProfile()
    expected = (profile.right_joint, profile.left_joint)
    if (not isinstance(names, (list, tuple)) or len(names) != 2
            or set(names) != set(expected) or len(set(names)) != 2
            or not isinstance(values, (list, tuple)) or len(values) != 2):
        raise ValueError('WSG_TWO_INDEPENDENT_JAWS_REQUIRED')
    by_name = dict(zip(names, values))
    return JawMeasurement(session, sequence,
                          measured_jaw_m(by_name[profile.left_joint]),
                          measured_jaw_m(by_name[profile.right_joint]))


class JawStateStream:
    """No cached restamping, default-open fallback, or automatic session reset."""

    def __init__(self):
        self.session = None
        self.sequence = -1
        self.session_changed = False

    def accept(self, status, arm_names, arm_positions, *, sent_at, received_at):
        sent, received = finite_time(sent_at), finite_time(received_at)
        if not 0. <= received - sent <= MAX_STATUS_AGE_SEC:
            raise ValueError('WSG_STATUS_STALE')
        reading = decode_jaw_status(status)
        if self.session is not None and reading.session != self.session:
            self.session_changed = True
        if self.session_changed:
            raise ValueError('WSG_SESSION_CHANGED_RESYNC_REQUIRED')
        if reading.sequence <= self.sequence:
            raise ValueError('WSG_MEASUREMENT_NOT_NEW')
        state = planning_joint_state(arm_names, arm_positions,
                                     left_m=reading.left_m, right_m=reading.right_m)
        self.session, self.sequence = reading.session, reading.sequence
        return state
