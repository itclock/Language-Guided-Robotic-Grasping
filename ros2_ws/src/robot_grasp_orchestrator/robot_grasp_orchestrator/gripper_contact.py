"""Metre-valued WSG contact configuration and bounded command waiting.

Installed as gripper_contact.py. Never changes the 45/30/120s gates, accepts
angle-valued 2F settings, or substitutes metadata for real bilateral contact.
"""
import math
import struct

from robot_control_server.wsg_jaw_state import decode_jaw_status
from robot_control_server.wsg_joint_state import measured_jaw_m


CONTACT_POLICY = 'finite_visible_pad_same_body_20_steps'
CONTACT_FIELDS = ('maximum_pad_penetration_m', 'closure_speed_m_sec', 'contact_command_timeout_sec')
TRAVEL_M = struct.unpack('<f', struct.pack('<f', .055))[0]
NO_GRASP_PREFIX = 'WSG_NO_GRASP: '
NO_GRASP_REASONS = frozenset(('CONTACT_NOT_STABLE', 'UNSUPPORTED_HOLD_EXCURSION',
                             'NO_BILATERAL_CONTACT_AT_END_OF_STROKE', 'CONTACT_LOST_AFTER_ATTACHMENT'))


class GraspNotEstablished(RuntimeError):
    """A completed unsuccessful grasp; not a transport timeout or attachment."""


def grasp_attempt_result(status, command_id, expected_object_handle):
    """None while pending, 'held' or 'no_grasp' only for this stopped command.

    A quality result supplies no attachment permission. The plan owner ends
    an unsuccessful closing attempt without submitting the frozen lift.
    """
    raise_if_gripper_fault(status)
    if (type(command_id) is not int or type(status.get('last_command_id')) is not int
            or status['last_command_id'] != command_id):
        return None
    if status.get('ready') is not True or status.get('moving') is not False:
        return None
    decode_jaw_status(status)
    if status.get('attached') is True:
        if (status.get('contact_execution_supported') is not True or
                status.get('attached_object_handle') != expected_object_handle):
            raise RuntimeError('WSG_GRASP_RESULT_ATTACHMENT_MISMATCH')
        if str(status.get('message', '')).startswith(NO_GRASP_PREFIX):
            raise RuntimeError('WSG_CONTRADICTORY_NO_GRASP_RESULT')
        return 'held'
    message = status.get('message', '')
    if isinstance(message, str) and message.startswith(NO_GRASP_PREFIX):
        if (message[len(NO_GRASP_PREFIX):] not in NO_GRASP_REASONS or
                status.get('attached') is not False or
                status.get('attached_object_handle') != '' or
                status.get('contact_execution_supported') is not True):
            raise RuntimeError('WSG_INVALID_NO_GRASP_RESULT')
        return 'no_grasp'
    return None


def _real(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('WSG_CONTACT_INVALID_NUMBER: '+field)
    return float(value)


def _f32(value):
    try:
        value = struct.unpack('<f', struct.pack('<f', value))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError('WSG_CONTACT_INVALID_BINARY32') from exc
    if not math.isfinite(value):
        raise ValueError('WSG_CONTACT_NONFINITE_BINARY32')
    return value


def raise_if_gripper_fault(status):
    if not isinstance(status, dict):
        raise ValueError('WSG_GRIPPER_STATUS_REQUIRED')
    message = status.get('message', '')
    if isinstance(message, str) and message.startswith(('WSG_FAULT:', 'CONTACT_REJECTED:', 'CONTACT_LOST:')):
        raise RuntimeError(message)


def contact_configuration(status):
    raise_if_gripper_fault(status)
    reading = decode_jaw_status(status)
    if status.get('contact_policy') != CONTACT_POLICY:
        raise ValueError('WSG_CONTACT_POLICY_MISMATCH')
    values = {key: _f32(_real(status.get(key), key)) for key in CONTACT_FIELDS}
    limit, speed, budget = (values[key] for key in CONTACT_FIELDS)
    if not 0. <= limit <= _f32(.0008):
        raise ValueError('WSG_CONTACT_PENETRATION_EXCEEDS_0_8_MM_PER_SIDE')
    if not 0. < speed <= _f32(.02):
        raise ValueError('WSG_CONTACT_SPEED_OUTSIDE_MODEL_LIMIT')
    # Match the owning C# float arithmetic, not a stricter decimal/double
    # re-evaluation of an otherwise identical displayed setting.
    required = _f32(_f32(TRAVEL_M/speed)+2.5)
    if not required <= budget <= 120.:
        raise ValueError('WSG_CONTACT_DEADLINE_DOES_NOT_COVER_TRAVEL')
    values['runtime_session_id'] = reading.session
    return values


def require_contact_configuration(status, expected):
    if contact_configuration(status) != expected:
        raise ValueError('WSG_CONTACT_CONFIGURATION_OR_SESSION_CHANGED')


def contact_wait_timeout(config):
    # Local transport allowance only, not a Unity deadline/monitor extension.
    return config['contact_command_timeout_sec']+2.


def position_wait_timeout(status, config, position, *, minimum_sec=5.):
    position = _real(position, 'normalized position')
    if not 0. <= position <= 1.:
        raise ValueError('WSG_NORMALIZED_POSITION_OUTSIDE_0_1')
    minimum = _real(minimum_sec, 'minimum timeout')
    if not 0. < minimum <= 120.:
        raise ValueError('WSG_POSITION_TIMEOUT_OUTSIDE_EXECUTION_WINDOW')
    reading = decode_jaw_status(status)
    goal = measured_jaw_m(_f32(TRAVEL_M*_f32(1.-_f32(position))))
    distance = max(abs(reading.left_m-goal), abs(reading.right_m-goal))
    # A complete stroke is bounded by the controller's actual advertised
    # deadline. Do not blindly assign the old five seconds to every move.
    estimated = distance/config['closure_speed_m_sec']+2.5+2.
    return max(minimum, min(contact_wait_timeout(config), estimated))


def command_complete(status, command_id, attach_target, expected_object_handle=''):
    raise_if_gripper_fault(status)
    if type(status.get('last_command_id')) is not int or status['last_command_id'] != command_id:
        return False
    if status.get('ready') is not True:
        return False
    decode_jaw_status(status)
    if attach_target:
        if str(status.get('message', '')).startswith(NO_GRASP_PREFIX):
            return grasp_attempt_result(status, command_id, expected_object_handle) == 'no_grasp'
        # A proven hold may report residual jaw motion during settling. That
        # does not revoke its actual bilateral proof or delay the frozen lift.
        return (status.get('attached') is True and status.get('contact_execution_supported') is True
                and status.get('attached_object_handle') == expected_object_handle)
    return status.get('moving') is False
