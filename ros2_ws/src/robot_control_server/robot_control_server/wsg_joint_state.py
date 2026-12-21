"""Package-local measured WSG coordinates; no staging/model-file dependency.

The same implementation is imported by offline planning checks and installed
ROS bridge. CommandedState remains the original six UR3 joints.
"""
import math
import struct

from .tool_profile import ToolProfile


ARM_JOINTS = (
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
)


def _number(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(field + ' must be a finite real number')
    return float(value)


def measured_jaw_m(value):
    """Decode the owning Unity binary32 representation, never clip a travel."""
    value = _number(value, 'measured jaw travel')
    try:
        decoded = struct.unpack('<f', struct.pack('<f', value))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError('Measured jaw travel cannot be represented as binary32') from exc
    upper = struct.unpack('<f', struct.pack('<f', .055))[0]
    if not math.isfinite(decoded) or not 0. <= decoded <= upper:
        raise ValueError('Measured jaw travel outside the WSG source joint limits')
    return decoded


def planning_joint_state(arm_names, arm_positions, *, left_m, right_m):
    """Append two independent metre readings to the six commanded rad values."""
    names = tuple(arm_names)
    if len(names) != 6 or len(set(names)) != 6 or set(names) != set(ARM_JOINTS):
        raise ValueError('Exactly the original six commandable UR3 joints required')
    if len(arm_positions) != 6:
        raise ValueError('Six UR3 positions required')
    arm = tuple(_number(value, 'UR3 position') for value in arm_positions)
    profile = ToolProfile()
    right, left = measured_jaw_m(right_m), measured_jaw_m(left_m)
    return {
        'joint_names': names + (profile.right_joint, profile.left_joint),
        'positions': arm + (right, left),
        'commanded_joint_names': names,
        'planning_only_joint_names': (profile.right_joint, profile.left_joint),
        'position_units': ('rad',) * 6 + ('m', 'm'),
        'formal_deployment': False,
        'execution_authorized': False,
    }
