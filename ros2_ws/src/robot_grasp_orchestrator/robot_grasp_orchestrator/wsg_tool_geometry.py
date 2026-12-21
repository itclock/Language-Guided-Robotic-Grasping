"""WSG flat-pad tool conversion consumed by the actual ROS-node derivative.

No target identity, ranking, network or execution authority. Static axis ID is
NOT the current-session tool0 calibration ID; the normal runtime calibration
and monitor gates are retained by the owning orchestrator.
"""
import math
import struct


MODEL_ID = 'WSG-50-110-flat-pad'
CENTER_REFERENCE = 'midpoint_between_visible_inner_pad_faces_at_measured_travel'
AXIS_PROFILE_ID = 'wsg_50_110_tool0_axes_v1'
PAD_HALF_APPROACH_M = .009991001337766647
MINIMUM_WIDTH_M = .005
MAXIMUM_WIDTH_M = .115


def _real(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('WSG finite number required: ' + field)
    return float(value)


def _f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def require_width(width, configured_max=MAXIMUM_WIDTH_M):
    """Preserve the received width; config may restrict, never enlarge WSG.

    Model/Unity values cross a binary32 JSON boundary. Compare the nominal
    limits in that owning representation, not against a stricter decimal
    spelling. This is not a physical contact-gap allowance or width override.
    """
    width = _real(width, 'width')
    maximum = min(_real(configured_max, 'configured maximum'), _f32(MAXIMUM_WIDTH_M))
    # An exactly nominal config denotes the same binary32 physical limit.
    if configured_max == MAXIMUM_WIDTH_M:
        maximum = _f32(MAXIMUM_WIDTH_M)
    if not _f32(MINIMUM_WIDTH_M) <= width <= maximum:
        raise ValueError('WSG width is outside [0.005, min(configured maximum, 0.115)] m')
    return width


def pad_center_for_grasp(point, approach, depth):
    """FGC front = model point + approach * depth; subtract real pad half-span.

    Do not cap depth at the new ~20mm pad length. Depth is measured from the
    model point, not the physical finger length; the installed FGC decoder
    provides four classes (10/20/30/40mm) using float32 multiplication.
    """
    depth = _real(depth, 'depth')
    supported = {v for i in range(1, 5) for v in (i * .01, _f32(i * _f32(.01)))}
    if depth not in supported:
        raise ValueError('WSG depth is not from the checked FGC four-class profile')
    if not isinstance(point, (list, tuple)) or not isinstance(approach, (list, tuple)) or len(point) != 3 or len(approach) != 3:
        raise ValueError('WSG three-dimensional point/approach required')
    point = tuple(_real(v, 'point') for v in point)
    axis = tuple(_real(v, 'approach') for v in approach)
    norm = math.sqrt(sum(v*v for v in axis))
    if not math.isfinite(norm) or norm < 1.e-9:
        raise ValueError('WSG approach is degenerate')
    return [p + a * (depth - PAD_HALF_APPROACH_M) / norm for p, a in zip(point, axis)]


def validate_stationary_status(status):
    """Validate real WSG tool/metres while stationary, not an open certificate.

    Calibration may keep either real opening. Only the explicitly model-free
    diagnostic may plan an initial opening step from closed; normal model
    planning still calls validate_planning_status and requires actual open.
    """
    expected = {
        'gripper_model': MODEL_ID, 'tool_frame_id': 'tool0',
        'tool_coordinate_convention': 'ros_flu', 'grasp_center_reference': CENTER_REFERENCE,
    }
    if not isinstance(status, dict):
        raise ValueError('WSG status object required')
    for key, value in expected.items():
        if status.get(key) != value:
            raise ValueError('WSG tool contract mismatch: ' + key)
    if status.get('ready') is not True or status.get('moving') is not False:
        raise ValueError('WSG gripper must be ready and stationary for planning')
    position = _real(status.get('position'), 'normalized position')
    if not 0. <= position <= 1.:
        raise ValueError('WSG normalized command must be within [0,1]')
    if abs(_real(status.get('max_opening_m'), 'maximum opening') - MAXIMUM_WIDTH_M) > 1.e-6:
        raise ValueError('WSG maximum opening must be 0.115 m')
    if status.get('grasp_center_is_opening_dependent') is not True:
        raise ValueError('WSG measured center dependency required')
    for key, expected_axis in (
        ('approach_axis_tool0_flu', (0., 0., 1.)),
        ('closing_axis_tool0_flu_undirected', (1., 0., 0.)),
        ('binormal_axis_tool0_flu_undirected', (0., 1., 0.)),
    ):
        axis = status.get(key)
        if (not isinstance(axis, (tuple, list)) or len(axis) != 3
                or any(abs(_real(v, key) - expected_axis[i]) > 1.e-6 for i, v in enumerate(axis))):
            raise ValueError('WSG tool axis mismatch: ' + key)
    if (status.get('tool_axis_calibration_id') != AXIS_PROFILE_ID
            or status.get('tool_axis_calibration_status') != 'editor_evidence_required_for_execution'):
        raise ValueError('WSG_AXIS_EVIDENCE_REQUIRED: candidate metadata is not a runtime axis certificate')
    # Explicit independent live fields, not a normalized command or mimic.
    from robot_control_server.wsg_jaw_state import decode_jaw_status
    decode_jaw_status(status)
    return AXIS_PROFILE_ID


def validate_planning_status(status):
    """Normal CROG/VLG planning still requires the actual jaws to be open."""
    profile=validate_stationary_status(status)
    from robot_control_server.wsg_jaw_state import decode_jaw_status
    reading=decode_jaw_status(status)
    if status['position'] > .02:
        raise ValueError('WSG planning requires the gripper open')
    if min(reading.left_m, reading.right_m) < _f32(.055) - .02 * .055:
        raise ValueError('WSG measured jaws are not open for environment planning')
    return profile


def require_contact_execution(status):
    """Reject partial integration before opening, descending or arming motion.

    A compiled/status-capable WSG is not automatically a contact executor.
    This check adds no authority; plan/calibration/session/monitor validation
    still follows, and only the fully integrated Unity controller may enable
    its capability after native contact/carry callbacks are connected.
    """
    if (not isinstance(status, dict) or status.get('gripper_model') != MODEL_ID
            or status.get('contact_execution_supported') is not True):
        raise ValueError('WSG_CONTACT_EXECUTION_NOT_INTEGRATED')
