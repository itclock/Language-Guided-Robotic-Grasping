"""Nominal WSG geometry shared by planning and measured-state decoding.

The values are planning metadata from the accepted simulation variant, not
hardware specifications or a substitute for actual bilateral contact checks.
The legacy metadata digest is stable compatibility data, not a live deployment
or contact-capability report; query Unity for current runtime capabilities.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def number(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(field+' must be a finite real number, not a boolean')
    return float(value)


def vector(value, field):
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(field+' must have three entries')
    return tuple(number(x, field) for x in value)


@dataclass(frozen=True)
class ToolProfile:
    model_id: str = 'WSG-50-110-flat-pad'
    coordinate_convention: str = 'ros_flu'
    tool_frame_id: str = 'tool0'
    left_joint: str = 'wsg_left_finger_joint'
    right_joint: str = 'wsg_finger_joint'
    minimum_opening_m: float = .005
    maximum_opening_m: float = .115
    maximum_travel_m_per_side: float = .055
    nominal_center_from_tool0_m: tuple = (0., 0., .144382999382)
    approach_axis_tool0: tuple = (0., 0., 1.)
    closing_axis_tool0: tuple = (1., 0., 0.)
    binormal_axis_tool0: tuple = (0., 1., 0.)
    grasp_center_reference: str = 'midpoint_between_visible_inner_pad_faces_at_measured_travel'

    def __post_init__(self):
        # One audited variant, not a user-overridable source of permissive
        # capabilities. A new model must get a new reviewed profile.
        for key, expected in [('minimum_opening_m', .005), ('maximum_opening_m', .115),
                              ('maximum_travel_m_per_side', .055)]:
            if number(getattr(self, key), key) != expected:
                raise ValueError('Unreviewed WSG profile limit: '+key)
        for key, expected in [('nominal_center_from_tool0_m', (0., 0., .144382999382)),
                              ('approach_axis_tool0', (0., 0., 1.)), ('closing_axis_tool0', (1., 0., 0.)),
                              ('binormal_axis_tool0', (0., 1., 0.))]:
            if not isinstance(getattr(self, key), tuple) or vector(getattr(self, key), key) != expected:
                raise ValueError('Unreviewed immutable WSG frame: '+key)
        for key, expected in [('model_id', 'WSG-50-110-flat-pad'), ('coordinate_convention', 'ros_flu'),
                              ('tool_frame_id', 'tool0'), ('left_joint', 'wsg_left_finger_joint'),
                              ('right_joint', 'wsg_finger_joint'), ('grasp_center_reference',
                              'midpoint_between_visible_inner_pad_faces_at_measured_travel')]:
            if getattr(self, key) != expected:
                raise ValueError('Unreviewed WSG identity/semantics: '+key)

    def width(self, value):
        width = number(value, 'predicted width')
        if not self.minimum_opening_m <= width <= self.maximum_opening_m:
            raise ValueError('Predicted width is outside the declared WSG opening; never clip/override it')
        return width

    def travel_for_width(self, value):
        return (self.width(value)-self.minimum_opening_m)/2

    def travel_for_position(self, value):
        position = number(value, 'normalized position')
        if not 0 <= position <= 1:
            raise ValueError('Normalized position outside [0,1]')
        return self.maximum_travel_m_per_side*(1-position)

    def _travel(self, value):
        travel = number(value, 'nominal slider travel')
        if not 0 <= travel <= self.maximum_travel_m_per_side:
            raise ValueError('Nominal slider travel outside source limits')
        return travel

    def opening_for_travels(self, left, right):
        return self.minimum_opening_m+self._travel(left)+self._travel(right)

    def center_for_travels(self, left, right):
        left, right = self._travel(left), self._travel(right)
        # Left local +X is rotated by pi: increasing either q opens the jaw.
        # A nominal symmetric opening has a fixed center, but measured
        # asymmetry must NOT be hidden by returning that nominal center.
        return ((right-left)/2, 0., self.nominal_center_from_tool0_m[2])

    def metadata(self):
        from dataclasses import asdict
        data = asdict(self)
        data.update(schema=1, scope='offline_wsg_tool_profile_candidate_only',
                    execution_authorized=False, formal_deployment=False,
                    contact_proof=False, vlg_depth_conversion_verified=False,
                    positive_contact_gap_m=0., maximum_penetration_m_per_side=.0008,
                    normalized_position_semantics='0_open_1_closed_nominal_only',
                    supported_contact_target='single_BoxCollider_only_in_current_native_evidence')
        return data

    def digest(self):
        return hashlib.sha256(json.dumps(self.metadata(), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def verify_accepted_urdf(path, profile=ToolProfile()):
    """Read and independently check model facts; never rewrite the URDF."""
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) > 1_000_000 or b'<!DOCTYPE' in raw or b'<!ENTITY' in raw:
        raise ValueError('Only the small local accepted URDF is supported')
    expected = '2d94a13ea0ab462c0b7ef0315255fbfbcaa3d062b882f6952b67c2088ff29317'
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('URDF is not the exact accepted physical model; review new model/profile first')
    root = ET.fromstring(raw)
    joints = {j.attrib['name']: j for j in root.findall('joint')}
    mount = joints['wsg_tool_mount_joint']
    if mount.attrib['type'] != 'fixed' or mount.find('parent').attrib['link'] != 'tool0':
        raise ValueError('WSG direct mounting frame changed')
    for field in ['xyz', 'rpy']:
        if tuple(float(x) for x in mount.find('origin').attrib[field].split()) != (0., 0., 0.):
            raise ValueError('Nonzero direct mounting transform')
    for name in [profile.left_joint, profile.right_joint]:
        joint = joints[name]
        if joint.attrib['type'] != 'prismatic' or joint.find('axis').attrib['xyz'] != '1 0 0':
            raise ValueError('Slider type/axis changed')
        limits = joint.find('limit').attrib
        if float(limits['lower']) != 0 or float(limits['upper']) != profile.maximum_travel_m_per_side:
            raise ValueError('Source slider limits changed')
    center = tuple(float(x) for x in joints['wsg_grasp_center_joint'].find('origin').attrib['xyz'].split())
    if center != profile.nominal_center_from_tool0_m:
        raise ValueError('Source tool0 center changed')
    left = joints[profile.left_joint]
    right = joints[profile.right_joint]
    l_rpy = tuple(float(x) for x in left.find('origin').attrib['rpy'].split())
    r_rpy = tuple(float(x) for x in right.find('origin').attrib['rpy'].split())
    if max(abs(l_rpy[i]-(0, 0, math.pi)[i]) for i in range(3)) > 1e-12 or r_rpy != (0., 0., 0.):
        raise ValueError('Opposed slider frame rotations changed')
    right_link = root.find("link[@name='wsg_right_finger']")
    cap = right_link.find("collision[@name='wsg_flat_cover']")
    size = tuple(float(x) for x in cap.find('geometry/box').attrib['size'].split())
    cap_center = tuple(float(x) for x in cap.find('origin').attrib['xyz'].split())
    right_origin = tuple(float(x) for x in right.find('origin').attrib['xyz'].split())
    opening_from_faces = 2*(right_origin[0]+cap_center[0]-size[0]/2)
    # This is an offline nominal-metadata comparison of source decimals,
    # NOT a physical-contact/gap allowance. Actual native gates stay exact.
    if abs(opening_from_faces-profile.minimum_opening_m) > 1e-8:
        raise ValueError('Source cap fronts no longer match nominal opening')
    return {'passed': True, 'urdf_sha256': hashlib.sha256(raw).hexdigest(),
            'nominal_tool_profile_sha256': profile.digest(), 'source_closed_opening_m': opening_from_faces,
            'source_maximum_opening_m': opening_from_faces+2*profile.maximum_travel_m_per_side,
            'pad_approach_span_m': size[2], 'pad_binormal_span_m': size[1],
            'tool0_center_m': center, 'depth_conversion_verified': False,
            'formal_deployment': False, 'execution_authorized': False}
