"""Bind closure factorization to the WSG subtree of the actual MoveIt model.

Arm links may differ from the old independent rig; the installed hand collision
geometry and its two independent leaf sliders may not. No scene/object input.
"""
from dataclasses import dataclass, replace
import hashlib
import json
import math
import xml.etree.ElementTree as ET


HAND_LINKS = ('wsg_mount', 'wsg_body', 'wsg_right_finger', 'wsg_left_finger', 'wsg_grasp_center')
HAND_JOINTS = ('wsg_tool_mount_joint', 'wsg_body_joint', 'wsg_finger_joint',
               'wsg_left_finger_joint', 'wsg_grasp_center_joint')
HAND_COLLISION_SHA256 = 'ee412a60ddda054b2d153d93599636f10cb57ce8e3dfa56453a6f7bef0d5470d'


def need(value, message):
    if not value:
        raise ValueError(message)


def rotate(matrix, point):
    return tuple(sum(matrix[row*3+i]*point[i] for i in range(3)) for row in range(3))


def multiply(left, right):
    return tuple(sum(left[row*3+k]*right[k*3+col] for k in range(3))
                 for row in range(3) for col in range(3))


def rpy(values):
    roll, pitch, yaw = values
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return (cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr,
            sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr,
            -sp, cp*sr, cp*cr)


def _pose(element):
    origin = element.find('origin')
    values = {} if origin is None else origin.attrib
    return (tuple(float(x) for x in values.get('xyz', '0 0 0').split()),
            rpy(tuple(float(x) for x in values.get('rpy', '0 0 0').split())))


def _signature(node):
    numeric = {'xyz', 'rpy', 'size', 'lower', 'upper', 'effort', 'velocity', 'damping', 'friction'}
    attributes = []
    for key, value in sorted(node.attrib.items()):
        if key in numeric:
            numbers = tuple(float(x) for x in value.split())
            need(all(math.isfinite(x) for x in numbers), 'WSG_MODEL_NONFINITE_GEOMETRY')
            value = numbers
        attributes.append((key, value))
    return node.tag, attributes, [_signature(child) for child in node]


def hand_collision_signature(root):
    """Formatting-neutral hand kinematics/collisions, not a whole-UR hash."""
    parts = []
    for name in HAND_LINKS:
        link = root.find("link[@name='"+name+"']")
        need(link is not None, 'WSG_MODEL_MISSING_LINK: '+name)
        parts.append((name, [_signature(c) for c in link.findall('collision')]))
    for name in HAND_JOINTS:
        joint = root.find("joint[@name='"+name+"']")
        need(joint is not None, 'WSG_MODEL_MISSING_JOINT: '+name)
        parts.append((name, _signature(joint)))
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def branch_separation(root):
    """Same accepted closed-X-envelope proof, evaluated on the live model."""
    limits = {}
    for name, direction in (('wsg_left_finger_joint', -1.), ('wsg_finger_joint', 1.)):
        joint = root.find("joint[@name='"+name+"']")
        child = joint.find('child').get('link')
        need(joint.get('type') == 'prismatic' and joint.find('mimic') is None
             and joint.find('parent').get('link') == 'wsg_body'
             and root.find("joint/parent[@link='"+child+"']") is None,
             'WSG_CLOSURE_REQUIRES_INDEPENDENT_LEAF_JAWS')
        center, rotation = _pose(joint)
        axis = rotate(rotation, tuple(float(x) for x in joint.find('axis').get('xyz').split()))
        need(max(abs(axis[i]-(direction if i == 0 else 0.)) for i in range(3)) < 1.e-12,
             'WSG_CLOSURE_AXIS_DOES_NOT_SEPARATE_BRANCHES')
        low, high = float('inf'), -float('inf')
        shapes = root.findall("link[@name='"+child+"']/collision")
        need(bool(shapes), 'WSG_CLOSURE_COMPLETE_JAW_COLLISION_REQUIRED')
        for shape in shapes:
            box = shape.find('geometry/box')
            need(box is not None, 'WSG_CLOSURE_BOX_MODEL_REQUIRED')
            offset, local_rotation = _pose(shape)
            world_x = center[0] + rotate(rotation, offset)[0]
            combined = multiply(rotation, local_rotation)
            size = tuple(float(x) for x in box.get('size').split())
            need(len(size) == 3 and all(math.isfinite(x) and x > 0 for x in size), 'WSG_CLOSURE_INVALID_BOX')
            half_x = sum(abs(combined[i])*size[i]/2 for i in range(3))
            low, high = min(low, world_x-half_x), max(high, world_x+half_x)
        limits[name] = (low, high)
    result = limits['wsg_finger_joint'][0] - limits['wsg_left_finger_joint'][1]
    need(result > 0., 'WSG_CLOSURE_JAW_BRANCHES_OVERLAP')
    return result


@dataclass(frozen=True)
class WsgModelBinding:
    model_sha256: str
    hand_sha256: str
    separation_m: float


def bind_description(model_xml):
    if isinstance(model_xml, str):
        raw = model_xml.encode()
    elif isinstance(model_xml, bytes):
        raw = model_xml
    else:
        raise ValueError('WSG_MOVEIT_DESCRIPTION_REQUIRED')
    need(0 < len(raw) <= 2_000_000 and b'<!DOCTYPE' not in raw and b'<!ENTITY' not in raw,
         'WSG_MOVEIT_DESCRIPTION_INVALID')
    root = ET.fromstring(raw)
    need(root.tag == 'robot', 'WSG_MOVEIT_ROBOT_REQUIRED')
    links = [n.get('name') for n in root.findall('link')]
    joints = [n.get('name') for n in root.findall('joint')]
    need(len(links) == len(set(links)) and len(joints) == len(set(joints)), 'WSG_MOVEIT_DUPLICATE_IDENTIFIERS')
    need({name for name in links if name.startswith('wsg_')} == set(HAND_LINKS)
         and {name for name in joints if name.startswith('wsg_')} == set(HAND_JOINTS),
         'WSG_MOVEIT_HAND_MEMBERS_CHANGED')
    for joint in root.findall('joint'):
        if joint.find('parent').get('link') in HAND_LINKS:
            need(joint.get('name') in HAND_JOINTS, 'WSG_MOVEIT_EXTRA_JAW_DESCENDANT')
    hand = hand_collision_signature(root)
    need(hand == HAND_COLLISION_SHA256, 'WSG_MOVEIT_HAND_COLLISION_MODEL_CHANGED')
    return WsgModelBinding(hashlib.sha256(raw).hexdigest(), hand, branch_separation(root))


def bind_trajectory_sweep(arm_sweep, model_binding):
    """Bind the actual model and open-arm policy, without claiming a jaw sweep.

    The new domain prevents an old arm-and-closure receipt being mistaken for
    this policy. Native same-body contact still gates runtime attachment.
    """
    need(isinstance(model_binding, WsgModelBinding), 'WSG_ARM_SWEEP_MODEL_BINDING_REQUIRED')
    raw = ('robotplatform-wsg-open-arm-runtime-close-v1\n'+arm_sweep.sha256+'\n'
           +model_binding.model_sha256+'\n'+model_binding.hand_sha256+'\n0.055,0.055').encode()
    return replace(arm_sweep, sha256=hashlib.sha256(raw).hexdigest())
