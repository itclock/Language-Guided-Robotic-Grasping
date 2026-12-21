"""Read-only, full-robot WSG closure checks in metres, not old 2F degrees.

For the SHA-bound independent model, the two moving branches have disjoint
closed-position X envelopes and translate outwards as q increases. Thus they
cannot collide with one another at any independent travel pair. All other
pairs depend on at most one jaw: two one-dimensional sweeps cover those pairs
without a 551 x 551 Cartesian state grid. This is discrete collision sampling,
not physical contact proof or continuous-collision certification.
"""

from dataclasses import dataclass
import hashlib
import json
import math

from robot_control_server.tool_profile import ToolProfile
from robot_control_server.wsg_joint_state import measured_jaw_m, planning_joint_state
from .wsg_model_geometry import bind_description, rpy, rotate, multiply


MAX_JAW_STEP_M = .0001


@dataclass(frozen=True)
class ClosureSweep:
    joint_names: tuple
    states: tuple
    sha256: str
    separation_m: float
    maximum_jaw_step_m: float = MAX_JAW_STEP_M
    physical_contact_proof: bool = False


def _pose(element):
    origin = element.find('origin')
    attributes = {} if origin is None else origin.attrib
    point = tuple(float(value) for value in attributes.get('xyz', '0 0 0').split())
    rotation = rpy(tuple(float(value) for value in attributes.get('rpy', '0 0 0').split()))
    return point, rotation


def jaw_branch_separation(model_xml):
    return bind_description(model_xml).separation_m


def build_closure_sweep(arm_names, arm_positions, *, left_start_m, right_start_m,
                        model_xml, left_stop_m=0., right_stop_m=0.):
    """Freeze six arm axes; independently cover both permitted closing strokes.

    Full-close defaults validate even if contact never occurs. A narrower stop
    may be used only when the controller itself is bound to that stop; this
    helper does not infer a stop from a model width or move the physical jaws.
    """
    binding = bind_description(model_xml)
    separation = binding.separation_m
    start = planning_joint_state(arm_names, arm_positions,
                                 left_m=left_start_m, right_m=right_start_m)
    left, right = start['positions'][-1], start['positions'][-2]
    left_stop, right_stop = measured_jaw_m(left_stop_m), measured_jaw_m(right_stop_m)
    if left_stop > left or right_stop > right:
        raise ValueError('Closure cannot command increasing/opening travel')
    arm = start['positions'][:6]
    states = [start['positions']]
    for side, begin, end in (('left', left, left_stop), ('right', right, right_stop)):
        count = int(math.ceil((begin - end) / MAX_JAW_STEP_M))
        for index in range(1, count + 1):
            travel = end if index == count else begin + (end - begin) * index / count
            if side == 'left':
                left = travel
            else:
                right = travel
            states.append(arm + (right, left))
    data = {'planning_sha256': binding.model_sha256, 'joint_names': start['joint_names'],
            'states': states, 'maximum_jaw_step_m': MAX_JAW_STEP_M}
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()
    return ClosureSweep(start['joint_names'], tuple(states), digest, separation)


def validate_closure_sweep(sweep, *, check_state, require_same_scene, check_cancel,
                           monotonic, deadline):
    """Use one unchanged scene/deadline; callback must check the whole robot."""
    if not isinstance(sweep, ClosureSweep):
        raise ValueError('WSG closure sweep required')
    require_same_scene()
    for index, positions in enumerate(sweep.states):
        check_cancel()
        remaining = deadline - monotonic()
        if remaining <= 0.:
            raise TimeoutError(f'WSG_CLOSURE_TIMEOUT sample={index}')
        # Empty group is essential: checking only the arm omits moving pads,
        # backing, body and their collisions with the table/other objects.
        valid = check_state(sweep.joint_names, positions, group_name='',
                            is_diff=False, timeout_sec=remaining)
        if valid is not True:
            raise ValueError(f'WSG_CLOSURE_COLLISION_OR_NO_RESPONSE sample={index}')
    require_same_scene()
    return len(sweep.states)
