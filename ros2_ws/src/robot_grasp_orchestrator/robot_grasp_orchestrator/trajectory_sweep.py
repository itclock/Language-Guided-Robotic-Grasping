'''Deterministically densify frozen trajectories for MoveIt state validation.

Planning success alone does not preserve evidence that every later replayed
scene still accepts the frozen path.  This ROS-independent helper converts the
three trajectory segments into a bounded sequence of joint states.  The
orchestrator submits each state to MoveIt's read-only GetStateValidity service
while the exact target-excluded OctoMap is active.
'''

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Sequence, Tuple


@dataclass(frozen=True)
class TrajectorySweep:
    joint_names: Tuple[str, ...]
    states: Tuple[Tuple[float, ...], ...]
    maximum_joint_step_rad: float
    sha256: str

    @property
    def sample_count(self) -> int:
        return len(self.states)


def _ordered_positions(joint_names, positions, canonical_names, label):
    names = tuple(str(name) for name in joint_names)
    if not names or len(names) != len(set(names)) or set(names) != set(canonical_names):
        raise ValueError(f'{label} joint names do not match the frozen start')
    values = tuple(float(value) for value in positions)
    if len(values) != len(names) or not all(math.isfinite(value) for value in values):
        raise ValueError(f'{label} joint positions are invalid')
    by_name = dict(zip(names, values))
    return tuple(by_name[name] for name in canonical_names)


def build_trajectory_sweep(
    start_joint_names: Sequence[str],
    start_joint_positions: Sequence[float],
    trajectories: Sequence,
    *,
    maximum_joint_step_rad: float = 0.05,
    maximum_samples: int = 4096,
) -> TrajectorySweep:
    '''Return start-inclusive, interpolated samples for all frozen segments.'''

    canonical_names = tuple(str(name) for name in start_joint_names)
    if not canonical_names or len(canonical_names) != len(set(canonical_names)):
        raise ValueError('frozen start joint names must be non-empty and unique')
    previous = _ordered_positions(
        canonical_names,
        start_joint_positions,
        canonical_names,
        'frozen start',
    )
    step_limit = float(maximum_joint_step_rad)
    if not math.isfinite(step_limit) or not 0.001 <= step_limit <= 0.25:
        raise ValueError('maximum_joint_step_rad must be in [0.001,0.25]')
    if isinstance(maximum_samples, bool) or not isinstance(maximum_samples, int):
        raise ValueError('maximum_samples must be an integer')
    if not 2 <= maximum_samples <= 10000:
        raise ValueError('maximum_samples must be in [2,10000]')
    if not trajectories:
        raise ValueError('at least one trajectory is required')

    states = [previous]
    for segment_index, trajectory in enumerate(trajectories):
        points = getattr(trajectory, 'points', None)
        names = getattr(trajectory, 'joint_names', None)
        if not names or not points:
            raise ValueError(f'trajectory segment {segment_index} is empty')
        for point_index, point in enumerate(points):
            current = _ordered_positions(
                names,
                getattr(point, 'positions', ()),
                canonical_names,
                f'trajectory segment {segment_index} point {point_index}',
            )
            maximum_delta = max(
                abs(current[index] - previous[index])
                for index in range(len(canonical_names))
            )
            interpolation_steps = max(1, int(math.ceil(maximum_delta / step_limit)))
            for step in range(1, interpolation_steps + 1):
                fraction = step / interpolation_steps
                state = tuple(
                    previous[index]
                    + (current[index] - previous[index]) * fraction
                    for index in range(len(canonical_names))
                )
                states.append(state)
                if len(states) > maximum_samples:
                    raise ValueError(
                        f'trajectory sweep exceeds {maximum_samples} samples'
                    )
            previous = current

    digest = hashlib.sha256()
    digest.update(b'robotplatform-trajectory-sweep-v1\0')
    digest.update(struct.pack('>IdI', len(canonical_names), step_limit, len(states)))
    for name in canonical_names:
        encoded = name.encode('utf-8')
        digest.update(struct.pack('>I', len(encoded)))
        digest.update(encoded)
    for state in states:
        digest.update(struct.pack(f'>{len(state)}d', *state))
    return TrajectorySweep(
        joint_names=canonical_names,
        states=tuple(states),
        maximum_joint_step_rad=step_limit,
        sha256=digest.hexdigest(),
    )
