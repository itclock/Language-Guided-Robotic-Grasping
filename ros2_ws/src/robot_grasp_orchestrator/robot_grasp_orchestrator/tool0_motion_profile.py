'''Pure safety rules for the Unity-only runtime tool0 motion profile.

The calibration needs four distinct robot poses, but it does not need large arm
motion.  This module constructs three small, one-wrist-at-a-time targets around
the measured start and validates every MoveIt trajectory against a strict joint
envelope.  It contains no ROS calls and cannot command Unity.
'''

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple


CANONICAL_JOINT_NAMES = (
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
)
COVERAGE_JOINT_NAMES = CANONICAL_JOINT_NAMES[3:]
MINIMUM_PROFILE_DELTA_RAD = 0.05
MAXIMUM_PROFILE_DELTA_RAD = 0.08
LOCKED_JOINT_ENVELOPE_RAD = 0.005
WRIST_JOINT_EXTRA_ENVELOPE_RAD = 0.02
ENDPOINT_TOLERANCE_RAD = 0.003


@dataclass(frozen=True)
class CalibrationTarget:
    label: str
    joint_names: Tuple[str, ...]
    positions: Tuple[float, ...]
    coverage_joint: str


def _finite_positions(values: Sequence[float], label: str) -> tuple[float, ...]:
    positions = tuple(float(value) for value in values)
    if len(positions) != len(CANONICAL_JOINT_NAMES):
        raise ValueError(f'{label} must contain six joint positions')
    if not all(math.isfinite(value) for value in positions):
        raise ValueError(f'{label} contains a non-finite joint position')
    return positions


def canonical_positions(
    joint_names: Sequence[str], joint_positions: Sequence[float]
) -> tuple[float, ...]:
    '''Return a six-joint vector in the one accepted robot order.'''

    names = tuple(str(name) for name in joint_names)
    positions = _finite_positions(joint_positions, 'joint state')
    if len(names) != len(set(names)) or set(names) != set(CANONICAL_JOINT_NAMES):
        raise ValueError('joint state does not match the UR3 calibration contract')
    by_name = dict(zip(names, positions))
    return tuple(by_name[name] for name in CANONICAL_JOINT_NAMES)


def build_calibration_targets(
    baseline_positions: Sequence[float],
    *,
    delta_rad: float = 0.06,
) -> tuple[CalibrationTarget, ...]:
    '''Build one positive offset for each wrist joint around the same baseline.'''

    baseline = _finite_positions(baseline_positions, 'baseline')
    delta = float(delta_rad)
    if not math.isfinite(delta) or not (
        MINIMUM_PROFILE_DELTA_RAD <= delta <= MAXIMUM_PROFILE_DELTA_RAD
    ):
        raise ValueError(
            f'delta_rad must be in [{MINIMUM_PROFILE_DELTA_RAD:.2f}, '
            f'{MAXIMUM_PROFILE_DELTA_RAD:.2f}]'
        )
    targets = []
    for joint_name in COVERAGE_JOINT_NAMES:
        index = CANONICAL_JOINT_NAMES.index(joint_name)
        values = list(baseline)
        values[index] += delta
        # The production URDF permits the current neighborhood, but retain a
        # broad independent sanity limit before MoveIt sees the request.
        if abs(values[index]) > 2.0 * math.pi:
            raise ValueError(f'{joint_name} calibration target exceeds 2*pi')
        targets.append(CalibrationTarget(
            label=f'{joint_name}_plus_{delta:.3f}',
            joint_names=CANONICAL_JOINT_NAMES,
            positions=tuple(values),
            coverage_joint=joint_name,
        ))
    return tuple(targets)


def validate_trajectory_envelope(
    trajectory,
    baseline_positions: Sequence[float],
    target_positions: Sequence[float],
    *,
    delta_rad: float = 0.06,
) -> float:
    '''Reject a planner path that wanders outside the small calibration region.

    The first three UR joints must remain essentially locked.  Each wrist may
    use a small extra allowance for planner interpolation, but no path point can
    leave the baseline neighborhood.  The returned value is the largest joint
    displacement from the baseline.
    '''

    baseline = _finite_positions(baseline_positions, 'baseline')
    target = _finite_positions(target_positions, 'target')
    names = tuple(str(name) for name in getattr(trajectory, 'joint_names', ()))
    points = tuple(getattr(trajectory, 'points', ()))
    if len(names) != len(set(names)) or set(names) != set(CANONICAL_JOINT_NAMES):
        raise ValueError('planned trajectory has the wrong joint set')
    if not points:
        raise ValueError('planned trajectory is empty')
    allowed_wrist_delta = float(delta_rad) + WRIST_JOINT_EXTRA_ENVELOPE_RAD
    maximum = 0.0
    endpoint = None
    for point_index, point in enumerate(points):
        raw = tuple(float(value) for value in getattr(point, 'positions', ()))
        if len(raw) != len(names) or not all(math.isfinite(value) for value in raw):
            raise ValueError(f'planned point {point_index} is malformed')
        by_name = dict(zip(names, raw))
        ordered = tuple(by_name[name] for name in CANONICAL_JOINT_NAMES)
        for index, (value, start) in enumerate(zip(ordered, baseline)):
            displacement = abs(value - start)
            maximum = max(maximum, displacement)
            limit = (
                LOCKED_JOINT_ENVELOPE_RAD
                if index < 3 else allowed_wrist_delta
            )
            if displacement > limit + 1.0e-9:
                raise ValueError(
                    f'planned point {point_index} leaves the calibration '
                    f'envelope at {CANONICAL_JOINT_NAMES[index]}: '
                    f'{displacement:.6f} > {limit:.6f} rad'
                )
        endpoint = ordered
    endpoint_error = max(
        abs(value - expected) for value, expected in zip(endpoint, target)
    )
    if endpoint_error > ENDPOINT_TOLERANCE_RAD:
        raise ValueError(
            f'planned endpoint error {endpoint_error:.6f} exceeds '
            f'{ENDPOINT_TOLERANCE_RAD:.6f} rad'
        )
    return maximum
