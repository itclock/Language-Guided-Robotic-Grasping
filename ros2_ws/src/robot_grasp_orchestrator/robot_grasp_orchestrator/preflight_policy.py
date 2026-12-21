'''Pure validation rules for the VLG no-motion prepared-plan preflight.

The action callback performs read-only Unity/ROS calls, while this module owns
the deterministic decisions: plan lease freshness, named-joint start-state
comparison, and replay receipt equality.  Keeping these rules ROS-independent
makes the safety boundary easy to test without a running robot graph.
'''

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .environment_receipt import EnvironmentReceipt


@dataclass(frozen=True)
class PlanLeaseStatus:
    '''Result of checking a cached plan against its monotonic-time lease.'''

    age_sec: float
    ttl_sec: float
    fresh: bool
    reason: str


def plan_lease_status(
    *, created_monotonic: float, now_monotonic: float, ttl_sec: float, consumed: bool
) -> PlanLeaseStatus:
    '''Return a fail-closed lease decision without reading the wall clock.'''

    created = float(created_monotonic)
    now = float(now_monotonic)
    ttl = float(ttl_sec)
    if not all(math.isfinite(value) for value in (created, now, ttl)):
        raise ValueError('plan lease values must be finite')
    if ttl <= 0.0:
        raise ValueError('plan lease TTL must be positive')
    age = now - created
    if age < 0.0:
        return PlanLeaseStatus(age, ttl, False, 'monotonic clock moved backwards')
    if consumed:
        return PlanLeaseStatus(age, ttl, False, 'prepared plan was already consumed')
    if age > ttl:
        return PlanLeaseStatus(age, ttl, False, f'prepared plan expired ({age:.1f}s > {ttl:.1f}s)')
    return PlanLeaseStatus(age, ttl, True, 'fresh')


def require_fresh_preflight_authorization(
    *,
    created_monotonic: float,
    authorized_monotonic: float,
    now_monotonic: float,
    ttl_sec: float,
    expected_contract_sha256: str,
    authorized_contract_sha256: str,
) -> None:
    '''Require a recent authorization for the exact plan and contract.

    The prepared-plan lease is checked when Preflight begins. Its read-only
    occupancy replay may legitimately outlast that lease. Once Preflight has
    finished, this short authorization and the live Unity scene monitor gate
    Execute; the old preparation timestamp must not expire during replay.
    '''

    created = float(created_monotonic)
    authorized = float(authorized_monotonic)
    now = float(now_monotonic)
    ttl = float(ttl_sec)
    if not all(math.isfinite(value) for value in (created, authorized, now, ttl)):
        raise ValueError('preflight authorization times must be finite')
    if not 0.0 < ttl <= 90.0:
        raise ValueError('preflight authorization TTL is invalid')
    if (
        not expected_contract_sha256
        or authorized_contract_sha256 != expected_contract_sha256
        or authorized < created
        or authorized <= 0.0
        or now < authorized
        or now - authorized > ttl
    ):
        raise ValueError(
            'VLG execution requires a fresh preflight authorization for this contract'
        )


def max_named_joint_error(
    expected_names: Sequence[str],
    expected_positions: Sequence[float],
    actual_names: Sequence[str],
    actual_positions: Sequence[float],
) -> float:
    '''Compare two joint vectors by name and reject malformed/partial vectors.'''

    if len(expected_names) != len(expected_positions):
        raise ValueError('prepared joint names/positions length mismatch')
    if len(actual_names) != len(actual_positions):
        raise ValueError('current joint names/positions length mismatch')
    if not expected_names:
        raise ValueError('joint state must not be empty')
    if len(set(expected_names)) != len(expected_names):
        raise ValueError('prepared joint names contain duplicates')
    if len(set(actual_names)) != len(actual_names):
        raise ValueError('current joint names contain duplicates')
    if set(actual_names) != set(expected_names):
        raise ValueError('current joint names differ from the prepared start state')

    expected = {}
    actual = {}
    for name, value in zip(expected_names, expected_positions):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError('prepared joint positions must be finite')
        expected[name] = number
    for name, value in zip(actual_names, actual_positions):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError('current joint positions must be finite')
        actual[name] = number
    return max(abs(expected[name] - actual[name]) for name in expected_names)


def require_environment_replay_match(
    original: EnvironmentReceipt, replay: EnvironmentReceipt
) -> None:
    '''Require replayed geometry to equal the original, ignoring ROS time only.

    Receipt SHA-256 values must differ because each receipt binds its own source
    timestamp.  Equality is therefore checked on timestamp-independent filtered
    cloud content and on the complete timestamp-independent OctoMap snapshot.
    '''

    checks = (
        ('environment_id', original.environment_id, replay.environment_id),
        ('source_cloud_sha256', original.source_cloud_sha256, replay.source_cloud_sha256),
        (
            'filtered_content_sha256',
            original.filtered_cloud.content_sha256,
            replay.filtered_cloud.content_sha256,
        ),
        (
            'filtered_point_count',
            original.filtered_cloud.point_count,
            replay.filtered_cloud.point_count,
        ),
        (
            'filtered_serialized_data_bytes',
            original.filtered_cloud.serialized_data_bytes,
            replay.filtered_cloud.serialized_data_bytes,
        ),
        ('octomap_sha256', original.octomap_sha256, replay.octomap_sha256),
        (
            'octomap_serialized_tree_bytes',
            original.octomap_serialized_tree_bytes,
            replay.octomap_serialized_tree_bytes,
        ),
    )
    for field, expected, actual in checks:
        if actual != expected:
            raise ValueError(
                f'environment replay mismatch in {field}: '
                f'expected={expected}, actual={actual}'
            )
