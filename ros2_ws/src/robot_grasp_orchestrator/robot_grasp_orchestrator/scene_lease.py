'''Strict, ROS-independent contract for Unity scene-observation leases.

The lease answers one narrow question: has the camera, base, or any enabled
non-robot collision geometry changed since a particular RGB-D frame was used?
It deliberately does *not* claim that one camera observed every occluded
surface.  Mutation tracking and occupancy coverage are separate booleans so a
valid lease can never accidentally enable VLG execution.
'''

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Mapping


SCHEMA_VERSION = 1
LEASE_TTL_SEC = 45.0
CHANGE_TRACKING_SCOPE = (
    'camera_base_and_all_enabled_non_robot_nontrigger_colliders'
)
OCCUPANCY_SCOPE = 'single_registered_rgbd_first_hit_visible_surface'
VALIDATION_REASONS = (
    'valid', 'unknown_lease', 'expired', 'request_mismatch', 'frame_evicted',
    'camera_changed', 'base_changed', 'collision_geometry_changed',
    'scene_revision_changed',
)

_HEX_32 = re.compile(r'^[0-9a-f]{32}$')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_SAFE_FRAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:-]*$')

BEGIN_REQUEST_FIELDS = frozenset((
    'schema_version', 'frame_id', 'scene_revision', 'rgb_sha256',
    'depth_sha256', 'requested_ttl_sec',
))
LEASE_FIELDS = frozenset((
    'schema_version', 'lease_id', 'frame_id', 'scene_revision', 'rgb_sha256',
    'depth_sha256', 'issued_at_unity_sec', 'ttl_sec',
    'scene_fingerprint_sha256', 'lease_receipt_sha256',
    'tracked_collision_geometry_count', 'change_tracking_scope',
    'occupancy_scope', 'scene_change_tracking_ok',
    'full_scene_occupancy_coverage_ok', 'execution_scene_coverage_ok',
))
VALIDATE_REQUEST_FIELDS = frozenset((
    'schema_version', 'lease_id', 'frame_id', 'scene_revision',
    'lease_receipt_sha256', 'scene_fingerprint_sha256',
    'tracked_collision_geometry_count',
))
VALIDATE_RESPONSE_FIELDS = frozenset((
    'schema_version', 'lease_id', 'frame_id', 'valid', 'reason',
    'current_scene_revision', 'lease_age_sec', 'remaining_ttl_sec',
    'scene_fingerprint_sha256', 'lease_receipt_sha256',
    'tracked_collision_geometry_count', 'scene_unchanged', 'camera_unchanged',
    'base_unchanged', 'collision_geometry_unchanged', 'change_tracking_scope',
    'occupancy_scope', 'scene_change_tracking_ok',
    'full_scene_occupancy_coverage_ok', 'execution_scene_coverage_ok',
))


def _object(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f'{field} must be an object')
    return value


def _strict(value: Mapping[str, object], fields: frozenset[str], name: str) -> None:
    if set(value) != fields:
        missing = sorted(fields - set(value))
        extra = sorted(set(value) - fields)
        raise ValueError(f'{name} fields mismatch; missing={missing}, extra={extra}')


def _integer(value: object, field: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f'{field} must be an integer >= {minimum}')
    return value


def _finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{field} must be a finite number')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f'{field} must be a finite number')
    return result


def _text(value: object, field: str, maximum: int = 256) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise ValueError(f'{field} must contain 1..{maximum} characters')
    return value


def _frame_id(value: object, field: str) -> str:
    result = _text(value, field, 128)
    if _SAFE_FRAME.fullmatch(result) is None:
        raise ValueError(f'{field} contains unsafe characters')
    return result


def _digest(value: object, field: str) -> str:
    result = _text(value, field, 64)
    if _SHA256.fullmatch(result) is None:
        raise ValueError(f'{field} must be lowercase SHA-256 hex')
    return result


def _lease_id(value: object, field: str) -> str:
    result = _text(value, field, 32)
    if _HEX_32.fullmatch(result) is None:
        raise ValueError(f'{field} must be lowercase UUID hex')
    return result


def _flag(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f'{field} must be boolean')
    return value


def lease_receipt_sha256(
    *,
    lease_id: str,
    frame_id: str,
    scene_revision: int,
    rgb_sha256: str,
    depth_sha256: str,
    scene_fingerprint_sha256: str,
    tracked_collision_geometry_count: int,
    change_tracking_scope: str = CHANGE_TRACKING_SCOPE,
    occupancy_scope: str = OCCUPANCY_SCOPE,
    scene_change_tracking_ok: bool = True,
    full_scene_occupancy_coverage_ok: bool = False,
    execution_scene_coverage_ok: bool = False,
) -> str:
    '''Hash immutable lease identity without cross-language float formatting.'''

    canonical = '\n'.join((
        'scene-observation-lease-v1',
        lease_id,
        frame_id,
        str(scene_revision),
        rgb_sha256,
        depth_sha256,
        scene_fingerprint_sha256,
        str(tracked_collision_geometry_count),
        change_tracking_scope,
        occupancy_scope,
        '1' if scene_change_tracking_ok else '0',
        '1' if full_scene_occupancy_coverage_ok else '0',
        '1' if execution_scene_coverage_ok else '0',
    ))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def make_begin_request(
    *, frame_id: str, scene_revision: int, rgb_sha256: str, depth_sha256: str,
) -> dict:
    return {
        'schema_version': SCHEMA_VERSION,
        'frame_id': _frame_id(frame_id, 'frame_id'),
        'scene_revision': _integer(scene_revision, 'scene_revision'),
        'rgb_sha256': _digest(rgb_sha256, 'rgb_sha256'),
        'depth_sha256': _digest(depth_sha256, 'depth_sha256'),
        'requested_ttl_sec': LEASE_TTL_SEC,
    }


@dataclass(frozen=True)
class SceneObservationLease:
    lease_id: str
    frame_id: str
    scene_revision: int
    rgb_sha256: str
    depth_sha256: str
    issued_at_unity_sec: float
    ttl_sec: float
    scene_fingerprint_sha256: str
    receipt_sha256: str
    tracked_collision_geometry_count: int
    change_tracking_scope: str
    occupancy_scope: str
    scene_change_tracking_ok: bool
    full_scene_occupancy_coverage_ok: bool
    execution_scene_coverage_ok: bool


def validate_begin_exchange(
    request_value: object, response_value: object,
) -> SceneObservationLease:
    request = _object(request_value, 'begin_scene_lease request')
    response = _object(response_value, 'begin_scene_lease response')
    _strict(request, BEGIN_REQUEST_FIELDS, 'begin_scene_lease request')
    _strict(response, LEASE_FIELDS, 'begin_scene_lease response')
    if _integer(request['schema_version'], 'request.schema_version') != SCHEMA_VERSION:
        raise ValueError('begin_scene_lease request schema_version must be 1')
    if _integer(response['schema_version'], 'response.schema_version') != SCHEMA_VERSION:
        raise ValueError('begin_scene_lease response schema_version must be 1')

    request_frame = _frame_id(request['frame_id'], 'request.frame_id')
    request_revision = _integer(request['scene_revision'], 'request.scene_revision')
    request_rgb = _digest(request['rgb_sha256'], 'request.rgb_sha256')
    request_depth = _digest(request['depth_sha256'], 'request.depth_sha256')
    requested_ttl = _finite(request['requested_ttl_sec'], 'request.requested_ttl_sec')
    if abs(requested_ttl - LEASE_TTL_SEC) > 1.0e-6:
        raise ValueError('begin_scene_lease requested_ttl_sec is not the fixed profile')

    lease_id = _lease_id(response['lease_id'], 'response.lease_id')
    frame_id = _frame_id(response['frame_id'], 'response.frame_id')
    revision = _integer(response['scene_revision'], 'response.scene_revision')
    rgb = _digest(response['rgb_sha256'], 'response.rgb_sha256')
    depth = _digest(response['depth_sha256'], 'response.depth_sha256')
    if (frame_id, revision, rgb, depth) != (
        request_frame, request_revision, request_rgb, request_depth
    ):
        raise ValueError('scene lease does not match the requested RGB-D frame')

    issued = _finite(response['issued_at_unity_sec'], 'response.issued_at_unity_sec')
    ttl = _finite(response['ttl_sec'], 'response.ttl_sec')
    if issued < 0.0 or abs(ttl - LEASE_TTL_SEC) > 1.0e-6:
        raise ValueError('scene lease time contract is invalid')
    fingerprint = _digest(
        response['scene_fingerprint_sha256'], 'response.scene_fingerprint_sha256'
    )
    receipt = _digest(response['lease_receipt_sha256'], 'response.lease_receipt_sha256')
    count = _integer(
        response['tracked_collision_geometry_count'],
        'response.tracked_collision_geometry_count',
    )
    change_scope = _text(response['change_tracking_scope'], 'response.change_tracking_scope')
    occupancy_scope = _text(response['occupancy_scope'], 'response.occupancy_scope')
    tracking_ok = _flag(response['scene_change_tracking_ok'], 'response.scene_change_tracking_ok')
    full_occupancy = _flag(
        response['full_scene_occupancy_coverage_ok'],
        'response.full_scene_occupancy_coverage_ok',
    )
    execution_coverage = _flag(
        response['execution_scene_coverage_ok'], 'response.execution_scene_coverage_ok'
    )
    if change_scope != CHANGE_TRACKING_SCOPE or occupancy_scope != OCCUPANCY_SCOPE:
        raise ValueError('scene lease coverage scopes are unsupported')
    if not tracking_ok or full_occupancy or execution_coverage:
        raise ValueError('single-view lease overclaims execution-scene coverage')
    expected = lease_receipt_sha256(
        lease_id=lease_id,
        frame_id=frame_id,
        scene_revision=revision,
        rgb_sha256=rgb,
        depth_sha256=depth,
        scene_fingerprint_sha256=fingerprint,
        tracked_collision_geometry_count=count,
    )
    if receipt != expected:
        raise ValueError('scene lease receipt SHA-256 mismatch')
    return SceneObservationLease(
        lease_id=lease_id,
        frame_id=frame_id,
        scene_revision=revision,
        rgb_sha256=rgb,
        depth_sha256=depth,
        issued_at_unity_sec=issued,
        ttl_sec=ttl,
        scene_fingerprint_sha256=fingerprint,
        receipt_sha256=receipt,
        tracked_collision_geometry_count=count,
        change_tracking_scope=change_scope,
        occupancy_scope=occupancy_scope,
        scene_change_tracking_ok=tracking_ok,
        full_scene_occupancy_coverage_ok=full_occupancy,
        execution_scene_coverage_ok=execution_coverage,
    )


def make_validate_request(lease: SceneObservationLease) -> dict:
    return {
        'schema_version': SCHEMA_VERSION,
        'lease_id': lease.lease_id,
        'frame_id': lease.frame_id,
        'scene_revision': lease.scene_revision,
        'lease_receipt_sha256': lease.receipt_sha256,
        'scene_fingerprint_sha256': lease.scene_fingerprint_sha256,
        'tracked_collision_geometry_count': lease.tracked_collision_geometry_count,
    }


@dataclass(frozen=True)
class SceneLeaseValidation:
    valid: bool
    reason: str
    current_scene_revision: int
    age_sec: float
    remaining_ttl_sec: float
    scene_unchanged: bool
    camera_unchanged: bool
    base_unchanged: bool
    collision_geometry_unchanged: bool


def validate_lease_exchange(
    request_value: object,
    response_value: object,
    expected_lease: SceneObservationLease,
) -> SceneLeaseValidation:
    request = _object(request_value, 'validate_scene_lease request')
    response = _object(response_value, 'validate_scene_lease response')
    _strict(request, VALIDATE_REQUEST_FIELDS, 'validate_scene_lease request')
    _strict(response, VALIDATE_RESPONSE_FIELDS, 'validate_scene_lease response')
    expected_request = make_validate_request(expected_lease)
    if dict(request) != expected_request:
        raise ValueError('validate_scene_lease request does not match stored lease')
    if _integer(response['schema_version'], 'response.schema_version') != SCHEMA_VERSION:
        raise ValueError('validate_scene_lease response schema_version must be 1')
    if _lease_id(response['lease_id'], 'response.lease_id') != expected_lease.lease_id:
        raise ValueError('validate_scene_lease response lease_id mismatch')
    if _frame_id(response['frame_id'], 'response.frame_id') != expected_lease.frame_id:
        raise ValueError('validate_scene_lease response frame_id mismatch')
    if _digest(
        response['scene_fingerprint_sha256'], 'response.scene_fingerprint_sha256'
    ) != expected_lease.scene_fingerprint_sha256:
        raise ValueError('validate_scene_lease scene fingerprint mismatch')
    if _digest(
        response['lease_receipt_sha256'], 'response.lease_receipt_sha256'
    ) != expected_lease.receipt_sha256:
        raise ValueError('validate_scene_lease receipt mismatch')
    if _integer(
        response['tracked_collision_geometry_count'],
        'response.tracked_collision_geometry_count',
    ) != expected_lease.tracked_collision_geometry_count:
        raise ValueError('validate_scene_lease geometry count mismatch')
    if response['change_tracking_scope'] != expected_lease.change_tracking_scope:
        raise ValueError('validate_scene_lease change scope mismatch')
    if response['occupancy_scope'] != expected_lease.occupancy_scope:
        raise ValueError('validate_scene_lease occupancy scope mismatch')
    if _flag(
        response['scene_change_tracking_ok'], 'response.scene_change_tracking_ok'
    ) is not True:
        raise ValueError('validate_scene_lease lost scene-change tracking')
    if _flag(
        response['full_scene_occupancy_coverage_ok'],
        'response.full_scene_occupancy_coverage_ok',
    ) is not False:
        raise ValueError('validate_scene_lease overclaims full occupancy coverage')
    if _flag(
        response['execution_scene_coverage_ok'],
        'response.execution_scene_coverage_ok',
    ) is not False:
        raise ValueError('validate_scene_lease overclaims execution coverage')

    valid = _flag(response['valid'], 'response.valid')
    reason = _text(response['reason'], 'response.reason', 64)
    if reason not in VALIDATION_REASONS or valid != (reason == 'valid'):
        raise ValueError('validate_scene_lease valid/reason contract is inconsistent')
    age = _finite(response['lease_age_sec'], 'response.lease_age_sec')
    remaining = _finite(response['remaining_ttl_sec'], 'response.remaining_ttl_sec')
    if age < 0.0 or remaining < 0.0:
        raise ValueError('validate_scene_lease age/remaining must be non-negative')
    scene_unchanged = _flag(response['scene_unchanged'], 'response.scene_unchanged')
    camera_unchanged = _flag(response['camera_unchanged'], 'response.camera_unchanged')
    base_unchanged = _flag(response['base_unchanged'], 'response.base_unchanged')
    geometry_unchanged = _flag(
        response['collision_geometry_unchanged'],
        'response.collision_geometry_unchanged',
    )
    current_revision = _integer(
        response['current_scene_revision'], 'response.current_scene_revision'
    )
    if valid:
        if not all((scene_unchanged, camera_unchanged, base_unchanged, geometry_unchanged)):
            raise ValueError('valid scene lease reports changed geometry')
        if current_revision != expected_lease.scene_revision or remaining <= 0.0:
            raise ValueError('valid scene lease revision/time contract is inconsistent')
        if abs((age + remaining) - expected_lease.ttl_sec) > 0.05:
            raise ValueError('valid scene lease age/remaining do not match its TTL')
    else:
        if scene_unchanged:
            raise ValueError('invalid scene lease cannot report scene_unchanged')
        named_change_flags = {
            'camera_changed': camera_unchanged,
            'base_changed': base_unchanged,
            'collision_geometry_changed': geometry_unchanged,
        }
        if reason in named_change_flags and named_change_flags[reason]:
            raise ValueError(f'{reason} contradicts its unchanged flag')
        if (
            reason == 'scene_revision_changed'
            and current_revision == expected_lease.scene_revision
        ):
            raise ValueError('scene_revision_changed did not change the revision')
    return SceneLeaseValidation(
        valid=valid,
        reason=reason,
        current_scene_revision=current_revision,
        age_sec=age,
        remaining_ttl_sec=remaining,
        scene_unchanged=scene_unchanged,
        camera_unchanged=camera_unchanged,
        base_unchanged=base_unchanged,
        collision_geometry_unchanged=geometry_unchanged,
    )
