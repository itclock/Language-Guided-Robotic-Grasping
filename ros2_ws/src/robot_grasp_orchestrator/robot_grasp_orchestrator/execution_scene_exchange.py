'''Strict, ROS-free Unity wire exchange for VLG execution-scene evidence.

The orchestration node owns networking; this module owns parsing.  All payloads
use exact field sets so Unity names, transforms, collider IDs, masks or Ground
Truth cannot be smuggled into the execution association.  The only exported
identity is Unity's random Play-session object handle after the VLG candidate
has already been frozen.
'''

from __future__ import annotations

import base64
import binascii
import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple

from .environment_cloud import EnvironmentObservation
from .execution_scene_contract import (
    ASSOCIATION_GEOMETRY_SOURCE,
    ASSOCIATION_POLICY,
    ATTACHED_MOTION_POLICY,
    EXECUTION_OCCUPANCY_COVERAGE_SCOPE,
    EXECUTION_OCCUPANCY_ENCODING,
    EXECUTION_OCCUPANCY_FRAME,
    EXECUTION_OCCUPANCY_PROFILE_ID,
    EXECUTION_OCCUPANCY_SIZE_XYZ,
    EXECUTION_OCCUPANCY_SOURCE,
    EXECUTION_OCCUPANCY_TARGET_POLICY,
    EXECUTION_OCCUPANCY_TOTAL_VOXELS,
    MAXIMUM_ALLOWED_MONITOR_GAP_SEC,
    MONITOR_TRACKING_SCOPE,
    MONITOR_TTL_SEC,
    ExecutionOccupancyBinding,
    ExecutionSceneContractError,
    FrozenGraspAssociation,
    SceneMonitorLease,
    validate_frozen_grasp_association,
)


RESOLUTION_M = 0.02
MINIMUM_XYZ_M = (-1.0, -1.0, -0.8)
MAXIMUM_XYZ_M = (1.0, 1.0, 1.5)
PACKED_BYTES = (EXECUTION_OCCUPANCY_TOTAL_VOXELS + 7) // 8
_IDENTITY = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)

ASSOCIATION_REQUEST_FIELDS = frozenset((
    'schema_version', 'runtime_session_id', 'lease_id', 'frame_id',
    'scene_revision', 'lease_receipt_sha256', 'scene_fingerprint_sha256',
    'tracked_collision_geometry_count', 'occupancy_snapshot_id',
    'occupancy_receipt_sha256', 'occupancy_sha256', 'occupancy_profile_id',
    'candidate_id', 'grasp_center_base_m', 'approach_base', 'closing_base',
    'gripper_width_m',
))
ASSOCIATION_RESPONSE_FIELDS = frozenset((
    'schema_version', 'association_id', 'object_handle',
    'association_receipt_sha256', 'runtime_session_id', 'lease_id', 'frame_id',
    'scene_revision', 'lease_receipt_sha256', 'scene_fingerprint_sha256',
    'tracked_collision_geometry_count', 'occupancy_snapshot_id',
    'occupancy_receipt_sha256', 'occupancy_sha256', 'occupancy_profile_id',
    'candidate_id', 'candidate_contract_sha256', 'grasp_center_base_um',
    'approach_q1e6', 'closing_q1e6', 'gripper_width_um', 'geometry_source',
    'association_policy', 'ambiguous',
))
BEGIN_REQUEST_FIELDS = frozenset((
    'schema_version', 'runtime_session_id', 'association_id', 'object_handle',
    'association_receipt_sha256', 'requested_ttl_sec',
))
BEGIN_RESPONSE_FIELDS = frozenset((
    'schema_version', 'monitor_id', 'monitor_receipt_sha256', 'sequence',
    'active', 'runtime_session_id', 'association_id', 'object_handle',
    'association_receipt_sha256', 'lease_id', 'frame_id', 'scene_revision',
    'scene_fingerprint_sha256',
    'comparison_approach_baseline_fingerprint_sha256',
    'comparison_target_exempt_baseline_fingerprint_sha256',
    'tracked_collision_geometry_count', 'candidate_id',
    'issued_at_unity_sec', 'ttl_sec', 'internal_audit_continuous',
    'maximum_internal_audit_gap_sec', 'motion_interlock_active',
    'tracking_scope', 'attached_motion_policy', 'target_excluded_occupancy',
))
OCCUPANCY_FIELDS = frozenset((
    'schema_version', 'occupancy_snapshot_id', 'lease_id', 'frame_id',
    'scene_revision', 'lease_receipt_sha256', 'scene_fingerprint_sha256',
    'tracked_collision_geometry_count', 'profile_id', 'coordinate_frame',
    'encoding', 'resolution_m', 'minimum_xyz_m', 'maximum_xyz_m', 'size_xyz',
    'total_voxel_count', 'occupied_voxel_count', 'occupancy_data_base64',
    'occupancy_sha256', 'occupancy_receipt_sha256', 'source',
    'coverage_scope', 'target_policy', 'conservative_rasterization',
    'all_tracked_colliders_rasterized', 'excluded_collision_geometry_count',
    'rasterized_collision_geometry_count', 'association_id',
    'association_receipt_sha256', 'declared_volume_complete',
    'full_scene_occupancy_coverage_ok', 'execution_scene_coverage_ok',
))


def _fail(code: str, message: str):
    raise ExecutionSceneContractError(code, message)


def _mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        _fail('INVALID_WIRE_OBJECT', f'{field} must be an object')
    return value


def _strict(value: Mapping[str, object], fields: frozenset, field: str) -> None:
    actual = frozenset(value)
    if actual != fields:
        _fail(
            'WIRE_FIELDS_MISMATCH',
            f'{field} fields mismatch; missing={sorted(fields-actual)}, '
            f'extra={sorted(actual-fields)}',
        )


def _text(value: object, field: str, maximum: int = 128) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        _fail('INVALID_WIRE_TEXT', f'{field} must contain 1..{maximum} characters')
    return value


def _hex(value: object, field: str, length: int = 64) -> str:
    text = _text(value, field, length)
    if len(text) != length or any(ch not in '0123456789abcdef' for ch in text):
        _fail('INVALID_WIRE_DIGEST', f'{field} must be lowercase {length}-hex')
    return text


def _opaque_id(value: object, prefix: str, field: str) -> str:
    text = _text(value, field, len(prefix) + 32)
    if not text.startswith(prefix) or len(text) != len(prefix) + 32:
        _fail('INVALID_WIRE_ID', f'{field} must use {prefix}<32 lowercase hex>')
    _hex(text[len(prefix):], field, 32)
    return text


def _int(value: object, field: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        _fail('INVALID_WIRE_INTEGER', f'{field} must be an integer >= {minimum}')
    return value


def _float(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail('INVALID_WIRE_NUMBER', f'{field} must be finite')
    result = float(value)
    if not math.isfinite(result):
        _fail('INVALID_WIRE_NUMBER', f'{field} must be finite')
    return result


def _vector(value: object, length: int, field: str) -> Tuple[float, ...]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != length
    ):
        _fail('INVALID_WIRE_VECTOR', f'{field} must contain {length} values')
    return tuple(_float(item, f'{field}[{index}]') for index, item in enumerate(value))


def _int_vector(value: object, length: int, field: str) -> Tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        _fail('INVALID_WIRE_VECTOR', f'{field} must contain {length} integers')
    result = []
    for index, item in enumerate(value):
        if type(item) is not int:
            _fail('INVALID_WIRE_VECTOR', f'{field}[{index}] must be an integer')
        result.append(item)
    return tuple(result)


def _unit(value: Sequence[float], field: str) -> Tuple[float, float, float]:
    vector = _vector(value, 3, field)
    norm = math.sqrt(sum(item * item for item in vector))
    if norm <= 1.0e-9:
        _fail('INVALID_GRASP_AXIS', f'{field} has zero length')
    return tuple(item / norm for item in vector)


def _quantize(value: float) -> int:
    scaled = float(value) * 1_000_000.0
    return int(math.floor(scaled + 0.5) if scaled >= 0.0 else math.ceil(scaled - 0.5))


def _sha_lines(fields: Sequence[object]) -> str:
    return hashlib.sha256(
        '\n'.join(str(value) for value in fields).encode('utf-8')
    ).hexdigest()


@dataclass(frozen=True)
class TargetExcludedOccupancySnapshot:
    snapshot_id: str
    receipt_sha256: str
    data_sha256: str
    packed_data: bytes
    occupied_voxel_count: int
    total_voxel_count: int
    tracked_collision_geometry_count: int
    excluded_collision_geometry_count: int
    rasterized_collision_geometry_count: int
    profile_id: str
    lease_id: str
    lease_receipt_sha256: str
    frame_id: str
    scene_revision: int
    scene_fingerprint_sha256: str
    monitor_id: str
    association_id: str
    association_receipt_sha256: str
    object_handle: str


def make_associate_frozen_grasp_request(
    *, runtime_session_id: str, scene_lease, source_occupancy,
    candidate_id: str, grasp_center_base_m: Sequence[float],
    approach_base: Sequence[float], closing_base: Sequence[float],
    gripper_width_m: float, candidate_frozen: bool,
) -> dict:
    '''Build the only allowed post-freeze association request.'''

    if candidate_frozen is not True:
        _fail('CANDIDATE_NOT_FROZEN', 'association requires a frozen candidate')
    center = _vector(grasp_center_base_m, 3, 'grasp_center_base_m')
    if (
        abs(center[0]) > 2.0
        or abs(center[1]) > 2.0
        or not -0.5 <= center[2] <= 2.0
    ):
        _fail('INVALID_GRASP_CENTER', 'grasp center lies outside Unity base workspace')
    approach = _unit(approach_base, 'approach_base')
    closing = _unit(closing_base, 'closing_base')
    if abs(sum(a * b for a, b in zip(approach, closing))) > 0.1:
        _fail('INVALID_GRASP_AXIS', 'approach and closing must be approximately orthogonal')
    width = _float(gripper_width_m, 'gripper_width_m')
    if not 0.005 <= width <= 0.14:
        _fail('INVALID_GRIPPER_WIDTH', 'gripper_width_m must be in [0.005,0.14]')
    return {
        'schema_version': 1,
        'runtime_session_id': _hex(runtime_session_id, 'runtime_session_id', 32),
        'lease_id': _hex(scene_lease.lease_id, 'lease_id', 32),
        'frame_id': _text(scene_lease.frame_id, 'frame_id'),
        'scene_revision': _int(scene_lease.scene_revision, 'scene_revision'),
        'lease_receipt_sha256': _hex(scene_lease.receipt_sha256, 'lease_receipt_sha256'),
        'scene_fingerprint_sha256': _hex(
            scene_lease.scene_fingerprint_sha256, 'scene_fingerprint_sha256'
        ),
        'tracked_collision_geometry_count': _int(
            scene_lease.tracked_collision_geometry_count,
            'tracked_collision_geometry_count', 1,
        ),
        'occupancy_snapshot_id': _text(source_occupancy.snapshot_id, 'occupancy_snapshot_id'),
        'occupancy_receipt_sha256': _hex(
            source_occupancy.receipt_sha256, 'occupancy_receipt_sha256'
        ),
        'occupancy_sha256': _hex(source_occupancy.data_sha256, 'occupancy_sha256'),
        'occupancy_profile_id': _text(source_occupancy.profile_id, 'occupancy_profile_id'),
        'candidate_id': _text(candidate_id, 'candidate_id'),
        'grasp_center_base_m': list(center),
        'approach_base': list(approach),
        'closing_base': list(closing),
        'gripper_width_m': width,
    }


def validate_association_exchange(
    request_value: object, response_value: object, *, plan_id: str,
    candidate_frozen: bool,
) -> FrozenGraspAssociation:
    request = _mapping(request_value, 'association request')
    response = _mapping(response_value, 'association response')
    _strict(request, ASSOCIATION_REQUEST_FIELDS, 'association request')
    _strict(response, ASSOCIATION_RESPONSE_FIELDS, 'association response')
    if (
        _int(request['schema_version'], 'request.schema_version') != 1
        or _int(response['schema_version'], 'response.schema_version') != 1
    ):
        _fail('WIRE_SCHEMA_MISMATCH', 'association schema_version must be 1')
    _int(request['scene_revision'], 'request.scene_revision')
    _int(
        request['tracked_collision_geometry_count'],
        'request.tracked_collision_geometry_count',
        1,
    )
    if candidate_frozen is not True:
        _fail('CANDIDATE_NOT_FROZEN', 'association response arrived before candidate freeze')
    echoes = (
        ('runtime_session_id', 'runtime_session_id'), ('lease_id', 'lease_id'),
        ('frame_id', 'frame_id'), ('scene_revision', 'scene_revision'),
        ('lease_receipt_sha256', 'lease_receipt_sha256'),
        ('scene_fingerprint_sha256', 'scene_fingerprint_sha256'),
        ('tracked_collision_geometry_count', 'tracked_collision_geometry_count'),
        ('occupancy_snapshot_id', 'occupancy_snapshot_id'),
        ('occupancy_receipt_sha256', 'occupancy_receipt_sha256'),
        ('occupancy_sha256', 'occupancy_sha256'),
        ('occupancy_profile_id', 'occupancy_profile_id'),
        ('candidate_id', 'candidate_id'),
    )
    if any(response[out] != request[source] for out, source in echoes):
        _fail('ASSOCIATION_BINDING_MISMATCH', 'association response changed its request binding')
    if response['ambiguous'] is not False:
        _fail('AMBIGUOUS_ASSOCIATION', 'Unity association is ambiguous')

    approach = _unit(request['approach_base'], 'approach_base')
    closing = _unit(request['closing_base'], 'closing_base')
    projection = sum(a * b for a, b in zip(approach, closing))
    closing = _unit(
        tuple(c - a * projection for a, c in zip(approach, closing)),
        'orthogonalized closing_base',
    )
    expected_vectors = (
        tuple(_quantize(item) for item in _vector(request['grasp_center_base_m'], 3, 'center')),
        tuple(_quantize(item) for item in approach),
        tuple(_quantize(item) for item in closing),
    )
    received_vectors = (
        _int_vector(response['grasp_center_base_um'], 3, 'grasp_center_base_um'),
        _int_vector(response['approach_q1e6'], 3, 'approach_q1e6'),
        _int_vector(response['closing_q1e6'], 3, 'closing_q1e6'),
    )
    if any(
        any(abs(actual - expected) > 2 for actual, expected in zip(actuals, expecteds))
        for actuals, expecteds in zip(received_vectors, expected_vectors)
    ):
        _fail('ASSOCIATION_QUANTIZATION_MISMATCH', 'Unity changed frozen grasp geometry')
    width_um = _int(response['gripper_width_um'], 'gripper_width_um', 5000)
    if abs(width_um - _quantize(_float(request['gripper_width_m'], 'width'))) > 2:
        _fail('ASSOCIATION_QUANTIZATION_MISMATCH', 'Unity changed frozen gripper width')

    association = FrozenGraspAssociation(
        association_id=_opaque_id(response['association_id'], 'assoc-', 'association_id'),
        object_handle=_opaque_id(response['object_handle'], 'obj-', 'object_handle'),
        receipt_sha256=_hex(response['association_receipt_sha256'], 'association_receipt_sha256'),
        candidate_contract_sha256=_hex(
            response['candidate_contract_sha256'], 'candidate_contract_sha256'
        ),
        plan_id=_text(plan_id, 'plan_id'),
        candidate_id=_text(response['candidate_id'], 'candidate_id'),
        frame_id=_text(response['frame_id'], 'frame_id'),
        scene_revision=_int(response['scene_revision'], 'scene_revision'),
        scene_lease_id=_hex(response['lease_id'], 'lease_id', 32),
        scene_lease_receipt_sha256=_hex(
            response['lease_receipt_sha256'], 'lease_receipt_sha256'
        ),
        scene_fingerprint_sha256=_hex(
            response['scene_fingerprint_sha256'], 'scene_fingerprint_sha256'
        ),
        source_occupancy_snapshot_id=_text(
            response['occupancy_snapshot_id'], 'occupancy_snapshot_id'
        ),
        source_occupancy_receipt_sha256=_hex(
            response['occupancy_receipt_sha256'], 'occupancy_receipt_sha256'
        ),
        source_occupancy_sha256=_hex(response['occupancy_sha256'], 'occupancy_sha256'),
        source_occupancy_profile_id=_text(
            response['occupancy_profile_id'], 'occupancy_profile_id'
        ),
        tracked_collision_geometry_count=_int(
            response['tracked_collision_geometry_count'],
            'tracked_collision_geometry_count', 1,
        ),
        runtime_session_id=_hex(response['runtime_session_id'], 'runtime_session_id', 32),
        grasp_center_base_um=received_vectors[0],
        approach_q1e6=received_vectors[1],
        closing_q1e6=received_vectors[2],
        gripper_width_um=width_um,
        geometry_source=_text(response['geometry_source'], 'geometry_source'),
        association_policy=_text(response['association_policy'], 'association_policy'),
    )
    # Core contract validation recomputes both candidate and association receipts.
    validate_frozen_grasp_association(association)
    return association


def make_begin_monitor_request(association: FrozenGraspAssociation) -> dict:
    return {
        'schema_version': 1,
        'runtime_session_id': association.runtime_session_id,
        'association_id': association.association_id,
        'object_handle': association.object_handle,
        'association_receipt_sha256': association.receipt_sha256,
        'requested_ttl_sec': MONITOR_TTL_SEC,
    }


def _execution_snapshot_id(monitor_id: str, data_sha256: str) -> str:
    return 'exec-occ-' + _sha_lines((
        'execution-target-excluded-occupancy-id-v1', monitor_id,
        data_sha256, EXECUTION_OCCUPANCY_PROFILE_ID,
    ))[:24]


def _occupancy_receipt(snapshot: TargetExcludedOccupancySnapshot) -> str:
    return _sha_lines((
        'execution-target-excluded-occupancy-v1', snapshot.snapshot_id,
        snapshot.monitor_id, snapshot.association_id,
        snapshot.association_receipt_sha256, snapshot.object_handle,
        snapshot.lease_id, snapshot.frame_id, snapshot.scene_revision,
        snapshot.lease_receipt_sha256, snapshot.scene_fingerprint_sha256,
        snapshot.tracked_collision_geometry_count, EXECUTION_OCCUPANCY_PROFILE_ID,
        EXECUTION_OCCUPANCY_FRAME, EXECUTION_OCCUPANCY_ENCODING,
        *EXECUTION_OCCUPANCY_SIZE_XYZ, EXECUTION_OCCUPANCY_TOTAL_VOXELS,
        snapshot.excluded_collision_geometry_count,
        snapshot.rasterized_collision_geometry_count,
        snapshot.occupied_voxel_count, snapshot.data_sha256,
        EXECUTION_OCCUPANCY_SOURCE, EXECUTION_OCCUPANCY_COVERAGE_SCOPE,
        EXECUTION_OCCUPANCY_TARGET_POLICY, '1', '0', '1', '1', '1',
    ))


def _parse_occupancy(
    value: object, *, monitor_id: str, object_handle: str,
    association: FrozenGraspAssociation,
) -> TargetExcludedOccupancySnapshot:
    payload = _mapping(value, 'target_excluded_occupancy')
    _strict(payload, OCCUPANCY_FIELDS, 'target_excluded_occupancy')
    if _int(payload['schema_version'], 'occupancy.schema_version') != 1:
        _fail('WIRE_SCHEMA_MISMATCH', 'target occupancy schema_version must be 1')
    _int(payload['scene_revision'], 'occupancy.scene_revision')
    for field, expected in (
        ('lease_id', association.scene_lease_id), ('frame_id', association.frame_id),
        ('scene_revision', association.scene_revision),
        ('lease_receipt_sha256', association.scene_lease_receipt_sha256),
        ('scene_fingerprint_sha256', association.scene_fingerprint_sha256),
        ('tracked_collision_geometry_count', association.tracked_collision_geometry_count),
        ('profile_id', EXECUTION_OCCUPANCY_PROFILE_ID),
        ('coordinate_frame', EXECUTION_OCCUPANCY_FRAME),
        ('encoding', EXECUTION_OCCUPANCY_ENCODING),
        ('source', EXECUTION_OCCUPANCY_SOURCE),
        ('coverage_scope', EXECUTION_OCCUPANCY_COVERAGE_SCOPE),
        ('target_policy', EXECUTION_OCCUPANCY_TARGET_POLICY),
        ('association_id', association.association_id),
        ('association_receipt_sha256', association.receipt_sha256),
    ):
        if payload[field] != expected:
            _fail('EXECUTION_OCCUPANCY_BINDING_MISMATCH', f'occupancy {field} mismatch')
    if abs(_float(payload['resolution_m'], 'resolution_m') - RESOLUTION_M) > 1e-7:
        _fail('EXECUTION_OCCUPANCY_PROFILE_MISMATCH', 'occupancy resolution mismatch')
    for field, expected in (
        ('minimum_xyz_m', MINIMUM_XYZ_M), ('maximum_xyz_m', MAXIMUM_XYZ_M),
    ):
        actual = _vector(payload[field], 3, field)
        if any(abs(a-b) > 1e-7 for a, b in zip(actual, expected)):
            _fail('EXECUTION_OCCUPANCY_PROFILE_MISMATCH', f'{field} mismatch')
    if _int_vector(payload['size_xyz'], 3, 'size_xyz') != EXECUTION_OCCUPANCY_SIZE_XYZ:
        _fail('EXECUTION_OCCUPANCY_PROFILE_MISMATCH', 'occupancy size mismatch')
    total = _int(payload['total_voxel_count'], 'total_voxel_count', 1)
    occupied = _int(payload['occupied_voxel_count'], 'occupied_voxel_count', 1)
    tracked = _int(payload['tracked_collision_geometry_count'], 'tracked_count', 1)
    excluded = _int(payload['excluded_collision_geometry_count'], 'excluded_count', 1)
    rasterized = _int(payload['rasterized_collision_geometry_count'], 'rasterized_count', 1)
    if total != EXECUTION_OCCUPANCY_TOTAL_VOXELS or occupied > total or excluded + rasterized != tracked:
        _fail('INVALID_EXECUTION_OCCUPANCY', 'occupancy counts are inconsistent')
    try:
        packed = base64.b64decode(
            _text(payload['occupancy_data_base64'], 'occupancy_data_base64', 200_000),
            validate=True,
        )
    except (ValueError, binascii.Error) as exc:
        raise ExecutionSceneContractError(
            'INVALID_OCCUPANCY_BASE64', 'occupancy data is not strict Base64'
        ) from exc
    if len(packed) != PACKED_BYTES or sum(item.bit_count() for item in packed) != occupied:
        _fail('INVALID_EXECUTION_OCCUPANCY', 'occupancy byte length/popcount mismatch')
    data_sha = hashlib.sha256(packed).hexdigest()
    if payload['occupancy_sha256'] != data_sha:
        _fail('EXECUTION_OCCUPANCY_DIGEST_MISMATCH', 'occupancy SHA-256 mismatch')
    if not (
        payload['conservative_rasterization'] is True
        and payload['all_tracked_colliders_rasterized'] is False
        and payload['declared_volume_complete'] is True
        and payload['full_scene_occupancy_coverage_ok'] is True
        and payload['execution_scene_coverage_ok'] is True
    ):
        _fail('INCOMPLETE_SCENE_COVERAGE', 'target-excluded occupancy gates are not complete')
    snapshot = TargetExcludedOccupancySnapshot(
        snapshot_id=_text(payload['occupancy_snapshot_id'], 'occupancy_snapshot_id'),
        receipt_sha256=_hex(payload['occupancy_receipt_sha256'], 'occupancy_receipt_sha256'),
        data_sha256=data_sha, packed_data=packed,
        occupied_voxel_count=occupied, total_voxel_count=total,
        tracked_collision_geometry_count=tracked,
        excluded_collision_geometry_count=excluded,
        rasterized_collision_geometry_count=rasterized,
        profile_id=EXECUTION_OCCUPANCY_PROFILE_ID,
        lease_id=association.scene_lease_id,
        lease_receipt_sha256=association.scene_lease_receipt_sha256,
        frame_id=association.frame_id, scene_revision=association.scene_revision,
        scene_fingerprint_sha256=association.scene_fingerprint_sha256,
        monitor_id=monitor_id, association_id=association.association_id,
        association_receipt_sha256=association.receipt_sha256,
        object_handle=object_handle,
    )
    if snapshot.snapshot_id != _execution_snapshot_id(monitor_id, data_sha):
        _fail('EXECUTION_OCCUPANCY_ID_MISMATCH', 'occupancy snapshot ID mismatch')
    if snapshot.receipt_sha256 != _occupancy_receipt(snapshot):
        _fail('EXECUTION_OCCUPANCY_RECEIPT_MISMATCH', 'occupancy receipt mismatch')
    return snapshot


def _monitor_receipt(lease: SceneMonitorLease, association, occupancy) -> str:
    return _sha_lines((
        'execution-scene-monitor-v1', lease.monitor_id,
        association.runtime_session_id, association.association_id,
        association.receipt_sha256, association.object_handle,
        association.scene_lease_id, association.frame_id,
        association.scene_revision, association.scene_fingerprint_sha256,
        lease.comparison_approach_baseline_fingerprint_sha256,
        lease.comparison_target_exempt_baseline_fingerprint_sha256,
        association.tracked_collision_geometry_count, association.candidate_id,
        occupancy.snapshot_id, occupancy.receipt_sha256, occupancy.data_sha256,
        int(MONITOR_TTL_SEC), '1', 250000, '1', MONITOR_TRACKING_SCOPE,
        ATTACHED_MOTION_POLICY,
    ))


def validate_begin_monitor_exchange(
    request_value: object, response_value: object,
    association: FrozenGraspAssociation,
) -> Tuple[SceneMonitorLease, TargetExcludedOccupancySnapshot]:
    request = _mapping(request_value, 'begin monitor request')
    response = _mapping(response_value, 'begin monitor response')
    _strict(request, BEGIN_REQUEST_FIELDS, 'begin monitor request')
    _strict(response, BEGIN_RESPONSE_FIELDS, 'begin monitor response')
    if _int(request['schema_version'], 'request.schema_version') != 1:
        _fail('WIRE_SCHEMA_MISMATCH', 'monitor request schema_version must be 1')
    requested_ttl = _float(request['requested_ttl_sec'], 'request.requested_ttl_sec')
    if abs(requested_ttl - MONITOR_TTL_SEC) > 1e-6:
        _fail(
            'MONITOR_TTL_MISMATCH',
            f'monitor request TTL must be exactly {MONITOR_TTL_SEC:g} seconds',
        )
    if dict(request) != make_begin_monitor_request(association):
        _fail('MONITOR_BINDING_MISMATCH', 'begin monitor request changed')
    if (
        _int(response['schema_version'], 'response.schema_version') != 1
        or _int(response['sequence'], 'response.sequence') != 0
    ):
        _fail('WIRE_SCHEMA_MISMATCH', 'monitor must begin at schema 1 sequence 0')
    _int(response['scene_revision'], 'response.scene_revision')
    _int(
        response['tracked_collision_geometry_count'],
        'response.tracked_collision_geometry_count',
        1,
    )
    for field, expected in (
        ('runtime_session_id', association.runtime_session_id),
        ('association_id', association.association_id),
        ('object_handle', association.object_handle),
        ('association_receipt_sha256', association.receipt_sha256),
        ('lease_id', association.scene_lease_id), ('frame_id', association.frame_id),
        ('scene_revision', association.scene_revision),
        ('scene_fingerprint_sha256', association.scene_fingerprint_sha256),
        ('tracked_collision_geometry_count', association.tracked_collision_geometry_count),
        ('candidate_id', association.candidate_id),
        ('tracking_scope', MONITOR_TRACKING_SCOPE),
        ('attached_motion_policy', ATTACHED_MOTION_POLICY),
    ):
        if response[field] != expected:
            _fail('MONITOR_BINDING_MISMATCH', f'monitor {field} mismatch')
    if response['active'] is not True:
        _fail('MONITOR_INACTIVE', 'Unity monitor is not active')
    ttl = _float(response['ttl_sec'], 'ttl_sec')
    gap = _float(response['maximum_internal_audit_gap_sec'], 'maximum_internal_audit_gap_sec')
    if (
        abs(ttl - MONITOR_TTL_SEC) > 1e-6
        or response['internal_audit_continuous'] is not True
        or abs(gap - MAXIMUM_ALLOWED_MONITOR_GAP_SEC) > 1e-6
        or response['motion_interlock_active'] is not True
    ):
        _fail('CONTINUOUS_AUDIT_UNAVAILABLE', 'Unity monitor audit profile is invalid')
    lease = SceneMonitorLease(
        monitor_id=_opaque_id(response['monitor_id'], 'mon-', 'monitor_id'),
        begin_receipt_sha256=_hex(response['monitor_receipt_sha256'], 'monitor_receipt_sha256'),
        runtime_session_id=association.runtime_session_id,
        association_id=association.association_id,
        association_receipt_sha256=association.receipt_sha256,
        object_handle=association.object_handle,
        frame_id=association.frame_id,
        initial_scene_revision=association.scene_revision,
        baseline_scene_fingerprint_sha256=association.scene_fingerprint_sha256,
        comparison_approach_baseline_fingerprint_sha256=_hex(
            response['comparison_approach_baseline_fingerprint_sha256'],
            'comparison_approach_baseline_fingerprint_sha256',
        ),
        comparison_target_exempt_baseline_fingerprint_sha256=_hex(
            response['comparison_target_exempt_baseline_fingerprint_sha256'],
            'comparison_target_exempt_baseline_fingerprint_sha256',
        ),
        issued_at_unity_sec=_float(response['issued_at_unity_sec'], 'issued_at_unity_sec'),
        ttl_sec=ttl, internal_audit_continuous=True,
        maximum_internal_audit_gap_sec=gap, motion_interlock_active=True,
    )
    occupancy = _parse_occupancy(
        response['target_excluded_occupancy'], monitor_id=lease.monitor_id,
        object_handle=association.object_handle, association=association,
    )
    if lease.begin_receipt_sha256 != _monitor_receipt(lease, association, occupancy):
        _fail('MONITOR_RECEIPT_MISMATCH', 'monitor begin receipt mismatch')
    return lease, occupancy


def occupied_voxel_centers(
    snapshot: TargetExcludedOccupancySnapshot,
) -> Tuple[Tuple[float, float, float], ...]:
    '''Decode x-fastest/MSB-first bits into deterministic base_link centers.'''

    points = []
    sx, sy, _ = EXECUTION_OCCUPANCY_SIZE_XYZ
    plane = sx * sy
    for byte_index, value in enumerate(snapshot.packed_data):
        if not value:
            continue
        for bit in range(8):
            if not value & (1 << (7-bit)):
                continue
            linear = byte_index * 8 + bit
            if linear >= EXECUTION_OCCUPANCY_TOTAL_VOXELS:
                _fail('INVALID_EXECUTION_OCCUPANCY', 'padding bit is occupied')
            z, xy = divmod(linear, plane)
            y, x = divmod(xy, sx)
            points.append((
                MINIMUM_XYZ_M[0] + (x + 0.5) * RESOLUTION_M,
                MINIMUM_XYZ_M[1] + (y + 0.5) * RESOLUTION_M,
                MINIMUM_XYZ_M[2] + (z + 0.5) * RESOLUTION_M,
            ))
    if len(points) != snapshot.occupied_voxel_count:
        _fail('INVALID_EXECUTION_OCCUPANCY', 'decoded occupancy count mismatch')
    return tuple(points)


def occupancy_cloud_sha256(points: Sequence[Sequence[float]]) -> str:
    return hashlib.sha256(
        b''.join(struct.pack('<fff', *point) for point in points)
    ).hexdigest()


def as_environment_observation(
    snapshot: TargetExcludedOccupancySnapshot,
    source: EnvironmentObservation,
) -> EnvironmentObservation:
    '''Convert exact target-excluded voxel centers to MoveIt's pure observation.

    This is intentionally a *post-freeze* partition: Unity excluded only the
    anonymous body associated with the already-selected grasp.  It must never
    be mistaken for RefTR's earlier predicted-mask partition or fed back into
    candidate ranking.
    '''

    if (
        source.source_frame_id != snapshot.frame_id
        or source.source_scene_revision != snapshot.scene_revision
    ):
        _fail('EXECUTION_OCCUPANCY_BINDING_MISMATCH', 'source RGB-D frame changed')
    points = occupied_voxel_centers(snapshot)
    return EnvironmentObservation(
        environment_id=snapshot.receipt_sha256,
        source_frame_id=source.source_frame_id,
        source_scene_revision=source.source_scene_revision,
        source_depth_sha256=source.source_depth_sha256,
        target_mask_sha256=source.target_mask_sha256,
        optical_frame_id='base_link', base_frame_id='base_link',
        base_from_optical=_IDENTITY, voxel_size_m=RESOLUTION_M,
        min_depth_m=source.min_depth_m, max_depth_m=source.max_depth_m,
        target_padding_px=source.target_padding_px,
        valid_depth_pixel_count=source.valid_depth_pixel_count,
        invalid_depth_pixel_count=source.invalid_depth_pixel_count,
        range_rejected_pixel_count=source.range_rejected_pixel_count,
        predicted_target_pixel_count=source.predicted_target_pixel_count,
        excluded_target_pixel_count=source.excluded_target_pixel_count,
        occupied_voxel_count=len(points), cloud_sha256=occupancy_cloud_sha256(points),
        points_optical_xyz_m=points,
        target_surface_sha256=source.target_surface_sha256,
        target_surface_points_base_xyz_m=source.target_surface_points_base_xyz_m,
        semantic_labels_present=False,
        object_partitioning='post_freeze_anonymous_unity_target_exclusion',
        robot_geometry_excluded=True,
    )


def bind_execution_occupancy(
    snapshot: TargetExcludedOccupancySnapshot,
    *, planning_environment_id: str, planning_receipt_sha256: str,
    planning_octomap_sha256: str, planning_octomap_serialized_bytes: int,
) -> ExecutionOccupancyBinding:
    '''Bind the verified Unity bytes to the exact installed MoveIt snapshot.'''

    return ExecutionOccupancyBinding(
        snapshot_id=snapshot.snapshot_id, receipt_sha256=snapshot.receipt_sha256,
        data_sha256=snapshot.data_sha256, profile_id=snapshot.profile_id,
        occupied_voxel_count=snapshot.occupied_voxel_count,
        total_voxel_count=snapshot.total_voxel_count,
        tracked_collision_geometry_count=snapshot.tracked_collision_geometry_count,
        excluded_collision_geometry_count=snapshot.excluded_collision_geometry_count,
        rasterized_collision_geometry_count=snapshot.rasterized_collision_geometry_count,
        monitor_id=snapshot.monitor_id, object_handle=snapshot.object_handle,
        association_id=snapshot.association_id,
        association_receipt_sha256=snapshot.association_receipt_sha256,
        scene_lease_id=snapshot.lease_id,
        scene_lease_receipt_sha256=snapshot.lease_receipt_sha256,
        frame_id=snapshot.frame_id, scene_revision=snapshot.scene_revision,
        scene_fingerprint_sha256=snapshot.scene_fingerprint_sha256,
        planning_environment_id=planning_environment_id,
        planning_receipt_sha256=planning_receipt_sha256,
        planning_octomap_sha256=planning_octomap_sha256,
        planning_octomap_serialized_bytes=planning_octomap_serialized_bytes,
    )
