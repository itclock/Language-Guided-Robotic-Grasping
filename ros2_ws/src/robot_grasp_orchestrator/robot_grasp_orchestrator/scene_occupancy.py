'''Strict contract for Unity's anonymous conservative scene-occupancy grid.

The grid is intentionally captured only after VLG has frozen a model-ranked
candidate and its three trajectories. It therefore cannot influence target
selection.  This module validates every field and recomputes both content and
cross-language receipts without importing ROS, so malformed or overclaimed
occupancy data fails before it reaches the orchestrator.
'''

import base64
import binascii
import hashlib
import math
from dataclasses import dataclass


SCHEMA_VERSION = 1
PROFILE_ID = 'base_workspace_20mm_v2'
COORDINATE_FRAME = 'base_link'
ENCODING = 'bitpack_msb_x_fastest_y_then_z'
SOURCE = 'unity_physics_collider_conservative_voxelization'
COVERAGE_SCOPE = 'fixed_base_grid_all_enabled_non_robot_nontrigger_colliders'
TARGET_POLICY = 'includes_all_non_robot_colliders_no_target_identity_or_exclusion'
RESOLUTION_M = 0.02
MIN_XYZ_M = (-1.0, -1.0, -0.8)
MAX_XYZ_M = (1.0, 1.0, 1.5)
SIZE_XYZ = (100, 100, 115)
TOTAL_VOXELS = SIZE_XYZ[0] * SIZE_XYZ[1] * SIZE_XYZ[2]
PACKED_BYTES = (TOTAL_VOXELS + 7) // 8
# Unity serializes these profile values from IEEE-754 float fields. Accept one
# small serialization envelope, while still rejecting any meaningful profile
# or grid change.
PROFILE_FLOAT_TOLERANCE = 1.0e-7

REQUEST_FIELDS = frozenset({
    'schema_version', 'lease_id', 'frame_id', 'scene_revision',
    'lease_receipt_sha256', 'scene_fingerprint_sha256',
    'tracked_collision_geometry_count', 'profile_id',
})
RESPONSE_FIELDS = frozenset({
    'schema_version', 'occupancy_snapshot_id', 'lease_id', 'frame_id',
    'scene_revision', 'lease_receipt_sha256', 'scene_fingerprint_sha256',
    'tracked_collision_geometry_count', 'profile_id', 'coordinate_frame',
    'encoding', 'resolution_m', 'minimum_xyz_m', 'maximum_xyz_m',
    'size_xyz', 'total_voxel_count', 'occupied_voxel_count',
    'occupancy_data_base64', 'occupancy_sha256',
    'occupancy_receipt_sha256', 'source', 'coverage_scope', 'target_policy',
    'conservative_rasterization', 'all_tracked_colliders_rasterized',
    'excluded_collision_geometry_count',
    'rasterized_collision_geometry_count', 'association_id',
    'association_receipt_sha256',
    'declared_volume_complete', 'full_scene_occupancy_coverage_ok',
    'execution_scene_coverage_ok',
})


def _object(value, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be an object')
    return value


def _strict(value: dict, fields, label: str) -> None:
    actual = frozenset(value)
    if actual != fields:
        missing = sorted(fields - actual)
        extra = sorted(actual - fields)
        raise ValueError(f'{label} fields mismatch: missing={missing}, extra={extra}')


def _text(value, label: str, maximum: int = 256) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise ValueError(f'{label} must contain 1..{maximum} characters')
    return value


def _lower_hex(value, label: str, length: int = 64) -> str:
    text = _text(value, label, length)
    if len(text) != length or any(ch not in '0123456789abcdef' for ch in text):
        raise ValueError(f'{label} must be lowercase {length}-character hex')
    return text


def _integer(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{label} must be an integer')
    return value


def _flag(value, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f'{label} must be boolean')
    return value


def _finite(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label} must be numeric')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f'{label} must be finite')
    return result


def _numeric_triplet(
    value, expected, label: str, tolerance: float = PROFILE_FLOAT_TOLERANCE
):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f'{label} must be a three-element array')
    parsed = tuple(_finite(item, f'{label}[{index}]') for index, item in enumerate(value))
    if any(abs(actual - wanted) > tolerance for actual, wanted in zip(parsed, expected)):
        raise ValueError(f'{label} does not match profile {PROFILE_ID}')
    return parsed


def _integer_triplet(value, expected, label: str):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f'{label} must be a three-element array')
    parsed = tuple(_integer(item, f'{label}[{index}]') for index, item in enumerate(value))
    if parsed != expected:
        raise ValueError(f'{label} does not match profile {PROFILE_ID}')
    return parsed


def snapshot_id(lease_id: str, occupancy_sha256: str) -> str:
    canonical = '\n'.join((
        'scene-occupancy-id-v1', lease_id, occupancy_sha256, PROFILE_ID,
    ))
    return 'occ-' + hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:24]


def receipt_sha256(
    occupancy_snapshot_id: str,
    lease_id: str,
    lease_receipt_sha256: str,
    scene_fingerprint_sha256: str,
    tracked_collision_geometry_count: int,
    occupied_voxel_count: int,
    occupancy_sha256: str,
) -> str:
    '''Return the integer/string-only canonical receipt shared with Unity.'''

    canonical = '\n'.join((
        'scene-occupancy-snapshot-v1',
        occupancy_snapshot_id,
        lease_id,
        lease_receipt_sha256,
        scene_fingerprint_sha256,
        str(int(tracked_collision_geometry_count)),
        PROFILE_ID,
        COORDINATE_FRAME,
        ENCODING,
        str(SIZE_XYZ[0]),
        str(SIZE_XYZ[1]),
        str(SIZE_XYZ[2]),
        str(TOTAL_VOXELS),
        str(int(occupied_voxel_count)),
        occupancy_sha256,
        SOURCE,
        COVERAGE_SCOPE,
        TARGET_POLICY,
        '1',  # conservative_rasterization
        '1',  # all_tracked_colliders_rasterized
        '1',  # declared_volume_complete
        '0',  # full_scene_occupancy_coverage_ok
        '0',  # execution_scene_coverage_ok
    ))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def make_capture_request(lease) -> dict:
    return {
        'schema_version': SCHEMA_VERSION,
        'lease_id': lease.lease_id,
        'frame_id': lease.frame_id,
        'scene_revision': int(lease.scene_revision),
        'lease_receipt_sha256': lease.receipt_sha256,
        'scene_fingerprint_sha256': lease.scene_fingerprint_sha256,
        'tracked_collision_geometry_count': int(
            lease.tracked_collision_geometry_count
        ),
        'profile_id': PROFILE_ID,
    }


@dataclass(frozen=True)
class SceneOccupancySnapshot:
    snapshot_id: str
    lease_id: str
    frame_id: str
    scene_revision: int
    receipt_sha256: str
    data_sha256: str
    occupied_voxel_count: int
    total_voxel_count: int
    tracked_collision_geometry_count: int
    profile_id: str
    packed_data: bytes
    declared_volume_complete: bool
    full_scene_occupancy_coverage_ok: bool
    execution_scene_coverage_ok: bool

    def is_occupied(self, x: int, y: int, z: int) -> bool:
        '''Read one voxel using the published x-fastest, MSB-first encoding.'''

        if not (0 <= x < SIZE_XYZ[0] and 0 <= y < SIZE_XYZ[1] and 0 <= z < SIZE_XYZ[2]):
            raise IndexError('scene occupancy voxel index is outside the fixed grid')
        linear = x + SIZE_XYZ[0] * (y + SIZE_XYZ[1] * z)
        return bool(self.packed_data[linear >> 3] & (1 << (7 - (linear & 7))))


def validate_capture_exchange(request_value, response_value, lease) -> SceneOccupancySnapshot:
    request = _object(request_value, 'capture_scene_occupancy request')
    response = _object(response_value, 'capture_scene_occupancy response')
    _strict(request, REQUEST_FIELDS, 'capture_scene_occupancy request')
    _strict(response, RESPONSE_FIELDS, 'capture_scene_occupancy response')

    expected_request = make_capture_request(lease)
    if request != expected_request:
        raise ValueError('capture_scene_occupancy request does not match stored lease')
    if _integer(response['schema_version'], 'response.schema_version') != SCHEMA_VERSION:
        raise ValueError('capture_scene_occupancy schema_version must be 1')

    lease_bindings = {
        'lease_id': _lower_hex(response['lease_id'], 'response.lease_id', 32),
        'frame_id': _text(response['frame_id'], 'response.frame_id', 128),
        'scene_revision': _integer(
            response['scene_revision'], 'response.scene_revision'
        ),
        'lease_receipt_sha256': _lower_hex(
            response['lease_receipt_sha256'],
            'response.lease_receipt_sha256',
        ),
        'scene_fingerprint_sha256': _lower_hex(
            response['scene_fingerprint_sha256'],
            'response.scene_fingerprint_sha256',
        ),
        'tracked_collision_geometry_count': _integer(
            response['tracked_collision_geometry_count'],
            'response.tracked_collision_geometry_count',
        ),
    }
    expected_bindings = {
        'lease_id': lease.lease_id,
        'frame_id': lease.frame_id,
        'scene_revision': int(lease.scene_revision),
        'lease_receipt_sha256': lease.receipt_sha256,
        'scene_fingerprint_sha256': lease.scene_fingerprint_sha256,
        'tracked_collision_geometry_count': int(lease.tracked_collision_geometry_count),
    }
    for field, actual in lease_bindings.items():
        if actual != expected_bindings[field]:
            raise ValueError(f'capture_scene_occupancy {field} mismatch')

    if response['profile_id'] != PROFILE_ID:
        raise ValueError('capture_scene_occupancy profile mismatch')
    if response['coordinate_frame'] != COORDINATE_FRAME:
        raise ValueError('capture_scene_occupancy coordinate frame mismatch')
    if response['encoding'] != ENCODING:
        raise ValueError('capture_scene_occupancy encoding mismatch')
    if (
        abs(_finite(response['resolution_m'], 'response.resolution_m') - RESOLUTION_M)
        > PROFILE_FLOAT_TOLERANCE
    ):
        raise ValueError('capture_scene_occupancy resolution mismatch')
    _numeric_triplet(response['minimum_xyz_m'], MIN_XYZ_M, 'response.minimum_xyz_m')
    _numeric_triplet(response['maximum_xyz_m'], MAX_XYZ_M, 'response.maximum_xyz_m')
    _integer_triplet(response['size_xyz'], SIZE_XYZ, 'response.size_xyz')

    total = _integer(response['total_voxel_count'], 'response.total_voxel_count')
    occupied = _integer(response['occupied_voxel_count'], 'response.occupied_voxel_count')
    if total != TOTAL_VOXELS or not 0 < occupied <= total:
        raise ValueError('capture_scene_occupancy voxel counts are invalid')
    encoded = _text(response['occupancy_data_base64'], 'response.occupancy_data_base64', 200_000)
    try:
        packed = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError('capture_scene_occupancy data is not strict Base64') from exc
    if len(packed) != PACKED_BYTES:
        raise ValueError('capture_scene_occupancy packed byte length mismatch')
    actual_occupied = sum(byte.bit_count() for byte in packed)
    if actual_occupied != occupied:
        raise ValueError('capture_scene_occupancy occupied count mismatch')
    data_sha = hashlib.sha256(packed).hexdigest()
    if _lower_hex(response['occupancy_sha256'], 'response.occupancy_sha256') != data_sha:
        raise ValueError('capture_scene_occupancy data SHA-256 mismatch')

    for field, expected in (
        ('source', SOURCE),
        ('coverage_scope', COVERAGE_SCOPE),
        ('target_policy', TARGET_POLICY),
    ):
        if response[field] != expected:
            raise ValueError(f'capture_scene_occupancy {field} mismatch')
    conservative = _flag(
        response['conservative_rasterization'], 'response.conservative_rasterization'
    )
    all_rasterized = _flag(
        response['all_tracked_colliders_rasterized'],
        'response.all_tracked_colliders_rasterized',
    )
    excluded_count = _integer(
        response['excluded_collision_geometry_count'],
        'response.excluded_collision_geometry_count',
    )
    rasterized_count = _integer(
        response['rasterized_collision_geometry_count'],
        'response.rasterized_collision_geometry_count',
    )
    # Protocol 1.0 uses one DTO for both the original all-collider snapshot and
    # the later execution target-excluded snapshot.  The legacy capture must
    # carry explicit empty association bindings so it cannot be mistaken for
    # execution-grade occupancy.
    if (
        excluded_count != 0
        or rasterized_count != lease.tracked_collision_geometry_count
        or response['association_id'] != ''
        or response['association_receipt_sha256'] != ''
    ):
        raise ValueError(
            'capture_scene_occupancy unexpectedly contains target-exclusion bindings'
        )
    volume_complete = _flag(
        response['declared_volume_complete'], 'response.declared_volume_complete'
    )
    full_coverage = _flag(
        response['full_scene_occupancy_coverage_ok'],
        'response.full_scene_occupancy_coverage_ok',
    )
    execution_coverage = _flag(
        response['execution_scene_coverage_ok'],
        'response.execution_scene_coverage_ok',
    )
    if not conservative or not all_rasterized or not volume_complete:
        raise ValueError('capture_scene_occupancy does not prove its declared grid volume')
    if full_coverage or execution_coverage:
        raise ValueError('capture_scene_occupancy overclaims full/execution coverage')

    expected_snapshot_id = snapshot_id(lease.lease_id, data_sha)
    if response['occupancy_snapshot_id'] != expected_snapshot_id:
        raise ValueError('capture_scene_occupancy snapshot ID mismatch')
    expected_receipt = receipt_sha256(
        expected_snapshot_id,
        lease.lease_id,
        lease.receipt_sha256,
        lease.scene_fingerprint_sha256,
        lease.tracked_collision_geometry_count,
        occupied,
        data_sha,
    )
    receipt = _lower_hex(
        response['occupancy_receipt_sha256'],
        'response.occupancy_receipt_sha256',
    )
    if receipt != expected_receipt:
        raise ValueError('capture_scene_occupancy receipt SHA-256 mismatch')

    return SceneOccupancySnapshot(
        snapshot_id=expected_snapshot_id,
        lease_id=lease.lease_id,
        frame_id=lease.frame_id,
        scene_revision=int(lease.scene_revision),
        receipt_sha256=receipt,
        data_sha256=data_sha,
        occupied_voxel_count=occupied,
        total_voxel_count=total,
        tracked_collision_geometry_count=lease.tracked_collision_geometry_count,
        profile_id=PROFILE_ID,
        packed_data=packed,
        declared_volume_complete=volume_complete,
        full_scene_occupancy_coverage_ok=full_coverage,
        execution_scene_coverage_ok=execution_coverage,
    )
