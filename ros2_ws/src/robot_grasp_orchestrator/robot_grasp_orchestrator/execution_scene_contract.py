'''Fail-closed execution-scene evidence for the VLG backend.

This module is deliberately independent from ROS, Unity networking and robot
motion.  It answers two safety questions which must remain separate from
candidate selection:

1. Which *already frozen* plan, candidate, RGB-D frame, scene lease, anonymous
   geometric association, target-excluded occupancy, MoveIt snapshot,
   trajectory sweep, tool calibration and robot start state are authorized?
2. Did Unity continuously report the same execution scene while that one plan
   was being executed?

The anonymous object handle is accepted only after model rank and grasp pose
have been frozen.  It is an execution-consistency token, never an input to
ranking, IK or planning.  Names, tags, semantic labels, object transforms and
Ground Truth are intentionally absent from every public data structure.

执行侧原则：任何缺失字段、摘要不一致、序号跳变、监控超时、场景回退或未授权
几何变化都抛出 ``ExecutionSceneContractError``，调用方必须停止运动并使 plan 失效。
'''

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple


SCHEMA_VERSION = 1
CONTRACT_PROFILE_ID = 'vlg_execution_scene_contract_v1'
ASSOCIATION_GEOMETRY_SOURCE = 'unity_physics_generic_frozen_grasp_association'
ASSOCIATION_POLICY = (
    'unique_dynamic_rigidbody_in_frozen_parallel_jaw_corridor_v1'
)
EXECUTION_OCCUPANCY_SOURCE = (
    'unity_physics_collider_conservative_voxelization'
)
EXECUTION_OCCUPANCY_PROFILE_ID = 'base_workspace_20mm_v2'
EXECUTION_OCCUPANCY_FRAME = 'base_link'
EXECUTION_OCCUPANCY_ENCODING = 'bitpack_msb_x_fastest_y_then_z'
EXECUTION_OCCUPANCY_COVERAGE_SCOPE = (
    'fixed_base_grid_all_enabled_non_robot_nontrigger_colliders'
)
EXECUTION_OCCUPANCY_SIZE_XYZ = (100, 100, 115)
EXECUTION_OCCUPANCY_TOTAL_VOXELS = 1_150_000
EXECUTION_OCCUPANCY_TARGET_POLICY = (
    'excludes_server_associated_frozen_target_subtree_no_identity_export'
)
MONITOR_TRACKING_SCOPE = (
    'camera_base_and_all_enabled_non_robot_nontrigger_colliders_with_server_bound_target_partition'
)
ATTACHED_MOTION_POLICY = (
    'server_bound_target_motion_during_contact_closure_or_lift'
)

# The complete target-excluded OctoMap must be installed once during Prepare
# and independently replayed during Preflight before any motion is authorized.
# On the supported portable PointNet++/MoveIt path this consumes most of a
# 60-second lease, so the bounded execution monitor uses a two-minute profile.
# Unity still audits every rendered frame and failures remain sticky; this
# changes the time budget, not the scene-change or motion-interlock policy.
MONITOR_TTL_SEC = 120.0
DEFAULT_MAX_MONITOR_GAP_SEC = 0.25
MAXIMUM_ALLOWED_MONITOR_GAP_SEC = 0.25
MAXIMUM_TRAJECTORY_JOINT_STEP_RAD = 0.05
MAXIMUM_TRAJECTORY_SAMPLES = 10_000
REQUIRED_PHASES = ('approach', 'attached_lift')

_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
_UUID_HEX_RE = re.compile(r'^[0-9a-f]{32}$')
_SAFE_TOKEN_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:-]*$')


class ExecutionSceneContractError(ValueError):
    '''Stable fail-closed validation error suitable for an execution abort.'''

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _fail(code: str, message: str):
    raise ExecutionSceneContractError(code, message)


def _sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        _fail('INVALID_DIGEST', f'{field} must be lowercase SHA-256 hex')
    return value


def _uuid_hex(value: object, field: str) -> str:
    if not isinstance(value, str) or _UUID_HEX_RE.fullmatch(value) is None:
        _fail('INVALID_ID', f'{field} must be lowercase UUID hex')
    return value


def _safe_token(value: object, field: str, maximum: int = 128) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > maximum
        or _SAFE_TOKEN_RE.fullmatch(value) is None
    ):
        _fail('INVALID_ID', f'{field} contains an invalid token')
    return value


def _opaque_id(value: object, prefix: str, field: str) -> str:
    '''Validate Unity's Play-session-scoped opaque identifiers exactly.'''

    if (
        not isinstance(value, str)
        or not value.startswith(prefix)
        or _UUID_HEX_RE.fullmatch(value[len(prefix):]) is None
    ):
        _fail('INVALID_ID', f'{field} must use {prefix}<32 lowercase hex>')
    return value


def _execution_snapshot_id(value: object, field: str) -> str:
    '''Validate the shortened content-addressed execution occupancy ID.'''

    prefix = 'exec-occ-'
    suffix = (
        value[len(prefix):]
        if isinstance(value, str) and value.startswith(prefix)
        else ''
    )
    if len(suffix) != 24 or any(
        character not in '0123456789abcdef' for character in suffix
    ):
        _fail('INVALID_ID', f'{field} must use exec-occ-<24 lowercase hex>')
    return value


def _integer(value: object, field: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        _fail('INVALID_INTEGER', f'{field} must be an integer >= {minimum}')
    return value


def _finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail('INVALID_NUMBER', f'{field} must be a finite number')
    result = float(value)
    if not math.isfinite(result):
        _fail('INVALID_NUMBER', f'{field} must be a finite number')
    return result


def _flag(value: object, field: str) -> bool:
    if type(value) is not bool:
        _fail('INVALID_BOOLEAN', f'{field} must be boolean')
    return value


def _finite_vector(value: object, length: int, field: str) -> Tuple[float, ...]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes, bytearray))
        or len(value) != length
    ):
        _fail('INVALID_VECTOR', f'{field} must contain {length} finite numbers')
    result = tuple(_finite(item, f'{field}[{index}]') for index, item in enumerate(value))
    return result


def _integer_vector(value: object, length: int, field: str) -> Tuple[int, ...]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes, bytearray))
        or len(value) != length
    ):
        _fail('INVALID_VECTOR', f'{field} must contain {length} integers')
    return tuple(_integer(item, f'{field}[{index}]', -10_000_000) for index, item in enumerate(value))


def _joint_names(value: object, field: str) -> Tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        _fail('INVALID_JOINT_STATE', f'{field} must be a sequence')
    names = tuple(str(item) for item in value)
    if not names or len(names) != len(set(names)) or any(
        not name or len(name) > 96 or _SAFE_TOKEN_RE.fullmatch(name) is None
        for name in names
    ):
        _fail('INVALID_JOINT_STATE', f'{field} must contain unique safe joint names')
    return names


def _canonical_sha256(payload: Mapping[str, object], domain: bytes) -> str:
    try:
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(',', ':'),
            ensure_ascii=True,
            allow_nan=False,
        ).encode('ascii')
    except (TypeError, ValueError) as exc:
        raise ExecutionSceneContractError(
            'NON_CANONICAL_VALUE', 'contract payload is not canonical JSON'
        ) from exc
    return hashlib.sha256(domain + b'\0' + encoded).hexdigest()


def _newline_sha256(fields: Sequence[object]) -> str:
    '''Unity-compatible UTF-8 newline canonicalization with no trailing LF.'''

    return hashlib.sha256(
        '\n'.join(str(value) for value in fields).encode('utf-8')
    ).hexdigest()


def robot_start_sha256(
    joint_names: Sequence[str], joint_positions_rad: Sequence[float]
) -> str:
    '''Hash a named start state without depending on locale or JSON floats.'''

    names = _joint_names(joint_names, 'robot_start_joint_names')
    positions = _finite_vector(
        joint_positions_rad, len(names), 'robot_start_joint_positions_rad'
    )
    digest = hashlib.sha256(b'robotplatform-vlg-execution-start-v1\0')
    digest.update(struct.pack('>I', len(names)))
    for name, position in zip(names, positions):
        encoded = name.encode('utf-8')
        digest.update(struct.pack('>I', len(encoded)))
        digest.update(encoded)
        digest.update(struct.pack('>d', position))
    return digest.hexdigest()


@dataclass(frozen=True)
class FrozenGraspAssociation:
    '''Anonymous post-freeze geometry association returned by Unity.

    ``object_handle`` is deliberately private execution evidence.  A caller
    must never expose this object to the candidate loop or use it for rank
    fallback.  The booleans record the conditions under which it was created.
    '''

    association_id: str
    object_handle: str
    receipt_sha256: str
    candidate_contract_sha256: str
    plan_id: str
    candidate_id: str
    frame_id: str
    scene_revision: int
    scene_lease_id: str
    scene_lease_receipt_sha256: str
    scene_fingerprint_sha256: str
    source_occupancy_snapshot_id: str
    source_occupancy_receipt_sha256: str
    source_occupancy_sha256: str
    source_occupancy_profile_id: str
    tracked_collision_geometry_count: int
    runtime_session_id: str
    grasp_center_base_um: Tuple[int, int, int]
    approach_q1e6: Tuple[int, int, int]
    closing_q1e6: Tuple[int, int, int]
    gripper_width_um: int
    geometry_source: str = ASSOCIATION_GEOMETRY_SOURCE
    association_policy: str = ASSOCIATION_POLICY
    candidate_frozen_before_association: bool = True
    unique_geometry_match: bool = True
    semantic_identity_used: bool = False
    ground_truth_used: bool = False


def frozen_candidate_contract_sha256(association: FrozenGraspAssociation) -> str:
    '''Recompute Unity CandidateContractSha256 using quantized integers.'''

    return _newline_sha256((
        'frozen-grasp-candidate-v1',
        association.candidate_id,
        *association.grasp_center_base_um,
        *association.approach_q1e6,
        *association.closing_q1e6,
        association.gripper_width_um,
    ))


def frozen_association_receipt_sha256(association: FrozenGraspAssociation) -> str:
    '''Recompute Unity AssociationReceiptSha256 byte-for-byte.'''

    return _newline_sha256((
        'frozen-grasp-association-v1',
        association.association_id,
        association.runtime_session_id,
        association.scene_lease_id,
        association.frame_id,
        association.scene_revision,
        association.scene_lease_receipt_sha256,
        association.scene_fingerprint_sha256,
        association.tracked_collision_geometry_count,
        association.source_occupancy_snapshot_id,
        association.source_occupancy_receipt_sha256,
        association.source_occupancy_sha256,
        association.source_occupancy_profile_id,
        association.candidate_id,
        association.candidate_contract_sha256,
        association.object_handle,
        ASSOCIATION_GEOMETRY_SOURCE,
        ASSOCIATION_POLICY,
        '0',
    ))


@dataclass(frozen=True)
class ExecutionOccupancyBinding:
    '''Summary of Unity's complete fixed-grid occupancy with one target removed.'''

    snapshot_id: str
    receipt_sha256: str
    data_sha256: str
    profile_id: str
    occupied_voxel_count: int
    total_voxel_count: int
    tracked_collision_geometry_count: int
    excluded_collision_geometry_count: int
    rasterized_collision_geometry_count: int
    monitor_id: str
    object_handle: str
    association_id: str
    association_receipt_sha256: str
    scene_lease_id: str
    scene_lease_receipt_sha256: str
    frame_id: str
    scene_revision: int
    scene_fingerprint_sha256: str
    planning_environment_id: str
    planning_receipt_sha256: str
    planning_octomap_sha256: str
    planning_octomap_serialized_bytes: int
    source: str = EXECUTION_OCCUPANCY_SOURCE
    target_policy: str = EXECUTION_OCCUPANCY_TARGET_POLICY
    conservative_rasterization: bool = True
    all_non_target_colliders_rasterized: bool = True
    declared_volume_complete: bool = True
    associated_target_excluded_only: bool = True
    execution_scene_coverage_ok: bool = True


@dataclass(frozen=True)
class ExecutionSceneContract:
    '''All immutable evidence needed before a VLG plan may move the robot.'''

    sha256: str
    profile_id: str
    plan_id: str
    candidate_id: str
    candidate_rank: int
    frame_id: str
    scene_revision: int
    rgb_sha256: str
    depth_sha256: str
    scene_lease_id: str
    scene_lease_receipt_sha256: str
    scene_fingerprint_sha256: str
    monitor_id: str
    monitor_begin_receipt_sha256: str
    association: FrozenGraspAssociation
    occupancy: ExecutionOccupancyBinding
    trajectory_sweep_sha256: str
    trajectory_sweep_sample_count: int
    trajectory_sweep_max_joint_step_rad: float
    trajectory_segments: Tuple[str, ...]
    tool_axis_calibration_id: str
    tool0_runtime_calibration_id: str
    runtime_session_id: str
    robot_start_joint_names: Tuple[str, ...]
    robot_start_joint_positions_rad: Tuple[float, ...]
    robot_start_sha256: str
    maximum_monitor_gap_sec: float
    candidate_selection_frozen: bool = True
    candidate_fallback_forbidden: bool = True
    continuous_scene_monitoring_required: bool = True
    execution_ready: bool = True


def validate_frozen_grasp_association(value: FrozenGraspAssociation) -> None:
    '''Validate and recompute a Unity frozen-grasp association receipt.'''
    if not isinstance(value, FrozenGraspAssociation):
        _fail('MISSING_ASSOCIATION', 'frozen grasp association is required')
    _opaque_id(value.association_id, 'assoc-', 'association_id')
    _opaque_id(value.object_handle, 'obj-', 'object_handle')
    _sha256(value.receipt_sha256, 'association_receipt_sha256')
    _sha256(value.candidate_contract_sha256, 'candidate_contract_sha256')
    _safe_token(value.plan_id, 'association.plan_id')
    _safe_token(value.candidate_id, 'association.candidate_id')
    _safe_token(value.frame_id, 'association.frame_id')
    _integer(value.scene_revision, 'association.scene_revision')
    _uuid_hex(value.scene_lease_id, 'association.scene_lease_id')
    _sha256(value.scene_lease_receipt_sha256, 'association.scene_lease_receipt_sha256')
    _sha256(value.scene_fingerprint_sha256, 'association.scene_fingerprint_sha256')
    _safe_token(value.source_occupancy_snapshot_id, 'source_occupancy_snapshot_id')
    _sha256(value.source_occupancy_receipt_sha256, 'source_occupancy_receipt_sha256')
    _sha256(value.source_occupancy_sha256, 'source_occupancy_sha256')
    if value.source_occupancy_profile_id != EXECUTION_OCCUPANCY_PROFILE_ID:
        _fail('UNSUPPORTED_OCCUPANCY', 'source occupancy profile is unsupported')
    _integer(
        value.tracked_collision_geometry_count,
        'association.tracked_collision_geometry_count',
        1,
    )
    _uuid_hex(value.runtime_session_id, 'association.runtime_session_id')
    center = _integer_vector(value.grasp_center_base_um, 3, 'grasp_center_base_um')
    approach = _integer_vector(value.approach_q1e6, 3, 'approach_q1e6')
    closing = _integer_vector(value.closing_q1e6, 3, 'closing_q1e6')
    width = _integer(value.gripper_width_um, 'gripper_width_um', 5_000)
    if (
        abs(center[0]) > 2_000_000
        or abs(center[1]) > 2_000_000
        or not -500_000 <= center[2] <= 2_000_000
    ):
        _fail('INVALID_ASSOCIATION_CENTER', 'quantized grasp center is outside Unity workspace')
    if width > 115_000:
        _fail('INVALID_GRIPPER_WIDTH', 'quantized gripper width exceeds 0.115 m')
    for vector, field in ((approach, 'approach_q1e6'), (closing, 'closing_q1e6')):
        norm = math.sqrt(sum(component * component for component in vector))
        if abs(norm - 1_000_000.0) > 2.0:
            _fail('INVALID_ASSOCIATION_AXIS', f'{field} is not a quantized unit vector')
    dot = sum(left * right for left, right in zip(approach, closing))
    if abs(dot) > 2_000_000:
        _fail('INVALID_ASSOCIATION_AXIS', 'quantized grasp axes are not orthogonal')
    if value.geometry_source != ASSOCIATION_GEOMETRY_SOURCE:
        _fail('UNSUPPORTED_ASSOCIATION', 'association geometry source is unsupported')
    if value.association_policy != ASSOCIATION_POLICY:
        _fail('UNSUPPORTED_ASSOCIATION', 'association policy is unsupported')
    if _flag(
        value.candidate_frozen_before_association,
        'candidate_frozen_before_association',
    ) is not True:
        _fail('CANDIDATE_NOT_FROZEN', 'candidate was not frozen before association')
    if _flag(value.unique_geometry_match, 'unique_geometry_match') is not True:
        _fail('AMBIGUOUS_ASSOCIATION', 'frozen grasp did not identify exactly one body')
    semantic_identity_used = _flag(value.semantic_identity_used, 'semantic_identity_used')
    ground_truth_used = _flag(value.ground_truth_used, 'ground_truth_used')
    if semantic_identity_used or ground_truth_used:
        _fail('FORBIDDEN_IDENTITY_INPUT', 'association used semantic identity or Ground Truth')
    if value.candidate_contract_sha256 != frozen_candidate_contract_sha256(value):
        _fail('CANDIDATE_RECEIPT_MISMATCH', 'frozen candidate contract SHA-256 mismatch')
    if value.receipt_sha256 != frozen_association_receipt_sha256(value):
        _fail('ASSOCIATION_RECEIPT_MISMATCH', 'frozen grasp association receipt mismatch')


def _validate_occupancy(value: ExecutionOccupancyBinding) -> None:
    if not isinstance(value, ExecutionOccupancyBinding):
        _fail('MISSING_EXECUTION_OCCUPANCY', 'execution occupancy binding is required')
    _execution_snapshot_id(value.snapshot_id, 'execution_occupancy.snapshot_id')
    _sha256(value.receipt_sha256, 'execution_occupancy.receipt_sha256')
    _sha256(value.data_sha256, 'execution_occupancy.data_sha256')
    _safe_token(value.profile_id, 'execution_occupancy.profile_id')
    occupied = _integer(value.occupied_voxel_count, 'occupied_voxel_count', 1)
    total = _integer(value.total_voxel_count, 'total_voxel_count', 1)
    if occupied > total:
        _fail('INVALID_OCCUPANCY', 'occupied voxel count exceeds total voxel count')
    _integer(value.tracked_collision_geometry_count, 'tracked_collision_geometry_count', 1)
    excluded = _integer(
        value.excluded_collision_geometry_count,
        'excluded_collision_geometry_count',
        1,
    )
    rasterized = _integer(
        value.rasterized_collision_geometry_count,
        'rasterized_collision_geometry_count',
        1,
    )
    if excluded + rasterized != value.tracked_collision_geometry_count:
        _fail('INVALID_OCCUPANCY', 'excluded/rasterized collider counts do not cover the scene')
    _opaque_id(value.monitor_id, 'mon-', 'execution_occupancy.monitor_id')
    _opaque_id(value.object_handle, 'obj-', 'execution_occupancy.object_handle')
    _opaque_id(value.association_id, 'assoc-', 'execution_occupancy.association_id')
    _sha256(value.association_receipt_sha256, 'execution_occupancy.association_receipt')
    _uuid_hex(value.scene_lease_id, 'execution_occupancy.scene_lease_id')
    _sha256(
        value.scene_lease_receipt_sha256,
        'execution_occupancy.scene_lease_receipt_sha256',
    )
    _safe_token(value.frame_id, 'execution_occupancy.frame_id')
    _integer(value.scene_revision, 'execution_occupancy.scene_revision')
    _sha256(value.scene_fingerprint_sha256, 'execution_occupancy.scene_fingerprint')
    _sha256(value.planning_environment_id, 'planning_environment_id')
    _sha256(value.planning_receipt_sha256, 'planning_receipt_sha256')
    _sha256(value.planning_octomap_sha256, 'planning_octomap_sha256')
    _integer(
        value.planning_octomap_serialized_bytes,
        'planning_octomap_serialized_bytes',
        1,
    )
    if value.source != EXECUTION_OCCUPANCY_SOURCE:
        _fail('UNSUPPORTED_OCCUPANCY', 'execution occupancy source is unsupported')
    if value.profile_id != EXECUTION_OCCUPANCY_PROFILE_ID:
        _fail('UNSUPPORTED_OCCUPANCY', 'execution occupancy profile is unsupported')
    if value.total_voxel_count != EXECUTION_OCCUPANCY_TOTAL_VOXELS:
        _fail('UNSUPPORTED_OCCUPANCY', 'execution occupancy grid size is unsupported')
    if value.target_policy != EXECUTION_OCCUPANCY_TARGET_POLICY:
        _fail('UNSAFE_TARGET_POLICY', 'execution occupancy target policy is unsupported')
    gates = tuple(
        _flag(getattr(value, field), f'execution_occupancy.{field}')
        for field in (
            'conservative_rasterization',
            'all_non_target_colliders_rasterized',
            'declared_volume_complete',
            'associated_target_excluded_only',
            'execution_scene_coverage_ok',
        )
    )
    if not all(gates):
        _fail('INCOMPLETE_SCENE_COVERAGE', 'execution occupancy coverage is incomplete')
    expected_receipt = execution_occupancy_receipt_sha256(value)
    if value.receipt_sha256 != expected_receipt:
        _fail('EXECUTION_OCCUPANCY_RECEIPT_MISMATCH', 'execution occupancy receipt mismatch')


def execution_occupancy_receipt_sha256(value: ExecutionOccupancyBinding) -> str:
    '''Recompute SceneOccupancyProvider.ExecutionReceiptSha256 byte-for-byte.'''

    return _newline_sha256((
        'execution-target-excluded-occupancy-v1',
        value.snapshot_id,
        value.monitor_id,
        value.association_id,
        value.association_receipt_sha256,
        value.object_handle,
        value.scene_lease_id,
        value.frame_id,
        value.scene_revision,
        # The lease receipt/fingerprint are already bound into the occupancy
        # fields and repeated here exactly as Unity emits them.
        # NOTE: receipt uses the scene lease receipt stored on the association.
        # It is supplied below by fields added to the immutable binding.
        value.scene_lease_receipt_sha256,
        value.scene_fingerprint_sha256,
        value.tracked_collision_geometry_count,
        EXECUTION_OCCUPANCY_PROFILE_ID,
        EXECUTION_OCCUPANCY_FRAME,
        EXECUTION_OCCUPANCY_ENCODING,
        EXECUTION_OCCUPANCY_SIZE_XYZ[0],
        EXECUTION_OCCUPANCY_SIZE_XYZ[1],
        EXECUTION_OCCUPANCY_SIZE_XYZ[2],
        EXECUTION_OCCUPANCY_TOTAL_VOXELS,
        value.excluded_collision_geometry_count,
        value.rasterized_collision_geometry_count,
        value.occupied_voxel_count,
        value.data_sha256,
        EXECUTION_OCCUPANCY_SOURCE,
        EXECUTION_OCCUPANCY_COVERAGE_SCOPE,
        EXECUTION_OCCUPANCY_TARGET_POLICY,
        '1', '0', '1', '1', '1',
    ))


def _contract_payload(contract: ExecutionSceneContract) -> dict:
    association = contract.association
    occupancy = contract.occupancy
    return {
        'schema_version': SCHEMA_VERSION,
        'profile_id': contract.profile_id,
        'plan_id': contract.plan_id,
        'candidate_id': contract.candidate_id,
        'candidate_rank': contract.candidate_rank,
        'frame_id': contract.frame_id,
        'scene_revision': contract.scene_revision,
        'rgb_sha256': contract.rgb_sha256,
        'depth_sha256': contract.depth_sha256,
        'scene_lease_id': contract.scene_lease_id,
        'scene_lease_receipt_sha256': contract.scene_lease_receipt_sha256,
        'scene_fingerprint_sha256': contract.scene_fingerprint_sha256,
        'monitor_id': contract.monitor_id,
        'monitor_begin_receipt_sha256': contract.monitor_begin_receipt_sha256,
        'association': {
            'association_id': association.association_id,
            'object_handle': association.object_handle,
            'receipt_sha256': association.receipt_sha256,
            'candidate_contract_sha256': association.candidate_contract_sha256,
            'source_occupancy_snapshot_id': association.source_occupancy_snapshot_id,
            'source_occupancy_receipt_sha256': (
                association.source_occupancy_receipt_sha256
            ),
            'source_occupancy_sha256': association.source_occupancy_sha256,
            'source_occupancy_profile_id': association.source_occupancy_profile_id,
            'tracked_collision_geometry_count': (
                association.tracked_collision_geometry_count
            ),
            'grasp_center_base_um': list(association.grasp_center_base_um),
            'approach_q1e6': list(association.approach_q1e6),
            'closing_q1e6': list(association.closing_q1e6),
            'gripper_width_um': association.gripper_width_um,
            'geometry_source': association.geometry_source,
            'association_policy': association.association_policy,
        },
        'execution_occupancy': {
            'snapshot_id': occupancy.snapshot_id,
            'receipt_sha256': occupancy.receipt_sha256,
            'data_sha256': occupancy.data_sha256,
            'profile_id': occupancy.profile_id,
            'occupied_voxel_count': occupancy.occupied_voxel_count,
            'total_voxel_count': occupancy.total_voxel_count,
            'tracked_collision_geometry_count': (
                occupancy.tracked_collision_geometry_count
            ),
            'excluded_collision_geometry_count': (
                occupancy.excluded_collision_geometry_count
            ),
            'rasterized_collision_geometry_count': (
                occupancy.rasterized_collision_geometry_count
            ),
            'monitor_id': occupancy.monitor_id,
            'object_handle': occupancy.object_handle,
            'planning_environment_id': occupancy.planning_environment_id,
            'planning_receipt_sha256': occupancy.planning_receipt_sha256,
            'planning_octomap_sha256': occupancy.planning_octomap_sha256,
            'planning_octomap_serialized_bytes': (
                occupancy.planning_octomap_serialized_bytes
            ),
            'source': occupancy.source,
            'target_policy': occupancy.target_policy,
        },
        'trajectory_sweep_sha256': contract.trajectory_sweep_sha256,
        'trajectory_sweep_sample_count': contract.trajectory_sweep_sample_count,
        'trajectory_sweep_max_joint_step_rad': (
            contract.trajectory_sweep_max_joint_step_rad
        ),
        'trajectory_segments': list(contract.trajectory_segments),
        'tool_axis_calibration_id': contract.tool_axis_calibration_id,
        'tool0_runtime_calibration_id': contract.tool0_runtime_calibration_id,
        'runtime_session_id': contract.runtime_session_id,
        'robot_start_joint_names': list(contract.robot_start_joint_names),
        'robot_start_joint_positions_rad': list(
            contract.robot_start_joint_positions_rad
        ),
        'robot_start_sha256': contract.robot_start_sha256,
        'maximum_monitor_gap_sec': contract.maximum_monitor_gap_sec,
        'candidate_selection_frozen': contract.candidate_selection_frozen,
        'candidate_fallback_forbidden': contract.candidate_fallback_forbidden,
        'continuous_scene_monitoring_required': (
            contract.continuous_scene_monitoring_required
        ),
        'execution_ready': contract.execution_ready,
    }


def validate_execution_scene_contract(contract: ExecutionSceneContract) -> None:
    '''Recompute every invariant; safe to call immediately before each motion.'''

    if not isinstance(contract, ExecutionSceneContract):
        _fail('MISSING_CONTRACT', 'execution scene contract is required')
    if contract.profile_id != CONTRACT_PROFILE_ID:
        _fail('UNSUPPORTED_CONTRACT', 'execution scene contract profile is unsupported')
    _safe_token(contract.plan_id, 'plan_id')
    _safe_token(contract.candidate_id, 'candidate_id')
    _integer(contract.candidate_rank, 'candidate_rank', 1)
    _safe_token(contract.frame_id, 'frame_id')
    _integer(contract.scene_revision, 'scene_revision')
    _sha256(contract.rgb_sha256, 'rgb_sha256')
    _sha256(contract.depth_sha256, 'depth_sha256')
    _uuid_hex(contract.scene_lease_id, 'scene_lease_id')
    _sha256(contract.scene_lease_receipt_sha256, 'scene_lease_receipt_sha256')
    _sha256(contract.scene_fingerprint_sha256, 'scene_fingerprint_sha256')
    _opaque_id(contract.monitor_id, 'mon-', 'monitor_id')
    _sha256(contract.monitor_begin_receipt_sha256, 'monitor_begin_receipt_sha256')
    validate_frozen_grasp_association(contract.association)
    _validate_occupancy(contract.occupancy)

    association = contract.association
    occupancy = contract.occupancy
    common = (
        ('plan_id', association.plan_id, contract.plan_id),
        ('candidate_id', association.candidate_id, contract.candidate_id),
        ('frame_id', association.frame_id, contract.frame_id),
        ('scene_revision', association.scene_revision, contract.scene_revision),
        ('scene_lease_id', association.scene_lease_id, contract.scene_lease_id),
        (
            'scene_lease_receipt_sha256',
            association.scene_lease_receipt_sha256,
            contract.scene_lease_receipt_sha256,
        ),
        (
            'scene_fingerprint_sha256',
            association.scene_fingerprint_sha256,
            contract.scene_fingerprint_sha256,
        ),
        ('runtime_session_id', association.runtime_session_id, contract.runtime_session_id),
        ('occupancy.association_id', occupancy.association_id, association.association_id),
        ('occupancy.monitor_id', occupancy.monitor_id, contract.monitor_id),
        ('occupancy.object_handle', occupancy.object_handle, association.object_handle),
        (
            'occupancy.association_receipt_sha256',
            occupancy.association_receipt_sha256,
            association.receipt_sha256,
        ),
        (
            'occupancy.tracked_collision_geometry_count',
            occupancy.tracked_collision_geometry_count,
            association.tracked_collision_geometry_count,
        ),
        ('occupancy.scene_lease_id', occupancy.scene_lease_id, contract.scene_lease_id),
        (
            'occupancy.scene_lease_receipt_sha256',
            occupancy.scene_lease_receipt_sha256,
            contract.scene_lease_receipt_sha256,
        ),
        ('occupancy.frame_id', occupancy.frame_id, contract.frame_id),
        ('occupancy.scene_revision', occupancy.scene_revision, contract.scene_revision),
        (
            'occupancy.scene_fingerprint_sha256',
            occupancy.scene_fingerprint_sha256,
            contract.scene_fingerprint_sha256,
        ),
    )
    for field, actual, expected in common:
        if actual != expected:
            _fail('BINDING_MISMATCH', f'execution contract mismatch in {field}')

    _sha256(contract.trajectory_sweep_sha256, 'trajectory_sweep_sha256')
    samples = _integer(
        contract.trajectory_sweep_sample_count,
        'trajectory_sweep_sample_count',
        2,
    )
    if samples > MAXIMUM_TRAJECTORY_SAMPLES:
        _fail('TRAJECTORY_SWEEP_TOO_LARGE', 'trajectory sweep sample count is unbounded')
    step = _finite(
        contract.trajectory_sweep_max_joint_step_rad,
        'trajectory_sweep_max_joint_step_rad',
    )
    if not 0.001 <= step <= MAXIMUM_TRAJECTORY_JOINT_STEP_RAD:
        _fail(
            'TRAJECTORY_SWEEP_TOO_SPARSE',
            'trajectory sweep maximum joint step exceeds execution profile',
        )
    if contract.trajectory_segments != ('pregrasp', 'descend', 'lift'):
        _fail('TRAJECTORY_SEGMENTS_MISMATCH', 'execution requires pregrasp/descend/lift')

    _safe_token(contract.tool_axis_calibration_id, 'tool_axis_calibration_id')
    if not (
        isinstance(contract.tool0_runtime_calibration_id, str)
        and contract.tool0_runtime_calibration_id.startswith('tool0-runtime-v1-')
        and _SHA256_RE.fullmatch(contract.tool0_runtime_calibration_id[17:])
    ):
        _fail('INVALID_TOOL_CALIBRATION', 'tool0 runtime calibration ID is invalid')
    _uuid_hex(contract.runtime_session_id, 'runtime_session_id')
    names = _joint_names(contract.robot_start_joint_names, 'robot_start_joint_names')
    positions = _finite_vector(
        contract.robot_start_joint_positions_rad,
        len(names),
        'robot_start_joint_positions_rad',
    )
    if robot_start_sha256(names, positions) != contract.robot_start_sha256:
        _fail('ROBOT_START_DIGEST_MISMATCH', 'robot start SHA-256 mismatch')
    gap = _finite(contract.maximum_monitor_gap_sec, 'maximum_monitor_gap_sec')
    if abs(gap - MAXIMUM_ALLOWED_MONITOR_GAP_SEC) > 1.0e-9:
        _fail('INVALID_MONITOR_GAP', 'internal audit gap must use the 0.25 s profile')
    gates = tuple(
        _flag(getattr(contract, field), field)
        for field in (
            'candidate_selection_frozen',
            'candidate_fallback_forbidden',
            'continuous_scene_monitoring_required',
            'execution_ready',
        )
    )
    if not all(gates):
        _fail('EXECUTION_GATE_CLOSED', 'one or more execution contract gates are false')

    expected = _canonical_sha256(
        _contract_payload(contract), b'robotplatform-vlg-execution-scene-contract-v1'
    )
    if contract.sha256 != expected:
        _fail('CONTRACT_DIGEST_MISMATCH', 'execution scene contract SHA-256 mismatch')


def build_execution_scene_contract(
    *,
    plan_id: str,
    candidate_id: str,
    candidate_rank: int,
    frame_id: str,
    scene_revision: int,
    rgb_sha256: str,
    depth_sha256: str,
    scene_lease_id: str,
    scene_lease_receipt_sha256: str,
    scene_fingerprint_sha256: str,
    monitor_id: str,
    monitor_begin_receipt_sha256: str,
    association: FrozenGraspAssociation,
    occupancy: ExecutionOccupancyBinding,
    trajectory_sweep_sha256: str,
    trajectory_sweep_sample_count: int,
    trajectory_sweep_max_joint_step_rad: float,
    tool_axis_calibration_id: str,
    tool0_runtime_calibration_id: str,
    runtime_session_id: str,
    robot_start_joint_names: Sequence[str],
    robot_start_joint_positions_rad: Sequence[float],
    maximum_monitor_gap_sec: float = DEFAULT_MAX_MONITOR_GAP_SEC,
) -> ExecutionSceneContract:
    '''Create and self-verify one immutable execution authorization.

    Call this only after association, target-excluded occupancy application,
    same-candidate replan and dense MoveIt state-validity sweep have succeeded.
    A failed association or replan must abort the Prepare; it must not resume
    iteration over lower-ranked VLG candidates.
    '''

    names = _joint_names(robot_start_joint_names, 'robot_start_joint_names')
    positions = _finite_vector(
        robot_start_joint_positions_rad,
        len(names),
        'robot_start_joint_positions_rad',
    )
    provisional = ExecutionSceneContract(
        sha256='0' * 64,
        profile_id=CONTRACT_PROFILE_ID,
        plan_id=plan_id,
        candidate_id=candidate_id,
        candidate_rank=candidate_rank,
        frame_id=frame_id,
        scene_revision=scene_revision,
        rgb_sha256=rgb_sha256,
        depth_sha256=depth_sha256,
        scene_lease_id=scene_lease_id,
        scene_lease_receipt_sha256=scene_lease_receipt_sha256,
        scene_fingerprint_sha256=scene_fingerprint_sha256,
        monitor_id=monitor_id,
        monitor_begin_receipt_sha256=monitor_begin_receipt_sha256,
        association=association,
        occupancy=occupancy,
        trajectory_sweep_sha256=trajectory_sweep_sha256,
        trajectory_sweep_sample_count=trajectory_sweep_sample_count,
        trajectory_sweep_max_joint_step_rad=trajectory_sweep_max_joint_step_rad,
        trajectory_segments=('pregrasp', 'descend', 'lift'),
        tool_axis_calibration_id=tool_axis_calibration_id,
        tool0_runtime_calibration_id=tool0_runtime_calibration_id,
        runtime_session_id=runtime_session_id,
        robot_start_joint_names=names,
        robot_start_joint_positions_rad=positions,
        robot_start_sha256=robot_start_sha256(names, positions),
        maximum_monitor_gap_sec=maximum_monitor_gap_sec,
    )
    # dataclasses.replace would hide which fields form the trust boundary; keep
    # construction explicit so code review can see the complete immutable set.
    digest = _canonical_sha256(
        _contract_payload(provisional),
        b'robotplatform-vlg-execution-scene-contract-v1',
    )
    contract = ExecutionSceneContract(**{
        **provisional.__dict__,
        'sha256': digest,
    })
    validate_execution_scene_contract(contract)
    return contract


def require_runtime_binding(
    contract: ExecutionSceneContract,
    *,
    runtime_session_id: str,
    tool_axis_calibration_id: str,
    tool0_runtime_calibration_id: str,
) -> None:
    '''Reject Unity Play restarts or either calibration changing after Prepare.'''

    validate_execution_scene_contract(contract)
    checks = (
        ('runtime_session_id', runtime_session_id, contract.runtime_session_id),
        ('tool_axis_calibration_id', tool_axis_calibration_id, contract.tool_axis_calibration_id),
        (
            'tool0_runtime_calibration_id',
            tool0_runtime_calibration_id,
            contract.tool0_runtime_calibration_id,
        ),
    )
    for field, actual, expected in checks:
        if actual != expected:
            _fail('RUNTIME_BINDING_CHANGED', f'{field} changed after Prepare')


def require_robot_start_match(
    contract: ExecutionSceneContract,
    actual_joint_names: Sequence[str],
    actual_joint_positions_rad: Sequence[float],
    *,
    tolerance_rad: float,
) -> float:
    '''Compare named joints and return the maximum error when within tolerance.'''

    validate_execution_scene_contract(contract)
    tolerance = _finite(tolerance_rad, 'tolerance_rad')
    if tolerance <= 0.0 or tolerance > 0.05:
        _fail('INVALID_START_TOLERANCE', 'robot start tolerance is outside safe bounds')
    names = _joint_names(actual_joint_names, 'actual_joint_names')
    values = _finite_vector(
        actual_joint_positions_rad, len(names), 'actual_joint_positions_rad'
    )
    if set(names) != set(contract.robot_start_joint_names):
        _fail('ROBOT_START_JOINT_SET_CHANGED', 'robot joint set changed after Prepare')
    actual = dict(zip(names, values))
    maximum = max(
        abs(expected - actual[name])
        for name, expected in zip(
            contract.robot_start_joint_names,
            contract.robot_start_joint_positions_rad,
        )
    )
    if maximum > tolerance:
        _fail(
            'ROBOT_START_CHANGED',
            f'robot start error {maximum:.6f} rad exceeds {tolerance:.6f} rad',
        )
    return maximum


@dataclass(frozen=True)
class SceneMonitorLease:
    '''Validated result of ``execution/begin_scene_monitor``.'''

    monitor_id: str
    begin_receipt_sha256: str
    runtime_session_id: str
    association_id: str
    association_receipt_sha256: str
    object_handle: str
    frame_id: str
    initial_scene_revision: int
    baseline_scene_fingerprint_sha256: str
    comparison_approach_baseline_fingerprint_sha256: str
    comparison_target_exempt_baseline_fingerprint_sha256: str
    issued_at_unity_sec: float
    ttl_sec: float
    initial_sequence: int = 0
    tracking_scope: str = MONITOR_TRACKING_SCOPE
    attached_motion_policy: str = ATTACHED_MOTION_POLICY
    internal_audit_continuous: bool = True
    maximum_internal_audit_gap_sec: float = 0.25
    motion_interlock_active: bool = True
    active: bool = True


@dataclass(frozen=True)
class SceneMonitorCheckpoint:
    '''One receipt-chained Unity observation during trajectory execution.'''

    sequence: int
    receipt_sha256: str
    previous_receipt_sha256: str
    phase: str
    arm_motion_requested: bool
    valid: bool
    active: bool
    reason: str
    bound_scene_revision: int
    current_scene_revision: int
    comparison_baseline_fingerprint_sha256: str
    current_scene_fingerprint_sha256: str
    baseline_target_excluded_occupancy_sha256: str
    current_target_excluded_occupancy_sha256: str
    camera_unchanged: bool
    base_unchanged: bool
    environment_geometry_unchanged: bool
    target_geometry_unchanged: bool
    fixed_grid_environment_occupancy_unchanged: bool
    attached_target_present: bool
    attached_target_matches_association: bool
    attached_target_motion_exempted: bool
    remaining_ttl_sec: float
    observed_at_unity_sec: float
    internal_audit_continuous: bool = True
    maximum_internal_audit_gap_sec_observed: float = 0.0
    maximum_internal_audit_gap_us_observed: int = 0
    motion_interlock_armed: bool = True
    tracking_scope: str = MONITOR_TRACKING_SCOPE
    attached_motion_policy: str = ATTACHED_MOTION_POLICY


@dataclass(frozen=True)
class SceneMonitorCompletion:
    final_sequence: int
    final_receipt_sha256: str
    monitor_id: str
    monitor_receipt_sha256: str
    runtime_session_id: str
    association_id: str
    ended: bool
    already_ended: bool
    valid: bool
    reason: str
    phase: str
    current_scene_revision: int
    comparison_baseline_fingerprint_sha256: str
    current_scene_fingerprint_sha256: str
    baseline_target_excluded_occupancy_sha256: str
    current_target_excluded_occupancy_sha256: str
    camera_unchanged: bool
    base_unchanged: bool
    environment_geometry_unchanged: bool
    target_geometry_unchanged: bool
    fixed_grid_environment_occupancy_unchanged: bool
    attached_target_present: bool
    attached_target_matches_association: bool
    attached_target_motion_exempted: bool
    internal_audit_continuous: bool
    maximum_internal_audit_gap_sec_observed: float
    maximum_internal_audit_gap_us_observed: int
    motion_interlock_armed: bool


def monitor_begin_receipt_sha256(
    contract: ExecutionSceneContract, lease: SceneMonitorLease
) -> str:
    '''Recompute ExecutionSceneProvider.MonitorReceiptSha256 byte-for-byte.'''

    return _newline_sha256((
        'execution-scene-monitor-v1',
        lease.monitor_id,
        lease.runtime_session_id,
        lease.association_id,
        lease.association_receipt_sha256,
        lease.object_handle,
        contract.scene_lease_id,
        contract.frame_id,
        contract.scene_revision,
        contract.scene_fingerprint_sha256,
        lease.comparison_approach_baseline_fingerprint_sha256,
        lease.comparison_target_exempt_baseline_fingerprint_sha256,
        contract.occupancy.tracked_collision_geometry_count,
        contract.candidate_id,
        contract.occupancy.snapshot_id,
        contract.occupancy.receipt_sha256,
        contract.occupancy.data_sha256,
        int(MONITOR_TTL_SEC),
        '1',
        250_000,
        '1',
        MONITOR_TRACKING_SCOPE,
        ATTACHED_MOTION_POLICY,
    ))


def monitor_checkpoint_receipt_sha256(
    *,
    monitor_id: str,
    monitor_receipt_sha256: str,
    previous_receipt_sha256: str,
    checkpoint: SceneMonitorCheckpoint,
) -> str:
    '''Canonical rolling receipt; floats are deliberately excluded.

    Unity and ROS may represent seconds differently.  The receipt therefore
    binds all discrete decisions and geometry digests, while the client still
    validates finite/monotonic TTL and observation times separately.
    '''

    return _newline_sha256((
        'execution-scene-monitor-check-v1',
        monitor_id,
        monitor_receipt_sha256,
        previous_receipt_sha256,
        checkpoint.sequence,
        checkpoint.phase,
        '1' if checkpoint.arm_motion_requested else '0',
        '1' if checkpoint.valid else '0',
        '1' if checkpoint.active else '0',
        checkpoint.reason,
        checkpoint.current_scene_revision,
        checkpoint.comparison_baseline_fingerprint_sha256,
        checkpoint.current_scene_fingerprint_sha256,
        checkpoint.baseline_target_excluded_occupancy_sha256,
        checkpoint.current_target_excluded_occupancy_sha256,
        '1' if checkpoint.camera_unchanged else '0',
        '1' if checkpoint.base_unchanged else '0',
        '1' if checkpoint.environment_geometry_unchanged else '0',
        '1' if checkpoint.target_geometry_unchanged else '0',
        '1' if checkpoint.fixed_grid_environment_occupancy_unchanged else '0',
        '1' if checkpoint.attached_target_present else '0',
        '1' if checkpoint.attached_target_matches_association else '0',
        '1' if checkpoint.attached_target_motion_exempted else '0',
        '1' if checkpoint.internal_audit_continuous else '0',
        checkpoint.maximum_internal_audit_gap_us_observed,
        '1' if checkpoint.motion_interlock_armed else '0',
        250_000,
        MONITOR_TRACKING_SCOPE,
        ATTACHED_MOTION_POLICY,
    ))


def monitor_end_receipt_sha256(
    completion: SceneMonitorCompletion, final_check_receipt_sha256: str
) -> str:
    '''Recompute ExecutionSceneProvider.EndReceiptSha256 byte-for-byte.'''

    return _newline_sha256((
        'execution-scene-monitor-end-v1',
        completion.monitor_id,
        completion.monitor_receipt_sha256,
        final_check_receipt_sha256,
        completion.final_sequence,
        completion.phase,
        '1' if completion.valid else '0',
        completion.reason,
        completion.current_scene_revision,
        completion.comparison_baseline_fingerprint_sha256,
        completion.current_scene_fingerprint_sha256,
        completion.baseline_target_excluded_occupancy_sha256,
        completion.current_target_excluded_occupancy_sha256,
        '1' if completion.camera_unchanged else '0',
        '1' if completion.base_unchanged else '0',
        '1' if completion.environment_geometry_unchanged else '0',
        '1' if completion.target_geometry_unchanged else '0',
        '1' if completion.fixed_grid_environment_occupancy_unchanged else '0',
        '1' if completion.attached_target_present else '0',
        '1' if completion.attached_target_matches_association else '0',
        '1' if completion.attached_target_motion_exempted else '0',
        '1' if completion.internal_audit_continuous else '0',
        completion.maximum_internal_audit_gap_us_observed,
        '1' if completion.motion_interlock_armed else '0',
        250_000,
    ))


class ExecutionSceneGuard:
    '''Stateful monotonic validator for one active Unity scene monitor.

    One guard instance belongs to one execution attempt and is not reusable.
    Unity performs a sticky audit from ``Update`` every rendered frame, so a
    transient change cannot be hidden between RPCs.  The caller feeds the
    segment-boundary responses here in arrival order; this guard verifies the
    monotonic receipt chain and TTL rather than imposing a competing TCP poller.
    Any exception is an immediate stop signal.
    '''

    def __init__(self, contract: ExecutionSceneContract, lease: SceneMonitorLease) -> None:
        validate_execution_scene_contract(contract)
        if not isinstance(lease, SceneMonitorLease):
            _fail('MISSING_MONITOR_LEASE', 'scene monitor lease is required')
        if (
            _opaque_id(lease.monitor_id, 'mon-', 'monitor_id') != contract.monitor_id
            or _sha256(lease.begin_receipt_sha256, 'begin_receipt_sha256')
            != contract.monitor_begin_receipt_sha256
            or _uuid_hex(lease.runtime_session_id, 'runtime_session_id')
            != contract.runtime_session_id
            or lease.association_id != contract.association.association_id
            or lease.association_receipt_sha256
            != contract.association.receipt_sha256
            or lease.object_handle != contract.association.object_handle
            or lease.frame_id != contract.frame_id
            or lease.initial_scene_revision != contract.scene_revision
            or lease.baseline_scene_fingerprint_sha256
            != contract.scene_fingerprint_sha256
        ):
            _fail('MONITOR_BINDING_MISMATCH', 'scene monitor lease does not match contract')
        if _integer(lease.initial_sequence, 'initial_sequence') != 0:
            _fail('MONITOR_SEQUENCE_MISMATCH', 'scene monitor must begin at sequence zero')
        if _flag(lease.active, 'monitor.active') is not True:
            _fail('MONITOR_INACTIVE', 'scene monitor did not become active')
        if lease.tracking_scope != MONITOR_TRACKING_SCOPE:
            _fail('MONITOR_SCOPE_MISMATCH', 'scene monitor tracking scope is unsupported')
        if lease.attached_motion_policy != ATTACHED_MOTION_POLICY:
            _fail('ATTACHED_POLICY_MISMATCH', 'scene monitor attached-body policy is unsupported')
        if (
            lease.internal_audit_continuous is not True
            or lease.motion_interlock_active is not True
            or abs(
                _finite(
                    lease.maximum_internal_audit_gap_sec,
                    'maximum_internal_audit_gap_sec',
                ) - MAXIMUM_ALLOWED_MONITOR_GAP_SEC
            ) > 1.0e-9
        ):
            _fail('CONTINUOUS_AUDIT_UNAVAILABLE', 'Unity internal scene audit is not active')
        _sha256(
            lease.comparison_approach_baseline_fingerprint_sha256,
            'comparison_approach_baseline_fingerprint_sha256',
        )
        _sha256(
            lease.comparison_target_exempt_baseline_fingerprint_sha256,
            'comparison_target_exempt_baseline_fingerprint_sha256',
        )
        if (
            lease.comparison_approach_baseline_fingerprint_sha256
            == lease.comparison_target_exempt_baseline_fingerprint_sha256
        ):
            _fail('MONITOR_BASELINE_CHANGED', 'phase-specific comparison baselines collide')
        issued = _finite(lease.issued_at_unity_sec, 'issued_at_unity_sec')
        ttl = _finite(lease.ttl_sec, 'ttl_sec')
        if issued < 0.0 or abs(ttl - MONITOR_TTL_SEC) > 1.0e-6:
            _fail('MONITOR_TTL_MISMATCH', 'scene monitor TTL profile is invalid')
        if monitor_begin_receipt_sha256(contract, lease) != lease.begin_receipt_sha256:
            _fail('MONITOR_RECEIPT_MISMATCH', 'scene monitor begin receipt mismatch')
        self.contract = contract
        self.lease = lease
        self._sequence = 0
        self._receipt = lease.begin_receipt_sha256
        self._revision = lease.initial_scene_revision
        # The monitor may be opened during Prepare and first checked only when
        # Execute starts. Unity's own per-frame sticky audit provides continuous
        # coverage; RPC timing is governed by TTL and segment checkpoints.
        self._last_observed_unity_sec = None
        self._last_remaining_ttl_sec = ttl
        self._phase_index = 0
        self._phase_counts = {phase: 0 for phase in REQUIRED_PHASES}
        self._motion_armed = False
        self._ended = False
        self._cleanup_only = False
        self._cleanup_revision_floor = lease.initial_scene_revision
        self._last_authenticated_motion_armed = False

    @property
    def next_sequence(self) -> int:
        return self._sequence + 1

    @property
    def previous_receipt_sha256(self) -> str:
        return self._receipt

    @property
    def phase_counts(self) -> Mapping[str, int]:
        return dict(self._phase_counts)

    def _authenticate_and_advance_checkpoint(
        self, checkpoint: SceneMonitorCheckpoint
    ) -> None:
        '''Consume only the authenticated rolling cursor before policy checks.

        Unity advances its sequence when it returns a checkpoint, including a
        checkpoint that subsequently causes a fail-closed client decision.  By
        authenticating and adopting that cursor first, cleanup can end the
        armed monitor with the next sequence after the robot is confirmed
        stationary.  Forged, skipped or malformed responses never advance it.
        '''

        sequence = _integer(checkpoint.sequence, 'checkpoint.sequence', 1)
        if sequence != self.next_sequence:
            _fail(
                'MONITOR_SEQUENCE_MISMATCH',
                f'expected monitor sequence {self.next_sequence}, got {checkpoint.sequence}',
            )
        receipt = _sha256(checkpoint.receipt_sha256, 'checkpoint.receipt_sha256')
        previous = _sha256(
            checkpoint.previous_receipt_sha256,
            'checkpoint.previous_receipt_sha256',
        )
        if previous != self._receipt:
            _fail('MONITOR_RECEIPT_CHAIN_BROKEN', 'previous monitor receipt changed')
        if checkpoint.phase not in REQUIRED_PHASES:
            _fail('INVALID_MONITOR_PHASE', 'scene monitor phase is unsupported')
        if (
            not isinstance(checkpoint.reason, str)
            or not checkpoint.reason
            or len(checkpoint.reason) > 128
            or any(character.isspace() and character not in (' ',) for character in checkpoint.reason)
        ):
            _fail('INVALID_MONITOR_REASON', 'scene monitor reason is invalid')
        for field in (
            'arm_motion_requested',
            'valid',
            'active',
            'camera_unchanged',
            'base_unchanged',
            'environment_geometry_unchanged',
            'target_geometry_unchanged',
            'fixed_grid_environment_occupancy_unchanged',
            'attached_target_present',
            'attached_target_matches_association',
            'attached_target_motion_exempted',
            'internal_audit_continuous',
            'motion_interlock_armed',
        ):
            _flag(getattr(checkpoint, field), f'checkpoint.{field}')
        _integer(
            checkpoint.current_scene_revision,
            'checkpoint.current_scene_revision',
        )
        _integer(
            checkpoint.maximum_internal_audit_gap_us_observed,
            'checkpoint.maximum_internal_audit_gap_us_observed',
        )
        for field in (
            'comparison_baseline_fingerprint_sha256',
            'current_scene_fingerprint_sha256',
            'baseline_target_excluded_occupancy_sha256',
            'current_target_excluded_occupancy_sha256',
        ):
            _sha256(getattr(checkpoint, field), f'checkpoint.{field}')
        expected_receipt = monitor_checkpoint_receipt_sha256(
            monitor_id=self.contract.monitor_id,
            monitor_receipt_sha256=self.lease.begin_receipt_sha256,
            previous_receipt_sha256=previous,
            checkpoint=checkpoint,
        )
        if receipt != expected_receipt:
            _fail('MONITOR_RECEIPT_MISMATCH', 'scene monitor checkpoint receipt mismatch')
        self._cleanup_revision_floor = max(self._cleanup_revision_floor, checkpoint.current_scene_revision)
        self._last_authenticated_motion_armed = checkpoint.motion_interlock_armed
        self._sequence = sequence
        self._receipt = receipt

    def accept(self, checkpoint: SceneMonitorCheckpoint) -> None:
        if self._ended:
            _fail('MONITOR_ALREADY_ENDED', 'scene monitor has already ended')
        if not isinstance(checkpoint, SceneMonitorCheckpoint):
            _fail('INVALID_CHECKPOINT', 'scene monitor checkpoint is required')
        self._authenticate_and_advance_checkpoint(checkpoint)
        phase_index = REQUIRED_PHASES.index(checkpoint.phase)
        if phase_index < self._phase_index or phase_index > self._phase_index + 1:
            _fail('MONITOR_PHASE_ORDER', 'scene monitor phase moved backwards or skipped')
        if phase_index == 1 and self._phase_counts['approach'] == 0:
            _fail('MONITOR_PHASE_ORDER', 'attached_lift requires an approach checkpoint')
        arm_requested = _flag(
            checkpoint.arm_motion_requested, 'checkpoint.arm_motion_requested'
        )
        if arm_requested and checkpoint.phase != 'approach':
            _fail('MOTION_INTERLOCK_INVALID', 'motion may only be armed in approach')
        active = _flag(checkpoint.active, 'checkpoint.active')
        valid = _flag(checkpoint.valid, 'checkpoint.valid')
        if not active or not valid or checkpoint.reason != 'valid':
            _fail(
                'SCENE_MONITOR_REJECTED',
                f'Unity scene monitor rejected execution: {checkpoint.reason}',
            )
        revision = _integer(
            checkpoint.current_scene_revision, 'checkpoint.current_scene_revision'
        )
        if (
            _integer(
                checkpoint.bound_scene_revision,
                'checkpoint.bound_scene_revision',
            )
            != self.contract.scene_revision
        ):
            _fail('MONITOR_BASELINE_CHANGED', 'bound scene revision changed')
        if revision < self._revision:
            _fail('SCENE_REVISION_REGRESSED', 'scene revision moved backwards')
        for field in (
            'camera_unchanged',
            'base_unchanged',
            'environment_geometry_unchanged',
            'target_geometry_unchanged',
            'fixed_grid_environment_occupancy_unchanged',
            'attached_target_present',
            'attached_target_matches_association',
            'attached_target_motion_exempted',
            'internal_audit_continuous',
            'motion_interlock_armed',
        ):
            flag = _flag(getattr(checkpoint, field), f'checkpoint.{field}')
            if field in (
                'camera_unchanged',
                'base_unchanged',
                'environment_geometry_unchanged',
                'fixed_grid_environment_occupancy_unchanged',
            ) and flag is not True:
                _fail('UNAUTHORIZED_SCENE_CHANGE', f'{field} is false')
        _sha256(
            checkpoint.comparison_baseline_fingerprint_sha256,
            'comparison_baseline_fingerprint_sha256',
        )
        _sha256(
            checkpoint.current_scene_fingerprint_sha256,
            'current_scene_fingerprint_sha256',
        )
        _sha256(
            checkpoint.current_target_excluded_occupancy_sha256,
            'current_target_excluded_occupancy_sha256',
        )
        _sha256(
            checkpoint.baseline_target_excluded_occupancy_sha256,
            'baseline_target_excluded_occupancy_sha256',
        )
        expected_comparison_baseline = (
            self.lease.comparison_target_exempt_baseline_fingerprint_sha256
            if checkpoint.phase == 'attached_lift' or checkpoint.attached_target_motion_exempted
            else self.lease.comparison_approach_baseline_fingerprint_sha256
        )
        if checkpoint.comparison_baseline_fingerprint_sha256 != expected_comparison_baseline:
            _fail('MONITOR_BASELINE_CHANGED', 'comparison baseline fingerprint changed')
        if (
            checkpoint.current_target_excluded_occupancy_sha256
            != self.contract.occupancy.data_sha256
        ):
            _fail('EXECUTION_OCCUPANCY_CHANGED', 'target-excluded occupancy changed')
        if (
            checkpoint.baseline_target_excluded_occupancy_sha256
            != self.contract.occupancy.data_sha256
        ):
            _fail('MONITOR_BASELINE_CHANGED', 'baseline target-excluded occupancy changed')
        if (
            checkpoint.tracking_scope != MONITOR_TRACKING_SCOPE
            or checkpoint.attached_motion_policy != ATTACHED_MOTION_POLICY
        ):
            _fail('MONITOR_SCOPE_MISMATCH', 'monitor policy changed')
        observed_gap = _finite(
            checkpoint.maximum_internal_audit_gap_sec_observed,
            'maximum_internal_audit_gap_sec_observed',
        )
        observed_gap_us = _integer(
            checkpoint.maximum_internal_audit_gap_us_observed,
            'maximum_internal_audit_gap_us_observed',
        )
        if (
            checkpoint.internal_audit_continuous is not True
            or observed_gap > MAXIMUM_ALLOWED_MONITOR_GAP_SEC
            or abs(observed_gap * 1_000_000.0 - observed_gap_us) > 1.1
        ):
            _fail('CONTINUOUS_AUDIT_UNAVAILABLE', 'Unity internal audit/interlock is invalid')
        expected_armed = self._motion_armed or arm_requested
        if checkpoint.motion_interlock_armed is not expected_armed:
            _fail('MOTION_INTERLOCK_INVALID', 'Unity motion interlock arm state is inconsistent')
        if checkpoint.phase == 'attached_lift' and not expected_armed:
            _fail('MOTION_INTERLOCK_INVALID', 'attached_lift started before motion interlock arm')

        if checkpoint.phase == 'approach':
            closing = checkpoint.attached_target_motion_exempted
            if not closing and revision != self.contract.scene_revision:
                _fail('UNAUTHORIZED_SCENE_CHANGE', 'scene changed during approach')
            if checkpoint.current_scene_fingerprint_sha256 != expected_comparison_baseline:
                _fail('UNAUTHORIZED_SCENE_CHANGE', 'scene fingerprint changed during approach')
            if not closing and not checkpoint.target_geometry_unchanged:
                _fail('TARGET_CHANGED_BEFORE_ATTACH', 'target moved before attachment')
            if any((
                checkpoint.attached_target_present,
                checkpoint.attached_target_matches_association,
            )):
                _fail('EARLY_ATTACHMENT', 'attached-target exemption appeared during approach')
        else:
            quality_pending = (
                not checkpoint.attached_target_present
                and not checkpoint.attached_target_matches_association
                and checkpoint.attached_target_motion_exempted
            )
            if not quality_pending:
                if not checkpoint.attached_target_present:
                    _fail('ATTACHED_TARGET_MISSING', 'no attached target during lift')
                if not checkpoint.attached_target_matches_association:
                    _fail('ATTACHED_TARGET_MISMATCH', 'attached body differs from frozen association')
                # Unity reports whether the server-side target-motion exemption
                # is active, not whether motion happened in this individual
                # sample. Once attached_lift is established it is therefore
                # true even if the object happened to remain still.
                if not checkpoint.attached_target_motion_exempted:
                    _fail(
                        'ATTACHED_EXEMPTION_INCONSISTENT',
                        'server-bound attached target exemption is not active',
                    )
            if (
                checkpoint.current_scene_fingerprint_sha256
                != expected_comparison_baseline
            ):
                _fail(
                    'UNAUTHORIZED_SCENE_CHANGE',
                    'target-exempt scene fingerprint changed during lift',
                )

        observed = _finite(checkpoint.observed_at_unity_sec, 'observed_at_unity_sec')
        if observed <= self.lease.issued_at_unity_sec:
            _fail('MONITOR_TIME_NOT_MONOTONIC', 'monitor observation time did not advance')
        if (
            self._last_observed_unity_sec is not None
            and observed <= self._last_observed_unity_sec
        ):
            _fail('MONITOR_TIME_NOT_MONOTONIC', 'monitor observation time did not advance')
        remaining = _finite(checkpoint.remaining_ttl_sec, 'remaining_ttl_sec')
        if remaining <= 0.0 or remaining >= self._last_remaining_ttl_sec:
            _fail('MONITOR_TTL_INVALID', 'scene monitor remaining TTL is not decreasing')
        age = observed - self.lease.issued_at_unity_sec
        if age < 0.0 or abs((age + remaining) - self.lease.ttl_sec) > 0.10:
            _fail('MONITOR_TTL_INVALID', 'scene monitor TTL does not match Unity time')
        self._revision = revision
        self._last_observed_unity_sec = observed
        self._last_remaining_ttl_sec = remaining
        self._phase_index = phase_index
        self._phase_counts[checkpoint.phase] += 1
        self._motion_armed = expected_armed

    def finish(self, completion: SceneMonitorCompletion) -> None:
        '''Seal the monitor only after both execution phases were observed.'''

        if self._ended:
            _fail('MONITOR_ALREADY_ENDED', 'scene monitor has already ended')
        if not isinstance(completion, SceneMonitorCompletion):
            _fail('INVALID_MONITOR_END', 'scene monitor completion is required')
        final_sequence = _integer(
            completion.final_sequence, 'completion.final_sequence', 1
        )
        if final_sequence != self.next_sequence:
            _fail('MONITOR_SEQUENCE_MISMATCH', 'scene monitor end sequence is not next')
        _sha256(completion.final_receipt_sha256, 'final_receipt_sha256')
        if (
            completion.monitor_id != self.contract.monitor_id
            or completion.monitor_receipt_sha256 != self.lease.begin_receipt_sha256
            or completion.runtime_session_id != self.contract.runtime_session_id
            or completion.association_id != self.contract.association.association_id
        ):
            _fail('MONITOR_BINDING_MISMATCH', 'scene monitor end binding changed')
        ended = _flag(completion.ended, 'completion.ended')
        already_ended = _flag(completion.already_ended, 'completion.already_ended')
        valid = _flag(completion.valid, 'completion.valid')
        if not ended or already_ended:
            _fail('MONITOR_END_FAILED', 'scene monitor was not newly sealed')
        if not valid or completion.reason != 'valid':
            _fail('MONITOR_END_FAILED', f'scene monitor end failed: {completion.reason}')
        if any(self._phase_counts[phase] == 0 for phase in REQUIRED_PHASES):
            _fail('MONITOR_COVERAGE_INCOMPLETE', 'both execution phases require checkpoints')
        if not self._motion_armed:
            _fail('MOTION_INTERLOCK_INVALID', 'scene monitor ended without motion authorization')
        if completion.phase != 'attached_lift':
            _fail('MONITOR_PHASE_ORDER', 'scene monitor must end in attached_lift')
        current_revision = _integer(
            completion.current_scene_revision,
            'completion.current_scene_revision',
        )
        if current_revision < self._revision:
            _fail('SCENE_REVISION_REGRESSED', 'scene revision moved backwards at monitor end')
        for field in (
            'comparison_baseline_fingerprint_sha256',
            'current_scene_fingerprint_sha256',
            'baseline_target_excluded_occupancy_sha256',
            'current_target_excluded_occupancy_sha256',
        ):
            _sha256(getattr(completion, field), f'completion.{field}')
        for field in (
            'camera_unchanged',
            'base_unchanged',
            'environment_geometry_unchanged',
            'target_geometry_unchanged',
            'fixed_grid_environment_occupancy_unchanged',
            'attached_target_present',
            'attached_target_matches_association',
            'attached_target_motion_exempted',
            'internal_audit_continuous',
            'motion_interlock_armed',
        ):
            _flag(getattr(completion, field), f'completion.{field}')
        if (
            completion.comparison_baseline_fingerprint_sha256
            != self.lease.comparison_target_exempt_baseline_fingerprint_sha256
            or completion.baseline_target_excluded_occupancy_sha256
            != self.contract.occupancy.data_sha256
            or completion.current_target_excluded_occupancy_sha256
            != self.contract.occupancy.data_sha256
        ):
            _fail('MONITOR_BASELINE_CHANGED', 'scene monitor end baseline changed')
        quality_pending = (
            not completion.attached_target_present
            and not completion.attached_target_matches_association
            and completion.attached_target_motion_exempted
        )
        if not all((
            completion.camera_unchanged,
            completion.base_unchanged,
            completion.environment_geometry_unchanged,
            completion.fixed_grid_environment_occupancy_unchanged,
            completion.internal_audit_continuous,
            completion.motion_interlock_armed,
        )):
            _fail('UNAUTHORIZED_SCENE_CHANGE', 'scene monitor end reports unsafe geometry')
        if not quality_pending and not (
            completion.attached_target_present
            and completion.attached_target_matches_association
            and completion.attached_target_motion_exempted
        ):
            _fail(
                'ATTACHED_EXEMPTION_INCONSISTENT',
                'monitor end lacks a server-bound attachment or quality-pending exemption',
            )
        if (
            completion.current_scene_fingerprint_sha256
            != self.lease.comparison_target_exempt_baseline_fingerprint_sha256
        ):
            _fail('UNAUTHORIZED_SCENE_CHANGE', 'end target-exempt fingerprint changed')
        end_gap = _finite(
            completion.maximum_internal_audit_gap_sec_observed,
            'end.maximum_internal_audit_gap_sec_observed',
        )
        end_gap_us = _integer(
            completion.maximum_internal_audit_gap_us_observed,
            'end.maximum_internal_audit_gap_us_observed',
        )
        if (
            end_gap > MAXIMUM_ALLOWED_MONITOR_GAP_SEC
            or abs(end_gap * 1_000_000.0 - end_gap_us) > 1.1
        ):
            _fail('CONTINUOUS_AUDIT_UNAVAILABLE', 'end audit gap exceeds profile')

        # Unity evaluates one final check internally, then binds that hidden
        # check receipt into the public end receipt.  For a successful end its
        # check was active at evaluation time; reconstruct it exactly here.
        final_checkpoint = SceneMonitorCheckpoint(
            sequence=completion.final_sequence,
            receipt_sha256='0' * 64,
            previous_receipt_sha256=self._receipt,
            phase=completion.phase,
            arm_motion_requested=False,
            valid=completion.valid,
            active=True,
            reason=completion.reason,
            bound_scene_revision=self.contract.scene_revision,
            current_scene_revision=completion.current_scene_revision,
            comparison_baseline_fingerprint_sha256=(
                completion.comparison_baseline_fingerprint_sha256
            ),
            current_scene_fingerprint_sha256=(
                completion.current_scene_fingerprint_sha256
            ),
            baseline_target_excluded_occupancy_sha256=(
                completion.baseline_target_excluded_occupancy_sha256
            ),
            current_target_excluded_occupancy_sha256=(
                completion.current_target_excluded_occupancy_sha256
            ),
            camera_unchanged=completion.camera_unchanged,
            base_unchanged=completion.base_unchanged,
            environment_geometry_unchanged=completion.environment_geometry_unchanged,
            target_geometry_unchanged=completion.target_geometry_unchanged,
            fixed_grid_environment_occupancy_unchanged=(
                completion.fixed_grid_environment_occupancy_unchanged
            ),
            attached_target_present=completion.attached_target_present,
            attached_target_matches_association=(
                completion.attached_target_matches_association
            ),
            attached_target_motion_exempted=(
                completion.attached_target_motion_exempted
            ),
            remaining_ttl_sec=0.0,
            observed_at_unity_sec=0.0,
            internal_audit_continuous=completion.internal_audit_continuous,
            maximum_internal_audit_gap_sec_observed=(
                completion.maximum_internal_audit_gap_sec_observed
            ),
            maximum_internal_audit_gap_us_observed=(
                completion.maximum_internal_audit_gap_us_observed
            ),
            motion_interlock_armed=completion.motion_interlock_armed,
        )
        final_check_receipt = monitor_checkpoint_receipt_sha256(
            monitor_id=self.contract.monitor_id,
            monitor_receipt_sha256=self.lease.begin_receipt_sha256,
            previous_receipt_sha256=self._receipt,
            checkpoint=final_checkpoint,
        )
        expected_end_receipt = monitor_end_receipt_sha256(
            completion, final_check_receipt
        )
        if completion.final_receipt_sha256 != expected_end_receipt:
            _fail('MONITOR_END_RECEIPT_MISMATCH', 'scene monitor end receipt mismatch')
        self._sequence = completion.final_sequence
        self._receipt = completion.final_receipt_sha256
        self._ended = True

    def finish_cleanup(self, completion: SceneMonitorCompletion) -> None:
        """Authenticate a failed/stopped monitor closure without granting success."""
        if self._ended:
            _fail('MONITOR_ALREADY_ENDED', 'scene monitor has already ended')
        if not isinstance(completion, SceneMonitorCompletion):
            _fail('INVALID_MONITOR_END', 'scene monitor completion is required')
        sequence = _integer(completion.final_sequence, 'cleanup.final_sequence', 1)
        if sequence != self.next_sequence:
            _fail('MONITOR_SEQUENCE_MISMATCH', 'cleanup end sequence is not next')
        if (
            completion.monitor_id != self.contract.monitor_id
            or completion.monitor_receipt_sha256 != self.lease.begin_receipt_sha256
            or completion.runtime_session_id != self.contract.runtime_session_id
            or completion.association_id != self.contract.association.association_id
        ):
            _fail('MONITOR_BINDING_MISMATCH', 'cleanup end binding changed')
        if completion.phase not in REQUIRED_PHASES:
            _fail('INVALID_MONITOR_PHASE', 'cleanup phase is unsupported')
        for field in (
            'ended', 'already_ended', 'valid', 'camera_unchanged',
            'base_unchanged', 'environment_geometry_unchanged',
            'target_geometry_unchanged',
            'fixed_grid_environment_occupancy_unchanged',
            'attached_target_present', 'attached_target_matches_association',
            'attached_target_motion_exempted', 'internal_audit_continuous',
            'motion_interlock_armed',
        ):
            _flag(getattr(completion, field), 'cleanup.' + field)
        if completion.ended is not True:
            _fail('MONITOR_END_FAILED', 'Unity did not seal the cleanup monitor')
        if self._last_authenticated_motion_armed and completion.motion_interlock_armed is not True:
            _fail('MOTION_INTERLOCK_INVALID', 'cleanup lost the armed monitor state')
        if (not isinstance(completion.reason, str) or not completion.reason
                or len(completion.reason) > 128
                or any(c.isspace() and c != ' ' for c in completion.reason)):
            _fail('INVALID_MONITOR_REASON', 'cleanup reason is invalid')
        revision = _integer(
            completion.current_scene_revision, 'cleanup.current_scene_revision'
        )
        if revision < self._cleanup_revision_floor:
            _fail('SCENE_REVISION_REGRESSED', 'cleanup revision precedes authenticated evidence')
        for field in (
            'final_receipt_sha256', 'comparison_baseline_fingerprint_sha256',
            'current_scene_fingerprint_sha256',
            'baseline_target_excluded_occupancy_sha256',
            'current_target_excluded_occupancy_sha256',
        ):
            _sha256(getattr(completion, field), 'cleanup.' + field)
        quality_pending = (
            completion.attached_target_motion_exempted
            and not completion.attached_target_present
            and not completion.attached_target_matches_association
        )
        if completion.attached_target_matches_association and not completion.attached_target_present:
            _fail('ATTACHED_EXEMPTION_INCONSISTENT', 'cleanup target flags conflict')
        if completion.attached_target_motion_exempted and not quality_pending and not (
            completion.phase == 'attached_lift'
            and completion.attached_target_present
            and completion.attached_target_matches_association
        ):
            _fail('ATTACHED_EXEMPTION_INCONSISTENT', 'cleanup exemption is not server-bound')
        expected_baseline = (
            self.lease.comparison_target_exempt_baseline_fingerprint_sha256
            if completion.attached_target_motion_exempted
            else self.lease.comparison_approach_baseline_fingerprint_sha256
        )
        if completion.comparison_baseline_fingerprint_sha256 != expected_baseline:
            _fail('MONITOR_BASELINE_CHANGED', 'cleanup comparison baseline changed')
        if completion.baseline_target_excluded_occupancy_sha256 != self.contract.occupancy.data_sha256:
            _fail('MONITOR_BASELINE_CHANGED', 'cleanup occupancy baseline changed')
        # Current unsafe geometry remains authenticated failure evidence. It
        # cannot prevent closure after the actual stop has been confirmed.
        gap = _finite(
            completion.maximum_internal_audit_gap_sec_observed,
            'cleanup.maximum_internal_audit_gap_sec_observed',
        )
        gap_us = _integer(
            completion.maximum_internal_audit_gap_us_observed,
            'cleanup.maximum_internal_audit_gap_us_observed',
        )
        if gap < 0.0 or abs(gap * 1_000_000.0 - gap_us) > 1.1:
            _fail('CONTINUOUS_AUDIT_UNAVAILABLE', 'cleanup audit-gap encoding conflicts')
        final_checkpoint = SceneMonitorCheckpoint(
            sequence=sequence,
            receipt_sha256='0' * 64,
            previous_receipt_sha256=self._receipt,
            phase=completion.phase,
            arm_motion_requested=False,
            valid=completion.valid,
            active=completion.valid,
            reason=completion.reason,
            bound_scene_revision=self.contract.scene_revision,
            current_scene_revision=revision,
            comparison_baseline_fingerprint_sha256=completion.comparison_baseline_fingerprint_sha256,
            current_scene_fingerprint_sha256=completion.current_scene_fingerprint_sha256,
            baseline_target_excluded_occupancy_sha256=completion.baseline_target_excluded_occupancy_sha256,
            current_target_excluded_occupancy_sha256=completion.current_target_excluded_occupancy_sha256,
            camera_unchanged=completion.camera_unchanged,
            base_unchanged=completion.base_unchanged,
            environment_geometry_unchanged=completion.environment_geometry_unchanged,
            target_geometry_unchanged=completion.target_geometry_unchanged,
            fixed_grid_environment_occupancy_unchanged=completion.fixed_grid_environment_occupancy_unchanged,
            attached_target_present=completion.attached_target_present,
            attached_target_matches_association=completion.attached_target_matches_association,
            attached_target_motion_exempted=completion.attached_target_motion_exempted,
            remaining_ttl_sec=0.0,
            observed_at_unity_sec=0.0,
            internal_audit_continuous=completion.internal_audit_continuous,
            maximum_internal_audit_gap_sec_observed=completion.maximum_internal_audit_gap_sec_observed,
            maximum_internal_audit_gap_us_observed=completion.maximum_internal_audit_gap_us_observed,
            motion_interlock_armed=completion.motion_interlock_armed,
        )
        hidden_receipt = monitor_checkpoint_receipt_sha256(
            monitor_id=self.contract.monitor_id,
            monitor_receipt_sha256=self.lease.begin_receipt_sha256,
            previous_receipt_sha256=self._receipt,
            checkpoint=final_checkpoint,
        )
        if monitor_end_receipt_sha256(completion, hidden_receipt) != completion.final_receipt_sha256:
            _fail('MONITOR_END_RECEIPT_MISMATCH', 'cleanup end receipt mismatch')
        self._sequence = sequence
        self._receipt = completion.final_receipt_sha256
        self._revision = revision
        self._cleanup_only = True
        self._ended = True

    @property
    def cleanup_only(self) -> bool:
        return self._cleanup_only

    @property
    def complete(self) -> bool:
        return self._ended
