'''Pure runtime tool0 observation and multi-pose calibration rules.

Unity and MoveIt implement the kinematic chain independently.  A runtime sample
binds Unity's articulation-derived ``base_link -> tool0`` transform to MoveIt's
FK result for the exact measured six-joint state.  One sample is only a probe;
the calibration gate additionally requires distinct motion on every configured
coverage joint.  This module contains no ROS, networking, planning, or motion.
'''

from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import dataclass
from typing import Mapping, Sequence


EXPECTED_GEOMETRY_SOURCE = 'unity_articulation_runtime_transforms'
OBSERVATION_FIELDS = frozenset((
    'schema_version', 'runtime_session_id', 'sample_id',
    'captured_at_unity_sec', 'stable', 'base_frame_id', 'tool_frame_id',
    'joint_names', 'joint_positions_rad', 'tool_position_base_m',
    'tool_rotation_base_row_major', 'left_inner_finger_base_m',
    'right_inner_finger_base_m', 'grasp_center_base_m', 'gripper_position',
    'robot_last_command_id', 'gripper_last_command_id', 'geometry_source',
))


def _finite_vector(value, length: int, field: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f'{field} must contain {length} finite numbers')
    if len(value) != length:
        raise ValueError(f'{field} must contain {length} finite numbers')
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f'{field} contains a non-finite value')
    return result


def _matrix_det(rotation: Sequence[float]) -> float:
    a, b, c, d, e, f, g, h, i = rotation
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _validate_rotation(rotation: Sequence[float], field: str) -> tuple[float, ...]:
    value = _finite_vector(rotation, 9, field)
    columns = ((value[0], value[3], value[6]),
               (value[1], value[4], value[7]),
               (value[2], value[5], value[8]))
    for index, column in enumerate(columns):
        norm = math.sqrt(sum(component * component for component in column))
        if abs(norm - 1.0) > 1.0e-3:
            raise ValueError(f'{field} column {index} is not unit length')
    for left in range(3):
        for right in range(left + 1, 3):
            dot = sum(columns[left][axis] * columns[right][axis] for axis in range(3))
            if abs(dot) > 1.0e-3:
                raise ValueError(f'{field} columns are not orthogonal')
    if abs(_matrix_det(value) - 1.0) > 2.0e-3:
        raise ValueError(f'{field} is not proper right-handed rotation')
    return value


def quaternion_to_matrix_xyzw(quaternion: Sequence[float]) -> tuple[float, ...]:
    x, y, z, w = _finite_vector(quaternion, 4, 'MoveIt FK quaternion')
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1.0e-12:
        raise ValueError('MoveIt FK quaternion has zero norm')
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return (
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        2.0 * (x * z - y * w), 2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    )


def pose_error(
    observed_position: Sequence[float],
    observed_rotation: Sequence[float],
    expected_position: Sequence[float],
    expected_quaternion_xyzw: Sequence[float],
) -> tuple[float, float]:
    observed_position = _finite_vector(observed_position, 3, 'observed position')
    expected_position = _finite_vector(expected_position, 3, 'MoveIt FK position')
    observed_rotation = _validate_rotation(observed_rotation, 'observed rotation')
    expected_rotation = quaternion_to_matrix_xyzw(expected_quaternion_xyzw)

    position_error = math.sqrt(sum(
        (observed_position[index] - expected_position[index]) ** 2
        for index in range(3)
    ))
    # trace(R_expected^T R_observed) without constructing an intermediate matrix.
    trace = sum(
        expected_rotation[row * 3 + column] * observed_rotation[row * 3 + column]
        for row in range(3)
        for column in range(3)
    )
    cosine = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    orientation_error_deg = math.degrees(math.acos(cosine))
    return position_error, orientation_error_deg


@dataclass(frozen=True)
class Tool0Observation:
    runtime_session_id: str
    sample_id: str
    joint_names: tuple[str, ...]
    joint_positions: tuple[float, ...]
    tool_position: tuple[float, ...]
    tool_rotation: tuple[float, ...]
    left_inner_finger: tuple[float, ...]
    right_inner_finger: tuple[float, ...]
    grasp_center: tuple[float, ...]
    gripper_position: float
    robot_command_id: int
    gripper_command_id: int


def validate_observation(payload: Mapping[str, object]) -> Tool0Observation:
    if not isinstance(payload, Mapping):
        raise ValueError('tool0 observation must be an object')
    if set(payload) != OBSERVATION_FIELDS:
        raise ValueError('tool0 observation fields do not match the strict schema')
    if type(payload.get('schema_version')) is not int or payload.get('schema_version') != 1:
        raise ValueError('tool0 observation is not a schema-1 sample')
    if payload.get('stable') is not True:
        raise ValueError('tool0 observation is not a stable schema-1 sample')
    if payload.get('base_frame_id') != 'base_link' or payload.get('tool_frame_id') != 'tool0':
        raise ValueError('tool0 observation frame contract is invalid')
    if payload.get('geometry_source') != EXPECTED_GEOMETRY_SOURCE:
        raise ValueError('tool0 observation geometry source is invalid')
    captured_at = float(payload.get('captured_at_unity_sec', math.nan))
    if not math.isfinite(captured_at) or captured_at < 0.0:
        raise ValueError('captured_at_unity_sec must be finite and non-negative')
    sample_id = str(payload.get('sample_id', ''))
    runtime_session_id = str(payload.get('runtime_session_id', ''))
    if len(runtime_session_id) != 32 or any(
        character not in '0123456789abcdef' for character in runtime_session_id
    ):
        raise ValueError('tool0 runtime_session_id must be lowercase UUID hex')
    if len(sample_id) != 32 or any(character not in '0123456789abcdef' for character in sample_id):
        raise ValueError('tool0 sample_id must be lowercase UUID hex')
    names_raw = payload.get('joint_names')
    positions_raw = payload.get('joint_positions_rad')
    if not isinstance(names_raw, Sequence) or isinstance(names_raw, (str, bytes)):
        raise ValueError('joint_names must be an array')
    if any(not isinstance(name, str) for name in names_raw):
        raise ValueError('joint_names must contain strings')
    names = tuple(names_raw)
    if len(names) != 6 or len(set(names)) != 6 or any(not name for name in names):
        raise ValueError('tool0 observation must contain six unique joint names')
    positions = _finite_vector(positions_raw, len(names), 'joint_positions_rad')
    gripper_position = float(payload.get('gripper_position', math.nan))
    if not math.isfinite(gripper_position) or not 0.0 <= gripper_position <= 1.0:
        raise ValueError('gripper_position must be within [0, 1]')
    left = _finite_vector(
        payload.get('left_inner_finger_base_m'), 3, 'left_inner_finger_base_m'
    )
    right = _finite_vector(
        payload.get('right_inner_finger_base_m'), 3, 'right_inner_finger_base_m'
    )
    center = _finite_vector(
        payload.get('grasp_center_base_m'), 3, 'grasp_center_base_m'
    )
    midpoint_error = math.sqrt(sum(
        (center[index] - 0.5 * (left[index] + right[index])) ** 2
        for index in range(3)
    ))
    if midpoint_error > 1.0e-5:
        raise ValueError('grasp_center_base_m is not the inner-finger midpoint')
    if type(payload.get('robot_last_command_id')) is not int or type(
        payload.get('gripper_last_command_id')
    ) is not int:
        raise ValueError('tool0 command IDs must be integers')
    robot_command_id = payload['robot_last_command_id']
    gripper_command_id = payload['gripper_last_command_id']
    if robot_command_id < 0 or gripper_command_id < 0:
        raise ValueError('tool0 command IDs must be non-negative')
    return Tool0Observation(
        runtime_session_id=runtime_session_id,
        sample_id=sample_id,
        joint_names=names,
        joint_positions=positions,
        tool_position=_finite_vector(payload.get('tool_position_base_m'), 3, 'tool_position_base_m'),
        tool_rotation=_validate_rotation(
            payload.get('tool_rotation_base_row_major'),
            'tool_rotation_base_row_major',
        ),
        left_inner_finger=left,
        right_inner_finger=right,
        grasp_center=center,
        gripper_position=gripper_position,
        robot_command_id=robot_command_id,
        gripper_command_id=gripper_command_id,
    )


@dataclass(frozen=True)
class CalibrationSample:
    sha256: str
    observation: Tool0Observation
    fk_position: tuple[float, ...]
    fk_quaternion_xyzw: tuple[float, ...]
    position_error_m: float
    orientation_error_deg: float


@dataclass(frozen=True)
class CalibrationSummary:
    session_id: str
    sample_count: int
    maximum_position_error_m: float
    maximum_orientation_error_deg: float
    coverage_joint_names: tuple[str, ...]
    coverage_joint_spans_rad: tuple[float, ...]
    fk_match: bool
    coverage_ok: bool
    calibration_ok: bool
    calibration_id: str


class Tool0CalibrationSession:
    def __init__(
        self,
        *,
        position_tolerance_m: float,
        orientation_tolerance_deg: float,
        minimum_samples: int,
        minimum_joint_span_rad: float,
        coverage_joint_names: Sequence[str],
    ) -> None:
        self.position_tolerance_m = float(position_tolerance_m)
        self.orientation_tolerance_deg = float(orientation_tolerance_deg)
        self.minimum_samples = int(minimum_samples)
        self.minimum_joint_span_rad = float(minimum_joint_span_rad)
        self.coverage_joint_names = tuple(str(name) for name in coverage_joint_names)
        if self.position_tolerance_m <= 0.0 or self.orientation_tolerance_deg <= 0.0:
            raise ValueError('tool0 tolerances must be positive')
        if self.minimum_samples < 2 or self.minimum_joint_span_rad <= 0.0:
            raise ValueError('tool0 sample count/span must be positive')
        if not self.coverage_joint_names or len(set(self.coverage_joint_names)) != len(
            self.coverage_joint_names
        ):
            raise ValueError('coverage joints must be non-empty and unique')
        self.session_id = uuid.uuid4().hex
        self.samples: list[CalibrationSample] = []

    def add(
        self,
        observation: Tool0Observation,
        fk_position: Sequence[float],
        fk_quaternion_xyzw: Sequence[float],
    ) -> tuple[CalibrationSample, bool]:
        fk_position = _finite_vector(fk_position, 3, 'MoveIt FK position')
        fk_quaternion = _finite_vector(fk_quaternion_xyzw, 4, 'MoveIt FK quaternion')
        position_error, orientation_error = pose_error(
            observation.tool_position,
            observation.tool_rotation,
            fk_position,
            fk_quaternion,
        )
        canonical = {
            'schema_version': 1,
            'unity_runtime_session_id': observation.runtime_session_id,
            'joint_names': list(observation.joint_names),
            'joint_positions_rad': list(observation.joint_positions),
            'tool_position_base_m': list(observation.tool_position),
            'tool_rotation_base_row_major': list(observation.tool_rotation),
            'left_inner_finger_base_m': list(observation.left_inner_finger),
            'right_inner_finger_base_m': list(observation.right_inner_finger),
            'grasp_center_base_m': list(observation.grasp_center),
            'gripper_position': observation.gripper_position,
            'robot_last_command_id': observation.robot_command_id,
            'gripper_last_command_id': observation.gripper_command_id,
            'fk_position_base_m': list(fk_position),
            'fk_rotation_base_xyzw': list(fk_quaternion),
        }
        digest = hashlib.sha256(
            json.dumps(canonical, sort_keys=True, separators=(',', ':')).encode('utf-8')
        ).hexdigest()
        sample = CalibrationSample(
            sha256=digest,
            observation=observation,
            fk_position=fk_position,
            fk_quaternion_xyzw=fk_quaternion,
            position_error_m=position_error,
            orientation_error_deg=orientation_error,
        )
        if self.samples and observation.joint_names != self.samples[0].observation.joint_names:
            raise ValueError('joint name order changed during tool0 calibration')
        if (
            self.samples
            and observation.runtime_session_id
            != self.samples[0].observation.runtime_session_id
        ):
            raise ValueError('Unity runtime changed during tool0 calibration')
        if any(existing.sha256 == digest for existing in self.samples):
            return sample, False
        self.samples.append(sample)
        return sample, True

    def summary(self) -> CalibrationSummary:
        maximum_position = max(
            (sample.position_error_m for sample in self.samples), default=math.inf
        )
        maximum_orientation = max(
            (sample.orientation_error_deg for sample in self.samples), default=math.inf
        )
        fk_match = bool(self.samples) and (
            maximum_position <= self.position_tolerance_m
            and maximum_orientation <= self.orientation_tolerance_deg
        )
        spans = []
        if self.samples:
            indices = {
                name: self.samples[0].observation.joint_names.index(name)
                if name in self.samples[0].observation.joint_names else -1
                for name in self.coverage_joint_names
            }
            for name in self.coverage_joint_names:
                index = indices[name]
                if index < 0:
                    spans.append(0.0)
                else:
                    values = [sample.observation.joint_positions[index] for sample in self.samples]
                    spans.append(max(values) - min(values))
        else:
            spans = [0.0] * len(self.coverage_joint_names)
        coverage_ok = (
            len(self.samples) >= self.minimum_samples
            and all(span >= self.minimum_joint_span_rad for span in spans)
        )
        calibration_ok = fk_match and coverage_ok
        calibration_id = ''
        if calibration_ok:
            canonical = {
                'schema_version': 1,
                'sample_sha256': sorted(sample.sha256 for sample in self.samples),
                'position_tolerance_m': self.position_tolerance_m,
                'orientation_tolerance_deg': self.orientation_tolerance_deg,
                'minimum_samples': self.minimum_samples,
                'minimum_joint_span_rad': self.minimum_joint_span_rad,
                'coverage_joint_names': list(self.coverage_joint_names),
                'unity_runtime_session_id': self.samples[0].observation.runtime_session_id,
            }
            digest = hashlib.sha256(
                json.dumps(canonical, sort_keys=True, separators=(',', ':')).encode('utf-8')
            ).hexdigest()
            calibration_id = f'tool0-runtime-v1-{digest}'
        return CalibrationSummary(
            session_id=self.session_id,
            sample_count=len(self.samples),
            maximum_position_error_m=maximum_position,
            maximum_orientation_error_deg=maximum_orientation,
            coverage_joint_names=self.coverage_joint_names,
            coverage_joint_spans_rad=tuple(spans),
            fk_match=fk_match,
            coverage_ok=coverage_ok,
            calibration_ok=calibration_ok,
            calibration_id=calibration_id,
        )
