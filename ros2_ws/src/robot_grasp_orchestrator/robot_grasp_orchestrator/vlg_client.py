'''VL-Grasp 5009 的严格标准库 TCP 客户端与传感契约校验。

VLG 与 Unity 使用相同的“4 字节大端长度 + UTF-8 JSON envelope”。本模块故意
不依赖 NumPy、Pillow 或 Windows VLG 工程，VM 中可以独立核验 RGB-D、内外参、
SHA-256、候选姿态和请求关联。任何契约不一致都在 MoveIt 规划前失败。
'''

import base64
import binascii
import hashlib
import json
import math
import re
import socket
import struct
import threading
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple


PROTOCOL_VERSION = 1
SCHEMA_VERSION = 1
SERVICE_VERSION = '1.1.0'
DEFAULT_PORT = 5009
MAX_PACKET_SIZE = 4 * 1024 * 1024
MAX_REQUEST_ID = (1 << 63) - 1
MAX_IMAGE_WIDTH = 1280
MAX_IMAGE_HEIGHT = 720
MAX_IMAGE_PIXELS = MAX_IMAGE_WIDTH * MAX_IMAGE_HEIGHT
MAX_RGB_BYTES = 1024 * 1024
MAX_TOP_K = 50
MAX_PROMPT_CHARACTERS = 256
MAX_PROMPT_UTF8_BYTES = 512
SUPPORTED_SERVICES = ('system/ping', 'vlg/get_info', 'vlg/infer')
DEFAULT_PROFILE = {
    'profile_id': 'default-v1',
    'top_k': 5,
    'request_seed': 42,
    'num_point': 12000,
    'mask_threshold': 0.5,
    'collision_thresh': 0.01,
    'voxel_size_m': 0.01,
    'collision_cloud_scope': 'full_registered_depth',
    'crop_padding_ratio': 0.2,
    'crop_padding_pixels': 50,
    'max_text_tokens': 30,
}
DEFAULT_PROFILE_SHA256 = hashlib.sha256(
    json.dumps(
        DEFAULT_PROFILE,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    ).encode('utf-8')
).hexdigest()
RESULT_STATUSES = (
    'ok',
    'empty_target_mask',
    'insufficient_depth',
    'no_valid_grasp',
    'all_grasps_collide',
)
FRAME_VALIDATION_REASONS = (
    'valid', 'unknown_frame', 'expired', 'scene_changed', 'camera_changed',
)
ERROR_CODES = (
    'BAD_ENVELOPE', 'UNSUPPORTED_VERSION', 'UNSUPPORTED_SCHEMA_VERSION',
    'UNKNOWN_SERVICE', 'PACKET_TOO_LARGE', 'INVALID_ARGUMENT', 'INVALID_IMAGE',
    'CHECKSUM_MISMATCH', 'FRAME_CONTRACT_MISMATCH', 'INVALID_INTRINSICS',
    'INVALID_TRANSFORM', 'SERVICE_NOT_READY', 'SERVICE_BUSY',
    'INFERENCE_TIMEOUT', 'INFERENCE_FAILED', 'INTERNAL_ERROR',
)
ERROR_STAGES = (
    'transport', 'envelope', 'routing', 'validation', 'decode', 'grounding',
    'tokenization', 'pointcloud', 'grasp', 'inference', 'service',
)

_SAFE_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:-]*$')
_SAFE_FRAME = re.compile(r'^[A-Za-z][A-Za-z0-9_/-]*$')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_JPEG_SOF_MARKERS = frozenset((
    0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
))


class VlgProtocolError(RuntimeError):
    '''本地发现的 5009 framing 或业务契约错误。'''


class VlgRemoteError(VlgProtocolError):
    '''5009 以结构化失败 payload 返回的安全错误。'''

    def __init__(self, code: str, message: str, stage: str, retryable: bool) -> None:
        super().__init__(f'VLG {code} at {stage}: {message}')
        self.code = code
        self.stage = stage
        self.retryable = retryable


@dataclass(frozen=True)
class SensorFrameContract:
    frame_id: str
    scene_revision: int
    optical_frame_id: str
    width: int
    height: int
    rgb_sha256: str
    depth_sha256: str
    depth_scale: float


@dataclass(frozen=True)
class UnityRgbdHandoff:
    frame: Mapping[str, object]
    frame_contract: SensorFrameContract
    base_from_optical: Tuple[float, ...]


@dataclass(frozen=True)
class FrameValidation:
    valid: bool
    reason: str
    frame_age_sec: float
    current_scene_revision: int


def _fail(message: str) -> None:
    raise VlgProtocolError(message)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _object(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        _fail(f'{field} must be a JSON object')
    return value


def _strict_fields(
    value: Mapping[str, object],
    required: Sequence[str],
    optional: Sequence[str],
    field: str,
) -> None:
    required_set = set(required)
    allowed = required_set | set(optional)
    missing = sorted(required_set - set(value))
    unknown = sorted(set(value) - allowed)
    if missing or unknown:
        _fail(f'{field} fields are invalid; missing={missing}, unknown={unknown}')


def _integer(value: object, field: str, minimum: int, maximum: int) -> int:
    if not _is_int(value) or not minimum <= int(value) <= maximum:
        _fail(f'{field} must be an integer from {minimum} to {maximum}')
    return int(value)


def _number(
    value: object,
    field: str,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    exclusive_minimum: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f'{field} must be a finite number')
    result = float(value)
    if not math.isfinite(result):
        _fail(f'{field} must be a finite number')
    if minimum is not None:
        invalid = result <= minimum if exclusive_minimum else result < minimum
        if invalid:
            _fail(f'{field} is below its minimum')
    if maximum is not None and result > maximum:
        _fail(f'{field} exceeds its maximum')
    return result


def _string(value: object, field: str, maximum: int) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        _fail(f'{field} must be a non-empty string of at most {maximum} characters')
    return value


def _sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        _fail(f'{field} must be a lowercase SHA-256 digest')
    return value


def _ensure_finite_json(value: object, field: str = 'JSON') -> None:
    if isinstance(value, float) and not math.isfinite(value):
        _fail(f'{field} contains a non-finite number')
    if isinstance(value, list):
        for index, item in enumerate(value):
            _ensure_finite_json(item, f'{field}[{index}]')
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _ensure_finite_json(item, f'{field}.{key}')


def loads_json_object(value, context: str = 'JSON') -> dict:
    '''严格解码 UTF-8 JSON object，拒绝重复键、非有限数和非 object 根。'''
    if isinstance(value, bytes):
        try:
            value = value.decode('utf-8', errors='strict')
        except UnicodeDecodeError as exc:
            raise VlgProtocolError(f'{context} is not valid UTF-8') from exc
    if not isinstance(value, str):
        _fail(f'{context} must be UTF-8 JSON text')

    def reject_constant(constant):
        raise VlgProtocolError(f'{context} contains non-standard number {constant}')

    def reject_duplicates(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise VlgProtocolError(f'{context} contains duplicate key {key!r}')
            result[key] = item
        return result

    try:
        decoded = json.loads(
            value,
            parse_constant=reject_constant,
            object_pairs_hook=reject_duplicates,
        )
    except VlgProtocolError:
        raise
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise VlgProtocolError(f'{context} is not valid JSON') from exc
    if not isinstance(decoded, dict):
        _fail(f'{context} must decode to a JSON object')
    _ensure_finite_json(decoded, context)
    return decoded


def _dumps(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(',', ':'),
            allow_nan=False,
        ).encode('utf-8')
    except (TypeError, ValueError) as exc:
        raise VlgProtocolError('request cannot be encoded as standard JSON') from exc


def _decode_base64(value: object, field: str, maximum: int) -> bytes:
    if not isinstance(value, str) or not value or value.startswith('data:'):
        _fail(f'{field} must be plain non-empty Base64 text')
    if len(value) > 4 * ((maximum + 2) // 3):
        _fail(f'{field} exceeds its encoded-size limit')
    try:
        decoded = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise VlgProtocolError(f'{field} is not valid Base64') from exc
    if len(decoded) > maximum:
        _fail(f'{field} exceeds its decoded-size limit')
    return decoded


def _jpeg_dimensions(data: bytes) -> Tuple[int, int]:
    '''不引入 Pillow，从 JPEG SOF segment 读取 width/height。'''
    if len(data) < 4 or not data.startswith(b'\xff\xd8') or not data.endswith(b'\xff\xd9'):
        _fail('frame.rgb.data_base64 is not a JPEG byte stream')
    cursor = 2
    while cursor < len(data) - 1:
        if data[cursor] != 0xFF:
            cursor += 1
            continue
        while cursor < len(data) and data[cursor] == 0xFF:
            cursor += 1
        if cursor >= len(data):
            break
        marker = data[cursor]
        cursor += 1
        if marker in (0x01, 0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        if cursor + 2 > len(data):
            break
        segment_length = int.from_bytes(data[cursor:cursor + 2], 'big')
        if segment_length < 2 or cursor + segment_length > len(data):
            _fail('frame.rgb JPEG contains an invalid segment length')
        if marker in _JPEG_SOF_MARKERS:
            if segment_length < 7:
                _fail('frame.rgb JPEG SOF segment is truncated')
            height = int.from_bytes(data[cursor + 3:cursor + 5], 'big')
            width = int.from_bytes(data[cursor + 5:cursor + 7], 'big')
            if width <= 0 or height <= 0:
                _fail('frame.rgb JPEG dimensions are invalid')
            return width, height
        cursor += segment_length
    _fail('frame.rgb JPEG has no supported SOF dimension segment')


def _vector(value: object, field: str, length: int) -> Tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        _fail(f'{field} must contain exactly {length} numbers')
    return tuple(_number(item, f'{field}[{index}]') for index, item in enumerate(value))


def _determinant_3x3(matrix: Sequence[float]) -> float:
    a, b, c, d, e, f, g, h, i = matrix
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def validate_rotation_matrix(value: object, field: str) -> Tuple[float, ...]:
    matrix = _vector(value, field, 9)
    columns = (
        (matrix[0], matrix[3], matrix[6]),
        (matrix[1], matrix[4], matrix[7]),
        (matrix[2], matrix[5], matrix[8]),
    )
    for first in range(3):
        for second in range(3):
            dot = sum(columns[first][axis] * columns[second][axis] for axis in range(3))
            expected = 1.0 if first == second else 0.0
            if abs(dot - expected) > 1.0e-3:
                _fail(f'{field} is not orthonormal')
    if abs(_determinant_3x3(matrix) - 1.0) > 1.0e-3:
        _fail(f'{field} determinant is not +1')
    return matrix


def validate_rigid_transform(value: object, field: str) -> Tuple[float, ...]:
    matrix = _vector(value, field, 16)
    rotation = (
        matrix[0], matrix[1], matrix[2],
        matrix[4], matrix[5], matrix[6],
        matrix[8], matrix[9], matrix[10],
    )
    validate_rotation_matrix(list(rotation), field + '.rotation')
    expected_last = (0.0, 0.0, 0.0, 1.0)
    if any(abs(matrix[12 + index] - expected_last[index]) > 1.0e-6 for index in range(4)):
        _fail(f'{field} last row must be [0,0,0,1]')
    return matrix


def validate_sensor_frame(frame_value: object) -> SensorFrameContract:
    frame = _object(frame_value, 'frame')
    _strict_fields(
        frame,
        ('frame_id', 'scene_revision', 'captured_at_unity_sec', 'camera', 'rgb', 'depth'),
        (),
        'frame',
    )
    frame_id = _string(frame['frame_id'], 'frame.frame_id', 128)
    if _SAFE_ID.fullmatch(frame_id) is None:
        _fail('frame.frame_id contains unsupported characters')
    scene_revision = _integer(frame['scene_revision'], 'frame.scene_revision', 0, MAX_REQUEST_ID)
    _number(frame['captured_at_unity_sec'], 'frame.captured_at_unity_sec', minimum=0.0)

    camera = _object(frame['camera'], 'frame.camera')
    _strict_fields(
        camera,
        (
            'width', 'height', 'pixel_origin', 'rgb_depth_registered',
            'optical_frame_id', 'projection_model', 'coordinate_convention',
            'intrinsics', 'distortion',
        ),
        (),
        'frame.camera',
    )
    width = _integer(camera['width'], 'frame.camera.width', 1, MAX_IMAGE_WIDTH)
    height = _integer(camera['height'], 'frame.camera.height', 1, MAX_IMAGE_HEIGHT)
    if width * height > MAX_IMAGE_PIXELS:
        _fail('frame.camera exceeds the pixel-count limit')
    if camera['pixel_origin'] != 'top_left':
        _fail("frame.camera.pixel_origin must be 'top_left'")
    if camera['rgb_depth_registered'] is not True:
        _fail('frame.camera.rgb_depth_registered must be true')
    if camera['projection_model'] != 'pinhole':
        _fail("frame.camera.projection_model must be 'pinhole'")
    if camera['coordinate_convention'] != 'ros_camera_optical':
        _fail("frame.camera.coordinate_convention must be 'ros_camera_optical'")
    optical_frame = _string(camera['optical_frame_id'], 'frame.camera.optical_frame_id', 128)
    if _SAFE_FRAME.fullmatch(optical_frame) is None:
        _fail('frame.camera.optical_frame_id contains unsupported characters')
    intrinsics = _object(camera['intrinsics'], 'frame.camera.intrinsics')
    _strict_fields(intrinsics, ('fx', 'fy', 'cx', 'cy'), (), 'frame.camera.intrinsics')
    _number(intrinsics['fx'], 'frame.camera.intrinsics.fx', minimum=0.0, exclusive_minimum=True)
    _number(intrinsics['fy'], 'frame.camera.intrinsics.fy', minimum=0.0, exclusive_minimum=True)
    _number(intrinsics['cx'], 'frame.camera.intrinsics.cx', minimum=0.0, maximum=width - 1)
    _number(intrinsics['cy'], 'frame.camera.intrinsics.cy', minimum=0.0, maximum=height - 1)
    distortion = _object(camera['distortion'], 'frame.camera.distortion')
    _strict_fields(distortion, ('model', 'coefficients'), (), 'frame.camera.distortion')
    if distortion['model'] != 'none' or distortion['coefficients'] != []:
        _fail('frame.camera.distortion must be none with no coefficients')

    rgb = _object(frame['rgb'], 'frame.rgb')
    _strict_fields(rgb, ('encoding', 'color_space', 'data_base64', 'sha256'), (), 'frame.rgb')
    if rgb['encoding'] != 'jpeg' or rgb['color_space'] != 'srgb':
        _fail('frame.rgb must be sRGB JPEG')
    rgb_digest = _sha256(rgb['sha256'], 'frame.rgb.sha256')
    rgb_bytes = _decode_base64(rgb['data_base64'], 'frame.rgb.data_base64', MAX_RGB_BYTES)
    if hashlib.sha256(rgb_bytes).hexdigest() != rgb_digest:
        _fail('SHA-256 mismatch for frame.rgb')
    if _jpeg_dimensions(rgb_bytes) != (width, height):
        _fail('frame.rgb JPEG dimensions do not match camera dimensions')

    depth = _object(frame['depth'], 'frame.depth')
    _strict_fields(
        depth,
        ('encoding', 'data_base64', 'sha256', 'depth_scale', 'invalid_value', 'quantity'),
        (),
        'frame.depth',
    )
    if depth['encoding'] != 'uint16_le' or depth['quantity'] != 'optical_z':
        _fail('frame.depth must be uint16_le optical_z')
    if not _is_int(depth['invalid_value']) or depth['invalid_value'] != 0:
        _fail('frame.depth.invalid_value must be integer 0')
    depth_scale = _number(
        depth['depth_scale'], 'frame.depth.depth_scale', minimum=0.0, exclusive_minimum=True,
    )
    depth_digest = _sha256(depth['sha256'], 'frame.depth.sha256')
    expected_depth_bytes = width * height * 2
    depth_bytes = _decode_base64(
        depth['data_base64'], 'frame.depth.data_base64', expected_depth_bytes,
    )
    if len(depth_bytes) != expected_depth_bytes:
        _fail('frame.depth byte length does not match camera dimensions')
    if hashlib.sha256(depth_bytes).hexdigest() != depth_digest:
        _fail('SHA-256 mismatch for frame.depth')

    return SensorFrameContract(
        frame_id=frame_id,
        scene_revision=scene_revision,
        optical_frame_id=optical_frame,
        width=width,
        height=height,
        rgb_sha256=rgb_digest,
        depth_sha256=depth_digest,
        depth_scale=depth_scale,
    )


def validate_unity_handoff(
    payload_value: object,
    expected_width: int = 640,
    expected_height: int = 480,
) -> UnityRgbdHandoff:
    payload = _object(payload_value, 'capture_rgbd payload')
    _strict_fields(payload, ('schema_version', 'frame', 'extrinsics'), (), 'capture_rgbd payload')
    if payload['schema_version'] != SCHEMA_VERSION or not _is_int(payload['schema_version']):
        _fail('capture_rgbd schema_version must be 1')
    contract = validate_sensor_frame(payload['frame'])
    if (contract.width, contract.height) != (expected_width, expected_height):
        _fail('capture_rgbd dimensions do not match the fixed request')
    extrinsics = _object(payload['extrinsics'], 'capture_rgbd payload.extrinsics')
    _strict_fields(
        extrinsics,
        ('base_frame_id', 'base_from_optical_matrix_row_major'),
        (),
        'capture_rgbd payload.extrinsics',
    )
    if extrinsics['base_frame_id'] != 'base_link':
        _fail("capture_rgbd base_frame_id must be 'base_link'")
    matrix = validate_rigid_transform(
        extrinsics['base_from_optical_matrix_row_major'],
        'capture_rgbd base_from_optical_matrix_row_major',
    )
    return UnityRgbdHandoff(payload['frame'], contract, matrix)


def validate_frame_exchange(
    request_value: object,
    response_value: object,
) -> FrameValidation:
    request = _object(request_value, 'validate_frame request')
    _strict_fields(
        request, ('schema_version', 'frame_id', 'scene_revision'), (), 'validate_frame request',
    )
    if request['schema_version'] != 1 or not _is_int(request['schema_version']):
        _fail('validate_frame request schema_version must be 1')
    expected_id = _string(request['frame_id'], 'validate_frame request.frame_id', 128)
    expected_revision = _integer(
        request['scene_revision'], 'validate_frame request.scene_revision', 0, MAX_REQUEST_ID,
    )

    response = _object(response_value, 'validate_frame response')
    fields = (
        'schema_version', 'frame_id', 'valid', 'reason',
        'current_scene_revision', 'frame_age_sec',
    )
    _strict_fields(response, fields, (), 'validate_frame response')
    if response['schema_version'] != 1 or not _is_int(response['schema_version']):
        _fail('validate_frame response schema_version must be 1')
    if response['frame_id'] != expected_id:
        _fail('validate_frame response belongs to another frame')
    valid = response['valid']
    reason = response['reason']
    if not isinstance(valid, bool) or reason not in FRAME_VALIDATION_REASONS:
        _fail('validate_frame response valid/reason is invalid')
    if valid != (reason == 'valid'):
        _fail('validate_frame response valid and reason disagree')
    revision = _integer(
        response['current_scene_revision'],
        'validate_frame response.current_scene_revision',
        0,
        MAX_REQUEST_ID,
    )
    age = _number(response['frame_age_sec'], 'validate_frame response.frame_age_sec', minimum=0.0)
    if revision < expected_revision:
        _fail('Unity scene_revision moved backwards')
    if valid and revision != expected_revision:
        _fail('a valid frame must retain its captured scene_revision')
    if reason in ('scene_changed', 'camera_changed') and revision <= expected_revision:
        _fail('a scene or camera change must advance scene_revision')
    return FrameValidation(valid, reason, age, revision)


def _validate_pose_convention(value: object) -> None:
    convention = _object(value, 'result.pose_convention')
    expected = {
        'matrix_name': 'R_camera_optical_from_grasp',
        'storage': 'row_major',
        'vector_convention': 'column_vectors',
        'columns': ['approach', 'closing', 'binormal'],
        'handedness': 'right',
        'linear_unit': 'm',
        'translation_reference': 'grasp_center',
        'approach_direction': 'from_pregrasp_toward_object',
    }
    _strict_fields(convention, tuple(expected), (), 'result.pose_convention')
    for field, expected_value in expected.items():
        if convention[field] != expected_value:
            _fail(f'result.pose_convention.{field} does not match VLG v1')


def validate_infer_exchange(
    frame_value: object,
    prompt: str,
    profile_id: str,
    request_seed: int,
    requested_top_k: int,
    return_debug: bool,
    result_value: object,
) -> dict:
    '''验证 VLG result 自身，并逐项绑定原始 frame、prompt、profile、seed 和 Top-k。'''
    frame = validate_sensor_frame(frame_value)
    result = _object(result_value, 'VLG result')
    required = (
        'schema_version', 'status', 'frame_id', 'scene_revision',
        'camera_optical_frame_id', 'coordinate_convention', 'image_size',
        'pose_convention', 'grounding', 'target_mask', 'candidates', 'counts', 'processing',
        'timings_ms', 'model', 'request',
    )
    _strict_fields(result, required, ('debug',), 'VLG result')
    if result['schema_version'] != 1 or not _is_int(result['schema_version']):
        _fail('VLG result schema_version must be 1')
    status = result['status']
    if status not in RESULT_STATUSES:
        _fail('VLG result status is unknown')
    if result['frame_id'] != frame.frame_id:
        _fail('VLG result frame_id mismatch')
    if result['scene_revision'] != frame.scene_revision:
        _fail('VLG result scene_revision mismatch')
    if result['camera_optical_frame_id'] != frame.optical_frame_id:
        _fail('VLG result optical frame mismatch')
    if result['coordinate_convention'] != 'ros_camera_optical':
        _fail('VLG result coordinate convention is invalid')

    image_size = _object(result['image_size'], 'result.image_size')
    _strict_fields(image_size, ('width', 'height'), (), 'result.image_size')
    if image_size['width'] != frame.width or image_size['height'] != frame.height:
        _fail('VLG result image size mismatch')
    _validate_pose_convention(result['pose_convention'])

    grounding = _object(result['grounding'], 'result.grounding')
    _strict_fields(grounding, ('bbox_xyxy_px', 'mask_pixel_count'), (), 'result.grounding')
    bbox = _vector(grounding['bbox_xyxy_px'], 'result.grounding.bbox_xyxy_px', 4)
    if not (
        0.0 <= bbox[0] <= bbox[2] <= frame.width - 1
        and 0.0 <= bbox[1] <= bbox[3] <= frame.height - 1
    ):
        _fail('VLG grounding bbox is out of bounds or unordered')
    mask_count = _integer(
        grounding['mask_pixel_count'], 'result.grounding.mask_pixel_count',
        0, frame.width * frame.height,
    )

    # This is the RefTR prediction produced by VLG, not a Unity truth mask.
    # ROS validates the complete bitstream before it can be used to remove the
    # predicted target from the anonymous RGB-D obstacle observation.
    target_mask = _object(result['target_mask'], 'result.target_mask')
    _strict_fields(
        target_mask,
        ('encoding', 'width', 'height', 'data_base64', 'sha256'),
        (),
        'result.target_mask',
    )
    if target_mask['encoding'] != 'bitpack_msb_row_major':
        _fail("result.target_mask.encoding must be 'bitpack_msb_row_major'")
    if (
        _integer(target_mask['width'], 'result.target_mask.width', 1, MAX_IMAGE_WIDTH)
        != frame.width
        or _integer(
            target_mask['height'], 'result.target_mask.height', 1, MAX_IMAGE_HEIGHT
        ) != frame.height
    ):
        _fail('result.target_mask dimensions do not match the sensor frame')
    expected_mask_bytes = (frame.width * frame.height + 7) // 8
    packed_mask = _decode_base64(
        target_mask['data_base64'],
        'result.target_mask.data_base64',
        expected_mask_bytes,
    )
    if len(packed_mask) != expected_mask_bytes:
        _fail('result.target_mask packed byte length is invalid')
    mask_digest = _sha256(target_mask['sha256'], 'result.target_mask.sha256')
    if hashlib.sha256(packed_mask).hexdigest() != mask_digest:
        _fail('SHA-256 mismatch for result.target_mask')
    unused_tail_bits = len(packed_mask) * 8 - frame.width * frame.height
    if unused_tail_bits and packed_mask[-1] & ((1 << unused_tail_bits) - 1):
        _fail('result.target_mask has non-zero trailing padding bits')
    if sum(bin(byte).count('1') for byte in packed_mask) != mask_count:
        _fail('result.target_mask bit count does not match grounding.mask_pixel_count')

    candidates = result['candidates']
    if not isinstance(candidates, list) or len(candidates) > requested_top_k:
        _fail('VLG candidates exceed requested Top-k or are not a list')
    if status == 'ok' and not candidates:
        _fail("VLG status 'ok' requires candidates")
    if status != 'ok' and candidates:
        _fail('VLG non-ok status must not contain candidates')
    previous_score = None
    candidate_ids = set()
    for index, raw_candidate in enumerate(candidates):
        field = f'result.candidates[{index}]'
        candidate = _object(raw_candidate, field)
        fields = (
            'candidate_id', 'rank', 'model_score', 'grasp_center_xyz_m',
            'rotation_matrix_row_major', 'gripper_width_m',
            'gripper_height_m', 'gripper_depth_m', 'object_id',
        )
        _strict_fields(candidate, fields, (), field)
        candidate_id = _string(candidate['candidate_id'], field + '.candidate_id', 160)
        if candidate_id in candidate_ids:
            _fail('VLG candidate_id values must be unique')
        candidate_ids.add(candidate_id)
        if _integer(candidate['rank'], field + '.rank', 1, MAX_TOP_K) != index + 1:
            _fail('VLG candidate ranks must be consecutive and one-based')
        score = _number(candidate['model_score'], field + '.model_score')
        if previous_score is not None and score > previous_score:
            _fail('VLG candidates are not sorted by descending model_score')
        previous_score = score
        center = _vector(candidate['grasp_center_xyz_m'], field + '.grasp_center_xyz_m', 3)
        if center[2] <= 0.0:
            _fail('VLG candidate optical Z must be positive')
        validate_rotation_matrix(
            candidate['rotation_matrix_row_major'], field + '.rotation_matrix_row_major',
        )
        for dimension in ('gripper_width_m', 'gripper_height_m', 'gripper_depth_m'):
            _number(
                candidate[dimension], field + '.' + dimension,
                minimum=0.0, maximum=0.5, exclusive_minimum=True,
            )
        _integer(candidate['object_id'], field + '.object_id', -1, -1)

    counts = _object(result['counts'], 'result.counts')
    count_fields = (
        'raw_candidate_count', 'target_mask_candidate_count',
        'collision_free_candidate_count', 'returned_candidate_count',
    )
    _strict_fields(counts, count_fields, (), 'result.counts')
    values = tuple(_integer(counts[name], 'result.counts.' + name, 0, 10_000_000) for name in count_fields)
    raw_count, target_count, collision_count, returned_count = values
    if not raw_count >= target_count >= collision_count >= returned_count:
        _fail('VLG candidate counts are not monotonically non-increasing')
    if returned_count != len(candidates):
        _fail('VLG returned_candidate_count does not match candidates')

    processing = _object(result['processing'], 'result.processing')
    _strict_fields(
        processing,
        ('nms_applied', 'collision_precheck_applied', 'collision_cloud_scope'),
        (),
        'result.processing',
    )
    if not isinstance(processing['nms_applied'], bool):
        _fail('result.processing.nms_applied must be boolean')
    collision_reached = status in ('ok', 'all_grasps_collide')
    if processing['collision_precheck_applied'] is not collision_reached:
        _fail('VLG collision_precheck_applied disagrees with status')
    expected_scope = 'full_registered_depth' if collision_reached else 'not_run'
    if processing['collision_cloud_scope'] != expected_scope:
        _fail('VLG collision_cloud_scope disagrees with status')
    if status == 'empty_target_mask' and (mask_count != 0 or any(values)):
        _fail('empty_target_mask result has inconsistent counts')
    if status == 'insufficient_depth' and any(values):
        _fail('insufficient_depth result has inconsistent counts')
    if status == 'no_valid_grasp' and (target_count != 0 or collision_count != 0):
        _fail('no_valid_grasp result has inconsistent counts')
    if status == 'all_grasps_collide' and not (
        raw_count >= target_count > 0 and collision_count == 0 and returned_count == 0
    ):
        _fail('all_grasps_collide result has inconsistent counts')
    if status == 'ok' and not collision_count >= returned_count > 0:
        _fail('ok result has inconsistent counts')

    timings = _object(result['timings_ms'], 'result.timings_ms')
    timing_fields = ('decode', 'grounding', 'pointcloud', 'grasp', 'filtering', 'total')
    _strict_fields(timings, timing_fields, (), 'result.timings_ms')
    for name in timing_fields:
        _number(timings[name], 'result.timings_ms.' + name, minimum=0.0)

    model = _object(result['model'], 'result.model')
    model_fields = (
        'pipeline_name', 'service_version', 'visual_checkpoint_sha256',
        'grasp_checkpoint_sha256', 'profile_sha256',
    )
    _strict_fields(model, model_fields, (), 'result.model')
    _string(model['pipeline_name'], 'result.model.pipeline_name', 128)
    if model['service_version'] != SERVICE_VERSION:
        _fail(f'VLG service_version must be {SERVICE_VERSION}')
    for name in model_fields[2:]:
        _sha256(model[name], 'result.model.' + name)
    if model['profile_sha256'] != DEFAULT_PROFILE_SHA256:
        _fail('VLG result uses an unexpected default profile SHA-256')

    request = _object(result['request'], 'result.request')
    request_fields = (
        'profile_id', 'request_seed', 'requested_top_k',
        'rgb_sha256', 'depth_sha256', 'prompt_sha256',
    )
    _strict_fields(request, request_fields, (), 'result.request')
    expected_prompt_sha = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
    comparisons = (
        (request['profile_id'], profile_id, 'profile_id'),
        (request['request_seed'], request_seed, 'request_seed'),
        (request['requested_top_k'], requested_top_k, 'requested_top_k'),
        (request['rgb_sha256'], frame.rgb_sha256, 'rgb_sha256'),
        (request['depth_sha256'], frame.depth_sha256, 'depth_sha256'),
        (request['prompt_sha256'], expected_prompt_sha, 'prompt_sha256'),
    )
    for received, expected, field in comparisons:
        if received != expected:
            _fail(f'VLG result request echo mismatch: {field}')
    if 'debug' in result:
        if not return_debug or not isinstance(result['debug'], Mapping):
            _fail('VLG returned unexpected or invalid debug data')
    return dict(result)


def validate_info_infer_association(
    info_value: object,
    infer_value: object,
) -> None:
    '''绑定健康检查与随后推理的模型身份，拒绝两次短连接间的服务串换。'''
    info = _object(info_value, 'VLG info association')
    infer = _object(infer_value, 'VLG infer association')
    info_model = _object(info.get('model'), 'VLG info association.model')
    infer_model = _object(infer.get('model'), 'VLG infer association.model')
    info_profile = _object(
        info.get('active_profile'), 'VLG info association.active_profile'
    )
    comparisons = (
        (info.get('service_version'), infer_model.get('service_version'), 'service_version'),
        (info_model.get('pipeline_name'), infer_model.get('pipeline_name'), 'pipeline_name'),
        (
            info_model.get('visual_checkpoint_sha256'),
            infer_model.get('visual_checkpoint_sha256'),
            'visual_checkpoint_sha256',
        ),
        (
            info_model.get('grasp_checkpoint_sha256'),
            infer_model.get('grasp_checkpoint_sha256'),
            'grasp_checkpoint_sha256',
        ),
        (info_profile.get('sha256'), infer_model.get('profile_sha256'), 'profile_sha256'),
    )
    mismatches = [field for expected, received, field in comparisons if expected != received]
    if mismatches:
        _fail('VLG get_info/infer model identity mismatch: ' + ', '.join(mismatches))


def _validate_remote_error(payload: Mapping[str, object]) -> VlgRemoteError:
    _strict_fields(payload, ('schema_version', 'error'), (), 'VLG error payload')
    if payload['schema_version'] != 1 or not _is_int(payload['schema_version']):
        _fail('VLG error schema_version is invalid')
    error = _object(payload['error'], 'VLG error payload.error')
    _strict_fields(error, ('code', 'message', 'stage', 'retryable', 'details'), (), 'VLG error')
    if error['code'] not in ERROR_CODES or error['stage'] not in ERROR_STAGES:
        _fail('VLG returned an unknown error code or stage')
    message = _string(error['message'], 'VLG error.message', 512)
    if not isinstance(error['retryable'], bool) or not isinstance(error['details'], Mapping):
        _fail('VLG returned malformed error metadata')
    return VlgRemoteError(error['code'], message, error['stage'], error['retryable'])


class VlgTcpClient:
    '''短连接、线程安全 request-id 的 VL-Grasp 5009 客户端。'''

    def __init__(self, host: str, port: int = DEFAULT_PORT) -> None:
        self.host = str(host)
        self.port = int(port)
        if not self.host or not 1 <= self.port <= 65535:
            raise ValueError('VLG host/port is invalid')
        self._request_id = 1
        self._request_id_lock = threading.Lock()

    def _next_request_id(self) -> int:
        with self._request_id_lock:
            value = self._request_id
            self._request_id = 1 if value >= MAX_REQUEST_ID else value + 1
            return value

    @staticmethod
    def _recv_exact(sock: socket.socket, count: int) -> bytes:
        data = bytearray()
        while len(data) < count:
            block = sock.recv(count - len(data))
            if not block:
                raise ConnectionError('VLG server closed the TCP connection')
            data.extend(block)
        return bytes(data)

    def request(self, service: str, payload: Mapping[str, object], timeout: float = 30.0) -> dict:
        if service not in SUPPORTED_SERVICES:
            raise ValueError(f'Unsupported VLG service: {service}')
        if not isinstance(payload, Mapping):
            raise TypeError('VLG payload must be a mapping')
        timeout_value = float(timeout)
        if not math.isfinite(timeout_value) or timeout_value <= 0.0:
            raise ValueError('VLG timeout must be positive and finite')
        request_id = self._next_request_id()
        envelope = {
            'version': 1,
            'type': 'request',
            'service': service,
            'request_id': request_id,
            'payload_json': _dumps(dict(payload)).decode('utf-8'),
        }
        body = _dumps(envelope)
        if not body or len(body) > MAX_PACKET_SIZE:
            raise VlgProtocolError('VLG request exceeds the 4 MiB packet limit')

        with socket.create_connection((self.host, self.port), timeout=timeout_value) as sock:
            sock.settimeout(timeout_value)
            sock.sendall(struct.pack('!I', len(body)) + body)
            length = struct.unpack('!I', self._recv_exact(sock, 4))[0]
            if length <= 0 or length > MAX_PACKET_SIZE:
                raise VlgProtocolError('VLG response length is invalid')
            response = loads_json_object(self._recv_exact(sock, length), 'VLG envelope')

        fields = ('version', 'type', 'service', 'request_id', 'success', 'error', 'payload_json')
        _strict_fields(response, fields, (), 'VLG envelope')
        if response['version'] != PROTOCOL_VERSION or not _is_int(response['version']):
            _fail('VLG response protocol version mismatch')
        if response['type'] != 'response':
            _fail("VLG response type must be 'response'")
        if response['service'] != service or response['request_id'] != request_id:
            _fail('VLG response service/request_id correlation mismatch')
        if not isinstance(response['success'], bool) or not isinstance(response['error'], str):
            _fail('VLG response success/error fields are invalid')
        payload_json = response['payload_json']
        if not isinstance(payload_json, str):
            _fail('VLG response payload_json must be a string')
        decoded = loads_json_object(payload_json, 'VLG payload_json')
        if response['success']:
            if response['error']:
                _fail('successful VLG response contains a non-empty error')
            return decoded
        if not response['error']:
            _fail('failed VLG response contains an empty error')
        raise _validate_remote_error(decoded)

    def ping(self, timeout: float = 3.0) -> dict:
        payload = self.request('system/ping', {}, timeout)
        if payload != {'message': 'pong'}:
            _fail('VLG ping returned an unexpected payload')
        return payload

    def get_info(self, timeout: float = 5.0) -> dict:
        payload = self.request('vlg/get_info', {'schema_version': 1}, timeout)
        required = (
            'schema_version', 'contract_id', 'protocol_version', 'service_version',
            'ready', 'default_port', 'device', 'supported_services', 'encodings',
            'limits', 'active_profile', 'model',
        )
        _strict_fields(payload, required, (), 'vlg/get_info response')
        if (
            not _is_int(payload['schema_version'])
            or payload['schema_version'] != 1
            or payload['contract_id'] != 'vlg-service-v1'
            or not _is_int(payload['protocol_version'])
            or payload['protocol_version'] != 1
            or payload['service_version'] != SERVICE_VERSION
            or payload['ready'] is not True
            or not _is_int(payload['default_port'])
            or payload['default_port'] != DEFAULT_PORT
            or payload['supported_services'] != list(SUPPORTED_SERVICES)
        ):
            _fail('vlg/get_info response does not match the required service contract')

        device = _object(payload['device'], 'vlg/get_info response.device')
        _strict_fields(device, ('resolved', 'gpu_name'), (), 'vlg/get_info response.device')
        _string(device['resolved'], 'vlg/get_info response.device.resolved', 128)
        if device['gpu_name'] is not None and not isinstance(device['gpu_name'], str):
            _fail('vlg/get_info response.device.gpu_name must be a string or null')
        if payload['encodings'] != {
            'rgb': ['jpeg'],
            'depth': ['uint16_le'],
            'target_mask': ['bitpack_msb_row_major'],
        }:
            _fail('vlg/get_info response encodings do not match VLG v1')

        limits = _object(payload['limits'], 'vlg/get_info response.limits')
        expected_limits = {
            'max_packet_bytes': MAX_PACKET_SIZE,
            'max_image_width': MAX_IMAGE_WIDTH,
            'max_image_height': MAX_IMAGE_HEIGHT,
            'max_image_pixels': MAX_IMAGE_PIXELS,
            'max_rgb_encoded_bytes': MAX_RGB_BYTES,
            'max_prompt_characters': MAX_PROMPT_CHARACTERS,
            'max_prompt_utf8_bytes': MAX_PROMPT_UTF8_BYTES,
            'max_top_k': MAX_TOP_K,
        }
        _strict_fields(limits, tuple(expected_limits), (), 'vlg/get_info response.limits')
        for field, expected in expected_limits.items():
            if not _is_int(limits[field]) or limits[field] != expected:
                _fail(f'vlg/get_info response.limits.{field} does not match VLG v1')

        active_profile = _object(
            payload['active_profile'], 'vlg/get_info response.active_profile'
        )
        _strict_fields(
            active_profile, ('profile_id', 'sha256'), (),
            'vlg/get_info response.active_profile',
        )
        if (
            active_profile['profile_id'] != DEFAULT_PROFILE['profile_id']
            or active_profile['sha256'] != DEFAULT_PROFILE_SHA256
        ):
            _fail('vlg/get_info response active profile does not match the frozen default')

        model = _object(payload['model'], 'vlg/get_info response.model')
        _strict_fields(
            model,
            ('pipeline_name', 'visual_checkpoint_sha256', 'grasp_checkpoint_sha256'),
            (),
            'vlg/get_info response.model',
        )
        _string(model['pipeline_name'], 'vlg/get_info response.model.pipeline_name', 128)
        _sha256(
            model['visual_checkpoint_sha256'],
            'vlg/get_info response.model.visual_checkpoint_sha256',
        )
        _sha256(
            model['grasp_checkpoint_sha256'],
            'vlg/get_info response.model.grasp_checkpoint_sha256',
        )
        return payload

    def infer(
        self,
        frame: Mapping[str, object],
        prompt: str,
        *,
        profile_id: str = 'default-v1',
        top_k: int = 5,
        request_seed: int = 42,
        return_debug: bool = False,
        timeout: float = 120.0,
    ) -> dict:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('VLG prompt must be non-blank text')
        if len(prompt) > MAX_PROMPT_CHARACTERS or len(prompt.encode('utf-8')) > MAX_PROMPT_UTF8_BYTES:
            raise ValueError('VLG prompt exceeds the v1 character or UTF-8 byte limit')
        if not isinstance(profile_id, str) or _SAFE_ID.fullmatch(profile_id) is None:
            raise ValueError('VLG profile_id is invalid')
        _integer(top_k, 'VLG top_k', 1, MAX_TOP_K)
        _integer(request_seed, 'VLG request_seed', 0, (1 << 32) - 1)
        if not isinstance(return_debug, bool):
            raise TypeError('VLG return_debug must be boolean')
        validate_sensor_frame(frame)
        payload = {
            'schema_version': 1,
            # 这里保留 Unity frame 字典，不加入外参、机器人状态或物体真值。
            'frame': frame,
            'prompt': prompt,
            'prompt_language': 'en',
            'options': {
                'profile_id': profile_id,
                'top_k': int(top_k),
                'request_seed': int(request_seed),
                'return_debug': return_debug,
            },
        }
        result = self.request('vlg/infer', payload, timeout)
        return validate_infer_exchange(
            frame,
            prompt,
            profile_id,
            int(request_seed),
            int(top_k),
            return_debug,
            result,
        )
