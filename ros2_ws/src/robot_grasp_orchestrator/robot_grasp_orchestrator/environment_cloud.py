'''Build an anonymous obstacle observation from one validated Unity RGB-D frame.

The only pixels removed here are the target pixels predicted by RefTR.  Unity
object names, handles, layers, collider identities, transforms and simulator
segmentation never enter this module.  Robot points are deliberately retained:
MoveIt's PointCloudOctomapUpdater must remove them against the same robot model
used for planning, and execution remains gated until that update is verified.
'''

import base64
import binascii
import hashlib
import json
import math
import struct
from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple


class EnvironmentCloudError(ValueError):
    '''The RGB-D/mask observation cannot safely be converted to a point cloud.'''


def build_transport_batches(points, maximum_points: int):
    '''Split a large volumetric cloud into deterministic far-to-near batches.

    MoveIt's point-cloud updater ray-clears from the message frame origin.
    Sending farther occupied endpoints before nearer endpoints prevents a
    later far ray from erasing a previously registered nearer collider voxel.
    A cloud that already fits in one message keeps its original order so the
    existing single-view receipt remains byte-compatible.
    '''

    if isinstance(maximum_points, bool) or not isinstance(maximum_points, int):
        raise EnvironmentCloudError('maximum_points must be an integer')
    if not 1000 <= maximum_points <= 100000:
        raise EnvironmentCloudError('maximum_points must be in [1000,100000]')
    normalized = tuple(tuple(float(value) for value in point) for point in points)
    if not normalized or any(
        len(point) != 3 or not all(math.isfinite(value) for value in point)
        for point in normalized
    ):
        raise EnvironmentCloudError('transport points must be finite xyz triples')
    if len(normalized) > maximum_points:
        normalized = tuple(sorted(
            normalized,
            key=lambda point: (
                -sum(value * value for value in point),
                point[0],
                point[1],
                point[2],
            ),
        ))
    return tuple(
        normalized[start:start + maximum_points]
        for start in range(0, len(normalized), maximum_points)
    )


@dataclass(frozen=True)
class EnvironmentObservation:
    environment_id: str
    source_frame_id: str
    source_scene_revision: int
    source_depth_sha256: str
    target_mask_sha256: str
    optical_frame_id: str
    base_frame_id: str
    base_from_optical: Tuple[float, ...]
    voxel_size_m: float
    min_depth_m: float
    max_depth_m: float
    target_padding_px: int
    valid_depth_pixel_count: int
    invalid_depth_pixel_count: int
    range_rejected_pixel_count: int
    predicted_target_pixel_count: int
    excluded_target_pixel_count: int
    occupied_voxel_count: int
    cloud_sha256: str
    points_optical_xyz_m: Tuple[Tuple[float, float, float], ...]
    # RefTR-predicted target surface samples are retained only as anonymous
    # base_link geometry for the plan TTL. They are derived from the same
    # mask/depth/transform as the obstacle cloud and never contain an object
    # name, simulator handle, Collider identity, Transform or Ground Truth.
    target_surface_sha256: str
    target_surface_points_base_xyz_m: Tuple[Tuple[float, float, float], ...]
    semantic_labels_present: bool = False
    object_partitioning: str = 'none'
    robot_geometry_excluded: bool = False


def _object(value, field):
    if not isinstance(value, Mapping):
        raise EnvironmentCloudError(f'{field} must be an object')
    return value


def _finite(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EnvironmentCloudError(f'{field} must be finite')
    result = float(value)
    if not math.isfinite(result):
        raise EnvironmentCloudError(f'{field} must be finite')
    return result


def _decode_base64(value, field, expected_length):
    if not isinstance(value, str) or not value or value.startswith('data:'):
        raise EnvironmentCloudError(f'{field} must be plain non-empty Base64')
    try:
        decoded = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise EnvironmentCloudError(f'{field} is not valid Base64') from exc
    if len(decoded) != expected_length:
        raise EnvironmentCloudError(
            f'{field} has {len(decoded)} bytes; expected {expected_length}'
        )
    return decoded


def _sha256(value, field):
    if not isinstance(value, str) or len(value) != 64:
        raise EnvironmentCloudError(f'{field} must be a lowercase SHA-256 digest')
    if any(character not in '0123456789abcdef' for character in value):
        raise EnvironmentCloudError(f'{field} must be a lowercase SHA-256 digest')
    return value


def _validated_transform(value: Sequence[float]) -> Tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != 16:
        raise EnvironmentCloudError('base_from_optical must contain 16 numbers')
    matrix = tuple(_finite(item, 'base_from_optical') for item in value)
    if any(abs(matrix[12 + i] - expected) > 1.0e-6 for i, expected in enumerate((0, 0, 0, 1))):
        raise EnvironmentCloudError('base_from_optical last row must be [0,0,0,1]')
    columns = (
        (matrix[0], matrix[4], matrix[8]),
        (matrix[1], matrix[5], matrix[9]),
        (matrix[2], matrix[6], matrix[10]),
    )
    for first in range(3):
        for second in range(3):
            dot = sum(columns[first][axis] * columns[second][axis] for axis in range(3))
            expected = 1.0 if first == second else 0.0
            if abs(dot - expected) > 1.0e-3:
                raise EnvironmentCloudError('base_from_optical rotation is not orthonormal')
    determinant = (
        matrix[0] * (matrix[5] * matrix[10] - matrix[6] * matrix[9])
        - matrix[1] * (matrix[4] * matrix[10] - matrix[6] * matrix[8])
        + matrix[2] * (matrix[4] * matrix[9] - matrix[5] * matrix[8])
    )
    if abs(determinant - 1.0) > 1.0e-3:
        raise EnvironmentCloudError('base_from_optical rotation determinant is not +1')
    return matrix


def _decode_predicted_mask(target_mask, width, height):
    mask = _object(target_mask, 'target_mask')
    required = {'encoding', 'width', 'height', 'data_base64', 'sha256'}
    if set(mask) != required:
        raise EnvironmentCloudError('target_mask fields are invalid')
    if mask['encoding'] != 'bitpack_msb_row_major':
        raise EnvironmentCloudError('target_mask encoding is unsupported')
    if mask['width'] != width or mask['height'] != height:
        raise EnvironmentCloudError('target_mask dimensions do not match depth')
    byte_count = (width * height + 7) // 8
    packed = _decode_base64(mask['data_base64'], 'target_mask.data_base64', byte_count)
    digest = _sha256(mask['sha256'], 'target_mask.sha256')
    if hashlib.sha256(packed).hexdigest() != digest:
        raise EnvironmentCloudError('target_mask SHA-256 mismatch')
    unused_tail_bits = len(packed) * 8 - width * height
    if unused_tail_bits and packed[-1] & ((1 << unused_tail_bits) - 1):
        raise EnvironmentCloudError('target_mask trailing padding bits must be zero')
    decoded = bytearray(width * height)
    bit_count = 0
    for index in range(width * height):
        if packed[index // 8] & (1 << (7 - index % 8)):
            decoded[index] = 1
            bit_count += 1
    return decoded, bit_count, digest


def _dilate_mask(mask, width, height, padding):
    if padding == 0:
        return mask
    result = bytearray(len(mask))
    for index, selected in enumerate(mask):
        if not selected:
            continue
        row, column = divmod(index, width)
        min_row = max(0, row - padding)
        max_row = min(height - 1, row + padding)
        min_column = max(0, column - padding)
        max_column = min(width - 1, column + padding)
        for output_row in range(min_row, max_row + 1):
            start = output_row * width + min_column
            result[start:start + max_column - min_column + 1] = b'\x01' * (
                max_column - min_column + 1
            )
    return result


def _transform_point(matrix, x_value, y_value, z_value):
    return (
        matrix[0] * x_value + matrix[1] * y_value + matrix[2] * z_value + matrix[3],
        matrix[4] * x_value + matrix[5] * y_value + matrix[6] * z_value + matrix[7],
        matrix[8] * x_value + matrix[9] * y_value + matrix[10] * z_value + matrix[11],
    )


def build_environment_observation(
    frame,
    base_from_optical,
    target_mask,
    *,
    base_frame_id='base_link',
    voxel_size_m=0.01,
    min_depth_m=0.05,
    max_depth_m=3.0,
    target_padding_px=2,
):
    '''Deproject depth and remove only VLG-predicted target pixels.

    Voxel selection is done in ``base_link`` so the digest is stable in the
    planning frame.  The retained representative points remain in camera
    optical coordinates; publishing them with the captured transform lets
    MoveIt use the real sensor origin for ray clearing and robot self-filtering.
    '''
    frame = _object(frame, 'frame')
    camera = _object(frame.get('camera'), 'frame.camera')
    depth = _object(frame.get('depth'), 'frame.depth')
    width = camera.get('width')
    height = camera.get('height')
    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int):
        raise EnvironmentCloudError('camera width/height must be integers')
    if width <= 0 or height <= 0:
        raise EnvironmentCloudError('camera width/height must be positive')
    intrinsics = _object(camera.get('intrinsics'), 'frame.camera.intrinsics')
    fx = _finite(intrinsics.get('fx'), 'frame.camera.intrinsics.fx')
    fy = _finite(intrinsics.get('fy'), 'frame.camera.intrinsics.fy')
    cx = _finite(intrinsics.get('cx'), 'frame.camera.intrinsics.cx')
    cy = _finite(intrinsics.get('cy'), 'frame.camera.intrinsics.cy')
    if fx <= 0 or fy <= 0:
        raise EnvironmentCloudError('camera focal lengths must be positive')
    if depth.get('encoding') != 'uint16_le' or depth.get('quantity') != 'optical_z':
        raise EnvironmentCloudError('depth must be uint16_le optical_z')
    depth_scale = _finite(depth.get('depth_scale'), 'frame.depth.depth_scale')
    if depth_scale <= 0:
        raise EnvironmentCloudError('depth_scale must be positive')
    depth_digest = _sha256(depth.get('sha256'), 'frame.depth.sha256')
    depth_bytes = _decode_base64(
        depth.get('data_base64'), 'frame.depth.data_base64', width * height * 2
    )
    if hashlib.sha256(depth_bytes).hexdigest() != depth_digest:
        raise EnvironmentCloudError('depth SHA-256 mismatch')

    voxel_size = _finite(voxel_size_m, 'voxel_size_m')
    minimum = _finite(min_depth_m, 'min_depth_m')
    maximum = _finite(max_depth_m, 'max_depth_m')
    if voxel_size <= 0 or minimum <= 0 or maximum <= minimum:
        raise EnvironmentCloudError('depth and voxel limits are invalid')
    if isinstance(target_padding_px, bool) or not isinstance(target_padding_px, int):
        raise EnvironmentCloudError('target_padding_px must be an integer')
    if not 0 <= target_padding_px <= 32:
        raise EnvironmentCloudError('target_padding_px must be in [0,32]')
    matrix = _validated_transform(base_from_optical)
    predicted_mask, predicted_count, mask_digest = _decode_predicted_mask(
        target_mask, width, height
    )
    exclusion_mask = _dilate_mask(predicted_mask, width, height, target_padding_px)

    voxels = {}
    target_surface_voxels = {}
    valid_depth_count = 0
    invalid_depth_count = 0
    range_rejected_count = 0
    for index in range(width * height):
        raw_depth = depth_bytes[2 * index] | (depth_bytes[2 * index + 1] << 8)
        if raw_depth == 0:
            invalid_depth_count += 1
            continue
        optical_z = raw_depth / depth_scale
        if optical_z < minimum or optical_z > maximum:
            range_rejected_count += 1
            continue
        valid_depth_count += 1
        row, column = divmod(index, width)
        optical_x = (column - cx) * optical_z / fx
        optical_y = (row - cy) * optical_z / fy
        base_point = _transform_point(matrix, optical_x, optical_y, optical_z)
        if not all(math.isfinite(value) for value in base_point):
            raise EnvironmentCloudError('deprojection produced a non-finite point')
        if predicted_mask[index]:
            target_voxel = tuple(
                int(math.floor(value / voxel_size)) for value in base_point
            )
            # The same deterministic row-major representative rule used by
            # the environment cloud also applies to target surface samples.
            if target_voxel not in target_surface_voxels:
                target_surface_voxels[target_voxel] = base_point
        if exclusion_mask[index]:
            continue
        voxel = tuple(int(math.floor(value / voxel_size)) for value in base_point)
        # Row-major input plus set-if-absent makes the representative deterministic.
        if voxel not in voxels:
            voxels[voxel] = (optical_x, optical_y, optical_z)

    points = tuple(voxels[key] for key in sorted(voxels))
    cloud_bytes = b''.join(struct.pack('<fff', *point) for point in points)
    cloud_digest = hashlib.sha256(cloud_bytes).hexdigest()
    target_surface_points = tuple(
        target_surface_voxels[key] for key in sorted(target_surface_voxels)
    )
    target_surface_bytes = b''.join(
        struct.pack('<fff', *point) for point in target_surface_points
    )
    target_surface_digest = hashlib.sha256(target_surface_bytes).hexdigest()
    identity_payload = {
        'schema_version': 1,
        'frame_id': frame.get('frame_id'),
        'scene_revision': frame.get('scene_revision'),
        'depth_sha256': depth_digest,
        'target_mask_sha256': mask_digest,
        'base_frame_id': base_frame_id,
        'optical_frame_id': camera.get('optical_frame_id'),
        'base_from_optical': list(matrix),
        'voxel_size_m': voxel_size,
        'min_depth_m': minimum,
        'max_depth_m': maximum,
        'target_padding_px': target_padding_px,
        'cloud_sha256': cloud_digest,
        'target_surface_sha256': target_surface_digest,
    }
    environment_id = hashlib.sha256(
        json.dumps(
            identity_payload,
            sort_keys=True,
            separators=(',', ':'),
            ensure_ascii=True,
            allow_nan=False,
        ).encode('ascii')
    ).hexdigest()
    return EnvironmentObservation(
        environment_id=environment_id,
        source_frame_id=str(frame.get('frame_id', '')),
        source_scene_revision=int(frame.get('scene_revision', -1)),
        source_depth_sha256=depth_digest,
        target_mask_sha256=mask_digest,
        optical_frame_id=str(camera.get('optical_frame_id', '')),
        base_frame_id=str(base_frame_id),
        base_from_optical=matrix,
        voxel_size_m=voxel_size,
        min_depth_m=minimum,
        max_depth_m=maximum,
        target_padding_px=target_padding_px,
        valid_depth_pixel_count=valid_depth_count,
        invalid_depth_pixel_count=invalid_depth_count,
        range_rejected_pixel_count=range_rejected_count,
        predicted_target_pixel_count=predicted_count,
        excluded_target_pixel_count=sum(exclusion_mask),
        occupied_voxel_count=len(points),
        cloud_sha256=cloud_digest,
        points_optical_xyz_m=points,
        target_surface_sha256=target_surface_digest,
        target_surface_points_base_xyz_m=target_surface_points,
    )
