'''Derive a guarded target-excluded planning cloud without simulator identity.

The only target cue accepted here is the RefTR mask surface reconstructed from
the exact RGB-D frame.  Surface samples seed a short, bounded set of camera-ray
tubes in Unity's anonymous full-collider grid.  Only occupied voxels connected
to those seeds inside the tubes may be removed.  Names, handles, Collider IDs,
Unity transforms and Ground Truth are neither inputs nor outputs.

This is deliberately an experimental Plan-only exclusion.  A single visible
surface cannot prove the target's complete hidden geometry or distinguish a
support surface that occupies the same coarse voxel.  Consequently
``full_object_exclusion_coverage_ok`` and every execution gate stay false.
'''

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

from .environment_cloud import EnvironmentObservation
from .scene_occupancy import (
    MIN_XYZ_M,
    PACKED_BYTES,
    RESOLUTION_M,
    SIZE_XYZ,
    TOTAL_VOXELS,
    SceneOccupancySnapshot,
)


PROFILE_ID = 'predicted_mask_ray_tube_component_20mm_v1'
FRONT_MARGIN_M = 0.02
MINIMUM_BACKFILL_M = 0.06
BACKFILL_VISIBLE_EXTENT_SCALE = 1.5
MAXIMUM_BACKFILL_M = 0.20
TUBE_RADIUS_VOXELS = 1
SEED_SEARCH_RADIUS_VOXELS = 1
MINIMUM_TARGET_SURFACE_POINTS = 8
MINIMUM_SEED_VOXELS = 3
MINIMUM_EXCLUDED_VOXELS = 3
MINIMUM_RETAINED_VOXELS = 20
MAXIMUM_VISIBLE_TARGET_EXTENT_M = 0.35
MAXIMUM_EXCLUDED_VOXELS = 5000
MAXIMUM_EXCLUDED_FRACTION = 0.10
MINIMUM_IN_GRID_SURFACE_FRACTION = 0.95
SUPPORT_GUARD = 'do_not_remove_below_lowest_predicted_surface_voxel_center'
SOURCE = 'reftr_mask_rgbd_seeded_anonymous_collider_grid'

_IDENTITY = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


class PredictedTargetExclusionError(ValueError):
    '''The predicted target cannot be conservatively isolated for Plan-only.'''


@dataclass(frozen=True)
class PredictedTargetExclusion:
    exclusion_id: str
    profile_id: str
    source_occupancy_snapshot_id: str
    source_occupancy_sha256: str
    source_frame_id: str
    source_scene_revision: int
    target_mask_sha256: str
    target_surface_sha256: str
    visible_target_extent_xyz_m: Tuple[float, float, float]
    ray_backfill_m: float
    in_grid_target_surface_point_count: int
    seed_voxel_count: int
    excluded_voxel_count: int
    retained_voxel_count: int
    excluded_fraction: float
    excluded_data_sha256: str
    retained_data_sha256: str
    retained_cloud_sha256: str
    receipt_sha256: str
    retained_packed_data: bytes
    retained_points_base_xyz_m: Tuple[Tuple[float, float, float], ...]
    support_guard: str = SUPPORT_GUARD
    predicted_target_exclusion_verified: bool = True
    full_object_exclusion_coverage_ok: bool = False
    execution_target_exclusion_ok: bool = False

    def as_planning_observation(
        self, source: EnvironmentObservation
    ) -> EnvironmentObservation:
        '''Return the retained fixed-grid centers as a base_link point cloud.'''

        if source.source_frame_id != self.source_frame_id:
            raise PredictedTargetExclusionError('source frame changed after exclusion')
        if source.target_mask_sha256 != self.target_mask_sha256:
            raise PredictedTargetExclusionError('target mask changed after exclusion')
        return EnvironmentObservation(
            # EnvironmentReceipt requires a full lowercase SHA-256. The
            # human-readable ``tex-...`` identifier remains the exclusion ID,
            # while its canonical receipt digest identifies the derived
            # planning geometry.
            environment_id=self.receipt_sha256,
            source_frame_id=source.source_frame_id,
            source_scene_revision=source.source_scene_revision,
            source_depth_sha256=source.source_depth_sha256,
            target_mask_sha256=source.target_mask_sha256,
            # Retained voxel centers are already expressed in base_link.
            # Publishing them directly in that frame avoids introducing an
            # unnecessary identity TF whose exact timestamp can delay the
            # MoveIt message filter.
            optical_frame_id='base_link',
            base_frame_id='base_link',
            base_from_optical=_IDENTITY,
            voxel_size_m=RESOLUTION_M,
            min_depth_m=source.min_depth_m,
            max_depth_m=source.max_depth_m,
            target_padding_px=source.target_padding_px,
            valid_depth_pixel_count=source.valid_depth_pixel_count,
            invalid_depth_pixel_count=source.invalid_depth_pixel_count,
            range_rejected_pixel_count=source.range_rejected_pixel_count,
            predicted_target_pixel_count=source.predicted_target_pixel_count,
            excluded_target_pixel_count=source.excluded_target_pixel_count,
            occupied_voxel_count=self.retained_voxel_count,
            cloud_sha256=self.retained_cloud_sha256,
            points_optical_xyz_m=self.retained_points_base_xyz_m,
            target_surface_sha256=source.target_surface_sha256,
            target_surface_points_base_xyz_m=(
                source.target_surface_points_base_xyz_m
            ),
            semantic_labels_present=False,
            object_partitioning='none',
            robot_geometry_excluded=True,
        )


def _finite_point(point: Sequence[float]) -> Tuple[float, float, float]:
    if not isinstance(point, (list, tuple)) or len(point) != 3:
        raise PredictedTargetExclusionError('target surface point must contain xyz')
    result = tuple(float(value) for value in point)
    if not all(math.isfinite(value) for value in result):
        raise PredictedTargetExclusionError('target surface point is not finite')
    return result


def _grid_index(point: Sequence[float]):
    indices = tuple(
        int(math.floor((float(value) - MIN_XYZ_M[axis]) / RESOLUTION_M))
        for axis, value in enumerate(point)
    )
    if any(index < 0 or index >= SIZE_XYZ[axis] for axis, index in enumerate(indices)):
        return None
    return indices


def _linear(index: Sequence[int]) -> int:
    x, y, z = index
    return x + SIZE_XYZ[0] * (y + SIZE_XYZ[1] * z)


def _index(linear: int) -> Tuple[int, int, int]:
    z, xy = divmod(linear, SIZE_XYZ[0] * SIZE_XYZ[1])
    y, x = divmod(xy, SIZE_XYZ[0])
    return x, y, z


def _occupied_linear_indices(packed: bytes) -> set[int]:
    if not isinstance(packed, bytes) or len(packed) != PACKED_BYTES:
        raise PredictedTargetExclusionError('source occupancy packed data is invalid')
    occupied = set()
    for byte_index, value in enumerate(packed):
        if not value:
            continue
        for bit in range(8):
            if value & (1 << (7 - bit)):
                linear = byte_index * 8 + bit
                if linear < TOTAL_VOXELS:
                    occupied.add(linear)
    return occupied


def _nearest_occupied_seed(
    center: Sequence[int], occupied: set[int], permitted: set[int]
):
    candidates = []
    cx, cy, cz = center
    radius = SEED_SEARCH_RADIUS_VOXELS
    for dz in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                x, y, z = cx + dx, cy + dy, cz + dz
                if not (0 <= x < SIZE_XYZ[0] and 0 <= y < SIZE_XYZ[1] and 0 <= z < SIZE_XYZ[2]):
                    continue
                linear = _linear((x, y, z))
                if linear in occupied and linear in permitted:
                    candidates.append((dx * dx + dy * dy + dz * dz, linear))
    return min(candidates)[1] if candidates else None


def _neighbors(linear: int) -> Iterable[int]:
    x, y, z = _index(linear)
    if x > 0:
        yield linear - 1
    if x + 1 < SIZE_XYZ[0]:
        yield linear + 1
    if y > 0:
        yield linear - SIZE_XYZ[0]
    if y + 1 < SIZE_XYZ[1]:
        yield linear + SIZE_XYZ[0]
    plane = SIZE_XYZ[0] * SIZE_XYZ[1]
    if z > 0:
        yield linear - plane
    if z + 1 < SIZE_XYZ[2]:
        yield linear + plane


def _packed_from_indices(indices: Iterable[int]) -> bytes:
    packed = bytearray(PACKED_BYTES)
    for linear in indices:
        packed[linear >> 3] |= 1 << (7 - (linear & 7))
    return bytes(packed)


def _voxel_center(linear: int) -> Tuple[float, float, float]:
    x, y, z = _index(linear)
    return (
        MIN_XYZ_M[0] + (x + 0.5) * RESOLUTION_M,
        MIN_XYZ_M[1] + (y + 0.5) * RESOLUTION_M,
        MIN_XYZ_M[2] + (z + 0.5) * RESOLUTION_M,
    )


def derive_predicted_target_exclusion(
    snapshot: SceneOccupancySnapshot,
    observation: EnvironmentObservation,
) -> PredictedTargetExclusion:
    '''Build one deterministic, bounded, target-excluded Plan-only grid.'''

    if snapshot.frame_id != observation.source_frame_id:
        raise PredictedTargetExclusionError('occupancy and target surface frame mismatch')
    if snapshot.total_voxel_count != TOTAL_VOXELS:
        raise PredictedTargetExclusionError('occupancy profile voxel count mismatch')
    if snapshot.full_scene_occupancy_coverage_ok or snapshot.execution_scene_coverage_ok:
        raise PredictedTargetExclusionError('source occupancy overclaims execution coverage')
    points = tuple(
        _finite_point(point)
        for point in observation.target_surface_points_base_xyz_m
    )
    if len(points) < MINIMUM_TARGET_SURFACE_POINTS:
        raise PredictedTargetExclusionError(
            f'predicted target has only {len(points)} surface points; '
            f'at least {MINIMUM_TARGET_SURFACE_POINTS} are required'
        )
    surface_bytes = b''.join(struct.pack('<fff', *point) for point in points)
    if hashlib.sha256(surface_bytes).hexdigest() != observation.target_surface_sha256:
        raise PredictedTargetExclusionError('predicted target surface SHA-256 mismatch')

    minima = tuple(min(point[axis] for point in points) for axis in range(3))
    maxima = tuple(max(point[axis] for point in points) for axis in range(3))
    extents = tuple(maxima[axis] - minima[axis] for axis in range(3))
    if any(extent > MAXIMUM_VISIBLE_TARGET_EXTENT_M for extent in extents):
        raise PredictedTargetExclusionError(
            f'predicted target extent {extents} exceeds '
            f'{MAXIMUM_VISIBLE_TARGET_EXTENT_M:.3f} m'
        )
    visible_extent = max(extents)
    backfill = min(
        MAXIMUM_BACKFILL_M,
        max(MINIMUM_BACKFILL_M, visible_extent * BACKFILL_VISIBLE_EXTENT_SCALE),
    )

    indexed_points = [(point, _grid_index(point)) for point in points]
    in_grid = [(point, index) for point, index in indexed_points if index is not None]
    if len(in_grid) / len(points) < MINIMUM_IN_GRID_SURFACE_FRACTION:
        raise PredictedTargetExclusionError('too much predicted target surface is outside the grid')

    matrix = observation.base_from_optical
    if not isinstance(matrix, (list, tuple)) or len(matrix) != 16:
        raise PredictedTargetExclusionError('source camera transform is invalid')
    camera = (float(matrix[3]), float(matrix[7]), float(matrix[11]))
    support_floor_z = min(index[2] for _, index in in_grid)
    permitted = set()
    half_step = RESOLUTION_M * 0.5
    for point, _ in in_grid:
        ray = tuple(point[axis] - camera[axis] for axis in range(3))
        distance = math.sqrt(sum(value * value for value in ray))
        if distance <= 1.0e-9:
            raise PredictedTargetExclusionError('target surface coincides with camera origin')
        direction = tuple(value / distance for value in ray)
        steps = int(math.ceil((FRONT_MARGIN_M + backfill) / half_step))
        for step in range(steps + 1):
            offset = -FRONT_MARGIN_M + step * half_step
            if offset > backfill:
                offset = backfill
            sample = tuple(point[axis] + direction[axis] * offset for axis in range(3))
            center = _grid_index(sample)
            if center is None:
                continue
            cx, cy, cz = center
            for dz in range(-TUBE_RADIUS_VOXELS, TUBE_RADIUS_VOXELS + 1):
                for dy in range(-TUBE_RADIUS_VOXELS, TUBE_RADIUS_VOXELS + 1):
                    for dx in range(-TUBE_RADIUS_VOXELS, TUBE_RADIUS_VOXELS + 1):
                        x, y, z = cx + dx, cy + dy, cz + dz
                        if z < support_floor_z:
                            continue
                        if 0 <= x < SIZE_XYZ[0] and 0 <= y < SIZE_XYZ[1] and 0 <= z < SIZE_XYZ[2]:
                            permitted.add(_linear((x, y, z)))

    occupied = _occupied_linear_indices(snapshot.packed_data)
    if len(occupied) != snapshot.occupied_voxel_count:
        raise PredictedTargetExclusionError('source occupancy popcount mismatch')
    seeds = set()
    for _, index in in_grid:
        seed = _nearest_occupied_seed(index, occupied, permitted)
        if seed is not None:
            seeds.add(seed)
    if len(seeds) < MINIMUM_SEED_VOXELS:
        raise PredictedTargetExclusionError(
            f'only {len(seeds)} occupied target seeds were found; '
            f'at least {MINIMUM_SEED_VOXELS} are required'
        )

    excluded = set(seeds)
    queue = deque(sorted(seeds))
    while queue:
        current = queue.popleft()
        for neighbor in _neighbors(current):
            if neighbor in excluded or neighbor not in occupied or neighbor not in permitted:
                continue
            excluded.add(neighbor)
            queue.append(neighbor)
    excluded_count = len(excluded)
    if excluded_count < MINIMUM_EXCLUDED_VOXELS:
        raise PredictedTargetExclusionError('target exclusion removed too few voxels')
    if excluded_count > MAXIMUM_EXCLUDED_VOXELS:
        raise PredictedTargetExclusionError('target exclusion exceeds absolute voxel limit')
    fraction = excluded_count / len(occupied)
    if fraction > MAXIMUM_EXCLUDED_FRACTION:
        raise PredictedTargetExclusionError(
            f'target exclusion fraction {fraction:.6f} exceeds '
            f'{MAXIMUM_EXCLUDED_FRACTION:.6f}'
        )
    retained = occupied - excluded
    if len(retained) < MINIMUM_RETAINED_VOXELS:
        raise PredictedTargetExclusionError('target exclusion leaves too few scene voxels')

    excluded_packed = _packed_from_indices(excluded)
    retained_packed = _packed_from_indices(retained)
    excluded_sha = hashlib.sha256(excluded_packed).hexdigest()
    retained_sha = hashlib.sha256(retained_packed).hexdigest()
    retained_points = tuple(_voxel_center(linear) for linear in sorted(retained))
    cloud_bytes = b''.join(struct.pack('<fff', *point) for point in retained_points)
    cloud_sha = hashlib.sha256(cloud_bytes).hexdigest()
    identity = {
        'schema_version': 1,
        'profile_id': PROFILE_ID,
        'source_occupancy_snapshot_id': snapshot.snapshot_id,
        'source_occupancy_sha256': snapshot.data_sha256,
        'source_frame_id': observation.source_frame_id,
        'source_scene_revision': observation.source_scene_revision,
        'target_mask_sha256': observation.target_mask_sha256,
        'target_surface_sha256': observation.target_surface_sha256,
        'visible_target_extent_xyz_m': list(extents),
        'ray_backfill_m': backfill,
        'seed_voxel_count': len(seeds),
        'excluded_voxel_count': excluded_count,
        'retained_voxel_count': len(retained),
        'excluded_data_sha256': excluded_sha,
        'retained_data_sha256': retained_sha,
        'retained_cloud_sha256': cloud_sha,
        'support_guard': SUPPORT_GUARD,
        'source': SOURCE,
        'full_object_exclusion_coverage_ok': False,
        'execution_target_exclusion_ok': False,
    }
    canonical = json.dumps(
        identity,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=True,
        allow_nan=False,
    ).encode('ascii')
    receipt = hashlib.sha256(b'predicted-target-exclusion-receipt-v1\0' + canonical).hexdigest()
    exclusion_id = 'tex-' + hashlib.sha256(
        b'predicted-target-exclusion-id-v1\0' + canonical
    ).hexdigest()[:24]
    return PredictedTargetExclusion(
        exclusion_id=exclusion_id,
        profile_id=PROFILE_ID,
        source_occupancy_snapshot_id=snapshot.snapshot_id,
        source_occupancy_sha256=snapshot.data_sha256,
        source_frame_id=observation.source_frame_id,
        source_scene_revision=observation.source_scene_revision,
        target_mask_sha256=observation.target_mask_sha256,
        target_surface_sha256=observation.target_surface_sha256,
        visible_target_extent_xyz_m=extents,
        ray_backfill_m=backfill,
        in_grid_target_surface_point_count=len(in_grid),
        seed_voxel_count=len(seeds),
        excluded_voxel_count=excluded_count,
        retained_voxel_count=len(retained),
        excluded_fraction=fraction,
        excluded_data_sha256=excluded_sha,
        retained_data_sha256=retained_sha,
        retained_cloud_sha256=cloud_sha,
        receipt_sha256=receipt,
        retained_packed_data=retained_packed,
        retained_points_base_xyz_m=retained_points,
    )
