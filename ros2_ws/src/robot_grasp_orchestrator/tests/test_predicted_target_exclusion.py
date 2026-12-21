import base64
import hashlib
import struct
import unittest
from dataclasses import replace

from robot_grasp_orchestrator.environment_cloud import build_environment_observation
from robot_grasp_orchestrator.predicted_target_exclusion import (
    PredictedTargetExclusionError,
    derive_predicted_target_exclusion,
)
from robot_grasp_orchestrator.scene_occupancy import (
    MIN_XYZ_M,
    PACKED_BYTES,
    RESOLUTION_M,
    SIZE_XYZ,
    TOTAL_VOXELS,
    SceneOccupancySnapshot,
)


IDENTITY = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def _linear(x, y, z):
    return x + SIZE_XYZ[0] * (y + SIZE_XYZ[1] * z)


def _packed(indices):
    value = bytearray(PACKED_BYTES)
    for linear in indices:
        value[linear >> 3] |= 1 << (7 - (linear & 7))
    return bytes(value)


def _mask(width, height, indices):
    raw = _packed_mask = bytearray((width * height + 7) // 8)
    for index in indices:
        _packed_mask[index >> 3] |= 1 << (7 - (index & 7))
    encoded = bytes(raw)
    return {
        'encoding': 'bitpack_msb_row_major',
        'width': width,
        'height': height,
        'data_base64': base64.b64encode(encoded).decode('ascii'),
        'sha256': hashlib.sha256(encoded).hexdigest(),
    }


def _observation():
    width = height = 8
    depth_raw = b''.join(struct.pack('<H', 1000) for _ in range(width * height))
    frame = {
        'frame_id': 'rgbd-target-test',
        'scene_revision': 9,
        'camera': {
            'width': width,
            'height': height,
            'optical_frame_id': 'test_camera_optical',
            'intrinsics': {'fx': 100.0, 'fy': 100.0, 'cx': 3.5, 'cy': 3.5},
        },
        'depth': {
            'encoding': 'uint16_le',
            'quantity': 'optical_z',
            'depth_scale': 1000.0,
            'data_base64': base64.b64encode(depth_raw).decode('ascii'),
            'sha256': hashlib.sha256(depth_raw).hexdigest(),
        },
    }
    target = tuple(row * width + column for row in range(2, 6) for column in range(2, 6))
    return build_environment_observation(
        frame,
        IDENTITY,
        _mask(width, height, target),
        voxel_size_m=0.005,
        target_padding_px=0,
    )


def _grid_index(point):
    return tuple(
        int((point[axis] - MIN_XYZ_M[axis]) // RESOLUTION_M)
        for axis in range(3)
    )


def _snapshot(observation, *, retain_large_environment=True):
    occupied = set()
    # A small solid target behind every visible RefTR surface sample.
    for point in observation.target_surface_points_base_xyz_m:
        x, y, z = _grid_index(point)
        for dz in range(4):
            occupied.add(_linear(x, y, z + dz))
        # The support voxel is below the lowest visible target surface. The
        # v1.11 support guard must never remove it.
        occupied.add(_linear(x, y, z - 1))
    side = 10 if retain_large_environment else 3
    for z in range(5, 5 + side):
        for y in range(5, 5 + side):
            for x in range(5, 5 + side):
                occupied.add(_linear(x, y, z))
    packed = _packed(occupied)
    digest = hashlib.sha256(packed).hexdigest()
    return SceneOccupancySnapshot(
        snapshot_id='occ-synthetic-target',
        lease_id='1' * 32,
        frame_id=observation.source_frame_id,
        scene_revision=observation.source_scene_revision,
        receipt_sha256='2' * 64,
        data_sha256=digest,
        occupied_voxel_count=len(occupied),
        total_voxel_count=TOTAL_VOXELS,
        tracked_collision_geometry_count=3,
        profile_id='base_workspace_20mm_v2',
        packed_data=packed,
        declared_volume_complete=True,
        full_scene_occupancy_coverage_ok=False,
        execution_scene_coverage_ok=False,
    )


class PredictedTargetExclusionTests(unittest.TestCase):
    def test_derives_deterministic_guarded_target_exclusion(self):
        observation = _observation()
        snapshot = _snapshot(observation)
        first = derive_predicted_target_exclusion(snapshot, observation)
        second = derive_predicted_target_exclusion(snapshot, observation)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first.seed_voxel_count, 3)
        self.assertGreater(first.excluded_voxel_count, 0)
        self.assertEqual(
            first.excluded_voxel_count + first.retained_voxel_count,
            snapshot.occupied_voxel_count,
        )
        self.assertFalse(first.full_object_exclusion_coverage_ok)
        self.assertFalse(first.execution_target_exclusion_ok)
        planning = first.as_planning_observation(observation)
        self.assertEqual(planning.environment_id, first.receipt_sha256)
        self.assertNotEqual(planning.environment_id, first.exclusion_id)
        self.assertEqual(planning.base_frame_id, 'base_link')
        self.assertEqual(planning.optical_frame_id, 'base_link')
        self.assertEqual(planning.base_from_optical, (
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ))
        self.assertTrue(planning.robot_geometry_excluded)
        self.assertEqual(planning.occupied_voxel_count, first.retained_voxel_count)
        self.assertEqual(planning.cloud_sha256, first.retained_cloud_sha256)

    def test_support_voxels_below_visible_surface_are_retained(self):
        observation = _observation()
        snapshot = _snapshot(observation)
        result = derive_predicted_target_exclusion(snapshot, observation)
        for point in observation.target_surface_points_base_xyz_m:
            x, y, z = _grid_index(point)
            linear = _linear(x, y, z - 1)
            bit = 1 << (7 - (linear & 7))
            self.assertTrue(result.retained_packed_data[linear >> 3] & bit)

    def test_surface_hash_is_recomputed(self):
        observation = _observation()
        corrupted = replace(observation, target_surface_sha256='0' * 64)
        with self.assertRaisesRegex(PredictedTargetExclusionError, 'surface SHA-256'):
            derive_predicted_target_exclusion(_snapshot(observation), corrupted)

    def test_frame_substitution_is_rejected(self):
        observation = _observation()
        snapshot = replace(_snapshot(observation), frame_id='another-frame')
        with self.assertRaisesRegex(PredictedTargetExclusionError, 'frame mismatch'):
            derive_predicted_target_exclusion(snapshot, observation)

    def test_large_excluded_fraction_fails_closed(self):
        observation = _observation()
        snapshot = _snapshot(observation, retain_large_environment=False)
        with self.assertRaisesRegex(PredictedTargetExclusionError, 'fraction'):
            derive_predicted_target_exclusion(snapshot, observation)


if __name__ == '__main__':
    unittest.main()
