import base64
import hashlib
import struct
import unittest

from robot_grasp_orchestrator.environment_cloud import (
    EnvironmentCloudError,
    build_environment_observation,
    build_transport_batches,
)


def _mask(width, height, indices=()):
    packed = bytearray((width * height + 7) // 8)
    for index in indices:
        packed[index // 8] |= 1 << (7 - index % 8)
    raw = bytes(packed)
    return {
        'encoding': 'bitpack_msb_row_major',
        'width': width,
        'height': height,
        'data_base64': base64.b64encode(raw).decode('ascii'),
        'sha256': hashlib.sha256(raw).hexdigest(),
    }


def _frame(width=3, height=2, depth_values=(1000, 1000, 1000, 1000, 1000, 1000)):
    raw = b''.join(struct.pack('<H', value) for value in depth_values)
    return {
        'frame_id': 'rgbd-test-1',
        'scene_revision': 7,
        'camera': {
            'width': width,
            'height': height,
            'optical_frame_id': 'unity_capture_camera_optical',
            'intrinsics': {'fx': 100.0, 'fy': 100.0, 'cx': 1.0, 'cy': 0.5},
        },
        'depth': {
            'encoding': 'uint16_le',
            'quantity': 'optical_z',
            'depth_scale': 1000.0,
            'data_base64': base64.b64encode(raw).decode('ascii'),
            'sha256': hashlib.sha256(raw).hexdigest(),
        },
    }


IDENTITY = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


class EnvironmentCloudTests(unittest.TestCase):
    def test_large_transport_is_far_to_near_and_bounded(self):
        points = tuple((index / 1000.0, 0.0, 0.0) for index in range(2001))
        batches = build_transport_batches(points, 1000)
        self.assertEqual([len(batch) for batch in batches], [1000, 1000, 1])
        flattened = tuple(point for batch in batches for point in batch)
        radii = [sum(value * value for value in point) for point in flattened]
        self.assertTrue(all(a >= b for a, b in zip(radii, radii[1:])))
        self.assertEqual(batches, build_transport_batches(points, 1000))

    def test_small_transport_preserves_source_order(self):
        points = ((0.1, 0.0, 0.0), (0.9, 0.0, 0.0))
        self.assertEqual(build_transport_batches(points, 1000), (points,))

    def test_transport_rejects_invalid_limit_or_points(self):
        with self.assertRaisesRegex(EnvironmentCloudError, 'maximum_points'):
            build_transport_batches(((0.0, 0.0, 0.0),), 999)
        with self.assertRaisesRegex(EnvironmentCloudError, 'finite xyz'):
            build_transport_batches(((float('nan'), 0.0, 0.0),), 1000)

    def test_deprojects_in_top_left_row_major_order_and_removes_only_prediction(self):
        observation = build_environment_observation(
            _frame(), IDENTITY, _mask(3, 2, (1,)),
            voxel_size_m=0.001, target_padding_px=0,
        )
        self.assertEqual(observation.valid_depth_pixel_count, 6)
        self.assertEqual(observation.predicted_target_pixel_count, 1)
        self.assertEqual(observation.excluded_target_pixel_count, 1)
        self.assertEqual(observation.occupied_voxel_count, 5)
        self.assertNotIn((0.0, -0.005, 1.0), observation.points_optical_xyz_m)
        self.assertIn((-0.01, -0.005, 1.0), observation.points_optical_xyz_m)
        self.assertEqual(
            observation.target_surface_points_base_xyz_m,
            ((0.0, -0.005, 1.0),),
        )
        expected_surface = struct.pack('<fff', 0.0, -0.005, 1.0)
        self.assertEqual(
            observation.target_surface_sha256,
            hashlib.sha256(expected_surface).hexdigest(),
        )
        self.assertFalse(observation.semantic_labels_present)
        self.assertEqual(observation.object_partitioning, 'none')
        self.assertFalse(observation.robot_geometry_excluded)

    def test_padding_is_explicit_and_deterministic(self):
        frame = _frame(width=3, height=3, depth_values=(1000,) * 9)
        observation = build_environment_observation(
            frame, IDENTITY, _mask(3, 3, (4,)),
            voxel_size_m=0.001, target_padding_px=1,
        )
        self.assertEqual(observation.predicted_target_pixel_count, 1)
        self.assertEqual(observation.excluded_target_pixel_count, 9)
        self.assertEqual(observation.occupied_voxel_count, 0)

    def test_invalid_and_out_of_range_depth_are_counted(self):
        observation = build_environment_observation(
            _frame(depth_values=(0, 49, 50, 1000, 3000, 3001)),
            IDENTITY,
            _mask(3, 2),
            voxel_size_m=0.001,
            min_depth_m=0.05,
            max_depth_m=3.0,
            target_padding_px=0,
        )
        self.assertEqual(observation.invalid_depth_pixel_count, 1)
        self.assertEqual(observation.range_rejected_pixel_count, 2)
        self.assertEqual(observation.valid_depth_pixel_count, 3)

    def test_environment_id_binds_frame_revision_transform_mask_and_cloud(self):
        first = build_environment_observation(
            _frame(), IDENTITY, _mask(3, 2, (1,)), target_padding_px=0
        )
        second = build_environment_observation(
            _frame(), IDENTITY, _mask(3, 2, (1,)), target_padding_px=0
        )
        self.assertEqual(first.environment_id, second.environment_id)
        self.assertEqual(first.target_surface_sha256, second.target_surface_sha256)
        changed_frame = _frame()
        changed_frame['scene_revision'] = 8
        changed = build_environment_observation(
            changed_frame, IDENTITY, _mask(3, 2, (1,)), target_padding_px=0
        )
        self.assertNotEqual(first.environment_id, changed.environment_id)

    def test_depth_and_mask_hashes_are_verified_again(self):
        frame = _frame()
        frame['depth']['sha256'] = '0' * 64
        with self.assertRaisesRegex(EnvironmentCloudError, 'depth SHA-256'):
            build_environment_observation(frame, IDENTITY, _mask(3, 2))
        target = _mask(3, 2)
        target['sha256'] = '0' * 64
        with self.assertRaisesRegex(EnvironmentCloudError, 'target_mask SHA-256'):
            build_environment_observation(_frame(), IDENTITY, target)

    def test_nonzero_mask_padding_bits_are_rejected(self):
        raw = bytes((0x00, 0x01))
        target = {
            'encoding': 'bitpack_msb_row_major',
            'width': 3,
            'height': 3,
            'data_base64': base64.b64encode(raw).decode('ascii'),
            'sha256': hashlib.sha256(raw).hexdigest(),
        }
        frame = _frame(width=3, height=3, depth_values=(1000,) * 9)
        with self.assertRaisesRegex(EnvironmentCloudError, 'padding bits'):
            build_environment_observation(frame, IDENTITY, target)

    def test_mirrored_transform_is_rejected(self):
        mirrored = list(IDENTITY)
        mirrored[0] = -1.0
        with self.assertRaisesRegex(EnvironmentCloudError, 'determinant'):
            build_environment_observation(_frame(), mirrored, _mask(3, 2))


if __name__ == '__main__':
    unittest.main()
