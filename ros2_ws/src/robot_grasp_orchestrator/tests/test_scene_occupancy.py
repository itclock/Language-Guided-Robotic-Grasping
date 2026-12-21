import base64
import copy
import hashlib
import unittest
from types import SimpleNamespace

from robot_grasp_orchestrator.scene_occupancy import (
    COORDINATE_FRAME,
    COVERAGE_SCOPE,
    ENCODING,
    MAX_XYZ_M,
    MIN_XYZ_M,
    PACKED_BYTES,
    PROFILE_ID,
    RESOLUTION_M,
    SIZE_XYZ,
    SOURCE,
    TARGET_POLICY,
    TOTAL_VOXELS,
    make_capture_request,
    receipt_sha256,
    snapshot_id,
    validate_capture_exchange,
)


def lease_fixture():
    return SimpleNamespace(
        lease_id='b' * 32,
        frame_id='frame-1',
        scene_revision=7,
        receipt_sha256='c' * 64,
        scene_fingerprint_sha256='d' * 64,
        tracked_collision_geometry_count=3,
    )


def response_fixture(lease, occupied_indices=(0, TOTAL_VOXELS - 1)):
    packed = bytearray(PACKED_BYTES)
    for index in occupied_indices:
        packed[index >> 3] |= 1 << (7 - (index & 7))
    packed = bytes(packed)
    data_sha = hashlib.sha256(packed).hexdigest()
    identity = snapshot_id(lease.lease_id, data_sha)
    occupied = len(set(occupied_indices))
    receipt = receipt_sha256(
        identity,
        lease.lease_id,
        lease.receipt_sha256,
        lease.scene_fingerprint_sha256,
        lease.tracked_collision_geometry_count,
        occupied,
        data_sha,
    )
    return {
        'schema_version': 1,
        'occupancy_snapshot_id': identity,
        'lease_id': lease.lease_id,
        'frame_id': lease.frame_id,
        'scene_revision': lease.scene_revision,
        'lease_receipt_sha256': lease.receipt_sha256,
        'scene_fingerprint_sha256': lease.scene_fingerprint_sha256,
        'tracked_collision_geometry_count': lease.tracked_collision_geometry_count,
        'profile_id': PROFILE_ID,
        'coordinate_frame': COORDINATE_FRAME,
        'encoding': ENCODING,
        'resolution_m': RESOLUTION_M,
        'minimum_xyz_m': list(MIN_XYZ_M),
        'maximum_xyz_m': list(MAX_XYZ_M),
        'size_xyz': list(SIZE_XYZ),
        'total_voxel_count': TOTAL_VOXELS,
        'occupied_voxel_count': occupied,
        'occupancy_data_base64': base64.b64encode(packed).decode('ascii'),
        'occupancy_sha256': data_sha,
        'occupancy_receipt_sha256': receipt,
        'source': SOURCE,
        'coverage_scope': COVERAGE_SCOPE,
        'target_policy': TARGET_POLICY,
        'conservative_rasterization': True,
        'all_tracked_colliders_rasterized': True,
        'excluded_collision_geometry_count': 0,
        'rasterized_collision_geometry_count': (
            lease.tracked_collision_geometry_count
        ),
        'association_id': '',
        'association_receipt_sha256': '',
        'declared_volume_complete': True,
        'full_scene_occupancy_coverage_ok': False,
        'execution_scene_coverage_ok': False,
    }


class SceneOccupancyTests(unittest.TestCase):
    def test_valid_grid_and_bit_order(self):
        lease = lease_fixture()
        request = make_capture_request(lease)
        snapshot = validate_capture_exchange(request, response_fixture(lease), lease)
        self.assertTrue(snapshot.is_occupied(0, 0, 0))
        self.assertTrue(
            snapshot.is_occupied(
                SIZE_XYZ[0] - 1, SIZE_XYZ[1] - 1, SIZE_XYZ[2] - 1
            )
        )
        self.assertFalse(snapshot.is_occupied(1, 0, 0))
        self.assertFalse(snapshot.full_scene_occupancy_coverage_ok)

    def test_accepts_unity_float32_profile_serialization(self):
        lease = lease_fixture()
        request = make_capture_request(lease)
        response = response_fixture(lease)
        response['resolution_m'] = 0.019999999552965164
        response['minimum_xyz_m'][2] = -0.800000011920929
        snapshot = validate_capture_exchange(request, response, lease)
        self.assertEqual(snapshot.total_voxel_count, TOTAL_VOXELS)

    def test_request_must_match_stored_lease(self):
        lease = lease_fixture()
        request = make_capture_request(lease)
        request['scene_revision'] += 1
        with self.assertRaisesRegex(ValueError, 'stored lease'):
            validate_capture_exchange(request, response_fixture(lease), lease)

    def test_response_rejects_extra_fields(self):
        lease = lease_fixture()
        response = response_fixture(lease)
        response['object_name'] = 'must-not-leak'
        with self.assertRaisesRegex(ValueError, 'fields mismatch'):
            validate_capture_exchange(make_capture_request(lease), response, lease)

    def test_response_rejects_lease_substitution(self):
        lease = lease_fixture()
        response = response_fixture(lease)
        response['scene_fingerprint_sha256'] = 'e' * 64
        with self.assertRaisesRegex(ValueError, 'scene_fingerprint_sha256 mismatch'):
            validate_capture_exchange(make_capture_request(lease), response, lease)

    def test_boolean_cannot_substitute_integer_binding(self):
        lease = lease_fixture()
        response = response_fixture(lease)
        response['scene_revision'] = True
        with self.assertRaisesRegex(ValueError, 'must be an integer'):
            validate_capture_exchange(make_capture_request(lease), response, lease)

    def test_profile_geometry_is_frozen(self):
        lease = lease_fixture()
        response = response_fixture(lease)
        response['minimum_xyz_m'][0] = -0.99
        with self.assertRaisesRegex(ValueError, 'does not match profile'):
            validate_capture_exchange(make_capture_request(lease), response, lease)

    def test_payload_digest_and_occupied_count_are_recomputed(self):
        lease = lease_fixture()
        request = make_capture_request(lease)
        response = response_fixture(lease)
        response['occupied_voxel_count'] = 3
        with self.assertRaisesRegex(ValueError, 'occupied count mismatch'):
            validate_capture_exchange(request, response, lease)
        response = response_fixture(lease)
        response['occupancy_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'data SHA-256 mismatch'):
            validate_capture_exchange(request, response, lease)

    def test_strict_base64_and_length(self):
        lease = lease_fixture()
        request = make_capture_request(lease)
        response = response_fixture(lease)
        response['occupancy_data_base64'] = '***'
        with self.assertRaisesRegex(ValueError, 'strict Base64'):
            validate_capture_exchange(request, response, lease)
        response = response_fixture(lease)
        response['occupancy_data_base64'] = base64.b64encode(b'one-byte').decode('ascii')
        with self.assertRaisesRegex(ValueError, 'byte length'):
            validate_capture_exchange(request, response, lease)

    def test_completeness_proof_cannot_be_removed(self):
        lease = lease_fixture()
        request = make_capture_request(lease)
        for field in (
            'conservative_rasterization',
            'all_tracked_colliders_rasterized',
            'declared_volume_complete',
        ):
            response = response_fixture(lease)
            response[field] = False
            with self.assertRaisesRegex(ValueError, 'declared grid volume'):
                validate_capture_exchange(request, response, lease)

    def test_snapshot_cannot_overclaim_execution_coverage(self):
        lease = lease_fixture()
        request = make_capture_request(lease)
        for field in (
            'full_scene_occupancy_coverage_ok',
            'execution_scene_coverage_ok',
        ):
            response = response_fixture(lease)
            response[field] = True
            with self.assertRaisesRegex(ValueError, 'overclaims'):
                validate_capture_exchange(request, response, lease)

    def test_original_snapshot_rejects_execution_association_bindings(self):
        lease = lease_fixture()
        request = make_capture_request(lease)
        mutations = (
            ('excluded_collision_geometry_count', 1),
            ('rasterized_collision_geometry_count', 2),
            ('association_id', 'assoc-' + 'a' * 32),
            ('association_receipt_sha256', 'e' * 64),
        )
        for field, replacement in mutations:
            with self.subTest(field=field):
                response = response_fixture(lease)
                response[field] = replacement
                with self.assertRaisesRegex(
                    ValueError, 'target-exclusion bindings'
                ):
                    validate_capture_exchange(request, response, lease)

    def test_snapshot_id_and_receipt_are_recomputed(self):
        lease = lease_fixture()
        request = make_capture_request(lease)
        response = response_fixture(lease)
        response['occupancy_snapshot_id'] = 'occ-' + '0' * 24
        with self.assertRaisesRegex(ValueError, 'snapshot ID'):
            validate_capture_exchange(request, response, lease)
        response = response_fixture(lease)
        response['occupancy_receipt_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'receipt SHA-256'):
            validate_capture_exchange(request, response, lease)


if __name__ == '__main__':
    unittest.main()
