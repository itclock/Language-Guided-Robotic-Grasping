import copy
import unittest

from robot_grasp_orchestrator.scene_lease import (
    CHANGE_TRACKING_SCOPE,
    LEASE_TTL_SEC,
    OCCUPANCY_SCOPE,
    lease_receipt_sha256,
    make_begin_request,
    make_validate_request,
    validate_begin_exchange,
    validate_lease_exchange,
)


FRAME = '1-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
LEASE = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'
RGB = '1' * 64
DEPTH = '2' * 64
FINGERPRINT = '3' * 64


def begin_pair():
    request = make_begin_request(
        frame_id=FRAME,
        scene_revision=7,
        rgb_sha256=RGB,
        depth_sha256=DEPTH,
    )
    receipt = lease_receipt_sha256(
        lease_id=LEASE,
        frame_id=FRAME,
        scene_revision=7,
        rgb_sha256=RGB,
        depth_sha256=DEPTH,
        scene_fingerprint_sha256=FINGERPRINT,
        tracked_collision_geometry_count=12,
    )
    response = {
        'schema_version': 1,
        'lease_id': LEASE,
        'frame_id': FRAME,
        'scene_revision': 7,
        'rgb_sha256': RGB,
        'depth_sha256': DEPTH,
        'issued_at_unity_sec': 10.0,
        'ttl_sec': LEASE_TTL_SEC,
        'scene_fingerprint_sha256': FINGERPRINT,
        'lease_receipt_sha256': receipt,
        'tracked_collision_geometry_count': 12,
        'change_tracking_scope': CHANGE_TRACKING_SCOPE,
        'occupancy_scope': OCCUPANCY_SCOPE,
        'scene_change_tracking_ok': True,
        'full_scene_occupancy_coverage_ok': False,
        'execution_scene_coverage_ok': False,
    }
    return request, response


def valid_response(lease):
    return {
        'schema_version': 1,
        'lease_id': lease.lease_id,
        'frame_id': lease.frame_id,
        'valid': True,
        'reason': 'valid',
        'current_scene_revision': lease.scene_revision,
        'lease_age_sec': 1.5,
        'remaining_ttl_sec': 43.5,
        'scene_fingerprint_sha256': lease.scene_fingerprint_sha256,
        'lease_receipt_sha256': lease.receipt_sha256,
        'tracked_collision_geometry_count': lease.tracked_collision_geometry_count,
        'scene_unchanged': True,
        'camera_unchanged': True,
        'base_unchanged': True,
        'collision_geometry_unchanged': True,
        'change_tracking_scope': lease.change_tracking_scope,
        'occupancy_scope': lease.occupancy_scope,
        'scene_change_tracking_ok': True,
        'full_scene_occupancy_coverage_ok': False,
        'execution_scene_coverage_ok': False,
    }


class SceneLeaseTests(unittest.TestCase):
    def test_fixed_profile_is_45_seconds(self):
        request, response = begin_pair()
        self.assertEqual(LEASE_TTL_SEC, 45.0)
        self.assertEqual(request['requested_ttl_sec'], 45.0)
        self.assertEqual(response['ttl_sec'], 45.0)

    def test_valid_begin_and_validation(self):
        request, response = begin_pair()
        lease = validate_begin_exchange(request, response)
        validate_request = make_validate_request(lease)
        validation = validate_lease_exchange(
            validate_request, valid_response(lease), lease
        )
        self.assertTrue(validation.valid)
        self.assertFalse(lease.full_scene_occupancy_coverage_ok)
        self.assertFalse(lease.execution_scene_coverage_ok)

    def test_begin_rejects_extra_field(self):
        request, response = begin_pair()
        response['object_name'] = 'Cube'
        with self.assertRaisesRegex(ValueError, 'fields mismatch'):
            validate_begin_exchange(request, response)

    def test_begin_rejects_frame_or_hash_substitution(self):
        request, response = begin_pair()
        response['depth_sha256'] = '4' * 64
        with self.assertRaisesRegex(ValueError, 'requested RGB-D frame'):
            validate_begin_exchange(request, response)

    def test_begin_rejects_forged_receipt(self):
        request, response = begin_pair()
        response['lease_receipt_sha256'] = '5' * 64
        with self.assertRaisesRegex(ValueError, 'receipt SHA-256'):
            validate_begin_exchange(request, response)

    def test_single_view_cannot_claim_execution_coverage(self):
        request, response = begin_pair()
        response['execution_scene_coverage_ok'] = True
        with self.assertRaisesRegex(ValueError, 'overclaims'):
            validate_begin_exchange(request, response)

    def test_validation_rejects_stored_lease_substitution(self):
        request, response = begin_pair()
        lease = validate_begin_exchange(request, response)
        validate_request = make_validate_request(lease)
        result = valid_response(lease)
        result['scene_fingerprint_sha256'] = '6' * 64
        with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
            validate_lease_exchange(validate_request, result, lease)

    def test_expired_is_normal_invalid_result(self):
        request, response = begin_pair()
        lease = validate_begin_exchange(request, response)
        validate_request = make_validate_request(lease)
        result = valid_response(lease)
        result.update({
            'valid': False,
            'reason': 'expired',
            'lease_age_sec': 46.0,
            'remaining_ttl_sec': 0.0,
            'scene_unchanged': False,
        })
        validation = validate_lease_exchange(validate_request, result, lease)
        self.assertFalse(validation.valid)
        self.assertEqual(validation.reason, 'expired')

    def test_valid_result_cannot_hide_changed_geometry(self):
        request, response = begin_pair()
        lease = validate_begin_exchange(request, response)
        validate_request = make_validate_request(lease)
        result = valid_response(lease)
        result['collision_geometry_unchanged'] = False
        with self.assertRaisesRegex(ValueError, 'reports changed geometry'):
            validate_lease_exchange(validate_request, result, lease)

    def test_invalid_result_cannot_claim_unchanged_scene(self):
        request, response = begin_pair()
        lease = validate_begin_exchange(request, response)
        validate_request = make_validate_request(lease)
        result = valid_response(lease)
        result.update({'valid': False, 'reason': 'camera_changed'})
        with self.assertRaisesRegex(ValueError, 'cannot report scene_unchanged'):
            validate_lease_exchange(validate_request, result, lease)

    def test_named_change_reason_must_flip_its_flag(self):
        request, response = begin_pair()
        lease = validate_begin_exchange(request, response)
        validate_request = make_validate_request(lease)
        result = valid_response(lease)
        result.update({
            'valid': False,
            'reason': 'collision_geometry_changed',
            'scene_unchanged': False,
        })
        with self.assertRaisesRegex(ValueError, 'contradicts'):
            validate_lease_exchange(validate_request, result, lease)

    def test_validate_request_must_be_exact(self):
        request, response = begin_pair()
        lease = validate_begin_exchange(request, response)
        validate_request = make_validate_request(lease)
        changed = copy.deepcopy(validate_request)
        changed['scene_revision'] += 1
        with self.assertRaisesRegex(ValueError, 'does not match stored lease'):
            validate_lease_exchange(changed, valid_response(lease), lease)


if __name__ == '__main__':
    unittest.main()
