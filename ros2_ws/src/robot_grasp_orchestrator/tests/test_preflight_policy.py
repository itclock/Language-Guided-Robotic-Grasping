import unittest

from robot_grasp_orchestrator.environment_receipt import (
    environment_receipt,
    filtered_cloud_ack,
)
from robot_grasp_orchestrator.preflight_policy import (
    max_named_joint_error,
    plan_lease_status,
    require_environment_replay_match,
    require_fresh_preflight_authorization,
)


def _receipt(*, stamp_nanosec=1, data=b'\x00' * 24, octomap='b'):
    ack = filtered_cloud_ack(
        stamp_sec=10,
        stamp_nanosec=stamp_nanosec,
        frame_id='camera_optical',
        fields=(('x', 0, 7, 1), ('y', 4, 7, 1), ('z', 8, 7, 1)),
        height=1,
        width=2,
        is_bigendian=False,
        point_step=12,
        row_step=24,
        is_dense=True,
        data=data,
    )
    return environment_receipt(
        environment_id='e' * 64,
        source_cloud_sha256='a' * 64,
        source_stamp_ns=10_000_000_000 + stamp_nanosec,
        filtered_cloud=ack,
        octomap_sha256=octomap * 64,
        octomap_serialized_tree_bytes=321,
    )


class PlanLeaseTests(unittest.TestCase):
    def test_fresh_unconsumed_plan_is_valid(self):
        status = plan_lease_status(
            created_monotonic=100.0,
            now_monotonic=110.0,
            ttl_sec=30.0,
            consumed=False,
        )
        self.assertTrue(status.fresh)
        self.assertEqual(status.age_sec, 10.0)

    def test_expired_consumed_and_backward_clock_fail_closed(self):
        cases = (
            dict(created_monotonic=100.0, now_monotonic=131.0, consumed=False),
            dict(created_monotonic=100.0, now_monotonic=101.0, consumed=True),
            dict(created_monotonic=100.0, now_monotonic=99.0, consumed=False),
        )
        for case in cases:
            with self.subTest(case=case):
                self.assertFalse(plan_lease_status(ttl_sec=30.0, **case).fresh)


class PreflightAuthorizationTests(unittest.TestCase):
    def test_long_successful_replay_uses_post_replay_authorization(self):
        self.assertTrue(plan_lease_status(
            created_monotonic=100.0, now_monotonic=140.0,
            ttl_sec=45.0, consumed=False,
        ).fresh)
        # The complete replay takes 12 seconds, so the original plan is now
        # 52 seconds old; Execute is still bound to a five-second-old grant.
        require_fresh_preflight_authorization(
            created_monotonic=100.0,
            authorized_monotonic=152.0,
            now_monotonic=157.0,
            ttl_sec=90.0,
            expected_contract_sha256='a' * 64,
            authorized_contract_sha256='a' * 64,
        )

    def test_stale_plan_cannot_start_preflight(self):
        self.assertFalse(plan_lease_status(
            created_monotonic=100.0, now_monotonic=145.001,
            ttl_sec=45.0, consumed=False,
        ).fresh)

    def test_wrong_contract_stale_grant_and_invalid_times_fail_closed(self):
        base = dict(
            created_monotonic=100.0,
            authorized_monotonic=152.0,
            now_monotonic=157.0,
            ttl_sec=90.0,
            expected_contract_sha256='a' * 64,
            authorized_contract_sha256='a' * 64,
        )
        for changes in (
            {'authorized_contract_sha256': 'b' * 64},
            {'now_monotonic': 242.001},
            {'authorized_monotonic': 99.0},
            {'authorized_monotonic': float('nan')},
            {'ttl_sec': 90.001},
            {'ttl_sec': 0.0},
            {'now_monotonic': 151.999},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    require_fresh_preflight_authorization(**{**base, **changes})



    def test_ninety_second_window_accepts_previous_failure_delay_and_boundary(self):
        for age in (30.812, 45.0, 89.999, 90.0):
            with self.subTest(age=age):
                require_fresh_preflight_authorization(
                    created_monotonic=100.0, authorized_monotonic=152.0,
                    now_monotonic=152.0 + age, ttl_sec=90.0,
                    expected_contract_sha256='a' * 64,
                    authorized_contract_sha256='a' * 64,
                )

    def test_ninety_second_window_rejects_expired_authorization(self):
        for age in (90.001, 91.0, 120.0):
            with self.subTest(age=age), self.assertRaisesRegex(ValueError, 'fresh preflight authorization'):
                require_fresh_preflight_authorization(
                    created_monotonic=100.0, authorized_monotonic=152.0,
                    now_monotonic=152.0 + age, ttl_sec=90.0,
                    expected_contract_sha256='a' * 64,
                    authorized_contract_sha256='a' * 64,
                )

    def test_shorter_configured_window_still_uses_its_own_deadline(self):
        with self.assertRaisesRegex(ValueError, 'fresh preflight authorization'):
            require_fresh_preflight_authorization(
                created_monotonic=100.0, authorized_monotonic=152.0,
                now_monotonic=182.812, ttl_sec=30.0,
                expected_contract_sha256='a' * 64,
                authorized_contract_sha256='a' * 64,
            )

class JointStartStateTests(unittest.TestCase):
    def test_joint_order_does_not_change_error(self):
        error = max_named_joint_error(
            ['a', 'b'], [1.0, 2.0], ['b', 'a'], [2.002, 0.999]
        )
        self.assertAlmostEqual(error, 0.002)

    def test_partial_or_duplicate_state_is_rejected(self):
        for names, positions in ((['a'], [1.0]), (['a', 'a'], [1.0, 1.0])):
            with self.subTest(names=names):
                with self.assertRaises(ValueError):
                    max_named_joint_error(['a', 'b'], [1.0, 2.0], names, positions)


class EnvironmentReplayTests(unittest.TestCase):
    def test_new_timestamp_with_identical_geometry_matches(self):
        original = _receipt(stamp_nanosec=1)
        replay = _receipt(stamp_nanosec=2)
        self.assertNotEqual(original.sha256, replay.sha256)
        self.assertNotEqual(
            original.filtered_cloud.cloud_sha256,
            replay.filtered_cloud.cloud_sha256,
        )
        self.assertEqual(
            original.filtered_cloud.content_sha256,
            replay.filtered_cloud.content_sha256,
        )
        require_environment_replay_match(original, replay)

    def test_changed_filtered_cloud_or_octomap_is_rejected(self):
        original = _receipt()
        for replay in (
            _receipt(stamp_nanosec=2, data=b'\x00' * 23 + b'\x01'),
            _receipt(stamp_nanosec=2, octomap='c'),
        ):
            with self.subTest(replay=replay):
                with self.assertRaisesRegex(ValueError, 'environment replay mismatch'):
                    require_environment_replay_match(original, replay)


if __name__ == '__main__':
    unittest.main()
