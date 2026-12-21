import unittest

from robot_grasp_orchestrator.environment_receipt import (
    aggregate_filtered_cloud_acks,
    environment_receipt,
    filtered_cloud_ack,
)


def _ack(data=b'\x00' * 24, stamp_nanosec=23):
    return filtered_cloud_ack(
        stamp_sec=17,
        stamp_nanosec=stamp_nanosec,
        frame_id='rgbd_optical_fixture',
        fields=(('x', 0, 7, 1), ('y', 4, 7, 1), ('z', 8, 7, 1)),
        height=1,
        width=2,
        is_bigendian=False,
        point_step=12,
        row_step=24,
        is_dense=True,
        data=data,
    )


class FilteredCloudAckTests(unittest.TestCase):
    def test_same_message_has_same_digest(self):
        self.assertEqual(_ack(), _ack())

    def test_content_digest_ignores_only_transport_timestamp(self):
        first = _ack(stamp_nanosec=23)
        replay = _ack(stamp_nanosec=24)
        self.assertNotEqual(first.cloud_sha256, replay.cloud_sha256)
        self.assertEqual(first.content_sha256, replay.content_sha256)

    def test_data_and_layout_are_bound(self):
        baseline = _ack()
        changed_data = _ack(data=b'\x00' * 23 + b'\x01')
        self.assertNotEqual(baseline.cloud_sha256, changed_data.cloud_sha256)
        self.assertNotEqual(baseline.content_sha256, changed_data.content_sha256)

        changed_layout = filtered_cloud_ack(
            stamp_sec=17,
            stamp_nanosec=23,
            frame_id='rgbd_optical_fixture',
            fields=(('x', 0, 7, 1), ('y', 4, 7, 1), ('z', 8, 7, 1)),
            height=2,
            width=1,
            is_bigendian=False,
            point_step=12,
            row_step=12,
            is_dense=True,
            data=b'\x00' * 24,
        )
        self.assertNotEqual(baseline.cloud_sha256, changed_layout.cloud_sha256)
        self.assertNotEqual(baseline.content_sha256, changed_layout.content_sha256)

    def test_ordered_chunk_aggregate_is_replay_stable(self):
        first = aggregate_filtered_cloud_acks((
            _ack(data=b'\x01' * 24, stamp_nanosec=23),
            _ack(data=b'\x02' * 24, stamp_nanosec=24),
        ))
        replay = aggregate_filtered_cloud_acks((
            _ack(data=b'\x01' * 24, stamp_nanosec=123),
            _ack(data=b'\x02' * 24, stamp_nanosec=124),
        ))
        self.assertEqual(first.point_count, 4)
        self.assertEqual(first.serialized_data_bytes, 48)
        self.assertEqual(first.content_sha256, replay.content_sha256)
        self.assertNotEqual(first.cloud_sha256, replay.cloud_sha256)
        self.assertEqual(first.stamp_ns, 17_000_000_024)

    def test_chunk_aggregate_rejects_empty_or_mixed_frames(self):
        with self.assertRaisesRegex(ValueError, 'at least one'):
            aggregate_filtered_cloud_acks(())
        other = filtered_cloud_ack(
            stamp_sec=17,
            stamp_nanosec=24,
            frame_id='other_frame',
            fields=(('x', 0, 7, 1), ('y', 4, 7, 1), ('z', 8, 7, 1)),
            height=1,
            width=2,
            is_bigendian=False,
            point_step=12,
            row_step=24,
            is_dense=True,
            data=b'\x00' * 24,
        )
        with self.assertRaisesRegex(ValueError, 'common frame_id'):
            aggregate_filtered_cloud_acks((_ack(), other))

    def test_invalid_payload_length_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'length mismatch'):
            _ack(data=b'\x00' * 12)


class EnvironmentReceiptTests(unittest.TestCase):
    def test_receipt_binds_source_filter_and_octomap(self):
        values = dict(
            environment_id='e' * 64,
            source_cloud_sha256='s' * 64,
            source_stamp_ns=17_000_000_023,
            filtered_cloud=_ack(),
            octomap_sha256='o' * 64,
            octomap_serialized_tree_bytes=456,
        )
        # Replace illustrative letters with valid lowercase hexadecimal.
        values['source_cloud_sha256'] = 'a' * 64
        values['octomap_sha256'] = 'b' * 64
        first = environment_receipt(**values)
        second = environment_receipt(**values)
        self.assertEqual(first, second)
        self.assertEqual(first.filtered_cloud.point_count, 2)

        values['octomap_sha256'] = 'c' * 64
        self.assertNotEqual(first.sha256, environment_receipt(**values).sha256)

    def test_cross_request_filtered_timestamp_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'timestamp does not match'):
            environment_receipt(
                environment_id='e' * 64,
                source_cloud_sha256='a' * 64,
                source_stamp_ns=17_000_000_024,
                filtered_cloud=_ack(),
                octomap_sha256='b' * 64,
                octomap_serialized_tree_bytes=456,
            )


if __name__ == '__main__':
    unittest.main()
