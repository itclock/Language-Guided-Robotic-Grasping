import array
import unittest
from unittest.mock import patch

from robot_grasp_orchestrator.planning_scene_snapshot import octomap_snapshot


def snapshot(data):
    return octomap_snapshot(frame_id='base_link', origin_position_xyz=(0., 0., 0.),
        origin_orientation_xyzw=(0., 0., 0., 1.), tree_id='OcTree', binary=False,
        resolution=.02, data=data)


class BufferDigestTests(unittest.TestCase):
    def test_full_signed_byte_range_matches_old_integer_conversion(self):
        signed = array.array('b', range(-128, 128))
        expected = snapshot(list(signed))
        for value in (signed, signed.tobytes(), bytearray(signed.tobytes()), memoryview(signed)):
            with self.subTest(kind=type(value).__name__):
                self.assertEqual(snapshot(value), expected)

    def test_noncontiguous_one_byte_view_has_same_logical_order(self):
        view = memoryview(array.array('b', range(-128, 128)))[::3]
        self.assertEqual(snapshot(view), snapshot(list(view)))

    def test_other_integer_containers_keep_original_masking(self):
        values = [-1000, 256, 32767, -32768]
        self.assertEqual(snapshot(array.array('h', values)), snapshot(values))
        self.assertEqual(snapshot(iter(values)), snapshot(values))

    def test_fast_path_never_calls_python_int_for_each_tree_byte(self):
        with patch('robot_grasp_orchestrator.planning_scene_snapshot.int',
                   side_effect=AssertionError('slow byte conversion'), create=True):
            result = snapshot(array.array('b', [-1, 0, 1]))
        self.assertEqual(result.serialized_tree_bytes, 3)

    def test_tail_byte_is_bound_not_sampled_or_truncated(self):
        data = bytearray(1024 * 1024)
        before = snapshot(data)
        data[-1] = 1
        self.assertNotEqual(snapshot(data).sha256, before.sha256)
        self.assertEqual(before.serialized_tree_bytes, len(data))

    def test_empty_and_invalid_inputs_keep_original_behaviour(self):
        self.assertFalse(snapshot(array.array('b')).nonempty)
        with self.assertRaises(ValueError):
            snapshot([object()])


if __name__ == '__main__':
    unittest.main()
