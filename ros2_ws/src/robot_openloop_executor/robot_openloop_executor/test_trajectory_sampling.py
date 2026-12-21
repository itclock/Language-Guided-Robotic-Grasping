import unittest
from types import SimpleNamespace

from .trajectory_sampling import interpolate_linear, validate_and_reorder


def point(sec, positions):
    return SimpleNamespace(
        positions=positions,
        time_from_start=SimpleNamespace(sec=sec, nanosec=0),
    )


class TrajectorySamplingTests(unittest.TestCase):
    def test_reorder_and_interpolate(self):
        times, positions = validate_and_reorder(
            ['b', 'a'],
            [point(0, [2.0, 1.0]), point(2, [4.0, 3.0])],
            ['a', 'b'],
        )
        self.assertEqual(positions, [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(interpolate_linear(1.0, times, positions), [2.0, 3.0])

    def test_rejects_non_monotonic_time(self):
        with self.assertRaises(ValueError):
            validate_and_reorder(
                ['a'], [point(2, [0.0]), point(1, [1.0])], ['a']
            )


if __name__ == '__main__':
    unittest.main()
