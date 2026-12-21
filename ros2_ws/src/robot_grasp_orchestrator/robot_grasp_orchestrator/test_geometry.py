import math
import unittest

from .geometry import quaternion_rotate, tool_origin_for_contact, top_down_quaternion_from_grasp_axis


class GeometryPackageTests(unittest.TestCase):
    def test_rotation_and_measured_offset(self):
        rotated = quaternion_rotate(
            (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
            (1.0, 0.0, 0.0),
        )
        self.assertAlmostEqual(rotated[1], 1.0, places=6)
        origin = tool_origin_for_contact(
            (1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.25)
        )
        self.assertEqual(origin, [1.0, 2.0, 2.75])

    def test_top_down_quaternion_is_unit_length(self):
        q = top_down_quaternion_from_grasp_axis((1.0, 0.0, 0.0))
        self.assertAlmostEqual(sum(value * value for value in q), 1.0, places=6)


if __name__ == '__main__':
    unittest.main()
