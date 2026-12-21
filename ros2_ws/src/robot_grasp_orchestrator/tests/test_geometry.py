import math
import pathlib
import unittest
import xml.etree.ElementTree as ET

from robot_grasp_orchestrator.geometry import (
    FINGER_PAD_HALF_APPROACH_LENGTH_M,
    max_joint_delta,
    normalize_quaternion,
    quaternion_rotate,
    shifted,
    tool_origin_for_contact,
    top_down_quaternion_from_grasp_axis,
    vlg_pad_center_for_grasp,
)


class GeometryTests(unittest.TestCase):
    def test_quaternion_rotation(self):
        q = normalize_quaternion((0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)))
        result = quaternion_rotate(q, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(result[0], 0.0, places=6)
        self.assertAlmostEqual(result[1], 1.0, places=6)

    def test_tool_origin_uses_calibrated_vector(self):
        result = tool_origin_for_contact((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.25))
        self.assertEqual(result, [1.0, 2.0, 2.75])

    def test_vlg_depth_places_real_pad_span_around_model_grasp(self):
        center = vlg_pad_center_for_grasp((0.1, 0.2, 0.3), (0, 0, -2), 0.03)
        self.assertAlmostEqual(center[2], 0.27 + FINGER_PAD_HALF_APPROACH_LENGTH_M)
        # The physical front of the WSG pad reaches the unchanged model depth.
        self.assertAlmostEqual(center[2] - FINGER_PAD_HALF_APPROACH_LENGTH_M, 0.27)
        with self.assertRaises(ValueError):
            vlg_pad_center_for_grasp((0, 0, 0), (0, 0, 1), 0.08)

    def test_physical_pad_length_matches_depth_conversion(self):
        description = (
            pathlib.Path(__file__).resolve().parents[2]
            / 'robot_openloop_description' / 'urdf'
            / 'wsg_gripper.xacro'
        )
        root = ET.parse(description).getroot()
        for side in ('left', 'right'):
            link = next(
                child for child in root.iter('link')
                if child.attrib.get('name') == f'${{prefix}}wsg_{side}_finger'
            )
            pad = link.find("collision[@name='wsg_flat_cover']/geometry/box")
            size = [float(value) for value in pad.attrib['size'].split()]
            self.assertAlmostEqual(size[2] / 2.0, FINGER_PAD_HALF_APPROACH_LENGTH_M)

    def test_top_down_quaternion_is_normalized(self):
        q = top_down_quaternion_from_grasp_axis((1.0, 0.0, 0.0))
        self.assertAlmostEqual(sum(value * value for value in q), 1.0, places=6)

    def test_top_down_quaternion_points_calibrated_tool_axis_down(self):
        q = top_down_quaternion_from_grasp_axis((0.2, -0.4, 0.7))
        tool_z = quaternion_rotate(q, (0.0, 0.0, 1.0))
        self.assertAlmostEqual(tool_z[0], 0.0, places=6)
        self.assertAlmostEqual(tool_z[1], 0.0, places=6)
        self.assertAlmostEqual(tool_z[2], -1.0, places=6)

    def test_top_down_quaternion_aligns_tool_x_with_horizontal_grasp_axis(self):
        q = top_down_quaternion_from_grasp_axis((0.2, -0.4, 0.7))
        tool_x = quaternion_rotate(q, (1.0, 0.0, 0.0))
        length = math.hypot(0.2, -0.4)
        self.assertAlmostEqual(tool_x[0], 0.2 / length, places=6)
        self.assertAlmostEqual(tool_x[1], -0.4 / length, places=6)
        self.assertAlmostEqual(tool_x[2], 0.0, places=6)

    def test_top_down_basis_is_right_handed_for_wsg_tool_axes(self):
        q = top_down_quaternion_from_grasp_axis((1.0, 0.0, 0.0))
        tool_x = quaternion_rotate(q, (1.0, 0.0, 0.0))
        tool_y = quaternion_rotate(q, (0.0, 1.0, 0.0))
        tool_z = quaternion_rotate(q, (0.0, 0.0, 1.0))
        self.assertEqual(tuple(round(value, 6) for value in tool_x), (1.0, 0.0, 0.0))
        self.assertEqual(tuple(round(value, 6) for value in tool_y), (0.0, -1.0, 0.0))
        self.assertEqual(tuple(round(value, 6) for value in tool_z), (0.0, 0.0, -1.0))

    def test_top_down_tool_origin_accounts_for_vertical_calibrated_offset(self):
        q = top_down_quaternion_from_grasp_axis((1.0, 0.0, 0.0))
        result = tool_origin_for_contact((0.2, 0.1, 0.05), q, (0.0, 0.0, 0.13))
        self.assertAlmostEqual(result[0], 0.2, places=6)
        self.assertAlmostEqual(result[1], 0.1, places=6)
        self.assertAlmostEqual(result[2], 0.18, places=6)

    def test_top_down_quaternion_rejects_degenerate_horizontal_axis(self):
        with self.assertRaises(ValueError):
            top_down_quaternion_from_grasp_axis((0.0, 0.0, 1.0))

    def test_shift_and_delta(self):
        self.assertEqual(shifted((0, 0, 1), (0, 0, 2), 0.1), [0.0, 0.0, 1.1])
        self.assertAlmostEqual(max_joint_delta((0, 0), [(0.1, -0.2), (0.2, -0.1)]), 0.2)


if __name__ == '__main__':
    unittest.main()
