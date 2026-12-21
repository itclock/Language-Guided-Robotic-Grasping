import math
import unittest

from robot_grasp_orchestrator.tool0_calibration import (
    Tool0CalibrationSession,
    pose_error,
    validate_observation,
)


JOINTS = (
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
)


def observation(sample_id, positions, position=(0.1, 0.2, 0.3)):
    return validate_observation({
        'schema_version': 1,
        'runtime_session_id': 'f' * 32,
        'sample_id': sample_id,
        'captured_at_unity_sec': 1.0,
        'captured_at_unity_sec': 1.0,
        'stable': True,
        'base_frame_id': 'base_link',
        'tool_frame_id': 'tool0',
        'joint_names': list(JOINTS),
        'joint_positions_rad': list(positions),
        'tool_position_base_m': list(position),
        'tool_rotation_base_row_major': [1, 0, 0, 0, 1, 0, 0, 0, 1],
        'left_inner_finger_base_m': [0.1, 0.23, 0.4],
        'right_inner_finger_base_m': [0.1, 0.17, 0.4],
        'grasp_center_base_m': [0.1, 0.2, 0.4],
        'gripper_position': 0.0,
        'robot_last_command_id': 0,
        'gripper_last_command_id': 0,
        'geometry_source': 'unity_articulation_runtime_transforms',
    })


class Tool0CalibrationTests(unittest.TestCase):
    def session(self):
        return Tool0CalibrationSession(
            position_tolerance_m=0.01,
            orientation_tolerance_deg=2.0,
            minimum_samples=4,
            minimum_joint_span_rad=0.04,
            coverage_joint_names=JOINTS[3:],
        )

    def test_identical_pose_has_zero_error(self):
        position, orientation = pose_error(
            (0.1, 0.2, 0.3),
            (1, 0, 0, 0, 1, 0, 0, 0, 1),
            (0.1, 0.2, 0.3),
            (0, 0, 0, 1),
        )
        self.assertAlmostEqual(position, 0.0)
        self.assertAlmostEqual(orientation, 0.0)

    def test_rotation_error_uses_shortest_angle(self):
        _, orientation = pose_error(
            (0, 0, 0),
            (1, 0, 0, 0, 1, 0, 0, 0, 1),
            (0, 0, 0),
            (0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)),
        )
        self.assertAlmostEqual(orientation, 90.0, places=6)

    def test_duplicate_sample_does_not_inflate_coverage(self):
        session = self.session()
        sample = observation('a' * 32, [0, 0, 0, 0, 0, 0])
        _, first = session.add(sample, sample.tool_position, (0, 0, 0, 1))
        _, duplicate = session.add(sample, sample.tool_position, (0, 0, 0, 1))
        self.assertTrue(first)
        self.assertFalse(duplicate)
        self.assertEqual(session.summary().sample_count, 1)

    def test_four_diverse_matching_samples_pass(self):
        session = self.session()
        poses = (
            [0, 0, 0, -0.05, -0.05, -0.05],
            [0, 0, 0, 0.05, -0.05, 0.05],
            [0, 0, 0, -0.05, 0.05, 0.05],
            [0, 0, 0, 0.05, 0.05, -0.05],
        )
        for index, joints in enumerate(poses):
            sample = observation(format(index + 1, '032x'), joints)
            session.add(sample, sample.tool_position, (0, 0, 0, 1))
        summary = session.summary()
        self.assertTrue(summary.fk_match)
        self.assertTrue(summary.coverage_ok)
        self.assertTrue(summary.calibration_ok)
        self.assertTrue(summary.calibration_id.startswith('tool0-runtime-v1-'))

    def test_bad_fk_or_insufficient_joint_span_fails_closed(self):
        session = self.session()
        for index in range(4):
            sample = observation(format(index + 1, '032x'), [0, 0, 0, 0.01 * index, 0, 0])
            session.add(sample, (0.2, 0.2, 0.3), (0, 0, 0, 1))
        summary = session.summary()
        self.assertFalse(summary.fk_match)
        self.assertFalse(summary.coverage_ok)
        self.assertFalse(summary.calibration_ok)
        self.assertEqual(summary.calibration_id, '')

    def test_invalid_rotation_or_scene_like_source_is_rejected(self):
        payload = {
            'schema_version': 1,
            'runtime_session_id': 'f' * 32,
            'sample_id': 'a' * 32,
            'captured_at_unity_sec': 1.0,
            'captured_at_unity_sec': 1.0,
            'stable': True,
            'base_frame_id': 'base_link',
            'tool_frame_id': 'tool0',
            'joint_names': list(JOINTS),
            'joint_positions_rad': [0] * 6,
            'tool_position_base_m': [0, 0, 0],
            'tool_rotation_base_row_major': [2, 0, 0, 0, 1, 0, 0, 0, 1],
            'left_inner_finger_base_m': [0, 0, 0],
            'right_inner_finger_base_m': [0, 0, 0],
            'grasp_center_base_m': [0, 0, 0],
            'gripper_position': 0,
            'robot_last_command_id': 0,
            'gripper_last_command_id': 0,
            'geometry_source': 'unity_scene_ground_truth',
        }
        with self.assertRaises(ValueError):
            validate_observation(payload)

        payload['tool_rotation_base_row_major'] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        payload['geometry_source'] = 'unity_articulation_runtime_transforms'
        payload['object_transform'] = [0, 0, 0]
        with self.assertRaisesRegex(ValueError, 'strict schema'):
            validate_observation(payload)


if __name__ == '__main__':
    unittest.main()
