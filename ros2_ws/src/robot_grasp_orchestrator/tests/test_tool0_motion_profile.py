import unittest
from pathlib import Path
from types import SimpleNamespace

from robot_grasp_orchestrator.tool0_motion_profile import (
    CANONICAL_JOINT_NAMES,
    build_calibration_targets,
    canonical_positions,
    validate_trajectory_envelope,
)


class Tool0MotionProfileTests(unittest.TestCase):
    def test_motion_cli_does_not_shadow_rclpy_node_executor_property(self):
        source = (
            Path(__file__).parents[1]
            / 'robot_grasp_orchestrator'
            / 'tool0_motion_calibration_cli.py'
        ).read_text(encoding='utf-8')
        self.assertNotIn('self.executor =', source)
        self.assertIn('self.trajectory_executor =', source)
        self.assertIn("SIMULATION_PROTOCOL = '1.0'", source)

    def test_targets_move_one_wrist_each_and_cover_all_wrist_joints(self):
        baseline = (0.1, -1.5, 0.2, 0.3, -0.4, 0.5)
        targets = build_calibration_targets(baseline, delta_rad=0.06)
        self.assertEqual(len(targets), 3)
        self.assertEqual(
            {target.coverage_joint for target in targets},
            set(CANONICAL_JOINT_NAMES[3:]),
        )
        for target in targets:
            changed = [
                index for index, (start, end) in enumerate(
                    zip(baseline, target.positions)
                ) if abs(start - end) > 1.0e-12
            ]
            self.assertEqual(changed, [CANONICAL_JOINT_NAMES.index(target.coverage_joint)])
            self.assertAlmostEqual(target.positions[changed[0]] - baseline[changed[0]], 0.06)

    def test_delta_is_bounded_by_calibration_contract(self):
        with self.assertRaisesRegex(ValueError, 'delta_rad'):
            build_calibration_targets((0.0,) * 6, delta_rad=0.04)
        with self.assertRaisesRegex(ValueError, 'delta_rad'):
            build_calibration_targets((0.0,) * 6, delta_rad=0.09)

    def test_canonical_positions_reorders_but_rejects_wrong_joint_set(self):
        names = tuple(reversed(CANONICAL_JOINT_NAMES))
        values = tuple(float(index) for index in reversed(range(6)))
        self.assertEqual(canonical_positions(names, values), tuple(float(i) for i in range(6)))
        with self.assertRaisesRegex(ValueError, 'UR3 calibration contract'):
            canonical_positions(CANONICAL_JOINT_NAMES[:-1] + ('bad_joint',), values)

    @staticmethod
    def _trajectory(points, names=CANONICAL_JOINT_NAMES):
        return SimpleNamespace(
            joint_names=list(names),
            points=[SimpleNamespace(positions=list(point)) for point in points],
        )

    def test_valid_small_wrist_trajectory_is_accepted(self):
        baseline = (0.0,) * 6
        target = (0.0, 0.0, 0.0, 0.06, 0.0, 0.0)
        trajectory = self._trajectory(((0.0,) * 6, target))
        self.assertAlmostEqual(
            validate_trajectory_envelope(trajectory, baseline, target), 0.06
        )

    def test_locked_arm_excursion_is_rejected(self):
        baseline = (0.0,) * 6
        target = (0.0, 0.0, 0.0, 0.06, 0.0, 0.0)
        trajectory = self._trajectory(((0.01, 0.0, 0.0, 0.03, 0.0, 0.0), target))
        with self.assertRaisesRegex(ValueError, 'shoulder_pan_joint'):
            validate_trajectory_envelope(trajectory, baseline, target)

    def test_wrist_excursion_and_wrong_endpoint_are_rejected(self):
        baseline = (0.0,) * 6
        target = (0.0, 0.0, 0.0, 0.06, 0.0, 0.0)
        with self.assertRaisesRegex(ValueError, 'wrist_1_joint'):
            validate_trajectory_envelope(
                self._trajectory(((0.0, 0.0, 0.0, 0.09, 0.0, 0.0), target)),
                baseline,
                target,
            )
        with self.assertRaisesRegex(ValueError, 'endpoint error'):
            validate_trajectory_envelope(
                self._trajectory(((0.0, 0.0, 0.0, 0.04, 0.0, 0.0),)),
                baseline,
                target,
            )


if __name__ == '__main__':
    unittest.main()
