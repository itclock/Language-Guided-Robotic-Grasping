import unittest
from types import SimpleNamespace

from robot_grasp_orchestrator.trajectory_sweep import build_trajectory_sweep


def _trajectory(names, points):
    return SimpleNamespace(
        joint_names=list(names),
        points=[SimpleNamespace(positions=list(point)) for point in points],
    )


class TrajectorySweepTests(unittest.TestCase):
    def test_interpolates_every_joint_jump_and_binds_digest(self):
        first = _trajectory(('a', 'b'), ((0.10, 0.0), (0.20, -0.10)))
        second = _trajectory(('b', 'a'), ((-0.20, 0.25),))
        sweep = build_trajectory_sweep(
            ('a', 'b'),
            (0.0, 0.0),
            (first, second),
            maximum_joint_step_rad=0.05,
        )
        self.assertEqual(sweep.states[0], (0.0, 0.0))
        self.assertEqual(sweep.states[-1], (0.25, -0.20))
        for previous, current in zip(sweep.states, sweep.states[1:]):
            self.assertLessEqual(
                max(abs(a - b) for a, b in zip(previous, current)),
                0.05 + 1.0e-12,
            )
        repeated = build_trajectory_sweep(
            ('a', 'b'), (0.0, 0.0), (first, second), maximum_joint_step_rad=0.05
        )
        self.assertEqual(sweep.sha256, repeated.sha256)

    def test_changed_path_changes_digest(self):
        first = build_trajectory_sweep(
            ('a',), (0.0,), (_trajectory(('a',), ((0.1,),)),)
        )
        second = build_trajectory_sweep(
            ('a',), (0.0,), (_trajectory(('a',), ((0.2,),)),)
        )
        self.assertNotEqual(first.sha256, second.sha256)

    def test_rejects_wrong_joint_set_or_nonfinite_value(self):
        with self.assertRaisesRegex(ValueError, 'joint names'):
            build_trajectory_sweep(
                ('a',), (0.0,), (_trajectory(('b',), ((0.1,),)),)
            )
        with self.assertRaisesRegex(ValueError, 'positions'):
            build_trajectory_sweep(
                ('a',), (0.0,), (_trajectory(('a',), ((float('nan'),),)),)
            )

    def test_sample_limit_fails_closed(self):
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            build_trajectory_sweep(
                ('a',),
                (0.0,),
                (_trajectory(('a',), ((1.0,),)),),
                maximum_joint_step_rad=0.01,
                maximum_samples=10,
            )


if __name__ == '__main__':
    unittest.main()
