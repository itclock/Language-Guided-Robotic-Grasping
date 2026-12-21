import unittest

from .commanded_state import (
    CommandedStateStore,
    planning_joint_state_fields,
    require_commanded_trajectory_joints,
)


class CommandedStateTests(unittest.TestCase):
    def test_named_update_reorders_and_invalidate(self):
        store = CommandedStateStore(['a', 'b'], [0.0, 0.0], True, 'initial')
        store.set_named(['b', 'a'], [2.0, 1.0], 'sync')
        snapshot = store.snapshot()
        self.assertTrue(snapshot.valid)
        self.assertEqual(snapshot.positions, [1.0, 2.0])
        store.invalidate('failed')
        self.assertFalse(store.snapshot().valid)

    def test_rejects_joint_name_mismatch(self):
        store = CommandedStateStore(['a'], [0.0], True, 'initial')
        with self.assertRaises(ValueError):
            store.set_named(['wrong'], [1.0], 'bad')

    def test_planning_gripper_is_published_without_entering_commanded_state(self):
        arm_names = ['shoulder', 'elbow']
        store = CommandedStateStore(arm_names, [0.1, -0.2], True, 'initial')
        snapshot = store.snapshot()
        published_names, published_positions = planning_joint_state_fields(
            snapshot.joint_names,
            snapshot.positions,
            'finger_joint',
            0.0,
        )
        self.assertEqual(published_names, ['shoulder', 'elbow', 'finger_joint'])
        self.assertEqual(published_positions, [0.1, -0.2, 0.0])
        self.assertEqual(store.snapshot().joint_names, arm_names)
        with self.assertRaisesRegex(ValueError, 'joint-name mismatch'):
            store.set_named(published_names, published_positions, 'must-not-enter')

    def test_execution_guard_rejects_planning_only_finger_joint(self):
        arm_names = ['shoulder', 'elbow']
        require_commanded_trajectory_joints(['elbow', 'shoulder'], arm_names)
        with self.assertRaisesRegex(ValueError, 'commanded UR set'):
            require_commanded_trajectory_joints(
                ['shoulder', 'elbow', 'finger_joint'], arm_names
            )

    def test_planning_only_joint_cannot_overlap_arm_or_be_non_finite(self):
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            planning_joint_state_fields(['joint'], [0.0], 'joint', 0.0)
        with self.assertRaisesRegex(ValueError, 'finite'):
            planning_joint_state_fields(['joint'], [0.0], 'finger_joint', float('nan'))


if __name__ == '__main__':
    unittest.main()
