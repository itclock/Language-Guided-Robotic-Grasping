"""The open-arm path stays checked; runtime closing is not pre-sampled."""
import inspect
import unittest

from robot_grasp_orchestrator.trajectory_sweep import TrajectorySweep
from robot_grasp_orchestrator.wsg_model_geometry import WsgModelBinding, bind_trajectory_sweep
from robot_grasp_orchestrator.orchestrator_node import RobotGraspOrchestrator
from robot_grasp_orchestrator.fixed_contact_diagnostic import FixedContactDiagnostic


class DirectClosePolicyTests(unittest.TestCase):
    def test_sweep_binds_the_full_model_and_new_policy(self):
        arm = TrajectorySweep(('joint',), ((0.,),), .05, 'a'*64)
        model = WsgModelBinding('b'*64, 'c'*64, .005)
        first = bind_trajectory_sweep(arm, model)
        self.assertEqual(first.states, arm.states)
        self.assertEqual(first.sha256, bind_trajectory_sweep(arm, model).sha256)
        self.assertNotEqual(first.sha256, arm.sha256)
        self.assertNotEqual(first.sha256, bind_trajectory_sweep(
            arm, WsgModelBinding('d'*64, 'c'*64, .005)).sha256)

    def test_unbound_model_is_rejected(self):
        arm = TrajectorySweep(('joint',), ((0.,),), .05, 'a'*64)
        with self.assertRaisesRegex(ValueError, 'MODEL_BINDING_REQUIRED'):
            bind_trajectory_sweep(arm, None)

    def test_model_and_fixed_entrypoints_do_not_build_closing_sweeps(self):
        for owner in (RobotGraspOrchestrator._validate_frozen_trajectory_sweep,
                      FixedContactDiagnostic.run):
            source = inspect.getsource(owner)
            self.assertNotIn('build_wsg_closure_sweep', source)
            self.assertNotIn('validate_wsg_closure_sweep', source)
            self.assertNotIn('self._closure_sweep', source)
        self.assertIn('left_m=.055, right_m=.055', inspect.getsource(
            RobotGraspOrchestrator._validate_frozen_trajectory_sweep))


if __name__ == '__main__':
    unittest.main()
