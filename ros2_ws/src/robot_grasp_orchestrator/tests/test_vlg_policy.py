import math
import unittest

from robot_grasp_orchestrator.geometry import (
    quaternion_rotate,
    require_point_in_workspace,
    vlg_grasp_in_base,
)
from robot_grasp_orchestrator.selection_policy import (
    VLG_EXECUTION_BLOCK_REASON,
    execution_policy,
    ordered_vlg_candidates,
    resolve_perception_backend,
)


def _candidate(rank, candidate_id=None, score=None):
    return {
        'candidate_id': candidate_id or f'frame:g{rank:04d}',
        'rank': rank,
        'model_score': float(10 - rank if score is None else score),
        'grasp_center_xyz_m': [0.1, 0.2, 0.7],
        'rotation_matrix_row_major': [1.0, 0.0, 0.0,
                                      0.0, 1.0, 0.0,
                                      0.0, 0.0, 1.0],
        'gripper_width_m': 0.04,
        'gripper_height_m': 0.02,
        'gripper_depth_m': 0.03,
        'object_id': -1,
    }


class VlgBackendPolicyTests(unittest.TestCase):
    def test_empty_backend_keeps_crog_default(self):
        self.assertEqual(resolve_perception_backend('', 'crog'), 'crog')
        self.assertEqual(resolve_perception_backend('  VLG  ', 'crog'), 'vlg')

    def test_unknown_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported perception backend'):
            resolve_perception_backend('ground-truth', 'crog')

    def test_vlg_requires_evidence_and_explicit_release_configuration(self):
        self.assertEqual(execution_policy('crog'), (True, ''))
        ready, reason = execution_policy('vlg')
        self.assertFalse(ready)
        self.assertEqual(reason, VLG_EXECUTION_BLOCK_REASON)

        ready, reason = execution_policy('vlg', tool0_calibration_ok=True)
        self.assertFalse(ready)
        self.assertIn('full-scene', reason)
        self.assertNotIn('multi-pose tool0', reason)

        ready, reason = execution_policy(
            'vlg',
            scene_collision_sync_ok=True,
            execution_scene_coverage_ok=True,
            tool0_calibration_ok=True,
        )
        self.assertFalse(ready)
        self.assertIn('disabled by configuration', reason)

        ready, reason = execution_policy(
            'vlg',
            scene_collision_sync_ok=True,
            execution_scene_coverage_ok=True,
            tool0_calibration_ok=True,
            controlled_unity_execution_enabled=True,
        )
        self.assertTrue(ready)
        self.assertEqual(reason, '')

    def test_vlg_candidates_are_checked_only_in_model_rank_order(self):
        ordered = ordered_vlg_candidates([
            _candidate(3), _candidate(1), _candidate(2),
        ])
        self.assertEqual([item['rank'] for item in ordered], [1, 2, 3])

    def test_duplicate_or_gapped_ranks_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unique'):
            ordered_vlg_candidates([_candidate(1), _candidate(1, 'other')])
        with self.assertRaisesRegex(ValueError, 'consecutive'):
            ordered_vlg_candidates([_candidate(1), _candidate(3)])

    def test_non_finite_model_score_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'score'):
            ordered_vlg_candidates([_candidate(1, score=math.nan)])


class VlgCoordinateMappingTests(unittest.TestCase):
    def test_identity_grasp_uses_fixed_tool_axis_mapping(self):
        identity = [1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    0.0, 0.0, 0.0, 1.0]
        center, approach, closing, binormal, quaternion = vlg_grasp_in_base(
            identity,
            (0.1, 0.2, 0.7),
            (1.0, 0.0, 0.0,
             0.0, 1.0, 0.0,
             0.0, 0.0, 1.0),
        )
        self.assertEqual(center, (0.1, 0.2, 0.7))
        self.assertEqual(approach, (1.0, 0.0, 0.0))
        self.assertEqual(closing, (0.0, 1.0, 0.0))
        self.assertEqual(binormal, (0.0, 0.0, 1.0))
        tool_x = quaternion_rotate(quaternion, (1.0, 0.0, 0.0))
        tool_y = quaternion_rotate(quaternion, (0.0, 1.0, 0.0))
        tool_z = quaternion_rotate(quaternion, (0.0, 0.0, 1.0))
        for actual, expected in zip(tool_x, closing):
            self.assertAlmostEqual(actual, expected, places=6)
        for actual, expected in zip(tool_y, binormal):
            self.assertAlmostEqual(actual, expected, places=6)
        for actual, expected in zip(tool_z, approach):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_parallel_gripper_symmetry_keeps_approach_and_flips_other_axes(self):
        identity = [1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    0.0, 0.0, 0.0, 1.0]
        normal = vlg_grasp_in_base(identity, (0, 0, 1), identity[:3] + identity[4:7] + identity[8:11])
        flipped = vlg_grasp_in_base(
            identity,
            (0, 0, 1),
            identity[:3] + identity[4:7] + identity[8:11],
            symmetric=True,
        )
        self.assertEqual(normal[1], flipped[1])
        self.assertEqual(tuple(-value for value in normal[2]), flipped[2])
        self.assertEqual(tuple(-value for value in normal[3]), flipped[3])
        for local_axis, result_index in (
            ((1.0, 0.0, 0.0), 2),
            ((0.0, 1.0, 0.0), 3),
            ((0.0, 0.0, 1.0), 1),
        ):
            for result in (normal, flipped):
                actual = quaternion_rotate(result[4], local_axis)
                for value, expected in zip(actual, result[result_index]):
                    self.assertAlmostEqual(value, expected, places=6)

    def test_base_transform_is_applied_to_center_and_orientation(self):
        # base <- optical: +90 degrees around Z, followed by translation (1, 2, 3).
        transform = [0.0, -1.0, 0.0, 1.0,
                     1.0, 0.0, 0.0, 2.0,
                     0.0, 0.0, 1.0, 3.0,
                     0.0, 0.0, 0.0, 1.0]
        grasp = [1.0, 0.0, 0.0,
                 0.0, 1.0, 0.0,
                 0.0, 0.0, 1.0]
        center, approach, closing, binormal, _ = vlg_grasp_in_base(
            transform, (0.5, 0.0, 1.0), grasp
        )
        self.assertEqual(center, (1.0, 2.5, 4.0))
        self.assertEqual(approach, (0.0, 1.0, 0.0))
        self.assertEqual(closing, (-1.0, 0.0, 0.0))
        self.assertEqual(binormal, (0.0, 0.0, 1.0))

    def test_workspace_filter_is_generic_geometry_only(self):
        self.assertEqual(
            require_point_in_workspace((0.2, -0.1, 0.3), (-1, -1, 0), (1, 1, 1)),
            (0.2, -0.1, 0.3),
        )
        with self.assertRaisesRegex(ValueError, 'workspace'):
            require_point_in_workspace((2, 0, 0.3), (-1, -1, 0), (1, 1, 1))


if __name__ == '__main__':
    unittest.main()
