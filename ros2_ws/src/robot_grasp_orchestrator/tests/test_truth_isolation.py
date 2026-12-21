import math
import unittest

from robot_grasp_orchestrator.selection_policy import (
    handles_match,
    require_anonymous_handle,
    select_primary_model_candidate,
)


def candidate(rank, u):
    return {
        'rank': rank,
        'center_u': u,
        'center_v': 120.0,
        'width_px': 30.0,
        'angle_rad': 0.25,
        'quality': 0.8,
    }


class TruthIsolationTests(unittest.TestCase):
    def test_selection_is_model_rank_only(self):
        # 输入顺序也不能让后续系统把 rank-2 当作模型首选。
        self.assertEqual(select_primary_model_candidate([candidate(2, 200), candidate(1, 100)])['center_u'], 100)

    def test_missing_rank_one_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'rank-1'):
            select_primary_model_candidate([candidate(2, 200)])

    def test_duplicate_rank_one_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'multiple rank-1'):
            select_primary_model_candidate([candidate(1, 100), candidate(1, 200)])

    def test_non_finite_model_value_is_rejected(self):
        value = candidate(1, 100)
        value['quality'] = math.nan
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            select_primary_model_candidate([value])

    def test_handle_cannot_fall_back_to_scene_name(self):
        with self.assertRaisesRegex(ValueError, 'object_handle'):
            require_anonymous_handle({'object_name': 'Cube'})

    def test_handle_identity_is_exact(self):
        self.assertEqual(
            require_anonymous_handle('obj-0123456789ab'),
            'obj-0123456789ab',
        )
        self.assertTrue(handles_match('obj-0123456789ab', 'obj-0123456789ab'))
        self.assertFalse(handles_match('obj-0123456789ab', 'obj-fedcba987654'))
        self.assertFalse(handles_match('', 'obj-fedcba987654'))


if __name__ == '__main__':
    unittest.main()
