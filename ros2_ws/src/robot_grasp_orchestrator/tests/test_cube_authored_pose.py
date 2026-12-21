"""Authored poses are labelled diagnostics, never model candidates."""
from copy import deepcopy
import json
import math
import unittest

from robot_grasp_orchestrator.fixed_contact_policy import load_fixture_bytes
from test_fixed_contact_policy import fixture


def cube(case='nominal'):
    data = fixture()
    data.update(diagnostic_target_source='scene_cube_authored_pose', preset_id=case,
                authored_pose_sha256='a'*64, gripper_width_m=.075)
    if case == 'offset_x_1mm':
        data['grasp_center_base_m'][0] += .001
    if case == 'yaw_3deg':
        angle = math.radians(3.)
        data['closing_base'] = [math.cos(angle), math.sin(angle), 0.]
    for key in ('grasp_center_base_m', 'closing_base', 'gripper_width_m'):
        data['association_request'][key] = deepcopy(data[key])
    return data


class CubeAuthoredPoseTests(unittest.TestCase):
    def test_three_authored_cases_keep_exact_association_and_distinct_hashes(self):
        digests = set()
        for case in ('nominal', 'offset_x_1mm', 'yaw_3deg'):
            value, digest = load_fixture_bytes(json.dumps(cube(case)).encode())
            self.assertEqual(value['diagnostic_target_source'], 'scene_cube_authored_pose')
            self.assertEqual(value['preset_id'], case)
            digests.add(digest)
        self.assertEqual(len(digests), 3)

    def test_invalid_or_model_source_is_not_accepted_as_a_diagnostic(self):
        for source in ('vlg', 'crog', 'model_fallback', ''):
            data = cube(); data['diagnostic_target_source'] = source
            with self.assertRaisesRegex(ValueError, 'target source'):
                load_fixture_bytes(json.dumps(data).encode())

    def test_bad_case_identity_and_missing_authored_hash_are_rejected(self):
        for key, value in (('preset_id', 'arbitrary'), ('authored_pose_sha256', ''),
                           ('authored_pose_sha256', None)):
            data = cube(); data[key] = value
            with self.assertRaisesRegex(ValueError, 'preset identity'):
                load_fixture_bytes(json.dumps(data).encode())

    def test_pose_cannot_be_changed_after_association(self):
        data = cube(); data['grasp_center_base_m'][0] += .01
        with self.assertRaisesRegex(ValueError, 'association mismatch'):
            load_fixture_bytes(json.dumps(data).encode())

    def test_original_fixture_does_not_inherit_cube_width_or_orientation(self):
        data = fixture(); data['gripper_width_m'] = .075
        with self.assertRaisesRegex(ValueError, 'width changed'):
            load_fixture_bytes(json.dumps(data).encode())


if __name__ == '__main__':
    unittest.main()
