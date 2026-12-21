import unittest

from robot_grasp_orchestrator.vlg_execution_policy import (
    authorize_vlg_unity_execution,
    confirmation_phrase,
)


CONTRACT = 'a' * 64
CALIBRATION = 'tool0-runtime-v1-' + 'b' * 64
SESSION = 'c' * 32
PLAN = 'plan-123'


def valid_arguments():
    return {
        'feature_enabled': True,
        'backend': 'vlg',
        'execution_ready': True,
        'scene_collision_sync_ok': True,
        'execution_scene_coverage_ok': True,
        'tool0_calibration_ok': True,
        'robot_type': 'UR3_Unity',
        'runtime_environment': 'unity_editor_simulation',
        'runtime_session_id': SESSION,
        'prepared_runtime_session_id': SESSION,
        'plan_id': PLAN,
        'prepared_contract_sha256': CONTRACT,
        'requested_contract_sha256': CONTRACT,
        'prepared_tool0_calibration_id': CALIBRATION,
        'requested_tool0_calibration_id': CALIBRATION,
        'live_tool0_calibration_id': CALIBRATION,
        'confirm_unity_simulation': True,
        'supplied_confirmation_phrase': confirmation_phrase(PLAN, CONTRACT),
    }


class VlgExecutionAuthorizationTests(unittest.TestCase):
    def test_complete_unity_only_evidence_is_accepted(self):
        result = authorize_vlg_unity_execution(**valid_arguments())
        self.assertEqual(result.plan_id, PLAN)
        self.assertEqual(result.execution_scene_contract_sha256, CONTRACT)

    def test_each_independent_gate_fails_closed(self):
        mutations = {
            'feature_enabled': False,
            'backend': 'crog',
            'execution_ready': False,
            'scene_collision_sync_ok': False,
            'execution_scene_coverage_ok': False,
            'tool0_calibration_ok': False,
            'robot_type': 'UR3_Hardware',
            'runtime_environment': 'hardware',
            'runtime_session_id': 'd' * 32,
            'requested_contract_sha256': 'd' * 64,
            'requested_tool0_calibration_id': 'wrong',
            'live_tool0_calibration_id': 'wrong',
            'confirm_unity_simulation': False,
            'supplied_confirmation_phrase': 'EXECUTE VLG UNITY maybe',
        }
        for field, replacement in mutations.items():
            with self.subTest(field=field):
                arguments = valid_arguments()
                arguments[field] = replacement
                with self.assertRaises(ValueError):
                    authorize_vlg_unity_execution(**arguments)

    def test_confirmation_binds_full_plan_and_contract_hash(self):
        phrase = confirmation_phrase(PLAN, CONTRACT)
        self.assertEqual(phrase, f'EXECUTE VLG UNITY {PLAN} {CONTRACT}')
        with self.assertRaises(ValueError):
            confirmation_phrase('', CONTRACT)
        with self.assertRaises(ValueError):
            confirmation_phrase(PLAN, 'not-a-sha')

    def test_missing_identifiers_never_degrade_to_boolean_confirmation(self):
        for field in (
            'prepared_runtime_session_id',
            'prepared_contract_sha256',
            'prepared_tool0_calibration_id',
            'requested_tool0_calibration_id',
            'live_tool0_calibration_id',
        ):
            with self.subTest(field=field):
                arguments = valid_arguments()
                arguments[field] = ''
                with self.assertRaises(ValueError):
                    authorize_vlg_unity_execution(**arguments)


if __name__ == '__main__':
    unittest.main()
