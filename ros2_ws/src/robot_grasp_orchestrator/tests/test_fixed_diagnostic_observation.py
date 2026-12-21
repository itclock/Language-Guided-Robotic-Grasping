"""Logging observes existing work; it must not authorize or query more work."""
from contextlib import redirect_stdout
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from robot_grasp_orchestrator.fixed_contact_diagnostic import FixedContactDiagnostic


class DiagnosticObservationTests(unittest.TestCase):
    def test_stage_timing_does_not_use_control_deadline_clock_or_services(self):
        node = object.__new__(FixedContactDiagnostic)
        node.last_stage, node.stage_started_at = 'PLAN', 10.
        node._robot_call = Mock(side_effect=AssertionError('Observation made an RPC'))
        output = io.StringIO()
        with redirect_stdout(output), \
                patch('robot_grasp_orchestrator.fixed_contact_diagnostic.time.perf_counter', return_value=12.5), \
                patch('robot_grasp_orchestrator.fixed_contact_diagnostic.time.monotonic', side_effect=AssertionError('Deadline clock used')):
            node._stage('EXECUTE_PREGRASP')
        lines = output.getvalue().splitlines()
        timing = json.loads(lines[0].split(': ', 1)[1])
        self.assertEqual(timing, dict(previous='PLAN', wall_sec=2.5, next='EXECUTE_PREGRASP'))
        self.assertEqual(lines[1], 'FIXED_CONTACT_STAGE: EXECUTE_PREGRASP')
        self.assertEqual(node.last_stage, 'EXECUTE_PREGRASP')
        node._robot_call.assert_not_called()

    def _node(self, reject=False):
        node = object.__new__(FixedContactDiagnostic)
        node.phase = 'approach'
        node._wait_stationary = Mock()
        node.monitor = SimpleNamespace(ended=False, end_request=Mock(return_value={'exact': 'cursor'}),
            accept_end=Mock(side_effect=ValueError('forged receipt') if reject else None))
        response = dict(ended=True, valid=False, reason='internal_audit_gap_exceeded',
            maximum_internal_audit_gap_us_observed=251000)
        node._robot_call = Mock(side_effect=[dict(ready=True, moving=False), response])
        return node, response

    def test_authenticated_abort_receipt_is_saved_without_an_extra_rpc(self):
        node, response = self._node()
        output = io.StringIO()
        with redirect_stdout(output):
            node._end_monitor(require_success=False)
        value = json.loads(output.getvalue().strip().split(': ', 1)[1])
        self.assertEqual(value, response)
        node.monitor.accept_end.assert_called_once_with(response, 'approach', False)
        self.assertEqual([call.args[0] for call in node._robot_call.call_args_list],
            ['gripper/get_status', 'execution/end_scene_monitor'])

    def test_bad_receipt_is_not_printed_as_an_authenticated_completion(self):
        node, _ = self._node(reject=True)
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaisesRegex(ValueError, 'forged receipt'):
            node._end_monitor(require_success=False)
        self.assertNotIn('DIAGNOSTIC_MONITOR_END:', output.getvalue())


if __name__ == '__main__':
    unittest.main()
