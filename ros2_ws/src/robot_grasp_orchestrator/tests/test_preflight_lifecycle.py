"""Exercise the actual CLI/cleanup methods without ROS, sockets or motion."""
import argparse
import ast
import math
from pathlib import Path
import threading
import types
import unittest
from unittest.mock import Mock, patch


SOURCE = Path(__file__).resolve().parents[1] / 'robot_grasp_orchestrator'


def methods(filename, names, **namespace):
    tree = ast.parse((SOURCE / filename).read_text(encoding='utf-8-sig'))
    nodes = [node for node in ast.walk(tree)
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                 str(SOURCE / filename), 'exec'), namespace)
    return types.SimpleNamespace(**{name: namespace[name] for name in names})


class PreflightClientTests(unittest.TestCase):
    def setUp(self):
        self.wait = Mock()
        self.cli = methods('grasp_cli.py', ['wait_preflight_result', 'positive_timeout'],
                           wait_future=self.wait, sys=types.SimpleNamespace(stderr=Mock()),
                           math=math, argparse=argparse)
        self.goal = Mock()

    def test_operation_uses_requested_budget_not_authorization_ttl(self):
        self.wait.return_value = 'result'
        for seconds in (20., 120., 300.):
            self.assertEqual(self.cli.wait_preflight_result(None, self.goal, seconds), 'result')
            self.assertEqual(self.wait.call_args.args[2], seconds)
        self.goal.cancel_goal_async.assert_not_called()
        tree = ast.parse((SOURCE / 'grasp_cli.py').read_text(encoding='utf-8-sig'))
        call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name) and node.func.id == 'wait_preflight_result')
        self.assertEqual(ast.unparse(call.args[2]), 'parsed.prepare_timeout')

    def test_timeout_and_interrupt_cancel_then_wait_for_terminal_result(self):
        for failure in (TimeoutError('wait expired'), KeyboardInterrupt()):
            self.goal.reset_mock()
            self.wait.side_effect = [failure, types.SimpleNamespace(goals_canceling=[object()]), object()]
            with patch('builtins.print'), self.assertRaises(type(failure)):
                self.cli.wait_preflight_result(None, self.goal, 120.)
            self.goal.cancel_goal_async.assert_called_once()
            self.assertEqual([call.args[2] for call in self.wait.call_args_list[-3:]], [120., 3., 5.])

    def test_cancel_ack_without_terminal_result_is_not_reported_as_clean(self):
        self.wait.side_effect = [TimeoutError(), types.SimpleNamespace(goals_canceling=[object()]), TimeoutError()]
        with patch('builtins.print') as output, self.assertRaises(TimeoutError):
            self.cli.wait_preflight_result(None, self.goal, 120.)
        self.assertTrue(any('PREFLIGHT_CANCEL_UNCONFIRMED' in str(call) for call in output.call_args_list))

    def test_nonfinite_or_nonpositive_timeout_is_rejected(self):
        for value in ('nan', 'inf', '-1', '0'):
            with self.assertRaises(argparse.ArgumentTypeError):
                self.cli.positive_timeout(value)

    def test_sigint_does_not_destroy_context_before_cancel_rpc(self):
        tree = ast.parse((SOURCE / 'grasp_cli.py').read_text(encoding='utf-8-sig'))
        call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute) and node.func.attr == 'init')
        value = next(keyword.value for keyword in call.keywords
                     if keyword.arg == 'signal_handler_options')
        self.assertEqual(ast.unparse(value), 'SignalHandlerOptions.NO')


class PreflightCleanupTests(unittest.TestCase):
    def setUp(self):
        self.cleanup = methods('orchestrator_node.py', ['_cleanup_failed_preflight'])._cleanup_failed_preflight
        self.plan = types.SimpleNamespace(plan_id='fresh', backend='vlg', consumed=False,
            preflight_authorized_contract_sha256='stale-grant', preflight_authorized_monotonic=10.,
            execution_scene_contract=object(), execution_scene_guard=types.SimpleNamespace(complete=False))
        self.owner = types.SimpleNamespace(_plans_lock=threading.Lock(), _plans={'fresh': self.plan},
            _end_vlg_execution_monitor=Mock(), get_logger=lambda: Mock())

    def test_cancel_revokes_cached_grant_and_ends_without_motion(self):
        self.assertEqual(self.cleanup(self.owner, self.plan), '')
        self.assertEqual(self.plan.preflight_authorized_contract_sha256, '')
        self.assertEqual(self.plan.preflight_authorized_monotonic, 0.)
        self.assertTrue(self.plan.consumed)
        self.owner._end_vlg_execution_monitor.assert_called_once_with(
            self.plan.execution_scene_contract, self.plan.execution_scene_guard,
            'approach', require_valid=False)

    def test_failed_end_keeps_explicit_error_not_a_fake_success(self):
        self.owner._end_vlg_execution_monitor.side_effect = RuntimeError('stationary state unavailable')
        self.assertIn('PREFLIGHT_MONITOR_CLEANUP_FAILED', self.cleanup(self.owner, self.plan))
        self.assertTrue(self.plan.consumed)
        self.assertEqual(self.plan.preflight_authorized_contract_sha256, '')

    def test_other_backend_or_consumed_plan_is_not_touched(self):
        for field, value in (('backend', 'crog'), ('consumed', True)):
            self.setUp()
            setattr(self.plan, field, value)
            self.assertEqual(self.cleanup(self.owner, self.plan), '')
            self.owner._end_vlg_execution_monitor.assert_not_called()
            self.assertEqual(self.plan.preflight_authorized_contract_sha256, 'stale-grant')

    def test_replaced_plan_is_not_touched(self):
        self.owner._plans['fresh'] = object()
        self.assertEqual(self.cleanup(self.owner, self.plan), '')
        self.owner._end_vlg_execution_monitor.assert_not_called()


if __name__ == '__main__':
    unittest.main()
