"""Bounded read-only waiting; no simulated movement or altered status flags."""
import unittest
from types import SimpleNamespace

from wsg_status_fixture import status as wsg_status
from robot_grasp_orchestrator.wsg_planning_status import wait_for_planning_status


def status(**changes):
    return wsg_status(last_command_id=10, attached=False, attached_object_handle='', **changes)


class PlanningStatusWaitTests(unittest.TestCase):
    def run_wait(self, samples, *, deadline=1., expected_identity=None, cancel=None):
        self.now = 0.
        self.reads = []
        self.logs = []
        self.samples = iter(samples)
        def read(remaining):
            self.reads.append(remaining)
            return next(self.samples)
        def sleep(seconds):
            self.now += seconds
        return wait_for_planning_status(read, deadline=deadline,
            check_cancel=cancel or (lambda: None),
            logger=SimpleNamespace(info=self.logs.append, warning=self.logs.append),
            expected_identity=expected_identity, monotonic=lambda: self.now, sleep=sleep)

    def test_ready_uses_original_validator_without_wait(self):
        sample = status()
        self.assertIs(self.run_wait([sample]), sample)
        self.assertEqual(len(self.reads), 1)
        self.assertEqual(self.logs, [])

    def test_transient_busy_can_recover_only_with_real_valid_status(self):
        sample = status()
        self.assertIs(self.run_wait([status(moving=True), status(ready=False, moving=True), sample]), sample)
        self.assertEqual(self.reads, [1., .95, .9])
        self.assertIn('WSG_PLANNING_WAIT_DONE', self.logs[-1])

    def test_persistent_busy_keeps_original_deadline(self):
        with self.assertRaisesRegex(TimeoutError, 'existing sweep deadline'):
            self.run_wait([status(moving=True)] * 5, deadline=.1)
        self.assertEqual(len(self.reads), 2)
        self.assertEqual(self.now, .1)

    def test_fault_never_waits_for_recovery(self):
        with self.assertRaisesRegex(RuntimeError, 'WSG_FAULT: collision'):
            self.run_wait([status(moving=True, message='WSG_FAULT: collision'), status()])
        self.assertEqual(len(self.reads), 1)

    def test_changed_session_or_command_refuses_without_polling_again(self):
        for changed in (dict(runtime_session_id='different'), dict(last_command_id=11)):
            sample = status()
            sample.update(changed)
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, 'session or command changed'):
                self.run_wait([status(moving=True), sample])
            self.assertEqual(len(self.reads), 2)

    def test_exit_check_cannot_inherit_another_command(self):
        with self.assertRaisesRegex(ValueError, 'session or command changed'):
            self.run_wait([status()], expected_identity=('unit-test-session', 9))

    def test_ready_sample_with_closed_jaws_or_bad_axes_still_refuses(self):
        for changed in (dict(jaw_positions_m=[.02, .02]), dict(approach_axis_tool0_flu=[1., 0., 0.])):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.run_wait([status(moving=True), status(**changed)])

    def test_payload_or_malformed_flags_refuse(self):
        for key, value in (('attached', True), ('ready', 1), ('moving', None)):
            sample = status()
            sample[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.run_wait([sample])

    def test_cancellation_is_not_a_busy_sample(self):
        def cancel():
            raise RuntimeError('cancelled')
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            self.run_wait([status()], cancel=cancel)
        self.assertEqual(self.reads, [])


if __name__ == '__main__':
    unittest.main()
