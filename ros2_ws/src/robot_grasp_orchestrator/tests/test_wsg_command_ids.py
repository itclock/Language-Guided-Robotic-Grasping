import threading
from types import SimpleNamespace
import unittest

from wsg_status_fixture import status as wsg_status
from robot_grasp_orchestrator.orchestrator_node import RobotGraspOrchestrator


class GripperCommandIdTests(unittest.TestCase):
    def node(self):
        return SimpleNamespace(_gripper_command_lock=threading.Lock(), _gripper_command_id=1)

    def test_fresh_unity_still_starts_at_one(self):
        node = self.node()
        self.assertEqual(RobotGraspOrchestrator._next_gripper_command_id(node, 0), 1)

    def test_ros_only_restart_continues_above_actual_unity_cursor(self):
        node = self.node()
        self.assertEqual(RobotGraspOrchestrator._next_gripper_command_id(node, 284317234605413), 284317234605414)
        self.assertEqual(RobotGraspOrchestrator._next_gripper_command_id(node, 284317234605414), 284317234605415)

    def test_locally_reserved_id_is_not_reused_on_same_status(self):
        node = self.node()
        values = [RobotGraspOrchestrator._next_gripper_command_id(node, 12) for _ in range(3)]
        self.assertEqual(values, [13, 14, 15])

    def test_malformed_or_exhausted_cursor_refuses_before_reservation(self):
        for value in (None, True, -1, 1., '3', 2**63-1):
            node = self.node()
            with self.subTest(value=value), self.assertRaises(ValueError):
                RobotGraspOrchestrator._next_gripper_command_id(node, value)
            self.assertEqual(node._gripper_command_id, 1)

    def test_final_signed_int64_id_then_refuse_without_wrap(self):
        node = self.node()
        self.assertEqual(RobotGraspOrchestrator._next_gripper_command_id(node, 2**63-2), 2**63-1)
        with self.assertRaises(ValueError):
            RobotGraspOrchestrator._next_gripper_command_id(node, 0)

    def test_set_gripper_uses_live_cursor_not_old_counter(self):
        node = self.node()
        accepted = 284317234605413
        calls = []
        def call(service, payload, **_kwargs):
            nonlocal accepted
            if service == 'gripper/set_position':
                calls.append(payload)
                accepted = payload['command_id']
                return {}
            self.assertEqual(service, 'gripper/get_status')
            return wsg_status(last_command_id=accepted, attached=False, attached_object_handle='')
        node._robot_call = call
        node._next_gripper_command_id = lambda observed: RobotGraspOrchestrator._next_gripper_command_id(node, observed)
        node._gripper_command_complete = lambda *_args: True
        RobotGraspOrchestrator._set_gripper(node, 0., False)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['command_id'], 284317234605414)
        self.assertIs(calls[0]['attach_target'], False)


if __name__ == '__main__':
    unittest.main()
