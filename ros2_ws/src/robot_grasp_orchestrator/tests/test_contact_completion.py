import pytest
from unittest.mock import Mock, patch

from robot_grasp_orchestrator.orchestrator_node import RobotGraspOrchestrator
from robot_grasp_orchestrator.gripper_contact import CONTACT_POLICY
from wsg_status_fixture import status


@pytest.mark.parametrize('message', [
    'CONTACT_REJECTED: pad penetration exceeds the configured limit',
    'CONTACT_LOST: attached target no longer touches both pads',
])
def test_reported_contact_failure_cannot_complete_even_with_attached_flag(message):
    with pytest.raises(RuntimeError, match='CONTACT_'):
        RobotGraspOrchestrator._gripper_command_complete(
            status(last_command_id=7, attached=True, moving=False,
                   attached_object_handle='obj-0123456789ab', message=message),
            7, True, 'obj-0123456789ab',
        )


def test_formal_model_close_uses_the_controller_full_travel_budget():
    node = object.__new__(RobotGraspOrchestrator)
    grip = status()
    final = dict(grip, last_command_id=7, attached=True, moving=False, message='attached',
                 attached_object_handle='obj-0123456789ab')
    node._next_gripper_command_id = Mock(return_value=7)
    node._robot_call = Mock(side_effect=[grip, {}, final])
    with patch('robot_grasp_orchestrator.orchestrator_node.time.monotonic', side_effect=[0., 10., 10.]):
        assert node._set_gripper(1., True, 'obj-0123456789ab') == final
    assert node._robot_call.call_count == 3


def test_unconfigured_contact_controller_cannot_send_formal_close():
    node = object.__new__(RobotGraspOrchestrator)
    node._robot_call = Mock(return_value=status(maximum_pad_penetration_m=-1.))
    node._next_gripper_command_id = Mock()
    with pytest.raises(ValueError, match='PENETRATION'):
        node._set_gripper(1., True, 'obj-0123456789ab')
    node._next_gripper_command_id.assert_not_called()
    assert node._robot_call.call_count == 1
