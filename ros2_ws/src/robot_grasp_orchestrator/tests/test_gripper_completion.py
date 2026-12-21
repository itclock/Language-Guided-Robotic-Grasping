from robot_grasp_orchestrator.orchestrator_node import RobotGraspOrchestrator
from wsg_status_fixture import status as wsg_status


def complete(
    status,
    command_id=7,
    attach_target=True,
    expected_object_handle='obj-0123456789ab',
):
    return RobotGraspOrchestrator._gripper_command_complete(
        status, command_id, attach_target, expected_object_handle
    )


def test_attached_is_complete_even_while_fingers_report_motion():
    status = dict(wsg_status(), **{
        'last_command_id': 7,
        'moving': True,
        'attached': True,
        'attached_object_handle': 'obj-0123456789ab',
        'message': 'attached',
    })
    assert complete(status)


def test_stale_attached_state_cannot_complete_new_command():
    status = dict(wsg_status(), **{
        'last_command_id': 6,
        'moving': False,
        'attached': True,
        'attached_object_handle': 'obj-0123456789ab',
        'message': 'attached',
    })
    assert not complete(status)


def test_pending_attachment_keeps_waiting_when_motion_sample_is_false():
    status = dict(wsg_status(), **{
        'last_command_id': 7,
        'moving': False,
        'attached': False,
        'message': 'attachment pending',
    })
    assert not complete(status)


def test_settled_without_attachment_does_not_complete_close():
    status = dict(wsg_status(), **{
        'last_command_id': 7,
        'moving': False,
        'attached': False,
        'message': 'ready',
    })
    assert not complete(status)


def test_attached_wrong_handle_never_completes_expected_grasp():
    status = dict(wsg_status(), **{
        'last_command_id': 7,
        'moving': False,
        'attached': True,
        'attached_object_handle': 'obj-fedcba987654',
        'message': 'attached',
    })
    assert not complete(status)


def test_open_command_still_requires_motion_to_stop():
    moving = dict(wsg_status(), **{
        'last_command_id': 7,
        'moving': True,
        'attached': False,
        'message': 'ready',
    })
    settled = dict(moving, moving=False)
    assert not complete(moving, attach_target=False)
    assert complete(settled, attach_target=False)
