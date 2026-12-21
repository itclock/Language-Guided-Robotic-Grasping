"""Wait read-only for the unchanged WSG planning contract, on the caller's deadline.

An idle sampling epoch restart may temporarily reset the existing quiet proof.
Do not replace that proof with assumed ready flags or extend a sweep/monitor TTL.
"""
import math
import time

from .gripper_contact import contact_configuration, raise_if_gripper_fault
from .wsg_tool_geometry import require_contact_execution, validate_planning_status


def wait_for_planning_status(read_status, *, deadline, check_cancel, logger,
                             expected_identity=None, monotonic=time.monotonic, sleep=time.sleep):
    if not math.isfinite(deadline):
        raise ValueError('WSG planning deadline must be finite')
    identity = expected_identity
    waited = False
    started = monotonic()
    while True:
        check_cancel()
        remaining = deadline - monotonic()
        if remaining <= 0.:
            raise TimeoutError('WSG planning status did not settle within the existing sweep deadline')
        status = read_status(remaining)
        check_cancel()
        if monotonic() >= deadline:
            raise TimeoutError('WSG planning status exceeded the existing sweep deadline')
        raise_if_gripper_fault(status)
        session, command = status.get('runtime_session_id'), status.get('last_command_id')
        if (not isinstance(session, str) or not session.strip() or len(session) > 128
                or type(command) is not int or command < 0):
            raise ValueError('WSG planning status requires session and command identity')
        current_identity = (session, command)
        if identity is None:
            identity = current_identity
        if current_identity != identity:
            raise ValueError('WSG session or command changed during collision validation')
        if status.get('attached') is not False or status.get('attached_object_handle') != '':
            raise ValueError('WSG planning status must have no attached payload')
        if type(status.get('ready')) is not bool or type(status.get('moving')) is not bool:
            raise ValueError('WSG planning ready/moving fields must be booleans')
        if status['ready'] and not status['moving']:
            # Validate the original measured-open, axes, metre fields and real
            # quiet proof verbatim. A busy sample never receives a certificate.
            validate_planning_status(status)
            require_contact_execution(status)
            contact_configuration(status)
            if waited:
                logger.info(f'WSG_PLANNING_WAIT_DONE elapsed_sec={monotonic()-started:.6f}')
            return status
        if not waited:
            logger.warning('WSG_PLANNING_WAIT '
                f'ready={status["ready"]} moving={status["moving"]} message={status.get("message", "")!r}')
            waited = True
        sleep(min(.05, max(0., deadline-monotonic())))
