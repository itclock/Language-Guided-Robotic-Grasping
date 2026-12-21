'''Fail-closed authorization for the controlled Unity-only VLG executor.

This module deliberately has no ROS, Unity, or MoveIt dependencies.  It does
not decide which grasp to use and it cannot turn an unsafe plan into a safe
one.  Its only job is to require every independently produced release gate to
refer to the same frozen plan before the orchestrator is allowed to perform
its first side effect.
'''

from __future__ import annotations

import re
from dataclasses import dataclass


VLG_UNITY_CONFIRM_PREFIX = 'EXECUTE VLG UNITY'
_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')


@dataclass(frozen=True)
class VlgExecutionAuthorization:
    '''Auditable identifiers accepted at the no-motion authorization gate.'''

    plan_id: str
    execution_scene_contract_sha256: str
    tool0_runtime_calibration_id: str
    runtime_session_id: str
    confirmation_phrase: str


def confirmation_phrase(plan_id: str, contract_sha256: str) -> str:
    '''Return the exact phrase shown by the official interactive CLI.'''

    plan = str(plan_id).strip()
    digest = str(contract_sha256).strip().lower()
    if not plan or any(character.isspace() for character in plan):
        raise ValueError('VLG execution plan_id is invalid')
    if not _SHA256_RE.fullmatch(digest):
        raise ValueError('VLG execution scene contract SHA-256 is invalid')
    return f'{VLG_UNITY_CONFIRM_PREFIX} {plan} {digest}'


def authorize_vlg_unity_execution(
    *,
    feature_enabled: bool,
    backend: str,
    execution_ready: bool,
    scene_collision_sync_ok: bool,
    execution_scene_coverage_ok: bool,
    tool0_calibration_ok: bool,
    robot_type: str,
    runtime_environment: str,
    runtime_session_id: str,
    prepared_runtime_session_id: str,
    plan_id: str,
    prepared_contract_sha256: str,
    requested_contract_sha256: str,
    prepared_tool0_calibration_id: str,
    requested_tool0_calibration_id: str,
    live_tool0_calibration_id: str,
    confirm_unity_simulation: bool,
    supplied_confirmation_phrase: str,
) -> VlgExecutionAuthorization:
    '''Require all VLG execution evidence before any actuator/evaluation call.

    ``runtime_environment`` is intentionally exact.  Merely reporting a robot
    type containing the word ``Unity`` is insufficient to open this path on a
    hardware bridge or on an older server that does not implement the guarded
    execution contract.
    '''

    if not feature_enabled:
        raise ValueError('controlled VLG Unity execution is disabled by configuration')
    if str(backend).strip().lower() != 'vlg':
        raise ValueError('VLG Unity authorization accepts VLG plans only')
    if not execution_ready:
        raise ValueError('prepared VLG plan is not marked execution-ready')
    if not scene_collision_sync_ok or not execution_scene_coverage_ok:
        raise ValueError('prepared VLG plan has no execution-grade scene coverage')
    if not tool0_calibration_ok:
        raise ValueError('runtime multi-pose tool0 calibration is not live')
    if robot_type != 'UR3_Unity':
        raise ValueError('controlled VLG execution is restricted to UR3_Unity')
    if runtime_environment != 'unity_editor_simulation':
        raise ValueError(
            'controlled VLG execution requires an explicit Unity Editor simulation runtime'
        )

    live_session = str(runtime_session_id).strip()
    prepared_session = str(prepared_runtime_session_id).strip()
    if not live_session or live_session != prepared_session:
        raise ValueError('Unity runtime session changed after VLG Prepare')

    prepared_contract = str(prepared_contract_sha256).strip().lower()
    requested_contract = str(requested_contract_sha256).strip().lower()
    expected_phrase = confirmation_phrase(plan_id, prepared_contract)
    if requested_contract != prepared_contract:
        raise ValueError('requested execution scene contract does not match the frozen plan')

    prepared_calibration = str(prepared_tool0_calibration_id).strip()
    requested_calibration = str(requested_tool0_calibration_id).strip()
    live_calibration = str(live_tool0_calibration_id).strip()
    if (
        not prepared_calibration
        or requested_calibration != prepared_calibration
        or live_calibration != prepared_calibration
    ):
        raise ValueError('tool0 calibration ID does not match the frozen plan and live session')
    if confirm_unity_simulation is not True:
        raise ValueError('explicit Unity simulation confirmation is required')
    supplied = str(supplied_confirmation_phrase)
    if supplied != expected_phrase:
        raise ValueError('VLG Unity execution confirmation phrase does not match exactly')

    return VlgExecutionAuthorization(
        plan_id=str(plan_id).strip(),
        execution_scene_contract_sha256=prepared_contract,
        tool0_runtime_calibration_id=prepared_calibration,
        runtime_session_id=live_session,
        confirmation_phrase=expected_phrase,
    )
