import dataclasses
import base64
import hashlib
import unittest

from robot_grasp_orchestrator.environment_cloud import EnvironmentObservation
from robot_grasp_orchestrator.execution_scene_contract import (
    ASSOCIATION_GEOMETRY_SOURCE,
    ASSOCIATION_POLICY,
    ATTACHED_MOTION_POLICY,
    EXECUTION_OCCUPANCY_SOURCE,
    EXECUTION_OCCUPANCY_TARGET_POLICY,
    MONITOR_TTL_SEC,
    MONITOR_TRACKING_SCOPE,
    ExecutionOccupancyBinding,
    ExecutionSceneContractError,
    ExecutionSceneGuard,
    FrozenGraspAssociation,
    SceneMonitorCheckpoint,
    SceneMonitorCompletion,
    SceneMonitorLease,
    build_execution_scene_contract,
    execution_occupancy_receipt_sha256,
    frozen_association_receipt_sha256,
    frozen_candidate_contract_sha256,
    monitor_checkpoint_receipt_sha256,
    monitor_begin_receipt_sha256,
    monitor_end_receipt_sha256,
    require_robot_start_match,
    require_runtime_binding,
    validate_execution_scene_contract,
)
from robot_grasp_orchestrator.execution_scene_exchange import (
    PACKED_BYTES,
    TargetExcludedOccupancySnapshot,
    as_environment_observation,
    make_begin_monitor_request,
    occupancy_cloud_sha256,
    occupied_voxel_centers,
    validate_association_exchange,
    validate_begin_monitor_exchange,
)


def _sha_lines(*values):
    return hashlib.sha256(
        '\n'.join(str(value) for value in values).encode('utf-8')
    ).hexdigest()


def _association(**changes):
    values = dict(
        association_id='assoc-' + '0' * 32,
        object_handle='obj-0123456789abcdef0123456789abcdef',
        receipt_sha256='0' * 64,
        candidate_contract_sha256='0' * 64,
        plan_id='plan-001',
        candidate_id='candidate-rank-3',
        frame_id='rgbd-0001',
        scene_revision=7,
        scene_lease_id='a' * 32,
        scene_lease_receipt_sha256='3' * 64,
        scene_fingerprint_sha256='4' * 64,
        source_occupancy_snapshot_id='occ-0123456789abcdef01234567',
        source_occupancy_receipt_sha256='6' * 64,
        source_occupancy_sha256='5' * 64,
        source_occupancy_profile_id='base_workspace_20mm_v2',
        tracked_collision_geometry_count=11,
        runtime_session_id='b' * 32,
        grasp_center_base_um=(400000, 0, 200000),
        approach_q1e6=(0, 0, -1000000),
        closing_q1e6=(0, 1000000, 0),
        gripper_width_um=60000,
        geometry_source=ASSOCIATION_GEOMETRY_SOURCE,
        association_policy=ASSOCIATION_POLICY,
        candidate_frozen_before_association=True,
        unique_geometry_match=True,
        semantic_identity_used=False,
        ground_truth_used=False,
    )
    values.update(changes)
    association = FrozenGraspAssociation(**values)
    if 'candidate_contract_sha256' not in changes:
        association = dataclasses.replace(
            association,
            candidate_contract_sha256=frozen_candidate_contract_sha256(association),
        )
    if 'receipt_sha256' not in changes:
        association = dataclasses.replace(
            association,
            receipt_sha256=frozen_association_receipt_sha256(association),
        )
    return association


def _wire_association_exchange():
    '''Return one response shaped exactly like Unity 1.0's association DTO.'''

    association = _association()
    request = {
        'schema_version': 1,
        'runtime_session_id': association.runtime_session_id,
        'lease_id': association.scene_lease_id,
        'frame_id': association.frame_id,
        'scene_revision': association.scene_revision,
        'lease_receipt_sha256': association.scene_lease_receipt_sha256,
        'scene_fingerprint_sha256': association.scene_fingerprint_sha256,
        'tracked_collision_geometry_count': (
            association.tracked_collision_geometry_count
        ),
        'occupancy_snapshot_id': association.source_occupancy_snapshot_id,
        'occupancy_receipt_sha256': (
            association.source_occupancy_receipt_sha256
        ),
        'occupancy_sha256': association.source_occupancy_sha256,
        'occupancy_profile_id': association.source_occupancy_profile_id,
        'candidate_id': association.candidate_id,
        'grasp_center_base_m': [0.4, 0.0, 0.2],
        'approach_base': [0.0, 0.0, -1.0],
        'closing_base': [0.0, 1.0, 0.0],
        'gripper_width_m': 0.06,
    }
    response = {
        'schema_version': 1,
        'association_id': association.association_id,
        'object_handle': association.object_handle,
        'association_receipt_sha256': association.receipt_sha256,
        'runtime_session_id': association.runtime_session_id,
        'lease_id': association.scene_lease_id,
        'frame_id': association.frame_id,
        'scene_revision': association.scene_revision,
        'lease_receipt_sha256': association.scene_lease_receipt_sha256,
        'scene_fingerprint_sha256': association.scene_fingerprint_sha256,
        'tracked_collision_geometry_count': (
            association.tracked_collision_geometry_count
        ),
        'occupancy_snapshot_id': association.source_occupancy_snapshot_id,
        'occupancy_receipt_sha256': (
            association.source_occupancy_receipt_sha256
        ),
        'occupancy_sha256': association.source_occupancy_sha256,
        'occupancy_profile_id': association.source_occupancy_profile_id,
        'candidate_id': association.candidate_id,
        'candidate_contract_sha256': association.candidate_contract_sha256,
        'grasp_center_base_um': list(association.grasp_center_base_um),
        'approach_q1e6': list(association.approach_q1e6),
        'closing_q1e6': list(association.closing_q1e6),
        'gripper_width_um': association.gripper_width_um,
        'geometry_source': association.geometry_source,
        'association_policy': association.association_policy,
        'ambiguous': False,
    }
    return association, request, response


def _wire_begin_exchange(association):
    '''Return the final Unity 1.0 begin-monitor + nested occupancy shape.'''

    monitor_id = 'mon-' + 'c' * 32
    packed = bytearray(PACKED_BYTES)
    packed[0] = 0x80
    packed = bytes(packed)
    data_sha = hashlib.sha256(packed).hexdigest()
    snapshot_id = 'exec-occ-' + _sha_lines(
        'execution-target-excluded-occupancy-id-v1',
        monitor_id,
        data_sha,
        'base_workspace_20mm_v2',
    )[:24]
    occupancy_receipt = _sha_lines(
        'execution-target-excluded-occupancy-v1',
        snapshot_id,
        monitor_id,
        association.association_id,
        association.receipt_sha256,
        association.object_handle,
        association.scene_lease_id,
        association.frame_id,
        association.scene_revision,
        association.scene_lease_receipt_sha256,
        association.scene_fingerprint_sha256,
        association.tracked_collision_geometry_count,
        'base_workspace_20mm_v2',
        'base_link',
        'bitpack_msb_x_fastest_y_then_z',
        100, 100, 115, 1150000,
        1, 10, 1, data_sha,
        'unity_physics_collider_conservative_voxelization',
        'fixed_base_grid_all_enabled_non_robot_nontrigger_colliders',
        'excludes_server_associated_frozen_target_subtree_no_identity_export',
        '1', '0', '1', '1', '1',
    )
    occupancy = {
        'schema_version': 1,
        'occupancy_snapshot_id': snapshot_id,
        'lease_id': association.scene_lease_id,
        'frame_id': association.frame_id,
        'scene_revision': association.scene_revision,
        'lease_receipt_sha256': association.scene_lease_receipt_sha256,
        'scene_fingerprint_sha256': association.scene_fingerprint_sha256,
        'tracked_collision_geometry_count': 11,
        'profile_id': 'base_workspace_20mm_v2',
        'coordinate_frame': 'base_link',
        'encoding': 'bitpack_msb_x_fastest_y_then_z',
        'resolution_m': 0.02,
        'minimum_xyz_m': [-1.0, -1.0, -0.8],
        'maximum_xyz_m': [1.0, 1.0, 1.5],
        'size_xyz': [100, 100, 115],
        'total_voxel_count': 1150000,
        'occupied_voxel_count': 1,
        'occupancy_data_base64': base64.b64encode(packed).decode('ascii'),
        'occupancy_sha256': data_sha,
        'occupancy_receipt_sha256': occupancy_receipt,
        'source': 'unity_physics_collider_conservative_voxelization',
        'coverage_scope': (
            'fixed_base_grid_all_enabled_non_robot_nontrigger_colliders'
        ),
        'target_policy': (
            'excludes_server_associated_frozen_target_subtree_no_identity_export'
        ),
        'conservative_rasterization': True,
        'all_tracked_colliders_rasterized': False,
        'excluded_collision_geometry_count': 1,
        'rasterized_collision_geometry_count': 10,
        'association_id': association.association_id,
        'association_receipt_sha256': association.receipt_sha256,
        'declared_volume_complete': True,
        'full_scene_occupancy_coverage_ok': True,
        'execution_scene_coverage_ok': True,
    }
    approach_baseline = 'a' * 64
    target_exempt_baseline = 'b' * 64
    monitor_receipt = _sha_lines(
        'execution-scene-monitor-v1',
        monitor_id,
        association.runtime_session_id,
        association.association_id,
        association.receipt_sha256,
        association.object_handle,
        association.scene_lease_id,
        association.frame_id,
        association.scene_revision,
        association.scene_fingerprint_sha256,
        approach_baseline,
        target_exempt_baseline,
        association.tracked_collision_geometry_count,
        association.candidate_id,
        snapshot_id,
        occupancy_receipt,
        data_sha,
        int(MONITOR_TTL_SEC), '1', 250000, '1',
        MONITOR_TRACKING_SCOPE,
        ATTACHED_MOTION_POLICY,
    )
    request = make_begin_monitor_request(association)
    response = {
        'schema_version': 1,
        'monitor_id': monitor_id,
        'monitor_receipt_sha256': monitor_receipt,
        'sequence': 0,
        'active': True,
        'runtime_session_id': association.runtime_session_id,
        'association_id': association.association_id,
        'object_handle': association.object_handle,
        'association_receipt_sha256': association.receipt_sha256,
        'lease_id': association.scene_lease_id,
        'frame_id': association.frame_id,
        'scene_revision': association.scene_revision,
        'scene_fingerprint_sha256': association.scene_fingerprint_sha256,
        'comparison_approach_baseline_fingerprint_sha256': approach_baseline,
        'comparison_target_exempt_baseline_fingerprint_sha256': (
            target_exempt_baseline
        ),
        'tracked_collision_geometry_count': 11,
        'candidate_id': association.candidate_id,
        'issued_at_unity_sec': 10.0,
        'ttl_sec': MONITOR_TTL_SEC,
        'internal_audit_continuous': True,
        'maximum_internal_audit_gap_sec': 0.25,
        'motion_interlock_active': True,
        'tracking_scope': MONITOR_TRACKING_SCOPE,
        'attached_motion_policy': ATTACHED_MOTION_POLICY,
        'target_excluded_occupancy': occupancy,
    }
    return request, response


def _occupancy(association=None, **changes):
    association = association or _association()
    values = dict(
        snapshot_id='exec-occ-' + '1' * 24,
        receipt_sha256='0' * 64,
        data_sha256='7' * 64,
        profile_id='base_workspace_20mm_v2',
        occupied_voxel_count=1200,
        total_voxel_count=1150000,
        tracked_collision_geometry_count=11,
        excluded_collision_geometry_count=1,
        rasterized_collision_geometry_count=10,
        monitor_id='mon-' + 'c' * 32,
        object_handle='obj-0123456789abcdef0123456789abcdef',
        association_id='assoc-' + '0' * 32,
        association_receipt_sha256=association.receipt_sha256,
        scene_lease_id='a' * 32,
        scene_lease_receipt_sha256='3' * 64,
        frame_id='rgbd-0001',
        scene_revision=7,
        scene_fingerprint_sha256='4' * 64,
        planning_environment_id='8' * 64,
        planning_receipt_sha256='9' * 64,
        planning_octomap_sha256='c' * 64,
        planning_octomap_serialized_bytes=4096,
        source=EXECUTION_OCCUPANCY_SOURCE,
        target_policy=EXECUTION_OCCUPANCY_TARGET_POLICY,
        conservative_rasterization=True,
        all_non_target_colliders_rasterized=True,
        declared_volume_complete=True,
        associated_target_excluded_only=True,
        execution_scene_coverage_ok=True,
    )
    values.update(changes)
    value = ExecutionOccupancyBinding(**values)
    if 'receipt_sha256' not in changes:
        value = dataclasses.replace(
            value, receipt_sha256=execution_occupancy_receipt_sha256(value)
        )
    return value


def _contract(**changes):
    association = changes.pop('association', _association())
    occupancy = changes.pop('occupancy', _occupancy(association))
    values = dict(
        plan_id='plan-001',
        candidate_id='candidate-rank-3',
        candidate_rank=3,
        frame_id='rgbd-0001',
        scene_revision=7,
        rgb_sha256='d' * 64,
        depth_sha256='e' * 64,
        scene_lease_id='a' * 32,
        scene_lease_receipt_sha256='3' * 64,
        scene_fingerprint_sha256='4' * 64,
        monitor_id='mon-' + 'c' * 32,
        monitor_begin_receipt_sha256='f' * 64,
        association=association,
        occupancy=occupancy,
        trajectory_sweep_sha256='0' * 64,
        trajectory_sweep_sample_count=242,
        trajectory_sweep_max_joint_step_rad=0.05,
        tool_axis_calibration_id='robotplatform-2f140-tool0-v1',
        tool0_runtime_calibration_id='tool0-runtime-v1-' + 'a' * 64,
        runtime_session_id='b' * 32,
        robot_start_joint_names=('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint'),
        robot_start_joint_positions_rad=(0.0, -1.55, 0.04),
        maximum_monitor_gap_sec=0.25,
    )
    explicit_monitor_receipt = 'monitor_begin_receipt_sha256' in changes
    values.update(changes)
    provisional = build_execution_scene_contract(**values)
    if explicit_monitor_receipt:
        return provisional
    provisional_lease = _lease(provisional)
    values['monitor_begin_receipt_sha256'] = monitor_begin_receipt_sha256(
        provisional, provisional_lease
    )
    return build_execution_scene_contract(**values)


def _lease(contract, **changes):
    values = dict(
        monitor_id='mon-' + 'c' * 32,
        begin_receipt_sha256=contract.monitor_begin_receipt_sha256,
        runtime_session_id='b' * 32,
        association_id='assoc-' + '0' * 32,
        association_receipt_sha256=contract.association.receipt_sha256,
        object_handle=contract.association.object_handle,
        frame_id='rgbd-0001',
        initial_scene_revision=7,
        baseline_scene_fingerprint_sha256='4' * 64,
        comparison_approach_baseline_fingerprint_sha256='a' * 64,
        comparison_target_exempt_baseline_fingerprint_sha256='b' * 64,
        issued_at_unity_sec=10.0,
        ttl_sec=MONITOR_TTL_SEC,
        initial_sequence=0,
        tracking_scope=MONITOR_TRACKING_SCOPE,
        attached_motion_policy=ATTACHED_MOTION_POLICY,
        active=True,
    )
    values.update(changes)
    return SceneMonitorLease(**values)


def _checkpoint(contract, guard, *, phase='approach', time_sec=10.05, **changes):
    attached = phase == 'attached_lift'
    comparison_baseline = 'b' * 64 if attached else 'a' * 64
    values = dict(
        sequence=guard.next_sequence,
        receipt_sha256='0' * 64,
        previous_receipt_sha256=guard.previous_receipt_sha256,
        phase=phase,
        arm_motion_requested=not attached,
        valid=True,
        active=True,
        reason='valid',
        bound_scene_revision=7,
        current_scene_revision=7,
        comparison_baseline_fingerprint_sha256=comparison_baseline,
        current_scene_fingerprint_sha256=comparison_baseline,
        baseline_target_excluded_occupancy_sha256='7' * 64,
        current_target_excluded_occupancy_sha256='7' * 64,
        camera_unchanged=True,
        base_unchanged=True,
        environment_geometry_unchanged=True,
        target_geometry_unchanged=True,
        fixed_grid_environment_occupancy_unchanged=True,
        attached_target_present=attached,
        attached_target_matches_association=attached,
        attached_target_motion_exempted=attached,
        remaining_ttl_sec=MONITOR_TTL_SEC - (time_sec - 10.0),
        observed_at_unity_sec=time_sec,
        internal_audit_continuous=True,
        maximum_internal_audit_gap_sec_observed=0.02,
        maximum_internal_audit_gap_us_observed=20000,
        motion_interlock_armed=True,
    )
    values.update(changes)
    provisional = SceneMonitorCheckpoint(**values)
    receipt = monitor_checkpoint_receipt_sha256(
        monitor_id=contract.monitor_id,
        monitor_receipt_sha256=contract.monitor_begin_receipt_sha256,
        previous_receipt_sha256=guard.previous_receipt_sha256,
        checkpoint=provisional,
    )
    return dataclasses.replace(provisional, receipt_sha256=receipt)


def _completion(contract, guard, **changes):
    values = dict(
        final_sequence=guard.next_sequence,
        final_receipt_sha256='0' * 64,
        monitor_id=contract.monitor_id,
        monitor_receipt_sha256=contract.monitor_begin_receipt_sha256,
        runtime_session_id=contract.runtime_session_id,
        association_id=contract.association.association_id,
        ended=True,
        already_ended=False,
        valid=True,
        reason='valid',
        phase='attached_lift',
        current_scene_revision=8,
        comparison_baseline_fingerprint_sha256='b' * 64,
        current_scene_fingerprint_sha256='b' * 64,
        baseline_target_excluded_occupancy_sha256=contract.occupancy.data_sha256,
        current_target_excluded_occupancy_sha256=contract.occupancy.data_sha256,
        camera_unchanged=True,
        base_unchanged=True,
        environment_geometry_unchanged=True,
        target_geometry_unchanged=False,
        fixed_grid_environment_occupancy_unchanged=True,
        attached_target_present=True,
        attached_target_matches_association=True,
        attached_target_motion_exempted=True,
        internal_audit_continuous=True,
        maximum_internal_audit_gap_sec_observed=0.02,
        maximum_internal_audit_gap_us_observed=20000,
        motion_interlock_armed=True,
    )
    values.update(changes)
    completion = SceneMonitorCompletion(**values)
    final_checkpoint = SceneMonitorCheckpoint(
        sequence=completion.final_sequence,
        receipt_sha256='0' * 64,
        previous_receipt_sha256=guard.previous_receipt_sha256,
        phase=completion.phase,
        arm_motion_requested=False,
        valid=completion.valid,
        active=True,
        reason=completion.reason,
        bound_scene_revision=contract.scene_revision,
        current_scene_revision=completion.current_scene_revision,
        comparison_baseline_fingerprint_sha256=(
            completion.comparison_baseline_fingerprint_sha256
        ),
        current_scene_fingerprint_sha256=completion.current_scene_fingerprint_sha256,
        baseline_target_excluded_occupancy_sha256=(
            completion.baseline_target_excluded_occupancy_sha256
        ),
        current_target_excluded_occupancy_sha256=(
            completion.current_target_excluded_occupancy_sha256
        ),
        camera_unchanged=completion.camera_unchanged,
        base_unchanged=completion.base_unchanged,
        environment_geometry_unchanged=completion.environment_geometry_unchanged,
        target_geometry_unchanged=completion.target_geometry_unchanged,
        fixed_grid_environment_occupancy_unchanged=(
            completion.fixed_grid_environment_occupancy_unchanged
        ),
        attached_target_present=completion.attached_target_present,
        attached_target_matches_association=(
            completion.attached_target_matches_association
        ),
        attached_target_motion_exempted=completion.attached_target_motion_exempted,
        remaining_ttl_sec=0.0,
        observed_at_unity_sec=0.0,
        internal_audit_continuous=completion.internal_audit_continuous,
        maximum_internal_audit_gap_sec_observed=(
            completion.maximum_internal_audit_gap_sec_observed
        ),
        maximum_internal_audit_gap_us_observed=(
            completion.maximum_internal_audit_gap_us_observed
        ),
        motion_interlock_armed=completion.motion_interlock_armed,
    )
    final_check = monitor_checkpoint_receipt_sha256(
        monitor_id=contract.monitor_id,
        monitor_receipt_sha256=contract.monitor_begin_receipt_sha256,
        previous_receipt_sha256=guard.previous_receipt_sha256,
        checkpoint=final_checkpoint,
    )
    return dataclasses.replace(
        completion,
        final_receipt_sha256=monitor_end_receipt_sha256(completion, final_check),
    )


class ExecutionSceneContractTests(unittest.TestCase):
    def test_build_is_deterministic_and_fully_validated(self):
        first = _contract()
        second = _contract()
        self.assertEqual(first, second)
        validate_execution_scene_contract(first)
        self.assertTrue(first.execution_ready)

    def test_all_critical_bindings_change_the_digest(self):
        baseline = _contract()
        variants = (
            _contract(candidate_rank=4),
            _contract(rgb_sha256='1' * 64),
            _contract(depth_sha256='2' * 64),
            _contract(trajectory_sweep_sha256='3' * 64),
            _contract(tool0_runtime_calibration_id='tool0-runtime-v1-' + '4' * 64),
            _contract(robot_start_joint_positions_rad=(0.0, -1.54, 0.04)),
        )
        self.assertTrue(all(item.sha256 != baseline.sha256 for item in variants))

    def test_tampered_frozen_contract_is_rejected(self):
        contract = _contract()
        changed = dataclasses.replace(contract, candidate_id='candidate-rank-4')
        with self.assertRaisesRegex(ExecutionSceneContractError, 'mismatch') as caught:
            validate_execution_scene_contract(changed)
        self.assertIn(caught.exception.code, {'BINDING_MISMATCH', 'CONTRACT_DIGEST_MISMATCH'})

    def test_association_must_follow_candidate_freeze_and_be_unique(self):
        with self.assertRaises(ExecutionSceneContractError) as caught:
            _contract(association=_association(candidate_frozen_before_association=False))
        self.assertEqual(caught.exception.code, 'CANDIDATE_NOT_FROZEN')
        with self.assertRaises(ExecutionSceneContractError) as caught:
            _contract(association=_association(unique_geometry_match=False))
        self.assertEqual(caught.exception.code, 'AMBIGUOUS_ASSOCIATION')

    def test_semantics_and_ground_truth_are_forbidden(self):
        for field in ('semantic_identity_used', 'ground_truth_used'):
            with self.subTest(field=field), self.assertRaises(ExecutionSceneContractError) as caught:
                _contract(association=_association(**{field: True}))
            self.assertEqual(caught.exception.code, 'FORBIDDEN_IDENTITY_INPUT')

    def test_association_cannot_switch_candidate_frame_lease_or_runtime(self):
        changes = {
            'candidate_id': 'candidate-rank-4',
            'frame_id': 'rgbd-0002',
            'scene_lease_id': '9' * 32,
            'runtime_session_id': '8' * 32,
        }
        for field, value in changes.items():
            with self.subTest(field=field), self.assertRaises(ExecutionSceneContractError) as caught:
                _contract(association=_association(**{field: value}))
            self.assertEqual(caught.exception.code, 'BINDING_MISMATCH')

    def test_execution_occupancy_must_bind_same_association_and_scene(self):
        for field, value in (
            ('association_id', 'assoc-' + 'f' * 32),
            ('scene_revision', 8),
            ('frame_id', 'rgbd-0002'),
        ):
            with self.subTest(field=field), self.assertRaises(ExecutionSceneContractError) as caught:
                _contract(occupancy=_occupancy(**{field: value}))
            self.assertEqual(caught.exception.code, 'BINDING_MISMATCH')

    def test_execution_occupancy_fails_closed_on_every_coverage_gate(self):
        gates = (
            'conservative_rasterization',
            'all_non_target_colliders_rasterized',
            'declared_volume_complete',
            'associated_target_excluded_only',
            'execution_scene_coverage_ok',
        )
        for gate in gates:
            with self.subTest(gate=gate), self.assertRaises(ExecutionSceneContractError) as caught:
                _contract(occupancy=_occupancy(**{gate: False}))
            self.assertEqual(caught.exception.code, 'INCOMPLETE_SCENE_COVERAGE')

    def test_target_exclusion_policy_is_exact(self):
        with self.assertRaises(ExecutionSceneContractError) as caught:
            _contract(occupancy=_occupancy(target_policy='client_supplied_handle'))
        self.assertEqual(caught.exception.code, 'UNSAFE_TARGET_POLICY')

    def test_trajectory_sweep_must_be_dense_and_bounded(self):
        for arguments, expected in (
            ({'trajectory_sweep_max_joint_step_rad': 0.051}, 'TRAJECTORY_SWEEP_TOO_SPARSE'),
            ({'trajectory_sweep_sample_count': 1}, 'INVALID_INTEGER'),
            ({'trajectory_sweep_sample_count': 10001}, 'TRAJECTORY_SWEEP_TOO_LARGE'),
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ExecutionSceneContractError) as caught:
                _contract(**arguments)
            self.assertEqual(caught.exception.code, expected)

    def test_runtime_and_robot_start_revalidation(self):
        contract = _contract()
        require_runtime_binding(
            contract,
            runtime_session_id='b' * 32,
            tool_axis_calibration_id='robotplatform-2f140-tool0-v1',
            tool0_runtime_calibration_id='tool0-runtime-v1-' + 'a' * 64,
        )
        error = require_robot_start_match(
            contract,
            ('elbow_joint', 'shoulder_pan_joint', 'shoulder_lift_joint'),
            (0.0405, 0.0005, -1.5505),
            tolerance_rad=0.001,
        )
        self.assertAlmostEqual(error, 0.0005)

    def test_runtime_restart_and_robot_start_change_are_rejected(self):
        contract = _contract()
        with self.assertRaises(ExecutionSceneContractError) as caught:
            require_runtime_binding(
                contract,
                runtime_session_id='8' * 32,
                tool_axis_calibration_id='robotplatform-2f140-tool0-v1',
                tool0_runtime_calibration_id='tool0-runtime-v1-' + 'a' * 64,
            )
        self.assertEqual(caught.exception.code, 'RUNTIME_BINDING_CHANGED')
        with self.assertRaises(ExecutionSceneContractError) as caught:
            require_robot_start_match(
                contract,
                contract.robot_start_joint_names,
                (0.0, -1.50, 0.04),
                tolerance_rad=0.001,
            )
        self.assertEqual(caught.exception.code, 'ROBOT_START_CHANGED')

    def test_contract_schema_has_no_semantic_or_ground_truth_selection_fields(self):
        names = set(ExecutionOccupancyBinding.__dataclass_fields__)
        names.update(FrozenGraspAssociation.__dataclass_fields__)
        names.update(_contract().__dataclass_fields__)
        forbidden = {'object_name', 'tag', 'semantic_label', 'ground_truth_transform'}
        self.assertTrue(names.isdisjoint(forbidden))


class ExecutionSceneGuardTests(unittest.TestCase):
    def setUp(self):
        self.contract = _contract()
        self.guard = ExecutionSceneGuard(self.contract, _lease(self.contract))

    def accept_approach(self, time_sec=10.05, **changes):
        checkpoint = _checkpoint(
            self.contract, self.guard, phase='approach', time_sec=time_sec, **changes
        )
        self.guard.accept(checkpoint)
        return checkpoint

    def test_happy_path_accepts_approach_then_server_bound_attached_lift(self):
        self.accept_approach()
        lift = _checkpoint(
            self.contract,
            self.guard,
            phase='attached_lift',
            time_sec=10.10,
            current_scene_revision=8,
            current_scene_fingerprint_sha256='b' * 64,
            target_geometry_unchanged=False,
            attached_target_motion_exempted=True,
        )
        self.guard.accept(lift)
        self.guard.finish(_completion(self.contract, self.guard))
        self.assertTrue(self.guard.complete)
        self.assertEqual(self.guard.phase_counts, {'approach': 1, 'attached_lift': 1})

    def test_sequence_replay_skip_and_receipt_chain_break_are_rejected(self):
        first = _checkpoint(self.contract, self.guard)
        for changed in (
            dataclasses.replace(first, sequence=2),
            dataclasses.replace(first, previous_receipt_sha256='8' * 64),
        ):
            with self.subTest(changed=changed), self.assertRaises(ExecutionSceneContractError):
                self.guard.accept(changed)

    def test_forged_checkpoint_receipt_is_rejected(self):
        checkpoint = _checkpoint(self.contract, self.guard)
        with self.assertRaises(ExecutionSceneContractError) as caught:
            self.guard.accept(dataclasses.replace(checkpoint, receipt_sha256='8' * 64))
        self.assertEqual(caught.exception.code, 'MONITOR_RECEIPT_MISMATCH')
        self.assertEqual(self.guard.next_sequence, 1)
        self.assertEqual(
            self.guard.previous_receipt_sha256,
            self.guard.lease.begin_receipt_sha256,
        )

    def test_monitor_rejection_is_an_immediate_abort(self):
        checkpoint = _checkpoint(
            self.contract, self.guard, valid=False, reason='camera_changed'
        )
        with self.assertRaises(ExecutionSceneContractError) as caught:
            self.guard.accept(checkpoint)
        self.assertEqual(caught.exception.code, 'SCENE_MONITOR_REJECTED')
        self.assertEqual(self.guard.next_sequence, 2)
        self.assertEqual(self.guard.previous_receipt_sha256, checkpoint.receipt_sha256)

    def test_authenticated_policy_failure_advances_only_cleanup_cursor(self):
        checkpoint = _checkpoint(
            self.contract,
            self.guard,
            current_scene_fingerprint_sha256='8' * 64,
        )
        with self.assertRaises(ExecutionSceneContractError) as caught:
            self.guard.accept(checkpoint)
        self.assertEqual(caught.exception.code, 'UNAUTHORIZED_SCENE_CHANGE')
        self.assertEqual(self.guard.next_sequence, 2)
        self.assertEqual(self.guard.previous_receipt_sha256, checkpoint.receipt_sha256)
        self.assertEqual(self.guard.phase_counts, {'approach': 0, 'attached_lift': 0})

    def test_plan_only_preflight_does_not_arm_then_execute_can_arm(self):
        preflight = _checkpoint(
            self.contract,
            self.guard,
            time_sec=10.05,
            arm_motion_requested=False,
            motion_interlock_armed=False,
        )
        self.guard.accept(preflight)
        execute_arm = _checkpoint(
            self.contract,
            self.guard,
            time_sec=10.10,
            arm_motion_requested=True,
            motion_interlock_armed=True,
        )
        self.guard.accept(execute_arm)

    def test_internal_audit_gap_above_profile_is_rejected(self):
        checkpoint = _checkpoint(
            self.contract,
            self.guard,
            maximum_internal_audit_gap_sec_observed=0.251,
            maximum_internal_audit_gap_us_observed=251000,
        )
        with self.assertRaises(ExecutionSceneContractError) as caught:
            self.guard.accept(checkpoint)
        self.assertEqual(caught.exception.code, 'CONTINUOUS_AUDIT_UNAVAILABLE')

    def test_revision_cannot_regress(self):
        checkpoint = _checkpoint(self.contract, self.guard, current_scene_revision=6)
        with self.assertRaises(ExecutionSceneContractError) as caught:
            self.guard.accept(checkpoint)
        self.assertEqual(caught.exception.code, 'SCENE_REVISION_REGRESSED')

    def test_any_environment_change_is_rejected_in_both_phases(self):
        fields = (
            'camera_unchanged',
            'base_unchanged',
            'environment_geometry_unchanged',
            'fixed_grid_environment_occupancy_unchanged',
        )
        for field in fields:
            guard = ExecutionSceneGuard(self.contract, _lease(self.contract))
            checkpoint = _checkpoint(self.contract, guard, **{field: False})
            with self.subTest(field=field), self.assertRaises(ExecutionSceneContractError) as caught:
                guard.accept(checkpoint)
            self.assertEqual(caught.exception.code, 'UNAUTHORIZED_SCENE_CHANGE')

    def test_target_change_before_attachment_is_rejected(self):
        checkpoint = _checkpoint(
            self.contract,
            self.guard,
            current_scene_revision=8,
            current_scene_fingerprint_sha256='8' * 64,
            target_geometry_unchanged=False,
        )
        with self.assertRaises(ExecutionSceneContractError) as caught:
            self.guard.accept(checkpoint)
        self.assertEqual(caught.exception.code, 'UNAUTHORIZED_SCENE_CHANGE')

    def test_client_cannot_claim_attachment_without_server_match(self):
        self.accept_approach()
        for changes, code in (
            ({'attached_target_present': False}, 'ATTACHED_TARGET_MISSING'),
            ({'attached_target_matches_association': False}, 'ATTACHED_TARGET_MISMATCH'),
        ):
            guard = ExecutionSceneGuard(self.contract, _lease(self.contract))
            first = _checkpoint(self.contract, guard)
            guard.accept(first)
            checkpoint = _checkpoint(
                self.contract, guard, phase='attached_lift', time_sec=10.10, **changes
            )
            with self.subTest(changes=changes), self.assertRaises(ExecutionSceneContractError) as caught:
                guard.accept(checkpoint)
            self.assertEqual(caught.exception.code, code)

    def test_attached_exemption_is_server_policy_not_a_motion_detector(self):
        self.accept_approach()
        checkpoint = _checkpoint(
            self.contract,
            self.guard,
            phase='attached_lift',
            time_sec=10.10,
            target_geometry_unchanged=True,
            attached_target_motion_exempted=True,
        )
        self.guard.accept(checkpoint)

        guard = ExecutionSceneGuard(self.contract, _lease(self.contract))
        guard.accept(_checkpoint(self.contract, guard))
        checkpoint = _checkpoint(
            self.contract,
            guard,
            phase='attached_lift',
            time_sec=10.10,
            target_geometry_unchanged=True,
            attached_target_motion_exempted=False,
        )
        with self.assertRaises(ExecutionSceneContractError) as caught:
            guard.accept(checkpoint)
        self.assertEqual(caught.exception.code, 'ATTACHED_EXEMPTION_INCONSISTENT')

    def test_attached_lift_uses_the_target_exempt_comparison_fingerprint(self):
        self.accept_approach()
        checkpoint = _checkpoint(
            self.contract,
            self.guard,
            phase='attached_lift',
            time_sec=10.10,
            current_scene_fingerprint_sha256='8' * 64,
            target_geometry_unchanged=False,
        )
        with self.assertRaises(ExecutionSceneContractError) as caught:
            self.guard.accept(checkpoint)
        self.assertEqual(caught.exception.code, 'UNAUTHORIZED_SCENE_CHANGE')

    def test_phase_cannot_skip_or_move_backwards(self):
        lift = _checkpoint(
            self.contract, self.guard, phase='attached_lift', time_sec=10.05
        )
        with self.assertRaises(ExecutionSceneContractError) as caught:
            self.guard.accept(lift)
        self.assertEqual(caught.exception.code, 'MONITOR_PHASE_ORDER')
        self.accept_approach()
        lift = _checkpoint(self.contract, self.guard, phase='attached_lift', time_sec=10.10)
        self.guard.accept(lift)
        approach_again = _checkpoint(self.contract, self.guard, time_sec=10.15)
        with self.assertRaises(ExecutionSceneContractError) as caught:
            self.guard.accept(approach_again)
        self.assertEqual(caught.exception.code, 'MONITOR_PHASE_ORDER')

    def test_rpc_gap_uses_unity_sticky_audit_but_time_must_be_monotonic(self):
        # Unity audits every rendered frame and keeps failures sticky. Segment
        # RPCs therefore need not compete with trajectory traffic at 10 Hz.
        guard = ExecutionSceneGuard(self.contract, _lease(self.contract))
        first = _checkpoint(self.contract, guard, time_sec=10.20)
        guard.accept(first)
        later = _checkpoint(self.contract, guard, time_sec=10.50)
        guard.accept(later)

        guard = ExecutionSceneGuard(self.contract, _lease(self.contract))
        unchanged_time = _checkpoint(self.contract, guard, time_sec=10.0)
        with self.assertRaises(ExecutionSceneContractError) as caught:
            guard.accept(unchanged_time)
        self.assertEqual(caught.exception.code, 'MONITOR_TIME_NOT_MONOTONIC')

    def test_ttl_must_be_live_and_monotonically_decrease(self):
        for remaining in (0.0, MONITOR_TTL_SEC):
            guard = ExecutionSceneGuard(self.contract, _lease(self.contract))
            checkpoint = _checkpoint(
                self.contract, guard, remaining_ttl_sec=remaining
            )
            with self.subTest(remaining=remaining), self.assertRaises(ExecutionSceneContractError) as caught:
                guard.accept(checkpoint)
            self.assertEqual(caught.exception.code, 'MONITOR_TTL_INVALID')

    def test_finish_requires_both_phases_and_is_one_shot(self):
        self.accept_approach()
        completion = _completion(self.contract, self.guard)
        with self.assertRaises(ExecutionSceneContractError) as caught:
            self.guard.finish(completion)
        self.assertEqual(caught.exception.code, 'MONITOR_COVERAGE_INCOMPLETE')

    def test_forged_end_receipt_is_rejected(self):
        self.accept_approach()
        lift = _checkpoint(
            self.contract,
            self.guard,
            phase='attached_lift',
            time_sec=10.10,
            current_scene_revision=8,
            current_scene_fingerprint_sha256='b' * 64,
            target_geometry_unchanged=False,
            attached_target_motion_exempted=True,
        )
        self.guard.accept(lift)
        completion = dataclasses.replace(
            _completion(self.contract, self.guard), final_receipt_sha256='0' * 64
        )
        with self.assertRaises(ExecutionSceneContractError) as caught:
            self.guard.finish(completion)
        self.assertEqual(caught.exception.code, 'MONITOR_END_RECEIPT_MISMATCH')

    def test_wrong_monitor_binding_is_rejected_before_motion(self):
        for field, value in (
            ('runtime_session_id', '8' * 32),
            ('association_id', 'assoc-' + 'f' * 32),
            ('initial_scene_revision', 8),
            ('tracking_scope', 'partial'),
        ):
            with self.subTest(field=field), self.assertRaises(ExecutionSceneContractError):
                ExecutionSceneGuard(
                    self.contract, _lease(self.contract, **{field: value})
                )


class ExecutionOccupancyExchangeTests(unittest.TestCase):
    @staticmethod
    def snapshot():
        packed = bytearray(PACKED_BYTES)
        packed[0] = 0x80
        return TargetExcludedOccupancySnapshot(
            snapshot_id='exec-occ-' + '1' * 24,
            receipt_sha256='2' * 64,
            data_sha256=hashlib.sha256(bytes(packed)).hexdigest(),
            packed_data=bytes(packed),
            occupied_voxel_count=1,
            total_voxel_count=1150000,
            tracked_collision_geometry_count=2,
            excluded_collision_geometry_count=1,
            rasterized_collision_geometry_count=1,
            profile_id='base_workspace_20mm_v2',
            lease_id='a' * 32,
            lease_receipt_sha256='3' * 64,
            frame_id='rgbd-0001',
            scene_revision=7,
            scene_fingerprint_sha256='4' * 64,
            monitor_id='mon-' + '5' * 32,
            association_id='assoc-' + '6' * 32,
            association_receipt_sha256='7' * 64,
            object_handle='obj-' + '8' * 32,
        )

    @staticmethod
    def source(scene_revision=7):
        return EnvironmentObservation(
            environment_id='9' * 64,
            source_frame_id='rgbd-0001',
            source_scene_revision=scene_revision,
            source_depth_sha256='a' * 64,
            target_mask_sha256='b' * 64,
            optical_frame_id='camera_optical',
            base_frame_id='base_link',
            base_from_optical=tuple(float(index % 5 == 0) for index in range(16)),
            voxel_size_m=0.01,
            min_depth_m=0.1,
            max_depth_m=2.0,
            target_padding_px=2,
            valid_depth_pixel_count=100,
            invalid_depth_pixel_count=0,
            range_rejected_pixel_count=0,
            predicted_target_pixel_count=10,
            excluded_target_pixel_count=10,
            occupied_voxel_count=1,
            cloud_sha256='c' * 64,
            points_optical_xyz_m=((0.0, 0.0, 1.0),),
            target_surface_sha256='d' * 64,
            target_surface_points_base_xyz_m=((0.1, 0.2, 0.3),),
        )

    def test_decodes_x_fastest_msb_first_center_and_cloud_hash(self):
        points = occupied_voxel_centers(self.snapshot())
        self.assertEqual(points, ((-0.99, -0.99, -0.79),))
        self.assertEqual(len(occupancy_cloud_sha256(points)), 64)

    def test_environment_observation_declares_post_freeze_anonymous_exclusion(self):
        observation = as_environment_observation(self.snapshot(), self.source())
        self.assertEqual(
            observation.object_partitioning,
            'post_freeze_anonymous_unity_target_exclusion',
        )
        self.assertFalse(observation.semantic_labels_present)
        self.assertEqual(observation.optical_frame_id, 'base_link')

    def test_environment_conversion_rejects_scene_revision_substitution(self):
        with self.assertRaises(ExecutionSceneContractError) as caught:
            as_environment_observation(self.snapshot(), self.source(scene_revision=8))
        self.assertEqual(caught.exception.code, 'EXECUTION_OCCUPANCY_BINDING_MISMATCH')

    def test_final_unity_association_wire_shape_and_receipts(self):
        expected, request, response = _wire_association_exchange()
        actual = validate_association_exchange(
            request,
            response,
            plan_id=expected.plan_id,
            candidate_frozen=True,
        )
        self.assertEqual(actual, expected)

        # JSON ``true`` compares equal to integer 1 in Python; wire parsing
        # must still reject it as the wrong JSON type.
        invalid = dict(request, schema_version=True)
        with self.assertRaises(ExecutionSceneContractError):
            validate_association_exchange(
                invalid,
                response,
                plan_id=expected.plan_id,
                candidate_frozen=True,
            )

    def test_final_unity_begin_wire_shape_and_anonymous_occupancy(self):
        association, _, _ = _wire_association_exchange()
        request, response = _wire_begin_exchange(association)
        lease, snapshot = validate_begin_monitor_exchange(
            request, response, association
        )
        self.assertEqual(lease.monitor_id, response['monitor_id'])
        self.assertEqual(snapshot.association_id, association.association_id)
        self.assertEqual(snapshot.occupied_voxel_count, 1)

        leaked = dict(response['target_excluded_occupancy'], object_name='Cube')
        invalid = dict(response, target_excluded_occupancy=leaked)
        with self.assertRaises(ExecutionSceneContractError) as caught:
            validate_begin_monitor_exchange(request, invalid, association)
        self.assertEqual(caught.exception.code, 'WIRE_FIELDS_MISMATCH')

    def test_wire_integer_and_guard_boolean_types_are_strict(self):
        association, _, _ = _wire_association_exchange()
        request, response = _wire_begin_exchange(association)
        invalid = dict(response, sequence=False)
        with self.assertRaises(ExecutionSceneContractError):
            validate_begin_monitor_exchange(request, invalid, association)

        contract = _contract()
        guard = ExecutionSceneGuard(contract, _lease(contract))
        checkpoint = _checkpoint(contract, guard, active=1)
        with self.assertRaises(ExecutionSceneContractError) as caught:
            guard.accept(checkpoint)
        self.assertEqual(caught.exception.code, 'INVALID_BOOLEAN')

    def test_core_contract_rejects_non_unity_opaque_id_shapes(self):
        with self.assertRaises(ExecutionSceneContractError) as caught:
            _contract(association=_association(association_id='assoc-' + '1' * 24))
        self.assertEqual(caught.exception.code, 'INVALID_ID')


if __name__ == '__main__':
    unittest.main()
