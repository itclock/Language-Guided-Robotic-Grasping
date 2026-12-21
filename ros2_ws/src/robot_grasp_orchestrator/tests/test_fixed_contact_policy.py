'''No GPU, Unity process or motion is needed for diagnostic policy tests.'''
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
import math
import struct
from types import SimpleNamespace
import unittest

from robot_grasp_orchestrator.execution_scene_contract import (
    ATTACHED_MOTION_POLICY, MONITOR_TRACKING_SCOPE, SceneMonitorCheckpoint,
    SceneMonitorCompletion, monitor_checkpoint_receipt_sha256, monitor_end_receipt_sha256,
)
from robot_grasp_orchestrator.fixed_contact_policy import (
    DiagnosticMonitor, load_fixture_bytes, trajectory_digest, same_float32_configuration, compose_pose_chain,
)


def monitor():
    lease = SimpleNamespace(monitor_id='mon-' + '1' * 32, begin_receipt_sha256='2' * 64,
        runtime_session_id='3' * 32, association_id='assoc-' + '4' * 32,
        initial_scene_revision=7, issued_at_unity_sec=10., ttl_sec=120.,
        comparison_approach_baseline_fingerprint_sha256='5' * 64,
        comparison_target_exempt_baseline_fingerprint_sha256='6' * 64)
    return DiagnosticMonitor(lease, SimpleNamespace(data_sha256='7' * 64))


def checkpoint(guard, request, **changes):
    attached = request['phase'] == 'attached_lift'
    baseline = (guard.lease.comparison_target_exempt_baseline_fingerprint_sha256 if attached
                else guard.lease.comparison_approach_baseline_fingerprint_sha256)
    value = SceneMonitorCheckpoint(sequence=guard.sequence + 1, receipt_sha256='0' * 64,
        previous_receipt_sha256=guard.receipt, phase=request['phase'],
        arm_motion_requested=request['arm_motion'], valid=True, active=True, reason='valid',
        bound_scene_revision=7, current_scene_revision=7,
        comparison_baseline_fingerprint_sha256=baseline, current_scene_fingerprint_sha256=baseline,
        baseline_target_excluded_occupancy_sha256='7' * 64, current_target_excluded_occupancy_sha256='7' * 64,
        camera_unchanged=True, base_unchanged=True, environment_geometry_unchanged=True,
        target_geometry_unchanged=True, fixed_grid_environment_occupancy_unchanged=True,
        attached_target_present=attached, attached_target_matches_association=attached,
        attached_target_motion_exempted=attached, remaining_ttl_sec=guard.remaining - 0.25,
        observed_at_unity_sec=10.25, motion_interlock_armed=guard.armed or request['arm_motion'])
    value = replace(value, **changes)
    digest = monitor_checkpoint_receipt_sha256(monitor_id=guard.lease.monitor_id,
        monitor_receipt_sha256=guard.lease.begin_receipt_sha256,
        previous_receipt_sha256=guard.receipt, checkpoint=value)
    value = replace(value, receipt_sha256=digest)
    data = asdict(value)
    data.pop('previous_receipt_sha256')
    data.pop('observed_at_unity_sec')
    data['check_receipt_sha256'] = data.pop('receipt_sha256')
    data['comparison_current_fingerprint_sha256'] = data.pop('current_scene_fingerprint_sha256')
    data.update(schema_version=1, monitor_id=guard.lease.monitor_id,
        monitor_receipt_sha256=guard.lease.begin_receipt_sha256,
        runtime_session_id=guard.lease.runtime_session_id, association_id=guard.lease.association_id)
    return data, value


def completion(guard, phase, valid=True):
    request = dict(phase=phase, arm_motion=False)
    wire, final_check = checkpoint(guard, request, valid=valid, active=valid,
                                  reason='valid' if valid else 'target_geometry_changed')
    values = asdict(final_check)
    names = SceneMonitorCompletion.__dataclass_fields__
    shared = {key: value for key, value in values.items() if key in names}
    result = SceneMonitorCompletion(**shared, final_sequence=final_check.sequence,
        final_receipt_sha256='0' * 64, monitor_id=guard.lease.monitor_id,
        monitor_receipt_sha256=guard.lease.begin_receipt_sha256,
        runtime_session_id=guard.lease.runtime_session_id, association_id=guard.lease.association_id,
        ended=True, already_ended=False)
    result = replace(result, final_receipt_sha256=monitor_end_receipt_sha256(result, final_check.receipt_sha256))
    data = asdict(result)
    data['sequence'] = data.pop('final_sequence')
    data['comparison_current_fingerprint_sha256'] = data.pop('current_scene_fingerprint_sha256')
    data['schema_version'] = 1
    return data


def fixture():
    binding = dict(lease_id='a' * 32, frame_id='rgbd-test', scene_revision=7,
                   lease_receipt_sha256='b' * 64, scene_fingerprint_sha256='c' * 64,
                   tracked_collision_geometry_count=2)
    occupancy = dict(tracked_collision_geometry_count=2, occupancy_snapshot_id='occ-test',
        occupancy_receipt_sha256='d' * 64, occupancy_sha256='e' * 64, profile_id='profile')
    data = dict(schema_version=1, kind='gripper_contact_fixed_fixture', fixture_id='diag-' + 'f' * 32,
        runtime_session_id='1' * 32, grasp_center_base_m=[.28, -.18, .1], approach_base=[0., 0., -1.],
        closing_base=[1., 0., 0.], gripper_width_m=.053, gripper_model='WSG-50-110-flat-pad',
        maximum_pad_penetration_m=-1.,
        lease=deepcopy(binding), occupancy_request=deepcopy(binding), occupancy=occupancy,
        collision_boxes=[dict(id='diagnostic-0', center_base_m=[0., 0., 0.], size_m=[1., 1., 1.])])
    request = deepcopy(binding)
    request.update({key: data[key] for key in ('runtime_session_id', 'grasp_center_base_m',
        'approach_base', 'closing_base', 'gripper_width_m')})
    request.update(candidate_id=data['fixture_id'], occupancy_snapshot_id='occ-test',
        occupancy_receipt_sha256='d' * 64, occupancy_sha256='e' * 64, occupancy_profile_id='profile')
    data['association_request'] = request
    return data


class FixedContactPolicyTests(unittest.TestCase):
    def test_moveit_object_pose_and_primitive_pose_are_both_composed(self):
        position, rotation = compose_pose_chain(((1., 0., 0.), (0., 0., 0., 1.)),
            ((0., 1., 0.), (0., 0., math.sqrt(.5), math.sqrt(.5))),
            ((1., 0., 0.), (0., 0., -math.sqrt(.5), math.sqrt(.5))))
        for actual, expected in zip(position, (1., 2., 0.)):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(rotation, (0., 0., 0., 1.)):
            self.assertAlmostEqual(actual, expected)

    def test_unity_serializers_bind_the_same_exact_float32_configuration(self):
        self.assertTrue(same_float32_configuration(.0002, .00019999999494757503))
        bits = struct.unpack('>I', struct.pack('>f', .0002))[0]
        adjacent = struct.unpack('>f', struct.pack('>I', bits + 1))[0]
        self.assertFalse(same_float32_configuration(.0002, adjacent))
        for value in (True, float('nan'), float('inf'), '0.0002', 1e99, None):
            self.assertFalse(same_float32_configuration(value, .0002))

    def test_normal_chain_and_end(self):
        guard = monitor()
        for phase, arm in [('approach', False), ('approach', True), ('attached_lift', False)]:
            request = guard.request(phase, arm)
            data, _ = checkpoint(guard, request)
            guard.accept(data, request)
        guard.accept_end(completion(guard, 'attached_lift'), 'attached_lift', True)
        self.assertTrue(guard.ended)
        with self.assertRaises(ValueError):
            guard.request('approach')

    def test_authenticated_rejection_advances_cleanup_cursor(self):
        guard = monitor()
        request = guard.request('approach', True)
        data, _ = checkpoint(guard, request)
        guard.accept(data, request)
        request = guard.request('approach')
        data, _ = checkpoint(guard, request, valid=False, active=False,
                             reason='target_geometry_changed', target_geometry_unchanged=False)
        with self.assertRaises(ValueError):
            guard.accept(data, request)
        self.assertEqual(guard.sequence, 2)
        self.assertEqual(guard.receipt, data['check_receipt_sha256'])
        self.assertTrue(guard.rejected)
        self.assertEqual(guard.end_request('approach')['final_sequence'], 3)
        guard.accept_end(completion(guard, 'approach', False), 'approach', False)
        self.assertTrue(guard.ended)

    def test_empty_retreat_end_requires_explicit_approach_completion(self):
        for explicit in (False, True):
            guard = monitor()
            request = guard.request('approach', True)
            guard.accept(checkpoint(guard, request)[0], request)
            data = completion(guard, 'approach')
            if explicit:
                guard.accept_end(data, 'approach', True, expected_phase='approach')
                self.assertTrue(guard.ended)
            else:
                with self.assertRaisesRegex(ValueError, 'incomplete armed phase'):
                    guard.accept_end(data, 'approach', True)

    def test_empty_completion_cannot_bypass_scene_rejection_unarmed_or_attached_phase(self):
        for case in ('unarmed', 'rejected', 'scene', 'attached_phase'):
            guard = monitor()
            if case != 'unarmed':
                request = guard.request('approach', True)
                guard.accept(checkpoint(guard, request)[0], request)
            if case == 'rejected':
                guard.rejected = True
            phase = 'attached_lift' if case == 'attached_phase' else 'approach'
            data = completion(guard, phase, valid=case != 'scene')
            with self.assertRaises(ValueError):
                guard.accept_end(data, phase, True, expected_phase='approach')

    def test_forged_empty_completion_cannot_end_monitor(self):
        guard = monitor()
        request = guard.request('approach', True)
        guard.accept(checkpoint(guard, request)[0], request)
        data = completion(guard, 'approach')
        data['final_receipt_sha256'] = 'f' * 64
        with self.assertRaisesRegex(ValueError, 'receipt mismatch'):
            guard.accept_end(data, 'approach', True, expected_phase='approach')
        self.assertFalse(guard.ended)

    def test_forged_receipt_binding_sequence_and_types_do_not_advance(self):
        for field, value in [('check_receipt_sha256', 'f' * 64), ('sequence', 2),
                             ('schema_version', True), ('valid', 1),
                             ('runtime_session_id', 'bad'), ('remaining_ttl_sec', True)]:
            with self.subTest(field=field):
                guard = monitor()
                request = guard.request('approach')
                data, _ = checkpoint(guard, request)
                data[field] = value
                with self.assertRaises(ValueError):
                    guard.accept(data, request)
                self.assertEqual(guard.sequence, 0)

    def test_phase_cannot_skip_arm_or_move_backwards(self):
        guard = monitor()
        with self.assertRaises(ValueError):
            guard.request('attached_lift')
        for phase, arm in [('approach', True), ('attached_lift', False)]:
            request = guard.request(phase, arm)
            guard.accept(checkpoint(guard, request)[0], request)
        with self.assertRaises(ValueError):
            guard.request('approach')

    def test_continuous_audit_and_fingerprint_fail_closed(self):
        for changes in [dict(camera_unchanged=False), dict(base_unchanged=False),
                        dict(current_scene_fingerprint_sha256='f' * 64),
                        dict(remaining_ttl_sec=121.), dict(maximum_internal_audit_gap_us_observed=100000),
                        dict(attached_target_present=True), dict(current_scene_revision=6)]:
            with self.subTest(changes=changes):
                guard = monitor()
                request = guard.request('approach')
                with self.assertRaises(ValueError):
                    guard.accept(checkpoint(guard, request, **changes)[0], request)
                self.assertEqual(guard.sequence, 1)  # signed safety failure can be cleaned up
                self.assertTrue(guard.rejected)

    def test_tampered_end_cannot_clear_monitor(self):
        guard = monitor()
        data = completion(guard, 'approach')
        data['final_receipt_sha256'] = 'f' * 64
        with self.assertRaises(ValueError):
            guard.accept_end(data, 'approach', False)
        self.assertFalse(guard.ended)

    def test_fixture_hash_and_label(self):
        raw = json.dumps(fixture()).encode()
        data, digest = load_fixture_bytes(raw)
        self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
        self.assertEqual(data['kind'], 'gripper_contact_fixed_fixture')

    def test_fixture_accepts_exact_unity_float32_width_not_changed_width(self):
        data = fixture()
        data['gripper_width_m'] = data['association_request']['gripper_width_m'] = struct.unpack('>f',struct.pack('>f',.053))[0]
        load_fixture_bytes(json.dumps(data).encode())
        data['gripper_width_m'] = data['association_request']['gripper_width_m'] = .053001
        with self.assertRaises(ValueError):
            load_fixture_bytes(json.dumps(data).encode())

    def test_fixture_binding_and_obstacle_tampering(self):
        for mutate in [lambda d: d.update(schema_version=True),
                       lambda d: d.update(gripper_model='Robotiq 2F-140'),
                       lambda d: d.update(kind='vlg_prediction'),
                       lambda d: d['association_request'].update(frame_id='old-frame'),
                       lambda d: d['association_request'].update(occupancy_sha256='0' * 64),
                       lambda d: d['collision_boxes'][0].update(size_m=[1., 0., 1.]),
                       lambda d: d.update(grasp_center_base_m=[1., 1., float('nan')]),
                       lambda d: d['occupancy'].update(tracked_collision_geometry_count=True)]:
            with self.subTest(mutate=mutate):
                data = fixture()
                mutate(data)
                with self.assertRaises(ValueError):
                    load_fixture_bytes(json.dumps(data).encode())

    def test_duplicate_json_and_nonobject_rejected(self):
        for raw in [b'{"kind":1,"kind":2}', b'[]', b'{}' * (1024 * 1024 + 1)]:
            with self.assertRaises(ValueError):
                load_fixture_bytes(raw)

    def test_trajectory_digest_binds_timing_and_derivatives(self):
        point = SimpleNamespace(positions=[0.], velocities=[.1], accelerations=[.2], effort=[],
                                time_from_start=SimpleNamespace(sec=1, nanosec=0))
        trajectory = SimpleNamespace(joint_names=['joint'], points=[point])
        original = trajectory_digest(trajectory)
        for name in ('positions', 'velocities', 'accelerations', 'effort'):
            changed = deepcopy(trajectory)
            getattr(changed.points[0], name).append(.3)
            self.assertNotEqual(original, trajectory_digest(changed))
        changed = deepcopy(trajectory)
        changed.points[0].time_from_start.nanosec = 1
        self.assertNotEqual(original, trajectory_digest(changed))


if __name__ == '__main__':
    unittest.main()
