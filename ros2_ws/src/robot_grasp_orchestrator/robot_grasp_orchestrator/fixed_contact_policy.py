'''Policy for the explicitly model-free gripper fixture diagnostic.

Uses the existing Unity receipt functions, never claims VLG inference, and
authenticates a checkpoint before adopting its cursor or testing safety flags.
'''
from dataclasses import fields
import hashlib
import hmac
import json
import math
import re
import struct

from .execution_scene_contract import (
    ATTACHED_MOTION_POLICY, MONITOR_TRACKING_SCOPE,
    SceneMonitorCheckpoint, SceneMonitorCompletion,
    monitor_checkpoint_receipt_sha256, monitor_end_receipt_sha256,
)
from .geometry import normalize_quaternion, quaternion_rotate


def finite_vector(value, length, label):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f'{label} must contain {length} values')
    if any(isinstance(item, bool) or not isinstance(item, (float, int)) or
           not math.isfinite(item) for item in value):
        raise ValueError(f'{label} must be finite numeric values')
    return tuple(float(item) for item in value)


def same_float32_configuration(left, right):
    '''Bind Unity float settings across JsonUtility/Newtonsoft representations.

    This is exact binary32 equality, not a physical contact tolerance. Adjacent
    representable configuration values remain different; positive gaps do not
    enter this function or acquire an epsilon.
    '''
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or
           not math.isfinite(value) for value in (left, right)):
        return False
    try:
        return struct.pack('>f', left) == struct.pack('>f', right)
    except (OverflowError, struct.error):
        return False


def compose_pose_chain(*poses):
    '''Compose parent-from-child poses (position, xyzw), including object.pose.'''
    position = (0., 0., 0.)
    rotation = (0., 0., 0., 1.)
    for translation, quaternion in poses:
        translation = finite_vector(translation, 3, 'pose translation')
        quaternion = normalize_quaternion(finite_vector(quaternion, 4, 'pose rotation'))
        rotated = quaternion_rotate(rotation, translation)
        position = tuple(a + b for a, b in zip(position, rotated))
        ax, ay, az, aw = rotation
        bx, by, bz, bw = quaternion
        rotation = normalize_quaternion((aw*bx + ax*bw + ay*bz - az*by,
            aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw,
            aw*bw - ax*bx - ay*by - az*bz))
    return position, rotation


def load_fixture_bytes(raw):
    def reject_constant(value):
        raise ValueError(f'Non-finite JSON constant: {value}')

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result

    if len(raw) > 2 * 1024 * 1024:
        raise ValueError('Fixture handoff exceeds 2 MiB')
    data = json.loads(raw, parse_constant=reject_constant, object_pairs_hook=unique_pairs)
    if not isinstance(data, dict):
        raise ValueError('Fixture handoff must be a JSON object')
    if type(data.get('schema_version')) is not int or data['schema_version'] != 1 or data.get('kind') != 'gripper_contact_fixed_fixture':
        raise ValueError('Not an explicitly labelled fixed-fixture handoff')
    if not isinstance(data.get('fixture_id'), str) or not re.fullmatch(r'diag-[0-9a-f]{32}', data['fixture_id']):
        raise ValueError('Invalid diagnostic fixture identifier')
    center = finite_vector(data['grasp_center_base_m'], 3, 'fixture center')
    if any(abs(item) > 1.0 for item in center):
        raise ValueError('Fixture center outside the diagnostic workspace')
    if finite_vector(data['approach_base'], 3, 'approach') != (0., 0., -1.):
        raise ValueError('Diagnostic requires the authored top-down approach')
    source = data.get('diagnostic_target_source', 'temporary_fixture')
    if source not in ('temporary_fixture', 'scene_cube_authored_pose'):
        raise ValueError('Unknown diagnostic target source; never a model backend')
    closing = finite_vector(data['closing_base'], 3, 'closing')
    if source == 'scene_cube_authored_pose':
        case = data.get('preset_id')
        if case not in ('nominal', 'offset_x_1mm', 'yaw_3deg') or not isinstance(data.get('authored_pose_sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', data['authored_pose_sha256']):
            raise ValueError('Invalid authored Cube preset identity')
        angle = math.radians(3.) if case == 'yaw_3deg' else 0.
        expected = (math.cos(angle), math.sin(angle), 0.)
        if max(abs(a-b) for a,b in zip(closing, expected)) > 1.e-6:
            raise ValueError('Authored Cube closing direction changed')
    elif closing != (1., 0., 0.):
        raise ValueError('Diagnostic closing direction changed')
    if data.get('gripper_model') != 'WSG-50-110-flat-pad':
        raise ValueError('Fixture requires the current WSG model')
    if not same_float32_configuration(data['gripper_width_m'], 0.075 if source == 'scene_cube_authored_pose' else 0.053):
        raise ValueError('Fixture width changed')
    request = data['association_request']
    for field in ('grasp_center_base_m', 'approach_base', 'closing_base', 'gripper_width_m', 'runtime_session_id'):
        if request.get(field) != data[field]:
            raise ValueError(f'Fixture/association mismatch: {field}')
    if request.get('candidate_id') != data['fixture_id']:
        raise ValueError('Fixture candidate identifier changed')
    for field in ('lease_id', 'frame_id', 'scene_revision', 'lease_receipt_sha256',
                  'scene_fingerprint_sha256', 'tracked_collision_geometry_count'):
        if request.get(field) != data['lease'].get(field) or request.get(field) != data['occupancy_request'].get(field):
            raise ValueError(f'Fixture scene binding mismatch: {field}')
    for request_field, response_field in (
            ('occupancy_snapshot_id', 'occupancy_snapshot_id'),
            ('occupancy_receipt_sha256', 'occupancy_receipt_sha256'),
            ('occupancy_sha256', 'occupancy_sha256'), ('occupancy_profile_id', 'profile_id')):
        if request.get(request_field) != data['occupancy'].get(response_field):
            raise ValueError(f'Fixture occupancy binding mismatch: {request_field}')
    count = data['occupancy']['tracked_collision_geometry_count']
    if type(count) is not int or count < 2:
        raise ValueError('Invalid tracked collider count')
    boxes = data['collision_boxes']
    if not isinstance(boxes, list) or not 1 <= len(boxes) <= 256:
        raise ValueError('Invalid diagnostic collision coverage')
    for index, box in enumerate(boxes):
        if box['id'] != f'diagnostic-{index}':
            raise ValueError('Diagnostic collision identifiers changed')
        finite_vector(box['center_base_m'], 3, 'obstacle center')
        if any(item <= 0. or item > 100. for item in finite_vector(box['size_m'], 3, 'obstacle size')):
            raise ValueError('Invalid obstacle dimensions')
    if len(boxes) != count - 1:
        raise ValueError('Diagnostic collision coverage count changed')
    return data, hashlib.sha256(raw).hexdigest()


def empty_retreat_target_box(data):
    """Diagnostic-only conservative target geometry, never a model selector."""
    box = data.get('empty_retreat_target_box')
    if not isinstance(box, dict) or box.get('id') != 'diagnostic-target':
        raise ValueError('Fixed empty retreat requires the newly exported solid target box')
    center = finite_vector(box.get('center_base_m'), 3, 'empty-retreat target center')
    size = finite_vector(box.get('size_m'), 3, 'empty-retreat target size')
    if any(abs(value) > 1. for value in center) or any(not 0. < value <= 1. for value in size):
        raise ValueError('Empty-retreat target box outside the diagnostic workspace')
    return dict(id='diagnostic-target', center_base_m=list(center), size_m=list(size))


def trajectory_payload(trajectory):
    return dict(joint_names=list(trajectory.joint_names), points=[
        dict(positions=list(p.positions), velocities=list(p.velocities),
             accelerations=list(p.accelerations), effort=list(p.effort),
             seconds=p.time_from_start.sec, nanoseconds=p.time_from_start.nanosec)
        for p in trajectory.points])


def trajectory_digest(trajectory):
    return hashlib.sha256(json.dumps(trajectory_payload(trajectory), sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class DiagnosticMonitor:
    '''Receipt-chain checks shared with, but not presented as, a VLG plan.'''

    def __init__(self, lease, occupancy):
        self.lease = lease
        self.occupancy = occupancy
        self.sequence = 0
        self.receipt = lease.begin_receipt_sha256
        self.remaining = float(lease.ttl_sec)
        self.rejected = False
        self.ended = False
        self.armed = False
        self.phase = 'approach'
        self.revision = lease.initial_scene_revision

    def request(self, phase, arm_motion=False):
        if self.ended or self.rejected:
            raise ValueError('Diagnostic monitor cannot authorize more motion')
        if phase not in ('approach', 'attached_lift') or type(arm_motion) is not bool:
            raise ValueError('Invalid diagnostic checkpoint phase/arm request')
        if (self.phase == 'attached_lift' and phase != self.phase or
                phase == 'attached_lift' and not self.armed or arm_motion and phase != 'approach'):
            raise ValueError('Diagnostic monitor phase order invalid')
        return dict(schema_version=1, runtime_session_id=self.lease.runtime_session_id,
                    monitor_id=self.lease.monitor_id,
                    monitor_receipt_sha256=self.lease.begin_receipt_sha256,
                    expected_sequence=self.sequence + 1,
                    previous_check_receipt_sha256=self.receipt,
                    phase=phase, arm_motion=arm_motion)

    def _binding(self, payload):
        if type(payload.get('schema_version')) is not int:
            raise ValueError('Diagnostic schema_version must be an integer')
        for key, expected in (
            ('schema_version', 1), ('monitor_id', self.lease.monitor_id),
            ('monitor_receipt_sha256', self.lease.begin_receipt_sha256),
            ('runtime_session_id', self.lease.runtime_session_id),
            ('association_id', self.lease.association_id),
        ):
            if payload.get(key) != expected:
                raise ValueError(f'Diagnostic monitor binding mismatch: {key}')
        if type(payload.get('sequence')) is not int or payload['sequence'] != self.sequence + 1:
            raise ValueError('Diagnostic monitor sequence mismatch')

    @staticmethod
    def _typed(payload, names):
        boolean_fields = {
            'valid', 'active', 'arm_motion_requested', 'camera_unchanged', 'base_unchanged',
            'environment_geometry_unchanged', 'target_geometry_unchanged',
            'fixed_grid_environment_occupancy_unchanged', 'attached_target_present',
            'attached_target_matches_association', 'attached_target_motion_exempted',
            'internal_audit_continuous', 'motion_interlock_armed', 'ended', 'already_ended',
        }
        for name in boolean_fields.intersection(names):
            if type(payload[name]) is not bool:
                raise ValueError(f'Invalid boolean {name}')
        for name in names:
            value = payload[name]
            if name.endswith('sha256') and (not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value)):
                raise ValueError(f'Invalid digest {name}')
            if name in ('remaining_ttl_sec', 'observed_at_unity_sec', 'maximum_internal_audit_gap_sec_observed'):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f'Invalid finite number {name}')

    def _geometry_safe(self, checkpoint):
        if checkpoint.current_scene_revision < self.revision:
            raise ValueError('Diagnostic scene revision regressed')
        if (checkpoint.phase == 'approach' and not checkpoint.attached_target_motion_exempted
                and checkpoint.current_scene_revision != self.lease.initial_scene_revision):
            raise ValueError('Diagnostic scene changed before attachment')
        if not checkpoint.valid or checkpoint.reason != 'valid':
            raise ValueError(f'Unity rejected diagnostic scene: {checkpoint.reason}')
        required = (checkpoint.camera_unchanged, checkpoint.base_unchanged,
                    checkpoint.environment_geometry_unchanged,
                    checkpoint.fixed_grid_environment_occupancy_unchanged,
                    checkpoint.internal_audit_continuous)
        gap = checkpoint.maximum_internal_audit_gap_sec_observed
        gap_us = checkpoint.maximum_internal_audit_gap_us_observed
        if not all(required) or not (0 <= gap_us <= 250000 and 0. <= gap <= 0.25) or abs(gap * 1000000. - gap_us) > 1.1:
            raise ValueError('Diagnostic continuous scene audit failed')
        expected = (self.lease.comparison_target_exempt_baseline_fingerprint_sha256
                    if checkpoint.phase == 'attached_lift' or checkpoint.attached_target_motion_exempted else
                    self.lease.comparison_approach_baseline_fingerprint_sha256)
        if (checkpoint.comparison_baseline_fingerprint_sha256 != expected or
                checkpoint.current_scene_fingerprint_sha256 != expected or
                checkpoint.baseline_target_excluded_occupancy_sha256 != self.occupancy.data_sha256 or
                checkpoint.current_target_excluded_occupancy_sha256 != self.occupancy.data_sha256):
            raise ValueError('Diagnostic comparison fingerprint/occupancy changed')
        attached = (checkpoint.attached_target_present, checkpoint.attached_target_matches_association,
                    checkpoint.attached_target_motion_exempted)
        if checkpoint.phase == 'approach':
            if checkpoint.attached_target_present or checkpoint.attached_target_matches_association:
                raise ValueError('Diagnostic attached target appeared before lift')
            if not checkpoint.attached_target_motion_exempted and not checkpoint.target_geometry_unchanged:
                raise ValueError('Diagnostic target changed before contact closure')
        if checkpoint.phase == 'attached_lift':
            quality_pending = (not checkpoint.attached_target_present and
                               not checkpoint.attached_target_matches_association and
                               checkpoint.attached_target_motion_exempted)
            if not quality_pending and not all(attached):
                raise ValueError('Diagnostic target is not the verified attached target')

    def accept(self, response, request):
        self._binding(response)
        aliases = {
            'receipt_sha256': 'check_receipt_sha256',
            'current_scene_fingerprint_sha256': 'comparison_current_fingerprint_sha256',
        }
        values = {field.name: response[aliases.get(field.name, field.name)]
                  for field in fields(SceneMonitorCheckpoint)
                  if field.name not in ('previous_receipt_sha256', 'observed_at_unity_sec')}
        self._typed(values, values.keys())
        for key in ('sequence', 'bound_scene_revision', 'current_scene_revision',
                    'maximum_internal_audit_gap_us_observed'):
            if type(values[key]) is not int:
                raise ValueError(f'Invalid checkpoint integer {key}')
        values['previous_receipt_sha256'] = self.receipt
        values['observed_at_unity_sec'] = (self.lease.issued_at_unity_sec + self.lease.ttl_sec -
                                          float(response['remaining_ttl_sec']))
        checkpoint = SceneMonitorCheckpoint(**values)
        if request != self.request(request['phase'], request['arm_motion']):
            raise ValueError('Diagnostic checkpoint request is stale or changed')
        if checkpoint.phase != request['phase'] or checkpoint.arm_motion_requested is not request['arm_motion']:
            raise ValueError('Diagnostic checkpoint request mismatch')
        if checkpoint.bound_scene_revision != self.lease.initial_scene_revision:
            raise ValueError('Diagnostic bound scene revision changed')
        if checkpoint.baseline_target_excluded_occupancy_sha256 != self.occupancy.data_sha256:
            raise ValueError('Diagnostic occupancy binding changed')
        digest = monitor_checkpoint_receipt_sha256(
            monitor_id=self.lease.monitor_id, monitor_receipt_sha256=self.lease.begin_receipt_sha256,
            previous_receipt_sha256=self.receipt, checkpoint=checkpoint)
        if not hmac.compare_digest(digest, checkpoint.receipt_sha256):
            raise ValueError('Diagnostic checkpoint receipt mismatch')
        # Authenticated cursor survives a safety rejection for stop-and-end cleanup.
        self.sequence = checkpoint.sequence
        self.receipt = checkpoint.receipt_sha256
        try:
            if checkpoint.tracking_scope != MONITOR_TRACKING_SCOPE or checkpoint.attached_motion_policy != ATTACHED_MOTION_POLICY:
                raise ValueError('Diagnostic scene policy changed')
            remaining = float(checkpoint.remaining_ttl_sec)
            if not 0. < remaining < self.remaining:
                raise ValueError('Diagnostic monitor TTL invalid')
            if not checkpoint.active:
                raise ValueError('Diagnostic monitor inactive')
            self._geometry_safe(checkpoint)
            if checkpoint.motion_interlock_armed is not (self.armed or request['arm_motion']):
                raise ValueError('Diagnostic motion interlock did not arm')
            self.remaining = remaining
            self.armed = checkpoint.motion_interlock_armed
            self.revision = checkpoint.current_scene_revision
            self.phase = checkpoint.phase
        except Exception:
            self.rejected = True
            raise

    def end_request(self, phase):
        if self.ended:
            raise ValueError('Diagnostic monitor already ended')
        return dict(schema_version=1, runtime_session_id=self.lease.runtime_session_id,
                    monitor_id=self.lease.monitor_id,
                    monitor_receipt_sha256=self.lease.begin_receipt_sha256,
                    final_sequence=self.sequence + 1,
                    previous_check_receipt_sha256=self.receipt, phase=phase)

    def accept_end(self, response, phase, require_success, *, expected_phase='attached_lift'):
        if expected_phase not in ('approach', 'attached_lift'):
            raise ValueError('Invalid diagnostic completion phase')
        self._binding(response)
        aliases = {'final_sequence': 'sequence',
                   'current_scene_fingerprint_sha256': 'comparison_current_fingerprint_sha256'}
        values = {field.name: response[aliases.get(field.name, field.name)]
                  for field in fields(SceneMonitorCompletion)}
        self._typed(values, values.keys())
        if type(values['current_scene_revision']) is not int or type(values['maximum_internal_audit_gap_us_observed']) is not int:
            raise ValueError('Invalid diagnostic end integer')
        completion = SceneMonitorCompletion(**values)
        # Unity evaluates one final hidden checkpoint before computing its end
        # receipt. Its active bit equals valid, including sticky rejection.
        shared = {field.name: getattr(completion, field.name) for field in fields(SceneMonitorCheckpoint)
                  if hasattr(completion, field.name)}
        final_check = SceneMonitorCheckpoint(**shared,
            sequence=completion.final_sequence, receipt_sha256='0' * 64,
            previous_receipt_sha256=self.receipt, arm_motion_requested=False,
            active=completion.valid, bound_scene_revision=self.lease.initial_scene_revision,
            remaining_ttl_sec=0., observed_at_unity_sec=0.)
        final_receipt = monitor_checkpoint_receipt_sha256(
            monitor_id=self.lease.monitor_id, monitor_receipt_sha256=self.lease.begin_receipt_sha256,
            previous_receipt_sha256=self.receipt, checkpoint=final_check)
        digest = monitor_end_receipt_sha256(completion, final_receipt)
        if not hmac.compare_digest(digest, completion.final_receipt_sha256):
            raise ValueError('Diagnostic end receipt mismatch')
        if not completion.ended or completion.already_ended or completion.phase != phase:
            raise ValueError('Diagnostic monitor did not end')
        self.ended = True
        self.sequence = completion.final_sequence
        self.receipt = completion.final_receipt_sha256
        if require_success:
            self._geometry_safe(final_check)
            if self.rejected or not self.armed or phase != expected_phase or not completion.motion_interlock_armed:
                raise ValueError('Diagnostic end has incomplete armed phase coverage')
