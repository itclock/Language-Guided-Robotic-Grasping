import ast
import base64
import hashlib
import inspect
import math
from pathlib import Path
import subprocess
import threading
import textwrap
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from wsg_status_fixture import status as wsg_status
from robot_grasp_orchestrator.tool0_motion_profile import CANONICAL_JOINT_NAMES
from robot_control_server.wsg_joint_state import measured_jaw_m

from robot_grasp_orchestrator.orchestrator_node import (
    CandidatePlanInfeasible,
    PlanningContractError,
    RobotGraspOrchestrator,
    VlgCandidateRejected,
)
from robot_grasp_orchestrator.environment_receipt import (
    EnvironmentReceipt,
    FilteredCloudAck,
)
from robot_grasp_orchestrator.execution_scene_contract import MONITOR_TTL_SEC
from robot_grasp_orchestrator.planning_scene_snapshot import OctomapSnapshot
from robot_grasp_orchestrator.selection_policy import VLG_EXECUTION_BLOCK_REASON
from robot_grasp_orchestrator.scene_lease import (
    CHANGE_TRACKING_SCOPE,
    LEASE_TTL_SEC,
    OCCUPANCY_SCOPE,
    lease_receipt_sha256,
    make_begin_request,
    validate_begin_exchange,
)
from robot_grasp_orchestrator.scene_occupancy import (
    COORDINATE_FRAME,
    COVERAGE_SCOPE,
    ENCODING,
    MAX_XYZ_M,
    MIN_XYZ_M,
    PACKED_BYTES,
    PROFILE_ID,
    RESOLUTION_M,
    SIZE_XYZ,
    SOURCE,
    TARGET_POLICY,
    TOTAL_VOXELS,
    make_capture_request as make_occupancy_request,
    receipt_sha256 as occupancy_receipt_sha256,
    snapshot_id as occupancy_snapshot_id,
    validate_capture_exchange as validate_occupancy_exchange,
)
from robot_grasp_orchestrator.tool0_calibration import Tool0CalibrationSession
from robot_grasp_orchestrator.vlg_client import DEFAULT_PROFILE_SHA256


def _candidate(rank):
    return {
        'candidate_id': f'rgbd-0001:g{rank:04d}',
        'rank': rank,
        'model_score': 1.0 / rank,
        'grasp_center_xyz_m': [0.1, 0.2, 0.7],
        'rotation_matrix_row_major': [1.0, 0.0, 0.0,
                                      0.0, 1.0, 0.0,
                                      0.0, 0.0, 1.0],
        'gripper_width_m': 0.04,
        'gripper_height_m': 0.02,
        'gripper_depth_m': 0.03,
        'object_id': -1,
    }


def _branch():
    trajectory = SimpleNamespace(points=[])
    plan = SimpleNamespace(trajectory=trajectory)
    pose = SimpleNamespace()
    return (0.2, 3.0, False, pose, pose, pose, plan, plan, plan)


def _target_exclusion_fixture(_observation=None):
    planning_observation = SimpleNamespace(
        environment_id='6' * 64,
        cloud_sha256='8' * 64,
        occupied_voxel_count=77,
    )
    return SimpleNamespace(
        exclusion_id='tex-' + '9' * 24,
        profile_id='predicted_mask_ray_tube_component_20mm_v1',
        target_surface_sha256='7' * 64,
        receipt_sha256=planning_observation.environment_id,
        excluded_data_sha256='5' * 64,
        retained_data_sha256='4' * 64,
        in_grid_target_surface_point_count=12,
        seed_voxel_count=5,
        excluded_voxel_count=9,
        retained_voxel_count=77,
        full_object_exclusion_coverage_ok=False,
        execution_target_exclusion_ok=False,
        as_planning_observation=lambda _source: planning_observation,
    )


def _scene_lease_fixture():
    request = make_begin_request(
        frame_id='rgbd-0001',
        scene_revision=7,
        rgb_sha256='1' * 64,
        depth_sha256='2' * 64,
    )
    response = {
        'schema_version': 1,
        'lease_id': 'b' * 32,
        'frame_id': 'rgbd-0001',
        'scene_revision': 7,
        'rgb_sha256': '1' * 64,
        'depth_sha256': '2' * 64,
        'issued_at_unity_sec': 10.0,
        'ttl_sec': LEASE_TTL_SEC,
        'scene_fingerprint_sha256': '3' * 64,
        'lease_receipt_sha256': lease_receipt_sha256(
            lease_id='b' * 32,
            frame_id='rgbd-0001',
            scene_revision=7,
            rgb_sha256='1' * 64,
            depth_sha256='2' * 64,
            scene_fingerprint_sha256='3' * 64,
            tracked_collision_geometry_count=12,
        ),
        'tracked_collision_geometry_count': 12,
        'change_tracking_scope': CHANGE_TRACKING_SCOPE,
        'occupancy_scope': OCCUPANCY_SCOPE,
        'scene_change_tracking_ok': True,
        'full_scene_occupancy_coverage_ok': False,
        'execution_scene_coverage_ok': False,
    }
    return validate_begin_exchange(request, response), response


def _valid_scene_lease_response(lease):
    return {
        'schema_version': 1,
        'lease_id': lease.lease_id,
        'frame_id': lease.frame_id,
        'valid': True,
        'reason': 'valid',
        'current_scene_revision': lease.scene_revision,
        'lease_age_sec': 1.0,
        'remaining_ttl_sec': lease.ttl_sec - 1.0,
        'scene_fingerprint_sha256': lease.scene_fingerprint_sha256,
        'lease_receipt_sha256': lease.receipt_sha256,
        'tracked_collision_geometry_count': lease.tracked_collision_geometry_count,
        'scene_unchanged': True,
        'camera_unchanged': True,
        'base_unchanged': True,
        'collision_geometry_unchanged': True,
        'change_tracking_scope': lease.change_tracking_scope,
        'occupancy_scope': lease.occupancy_scope,
        'scene_change_tracking_ok': True,
        'full_scene_occupancy_coverage_ok': False,
        'execution_scene_coverage_ok': False,
    }


def _scene_occupancy_fixture(lease):
    packed = bytearray(PACKED_BYTES)
    packed[0] = 0x80
    packed = bytes(packed)
    data_sha = hashlib.sha256(packed).hexdigest()
    identity = occupancy_snapshot_id(lease.lease_id, data_sha)
    response = {
        'schema_version': 1,
        'occupancy_snapshot_id': identity,
        'lease_id': lease.lease_id,
        'frame_id': lease.frame_id,
        'scene_revision': lease.scene_revision,
        'lease_receipt_sha256': lease.receipt_sha256,
        'scene_fingerprint_sha256': lease.scene_fingerprint_sha256,
        'tracked_collision_geometry_count': lease.tracked_collision_geometry_count,
        'profile_id': PROFILE_ID,
        'coordinate_frame': COORDINATE_FRAME,
        'encoding': ENCODING,
        'resolution_m': RESOLUTION_M,
        'minimum_xyz_m': list(MIN_XYZ_M),
        'maximum_xyz_m': list(MAX_XYZ_M),
        'size_xyz': list(SIZE_XYZ),
        'total_voxel_count': TOTAL_VOXELS,
        'occupied_voxel_count': 1,
        'occupancy_data_base64': base64.b64encode(packed).decode('ascii'),
        'occupancy_sha256': data_sha,
        'occupancy_receipt_sha256': occupancy_receipt_sha256(
            identity,
            lease.lease_id,
            lease.receipt_sha256,
            lease.scene_fingerprint_sha256,
            lease.tracked_collision_geometry_count,
            1,
            data_sha,
        ),
        'source': SOURCE,
        'coverage_scope': COVERAGE_SCOPE,
        'target_policy': TARGET_POLICY,
        'conservative_rasterization': True,
        'all_tracked_colliders_rasterized': True,
        'excluded_collision_geometry_count': 0,
        'rasterized_collision_geometry_count': (
            lease.tracked_collision_geometry_count
        ),
        'association_id': '',
        'association_receipt_sha256': '',
        'declared_volume_complete': True,
        'full_scene_occupancy_coverage_ok': False,
        'execution_scene_coverage_ok': False,
    }
    request = make_occupancy_request(lease)
    return validate_occupancy_exchange(request, response, lease), response


class _FakeLogger:
    def info(self, _message):
        pass

    def warning(self, _message):
        pass

    def error(self, _message):
        pass


class _FakeVlg:
    def __init__(self, candidates):
        self.candidates = candidates

    def get_info(self, **kwargs):
        self.info_kwargs = kwargs
        return {
            'service_version': '1.1.0',
            'active_profile': {'sha256': DEFAULT_PROFILE_SHA256},
            'model': {
                'pipeline_name': 'VL-Grasp RefTR-R50 + FGC-GraspNet',
                'visual_checkpoint_sha256': '1' * 64,
                'grasp_checkpoint_sha256': '2' * 64,
            },
        }

    def infer(self, frame, prompt, **kwargs):
        self.frame = frame
        self.prompt = prompt
        self.kwargs = kwargs
        return {
            'status': 'ok',
            'candidates': self.candidates,
            'model': {
                'pipeline_name': 'VL-Grasp RefTR-R50 + FGC-GraspNet',
                'service_version': '1.1.0',
                'visual_checkpoint_sha256': '1' * 64,
                'grasp_checkpoint_sha256': '2' * 64,
                'profile_sha256': DEFAULT_PROFILE_SHA256,
            },
        }


class _FakePrepareNode:
    def __init__(self, candidates, frame_valid=True):
        self.vlg = _FakeVlg(candidates)
        self.services = []
        self.attempted_ranks = []
        self.frame_valid = frame_valid
        self.environment_publish_count = 0
        self.environment_clear_count = 0
        self.environment_snapshot_checks = 0
        self.planning_environment_apply_count = 0
        self.frozen_branch_replan_count = 0
        self._vlg_environment_active = False
        self._vlg_environment_id = ''
        self._vlg_octomap_snapshot = None
        self._vlg_environment_receipt = None
        self.parameters = {
            'vlg_profile_id': 'default-v1',
            'vlg_top_k': 5,
            'vlg_request_seed': 42,
            'vlg_timeout_sec': 120.0,
        }

    def get_parameter(self, name):
        return SimpleNamespace(value=self.parameters[name])

    def _feedback_prepare(self, *_args):
        pass

    def _check_cancel(self, *_args):
        pass

    def get_logger(self):
        return _FakeLogger()

    def _robot_call(self, service, payload):
        self.services.append((service, payload))
        if service == 'perception/capture_rgbd':
            return {'will': 'be replaced by the handoff validator mock'}
        if service == 'perception/validate_frame':
            if self.frame_valid:
                return {
                    'schema_version': 1,
                    'frame_id': 'rgbd-0001',
                    'valid': True,
                    'reason': 'valid',
                    'current_scene_revision': 7,
                    'frame_age_sec': 1.0,
                }
            return {
                'schema_version': 1,
                'frame_id': 'rgbd-0001',
                'valid': False,
                'reason': 'scene_changed',
                'current_scene_revision': 8,
                'frame_age_sec': 1.0,
            }
        if service == 'perception/begin_scene_lease':
            _lease, response = _scene_lease_fixture()
            return response
        if service == 'perception/capture_scene_occupancy':
            lease, _lease_response = _scene_lease_fixture()
            _snapshot, response = _scene_occupancy_fixture(lease)
            return response
        raise AssertionError(f'unexpected Unity service {service}')

    def _begin_scene_observation_lease(self, handoff):
        return RobotGraspOrchestrator._begin_scene_observation_lease(self, handoff)

    def _capture_scene_occupancy(self, lease):
        return RobotGraspOrchestrator._capture_scene_occupancy(self, lease)

    def _plan_vlg_candidate(self, _goal, candidate, *_args, **_kwargs):
        rank = int(candidate['rank'])
        self.attempted_ranks.append(rank)
        if rank == 1 and len(self.vlg.candidates) > 1:
            raise VlgCandidateRejected('rank 1 has no MoveIt plan')
        return _branch()

    def _replan_frozen_vlg_branch(self, _goal, frozen_branch, *_args):
        self.frozen_branch_replan_count += 1
        return frozen_branch

    def _publish_vlg_environment(self, handoff, inference):
        self.environment_publish_count += 1
        self.environment_inputs = (handoff, inference)
        self._vlg_environment_id = 'e' * 64
        self._vlg_octomap_snapshot = OctomapSnapshot('o' * 64, 456, True)
        filtered = FilteredCloudAck(
            stamp_ns=123,
            frame_id='rgbd_optical_fixture',
            point_count=101,
            serialized_data_bytes=1212,
            data_sha256='d' * 64,
            content_sha256='1' * 64,
            cloud_sha256='f' * 64,
        )
        self._vlg_environment_receipt = EnvironmentReceipt(
            sha256='a' * 64,
            environment_id='e' * 64,
            source_cloud_sha256='c' * 64,
            source_stamp_ns=123,
            filtered_cloud=filtered,
            octomap_sha256='o' * 64,
            octomap_serialized_tree_bytes=456,
        )
        return SimpleNamespace(
            environment_id='e' * 64,
            cloud_sha256='c' * 64,
            occupied_voxel_count=123,
        )

    def _apply_vlg_environment_observation(self, observation):
        self.planning_environment_apply_count += 1
        self.planning_environment_input = observation
        snapshot = OctomapSnapshot('7' * 64, 654, True)
        filtered = FilteredCloudAck(
            stamp_ns=456,
            frame_id='base_link',
            point_count=observation.occupied_voxel_count,
            serialized_data_bytes=924,
            data_sha256='3' * 64,
            content_sha256='2' * 64,
            cloud_sha256='1' * 64,
        )
        receipt = EnvironmentReceipt(
            sha256='0' * 64,
            environment_id=observation.environment_id,
            source_cloud_sha256=observation.cloud_sha256,
            source_stamp_ns=456,
            filtered_cloud=filtered,
            octomap_sha256=snapshot.sha256,
            octomap_serialized_tree_bytes=snapshot.serialized_tree_bytes,
        )
        return snapshot, receipt

    def _validate_frozen_trajectory_sweep(self, *_args):
        return SimpleNamespace(
            sha256='a' * 64,
            sample_count=14,
            maximum_joint_step_rad=0.05,
        )

    def _validate_scene_observation_lease(self, _lease):
        return SimpleNamespace(valid=True, reason='valid')

    def _clear_vlg_environment(self):
        self.environment_clear_count += 1

    def _require_vlg_octomap_snapshot(self, expected):
        self.environment_snapshot_checks += 1
        self.asserted_snapshot = expected


def _handoff():
    return SimpleNamespace(
        frame={'frame_id': 'rgbd-0001', 'opaque_rgbd': 'forwarded unchanged'},
        frame_contract=SimpleNamespace(
            frame_id='rgbd-0001',
            scene_revision=7,
            rgb_sha256='1' * 64,
            depth_sha256='2' * 64,
        ),
        base_from_optical=(
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ),
    )


def _tool_status():
    return wsg_status()


class VlgToolContractTests(unittest.TestCase):
    def test_exact_wsg_plan_only_contract_is_accepted(self):
        self.assertEqual(
            RobotGraspOrchestrator._validate_vlg_tool_contract(_tool_status()),
            'wsg_50_110_tool0_axes_v1',
        )

    def test_closed_or_moving_gripper_is_rejected_without_motion(self):
        for field, value in (('position', 0.1), ('moving', True)):
            status = _tool_status()
            status[field] = value
            with self.subTest(field=field):
                with self.assertRaises(RuntimeError):
                    RobotGraspOrchestrator._validate_vlg_tool_contract(status)

    def test_axis_swap_or_wrong_model_is_rejected(self):
        status = _tool_status()
        status['closing_axis_tool0_flu_undirected'] = [0.0, 1.0, 0.0]
        with self.assertRaisesRegex(RuntimeError, 'closing_axis'):
            RobotGraspOrchestrator._validate_vlg_tool_contract(status)
        status = _tool_status()
        status['gripper_model'] = 'Robotiq 2F-85'
        with self.assertRaisesRegex(RuntimeError, 'gripper_model'):
            RobotGraspOrchestrator._validate_vlg_tool_contract(status)


class VlgOctomapBindingTests(unittest.TestCase):
    @staticmethod
    def _node(actual):
        return SimpleNamespace(
            get_parameter=lambda _name: SimpleNamespace(value=5.0),
            _query_octomap_snapshot=lambda _timeout: actual,
        )

    def test_identical_snapshot_is_accepted(self):
        expected = OctomapSnapshot('a' * 64, 10, True)
        RobotGraspOrchestrator._require_vlg_octomap_snapshot(
            self._node(expected), expected
        )

    def test_changed_or_empty_snapshot_aborts_whole_planning_contract(self):
        expected = OctomapSnapshot('a' * 64, 10, True)
        for actual, message in (
            (OctomapSnapshot('b' * 64, 10, True), 'changed'),
            (OctomapSnapshot('c' * 64, 0, False), 'empty'),
        ):
            with self.subTest(message=message):
                with self.assertRaises(PlanningContractError):
                    RobotGraspOrchestrator._require_vlg_octomap_snapshot(
                        self._node(actual), expected
                    )


class VlgEnvironmentApplyTransactionTests(unittest.TestCase):
    class _Header:
        def __init__(self):
            self.stamp = None
            self.frame_id = ''

    @staticmethod
    def _observation(point_count=2001):
        return SimpleNamespace(
            occupied_voxel_count=point_count,
            base_from_optical=(
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ),
            optical_frame_id='base_link',
            base_frame_id='base_link',
            points_optical_xyz_m=tuple(
                (float(index), 0.0, 0.0) for index in range(point_count)
            ),
            environment_id='e' * 64,
            cloud_sha256='c' * 64,
            target_mask_sha256='d' * 64,
        )

    @staticmethod
    def _ack(stamp_ns, point_count):
        return FilteredCloudAck(
            stamp_ns=stamp_ns,
            frame_id='base_link',
            point_count=point_count,
            serialized_data_bytes=point_count * 12,
            data_sha256='1' * 64,
            content_sha256='2' * 64,
            cloud_sha256='3' * 64,
        )

    def _node(self, events, final_snapshot):
        values = {
            'vlg_environment_min_voxels': 1,
            'vlg_environment_sync_timeout_sec': 5.0,
            'vlg_environment_filtered_cloud_topic': (
                '/robotplatform/vlg_environment_cloud_filtered'
            ),
            'vlg_environment_max_points_per_cloud': 1000,
            'vlg_environment_inter_batch_delay_sec': 0.5,
        }
        stamp_counter = iter((101, 102, 103))

        def wait_for_ack(stamp_ns, _timeout):
            events.append(('ack', stamp_ns))
            batch_size = 1000 if stamp_ns != 103 else 1
            return self._ack(stamp_ns, batch_size)

        def wait_for_final(previous, _timeout):
            events.append(('readback', previous))
            if isinstance(final_snapshot, Exception):
                raise final_snapshot
            return final_snapshot

        publisher = SimpleNamespace(
            get_subscription_count=lambda: 1,
            publish=lambda cloud: events.append(('publish', cloud)),
        )
        return SimpleNamespace(
            get_parameter=lambda name: SimpleNamespace(value=values[name]),
            _clear_vlg_environment=lambda _timeout: events.append(('clear',)),
            _environment_cloud=publisher,
            count_publishers=lambda _topic: 1,
            get_clock=lambda: SimpleNamespace(
                now=lambda: SimpleNamespace(
                    to_msg=lambda: SimpleNamespace(
                        sec=0, nanosec=next(stamp_counter)
                    )
                )
            ),
            _stamp_ns=RobotGraspOrchestrator._stamp_ns,
            _arm_filtered_cloud_ack=lambda stamp: events.append(('arm', stamp)),
            _wait_for_filtered_cloud_ack=wait_for_ack,
            _wait_for_octomap_update=wait_for_final,
            get_logger=lambda: SimpleNamespace(info=lambda _message: None),
            _vlg_environment_id='',
            _vlg_octomap_snapshot=None,
            _vlg_environment_receipt=None,
        )

    def test_multibatch_apply_reads_complete_octomap_once_after_all_acks(self):
        events = []
        snapshot = OctomapSnapshot('a' * 64, 1234, True)
        node = self._node(events, snapshot)
        with patch(
            'robot_grasp_orchestrator.orchestrator_node.Header', self._Header
        ), patch(
            'robot_grasp_orchestrator.orchestrator_node.point_cloud2.create_cloud_xyz32',
            side_effect=lambda header, batch: SimpleNamespace(
                header=header, point_count=len(batch)
            ),
        ), patch('robot_grasp_orchestrator.orchestrator_node.time.sleep'):
            actual_snapshot, receipt = (
                RobotGraspOrchestrator._apply_vlg_environment_observation(
                    node, self._observation()
                )
            )

        self.assertIs(actual_snapshot, snapshot)
        self.assertEqual(receipt.octomap_sha256, snapshot.sha256)
        self.assertEqual(receipt.filtered_cloud.point_count, 2001)
        self.assertEqual(
            [event[0] for event in events],
            ['clear', 'arm', 'publish', 'ack', 'arm', 'publish', 'ack',
             'arm', 'publish', 'ack', 'readback'],
        )
        self.assertEqual(
            [event for event in events if event[0] == 'readback'],
            [('readback', None)],
        )

    def test_final_readback_failure_does_not_commit_transaction(self):
        events = []
        node = self._node(events, TimeoutError('final readback unavailable'))
        with patch(
            'robot_grasp_orchestrator.orchestrator_node.Header', self._Header
        ), patch(
            'robot_grasp_orchestrator.orchestrator_node.point_cloud2.create_cloud_xyz32',
            side_effect=lambda header, batch: SimpleNamespace(
                header=header, point_count=len(batch)
            ),
        ), patch('robot_grasp_orchestrator.orchestrator_node.time.sleep'):
            with self.assertRaisesRegex(TimeoutError, 'final readback unavailable'):
                RobotGraspOrchestrator._apply_vlg_environment_observation(
                    node, self._observation()
                )

        self.assertEqual(len([event for event in events if event[0] == 'ack']), 3)
        self.assertEqual(len([event for event in events if event[0] == 'readback']), 1)
        self.assertEqual(node._vlg_environment_id, '')
        self.assertIsNone(node._vlg_octomap_snapshot)
        self.assertIsNone(node._vlg_environment_receipt)


class VlgPrepareSelectionTests(unittest.TestCase):
    def test_execution_association_validation_requires_explicit_frozen_proof(self):
        source = inspect.getsource(
            RobotGraspOrchestrator._build_vlg_execution_artifacts
        )
        self.assertIn('candidate_frozen=True', source)

    def test_first_feasible_rank_is_frozen_and_ground_truth_is_not_called(self):
        node = _FakePrepareNode([_candidate(1), _candidate(2), _candidate(3)])
        handoff = _handoff()
        exclusion = _target_exclusion_fixture()
        with patch(
            'robot_grasp_orchestrator.orchestrator_node.validate_unity_handoff',
            return_value=handoff,
        ), patch(
            'robot_grasp_orchestrator.orchestrator_node.derive_predicted_target_exclusion',
            return_value=exclusion,
        ):
            prepared = RobotGraspOrchestrator._prepare_vlg_plan(
                node,
                SimpleNamespace(is_cancel_requested=False),
                'the colorful cube',
                ['joint'],
                [0.0],
                [0.0, 0.0, 0.1],
                'robotiq_2f_140_tool0_axes_v1',
            )
        self.assertEqual(node.attempted_ranks, [1, 2])
        self.assertEqual(prepared.candidate_id, 'rgbd-0001:g0002')
        self.assertEqual(prepared.object_handle, '')
        self.assertEqual(prepared.evaluation_trial_id, '')
        self.assertFalse(prepared.execution_ready)
        self.assertTrue(prepared.environment_observation_applied)
        self.assertFalse(prepared.scene_collision_sync_ok)
        self.assertTrue(prepared.environment_snapshot_verified)
        self.assertEqual(prepared.environment_octomap_sha256, 'o' * 64)
        self.assertEqual(prepared.environment_octomap_serialized_bytes, 456)
        self.assertEqual(prepared.environment_id, 'e' * 64)
        self.assertTrue(prepared.environment_receipt_verified)
        self.assertEqual(prepared.environment_receipt_sha256, 'a' * 64)
        self.assertEqual(prepared.environment_filtered_cloud_sha256, 'f' * 64)
        self.assertEqual(prepared.environment_filtered_content_sha256, '1' * 64)
        self.assertEqual(prepared.environment_filtered_point_count, 101)
        self.assertEqual(prepared.environment_filtered_serialized_bytes, 1212)
        self.assertTrue(prepared.scene_observation_lease_verified)
        self.assertEqual(prepared.scene_lease_id, 'b' * 32)
        self.assertEqual(prepared.scene_fingerprint_sha256, '3' * 64)
        self.assertEqual(prepared.scene_tracked_collision_geometry_count, 12)
        self.assertTrue(prepared.full_scene_change_tracking_ok)
        self.assertFalse(prepared.full_scene_occupancy_coverage_ok)
        self.assertTrue(prepared.scene_occupancy_snapshot_verified)
        self.assertTrue(prepared.scene_occupancy_declared_volume_complete)
        self.assertEqual(prepared.scene_occupancy_occupied_voxel_count, 1)
        self.assertEqual(prepared.scene_occupancy_total_voxel_count, TOTAL_VOXELS)
        self.assertIsNotNone(prepared.scene_occupancy_snapshot)
        self.assertIsNotNone(prepared.scene_observation_lease)
        self.assertIsNotNone(prepared.environment_observation)
        self.assertIs(prepared.environment_receipt, node._vlg_environment_receipt)
        self.assertEqual(node.environment_publish_count, 1)
        self.assertEqual(node.environment_clear_count, 1)
        self.assertEqual(node.environment_snapshot_checks, 1)
        self.assertEqual(node.planning_environment_apply_count, 1)
        self.assertEqual(node.frozen_branch_replan_count, 1)
        self.assertTrue(prepared.predicted_target_exclusion_verified)
        self.assertFalse(prepared.full_object_exclusion_coverage_ok)
        self.assertTrue(prepared.planning_occupancy_applied)
        self.assertTrue(prepared.frozen_trajectory_sweep_verified)
        self.assertFalse(prepared.execution_scene_coverage_ok)
        self.assertEqual(node.vlg.info_kwargs, {'timeout': 5.0})
        self.assertEqual(
            [service for service, _payload in node.services],
            [
                'perception/capture_rgbd',
                'perception/validate_frame',
                'perception/begin_scene_lease',
                'perception/capture_scene_occupancy',
            ],
        )
        self.assertIs(node.vlg.frame, handoff.frame)

    def test_post_freeze_replan_failure_never_tries_a_lower_rank(self):
        node = _FakePrepareNode([_candidate(1), _candidate(2)])
        calls = []

        def freeze_first(_goal, candidate, *_args, **kwargs):
            calls.append((int(candidate['rank']), bool(kwargs.get('emit_feedback', True))))
            return _branch()

        def reject_frozen_branch(_goal, _branch_value, *_args):
            node.frozen_branch_replan_count += 1
            raise VlgCandidateRejected('collision in retained full-collider grid')

        node._plan_vlg_candidate = freeze_first
        node._replan_frozen_vlg_branch = reject_frozen_branch
        handoff = _handoff()
        exclusion = _target_exclusion_fixture()
        with patch(
            'robot_grasp_orchestrator.orchestrator_node.validate_unity_handoff',
            return_value=handoff,
        ), patch(
            'robot_grasp_orchestrator.orchestrator_node.derive_predicted_target_exclusion',
            return_value=exclusion,
        ):
            with self.assertRaisesRegex(
                PlanningContractError,
                'Frozen VLG candidate is infeasible',
            ):
                RobotGraspOrchestrator._prepare_vlg_plan(
                    node,
                    SimpleNamespace(is_cancel_requested=False),
                    'the colorful cube',
                    ['joint'],
                    [0.0],
                    [0.0, 0.0, 0.1],
                    'robotiq_2f_140_tool0_axes_v1',
                )
        self.assertEqual(calls, [(1, True)])
        self.assertEqual(node.frozen_branch_replan_count, 1)

    def test_frame_change_after_freeze_fails_without_trying_next_rank(self):
        node = _FakePrepareNode([_candidate(1), _candidate(2)], frame_valid=False)

        def first_rank_succeeds(_goal, candidate, *_args):
            node.attempted_ranks.append(int(candidate['rank']))
            return _branch()

        node._plan_vlg_candidate = first_rank_succeeds
        with patch(
            'robot_grasp_orchestrator.orchestrator_node.validate_unity_handoff',
            return_value=_handoff(),
        ):
            with self.assertRaisesRegex(RuntimeError, 'scene_changed'):
                RobotGraspOrchestrator._prepare_vlg_plan(
                    node,
                    SimpleNamespace(is_cancel_requested=False),
                    'the colorful cube',
                    ['joint'],
                    [0.0],
                    [0.0, 0.0, 0.1],
                    'robotiq_2f_140_tool0_axes_v1',
                )
        self.assertEqual(node.attempted_ranks, [1])

    def test_planner_timeout_aborts_prepare_without_falling_back(self):
        node = _FakePrepareNode([_candidate(1), _candidate(2)])

        def planner_times_out(_goal, candidate, *_args):
            node.attempted_ranks.append(int(candidate['rank']))
            raise TimeoutError('MoveIt service timed out')

        node._plan_vlg_candidate = planner_times_out
        with patch(
            'robot_grasp_orchestrator.orchestrator_node.validate_unity_handoff',
            return_value=_handoff(),
        ):
            with self.assertRaisesRegex(TimeoutError, 'MoveIt service timed out'):
                RobotGraspOrchestrator._prepare_vlg_plan(
                    node,
                    SimpleNamespace(is_cancel_requested=False),
                    'the colorful cube',
                    ['joint'],
                    [0.0],
                    [0.0, 0.0, 0.1],
                    'robotiq_2f_140_tool0_axes_v1',
                )
        self.assertEqual(node.attempted_ranks, [1])


class TrajectorySafetyMetricTests(unittest.TestCase):
    @staticmethod
    def _trajectory(*positions):
        return SimpleNamespace(
            joint_names=['joint'],
            points=[SimpleNamespace(positions=[value]) for value in positions],
        )

    def test_metric_catches_jump_between_opposite_sides_of_start(self):
        maximum = RobotGraspOrchestrator._maximum_plan_delta(
            ['joint'],
            [0.0],
            [self._trajectory(2.5), self._trajectory(-2.5)],
        )
        self.assertEqual(maximum, 5.0)

    def test_metric_preserves_total_excursion_limit(self):
        maximum = RobotGraspOrchestrator._maximum_plan_delta(
            ['joint'],
            [0.0],
            [self._trajectory(0.1, 2.0)],
        )
        self.assertEqual(maximum, 2.0)


class _StateValidityClient:
    def __init__(self, invalid_sample=None):
        self.invalid_sample = invalid_sample
        self.requests = []

    def call_async(self, request):
        sample_index = len(self.requests)
        self.requests.append(request)
        return SimpleNamespace(valid=sample_index != self.invalid_sample)


class FrozenTrajectorySweepMoveItTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / 'robot_openloop_description/urdf/ur3_gripper.urdf.xacro'
        cls.model_xml = subprocess.run(['xacro', str(path)], check=True, capture_output=True, text=True).stdout

    @classmethod
    def _node(cls, client, snapshot_checks):
        values = {
            'vlg_trajectory_sweep_max_joint_step_rad': 0.05,
            'vlg_trajectory_sweep_max_samples': 4096,
            'vlg_trajectory_sweep_timeout_sec': 10.0,
            'vlg_trajectory_sweep_group_name': 'ur_manipulator',
        }
        return SimpleNamespace(
            _get_state_validity=client,
            get_parameter=lambda name: SimpleNamespace(value=values[name]),
            _wait_client=lambda *_args: None,
            _wait_future=lambda future, _timeout: future,
            _require_vlg_octomap_snapshot=lambda snapshot: (
                snapshot_checks.append(snapshot)
            ),
            _check_cancel=lambda *_args: None,
            _trajectory_endpoint=RobotGraspOrchestrator._trajectory_endpoint,
            _read_wsg_model_description=lambda _deadline: cls.model_xml,
            _robot_call=lambda *_args, **_kwargs: wsg_status(
                last_command_id=10, attached=False, attached_object_handle=''),
            _validate_vlg_tool_contract=RobotGraspOrchestrator._validate_vlg_tool_contract,
            get_logger=lambda: _FakeLogger(),
        )

    @staticmethod
    def _trajectory(endpoint):
        return SimpleNamespace(
            joint_names=list(CANONICAL_JOINT_NAMES),
            points=[SimpleNamespace(positions=[endpoint]+[0.]*5)],
        )

    def test_every_dense_sample_is_submitted_to_moveit_read_only_service(self):
        client = _StateValidityClient()
        checks = []
        snapshot = OctomapSnapshot('a' * 64, 10, True)
        sweep = RobotGraspOrchestrator._validate_frozen_trajectory_sweep(
            self._node(client, checks),
            SimpleNamespace(is_cancel_requested=False),
            list(CANONICAL_JOINT_NAMES),
            [0.0]*6,
            [self._trajectory(0.12), self._trajectory(0.12), self._trajectory(0.12)],
            snapshot,
        )
        self.assertEqual(sweep.sample_count, 6)
        self.assertEqual(len(client.requests), sweep.sample_count)
        self.assertEqual(checks, [snapshot]*2)
        self.assertTrue(
            all(
                request.group_name == ''
                for request in client.requests
            )
        )
        self.assertTrue(all(not request.robot_state.is_diff for request in client.requests))
        self.assertEqual(client.requests[sweep.sample_count - 1].robot_state.joint_state.name,
                         list(CANONICAL_JOINT_NAMES)+['wsg_finger_joint','wsg_left_finger_joint'])
        self.assertAlmostEqual(
            client.requests[sweep.sample_count - 1].robot_state.joint_state.position[0],
            0.12,
        )
        self.assertTrue(all(
            request.robot_state.joint_state.name == list(CANONICAL_JOINT_NAMES)+['wsg_finger_joint', 'wsg_left_finger_joint']
            for request in client.requests
        ))
        self.assertTrue(all(list(request.robot_state.joint_state.position[-2:]) ==
                            [measured_jaw_m(.055)]*2 for request in client.requests))

    def test_one_colliding_sample_rejects_the_whole_frozen_trajectory(self):
        client = _StateValidityClient(invalid_sample=2)
        checks = []
        snapshot = OctomapSnapshot('a' * 64, 10, True)
        with self.assertRaisesRegex(
            CandidatePlanInfeasible,
            'Whole-robot WSG arm collision or no response at sample 2',
        ):
            RobotGraspOrchestrator._validate_frozen_trajectory_sweep(
                self._node(client, checks),
                SimpleNamespace(is_cancel_requested=False),
                list(CANONICAL_JOINT_NAMES),
                [0.0]*6,
                [self._trajectory(0.12), self._trajectory(0.12), self._trajectory(0.12)],
                snapshot,
            )
        self.assertEqual(len(client.requests), 3)
        self.assertEqual(checks, [snapshot])

    def test_no_hypothetical_closure_states_are_queried(self):
        client = _StateValidityClient(invalid_sample=8)
        snapshot = OctomapSnapshot('a' * 64, 10, True)
        sweep = RobotGraspOrchestrator._validate_frozen_trajectory_sweep(
                self._node(client, []),
                SimpleNamespace(is_cancel_requested=False),
                list(CANONICAL_JOINT_NAMES),
                [0.0]*6,
                [self._trajectory(0.12), self._trajectory(0.12), self._trajectory(0.12)],
                snapshot,
        )
        self.assertEqual(len(client.requests), sweep.sample_count)
        self.assertEqual(len(client.requests), 6)


class _FakeCandidatePlanner:
    def get_logger(self):
        return _FakeLogger()

    _trajectory_endpoint = staticmethod(RobotGraspOrchestrator._trajectory_endpoint)
    _trajectory_duration = staticmethod(RobotGraspOrchestrator._trajectory_duration)
    _maximum_plan_delta = staticmethod(RobotGraspOrchestrator._maximum_plan_delta)

    def __init__(self, branch_positions, branch_durations):
        self.branch_positions = branch_positions
        self.branch_durations = branch_durations
        self.calls = []
        self.parameters = {
            'max_grasp_width_m': 0.115,
            'vlg_workspace_min_xyz_m': [-1.0, -1.0, -1.0],
            'vlg_workspace_max_xyz_m': [1.0, 1.0, 1.0],
            'max_plan_joint_delta_rad': 3.0,
            'pregrasp_clearance_m': 0.10,
            'lift_distance_m': 0.08,
        }

    def get_parameter(self, name):
        return SimpleNamespace(value=self.parameters[name])

    def _check_cancel(self, _goal):
        pass

    def _feedback_prepare(self, *_args):
        pass

    def _make_pose(self, position, quaternion):
        return SimpleNamespace(position=tuple(position), quaternion=tuple(quaternion))

    def _plan(self, target_pose, start_names, start_positions, cartesian):
        call_index = len(self.calls)
        branch = call_index // 3
        segment = call_index % 3
        endpoint = self.branch_positions[branch][segment]
        duration = self.branch_durations[branch][segment]
        self.calls.append({
            'target': target_pose,
            'start_names': list(start_names),
            'start_positions': list(start_positions),
            'cartesian': cartesian,
        })
        point = SimpleNamespace(
            positions=[endpoint],
            time_from_start=SimpleNamespace(
                sec=int(duration),
                nanosec=int(round((duration - int(duration)) * 1.0e9)),
            ),
        )
        return SimpleNamespace(
            trajectory=SimpleNamespace(joint_names=['joint'], points=[point])
        )


class _FakeFrozenBranchPlanner:
    _trajectory_endpoint = staticmethod(RobotGraspOrchestrator._trajectory_endpoint)
    _trajectory_duration = staticmethod(RobotGraspOrchestrator._trajectory_duration)
    _maximum_plan_delta = staticmethod(RobotGraspOrchestrator._maximum_plan_delta)

    def __init__(self):
        self.joint_target_calls = []
        self.pose_calls = []

    def get_parameter(self, name):
        self.asserted_parameter = name
        return SimpleNamespace(value=3.0)

    def _check_cancel(self, _goal):
        pass

    @staticmethod
    def _response(endpoint, duration):
        point = SimpleNamespace(
            positions=[endpoint],
            time_from_start=SimpleNamespace(sec=duration, nanosec=0),
        )
        return SimpleNamespace(
            trajectory=SimpleNamespace(joint_names=['joint'], points=[point])
        )

    def _plan_joint_target(
        self, target_names, target_positions, start_names, start_positions
    ):
        self.joint_target_calls.append((
            list(target_names), list(target_positions),
            list(start_names), list(start_positions),
        ))
        return self._response(float(target_positions[0]), 1)

    def _plan(self, target_pose, start_names, start_positions, cartesian):
        endpoint = 0.2 + 0.1 * len(self.pose_calls)
        self.pose_calls.append((
            target_pose, list(start_names), list(start_positions), cartesian,
        ))
        return self._response(endpoint, len(self.pose_calls) + 1)


class FrozenBranchReplanTests(unittest.TestCase):
    def test_replan_reuses_frozen_symmetry_and_pregrasp_joint_endpoint(self):
        planner = _FakeFrozenBranchPlanner()
        contact_pose = object()
        pregrasp_pose = object()
        lift_pose = object()
        frozen_pregrasp = planner._response(0.15, 1)
        unused = planner._response(0.0, 1)
        frozen_branch = (
            0.4, 3.0, True,
            contact_pose, pregrasp_pose, lift_pose,
            frozen_pregrasp, unused, unused,
        )
        result = RobotGraspOrchestrator._replan_frozen_vlg_branch(
            planner,
            SimpleNamespace(is_cancel_requested=False),
            frozen_branch,
            ['joint'],
            [0.0],
        )
        self.assertEqual(
            planner.joint_target_calls,
            [(['joint'], [0.15], ['joint'], [0.0])],
        )
        self.assertEqual(
            planner.pose_calls,
            [
                (contact_pose, ['joint'], [0.15], True),
                (lift_pose, ['joint'], [0.2], True),
            ],
        )
        self.assertTrue(result[2])
        self.assertIs(result[3], contact_pose)
        self.assertIs(result[4], pregrasp_pose)
        self.assertIs(result[5], lift_pose)
        self.assertAlmostEqual(result[0], 0.3)


class VlgSymmetricBranchPlanningTests(unittest.TestCase):
    @staticmethod
    def _candidate():
        return {
            'candidate_id': 'rgbd-0001:g0001',
            'rank': 1,
            'model_score': 0.9,
            'grasp_center_xyz_m': [0.0, 0.0, 0.5],
            'rotation_matrix_row_major': [
                1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0,
            ],
            'gripper_width_m': 0.04,
            'gripper_height_m': 0.02,
            'gripper_depth_m': 0.03,
            'object_id': -1,
        }

    @staticmethod
    def _identity_transform():
        return (
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )

    def test_both_symmetries_chain_three_segments_and_joint_delta_wins(self):
        planner = _FakeCandidatePlanner(
            branch_positions=((0.10, 0.20, 0.30), (-0.05, -0.10, -0.15)),
            branch_durations=((1.0, 1.0, 1.0), (5.0, 5.0, 5.0)),
        )
        selected = RobotGraspOrchestrator._plan_vlg_candidate(
            planner,
            SimpleNamespace(is_cancel_requested=False),
            self._candidate(),
            self._identity_transform(),
            ['joint'],
            [0.0],
            [0.0, 0.0, 0.0],
        )
        self.assertEqual(len(planner.calls), 6)
        self.assertEqual(
            [call['cartesian'] for call in planner.calls],
            [False, True, True, False, True, True],
        )
        self.assertEqual(planner.calls[1]['start_positions'], [0.10])
        self.assertEqual(planner.calls[2]['start_positions'], [0.20])
        self.assertEqual(planner.calls[4]['start_positions'], [-0.05])
        self.assertEqual(planner.calls[5]['start_positions'], [-0.10])
        self.assertTrue(selected[2], 'smaller joint change must beat shorter duration')
        self.assertAlmostEqual(selected[0], 0.15)
        self.assertAlmostEqual(planner.calls[0]['target'].position[0], -0.07999100133776665)
        self.assertAlmostEqual(planner.calls[1]['target'].position[0], 0.02000899866223335)
        self.assertAlmostEqual(planner.calls[2]['target'].position[0], 0.02000899866223335)
        self.assertAlmostEqual(planner.calls[2]['target'].position[2], 0.58)

    def test_total_duration_breaks_equal_joint_delta_tie(self):
        planner = _FakeCandidatePlanner(
            branch_positions=((0.10, 0.20, 0.30), (-0.10, -0.20, -0.30)),
            branch_durations=((2.0, 2.0, 2.0), (1.0, 1.0, 1.0)),
        )
        selected = RobotGraspOrchestrator._plan_vlg_candidate(
            planner,
            SimpleNamespace(is_cancel_requested=False),
            self._candidate(),
            self._identity_transform(),
            ['joint'],
            [0.0],
            [0.0, 0.0, 0.0],
        )
        self.assertTrue(selected[2], 'shorter duration must break an equal-delta tie')

    def test_width_rejection_happens_before_moveit(self):
        planner = _FakeCandidatePlanner(
            branch_positions=((0.1, 0.2, 0.3), (-0.1, -0.2, -0.3)),
            branch_durations=((1.0, 1.0, 1.0), (1.0, 1.0, 1.0)),
        )
        candidate = self._candidate()
        candidate['gripper_width_m'] = 0.15
        with self.assertRaisesRegex(VlgCandidateRejected, 'WSG width'):
            RobotGraspOrchestrator._plan_vlg_candidate(
                planner,
                SimpleNamespace(is_cancel_requested=False),
                candidate,
                self._identity_transform(),
                ['joint'],
                [0.0],
                [0.0, 0.0, 0.0],
            )
        self.assertEqual(planner.calls, [])

    def test_supported_110mm_wsg_width_reaches_moveit(self):
        planner = _FakeCandidatePlanner(
            branch_positions=((0.1, 0.2, 0.3), (-0.1, -0.2, -0.3)),
            branch_durations=((1.0, 1.0, 1.0), (1.0, 1.0, 1.0)),
        )
        candidate = self._candidate()
        candidate['gripper_width_m'] = 0.11
        RobotGraspOrchestrator._plan_vlg_candidate(
            planner,
            SimpleNamespace(is_cancel_requested=False),
            candidate,
            self._identity_transform(),
            ['joint'],
            [0.0],
            [0.0, 0.0, 0.0],
        )
        self.assertEqual(len(planner.calls), 6)


class _FakeExecuteGoal:
    def __init__(self, plan_id, **request_fields):
        defaults = {
            'plan_id': plan_id,
            'confirm_unity_simulation': False,
            'confirmation_phrase': '',
            'execution_scene_contract_sha256': '',
            'tool0_runtime_calibration_id': '',
        }
        defaults.update(request_fields)
        self.request = SimpleNamespace(**defaults)
        self.is_cancel_requested = False
        self.aborted = False
        self.succeeded = False
        self.was_canceled = False

    def abort(self):
        self.aborted = True

    def succeed(self):
        self.succeeded = True

    def canceled(self):
        self.was_canceled = True


class _FakePreflightGoal:
    def __init__(self, plan_id):
        self.request = SimpleNamespace(plan_id=plan_id)
        self.succeeded = False
        self.aborted = False

    def succeed(self):
        self.succeeded = True

    def abort(self):
        self.aborted = True

    def canceled(self):
        raise AssertionError('preflight was unexpectedly canceled')


class _FakeTool0Goal:
    def __init__(self, reset=True, finalize=False):
        self.request = SimpleNamespace(
            reset_session=reset,
            finalize_session=finalize,
        )
        self.is_cancel_requested = False
        self.succeeded = False
        self.aborted = False

    def succeed(self):
        self.succeeded = True

    def abort(self):
        self.aborted = True

    def canceled(self):
        raise AssertionError('tool0 inspection was unexpectedly canceled')


class Tool0NoMotionInspectionTests(unittest.TestCase):
    def test_single_sample_uses_only_read_only_observation_and_fk(self):
        joint_names = [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
        ]
        payload = {
            'schema_version': 1,
            'runtime_session_id': 'f' * 32,
            'sample_id': 'a' * 32,
            'captured_at_unity_sec': 1.0,
            'stable': True,
            'base_frame_id': 'base_link',
            'tool_frame_id': 'tool0',
            'joint_names': joint_names,
            'joint_positions_rad': [0.0] * 6,
            'tool_position_base_m': [0.1, 0.2, 0.3],
            'tool_rotation_base_row_major': [1, 0, 0, 0, 1, 0, 0, 0, 1],
            'left_inner_finger_base_m': [0.1, 0.23, 0.4],
            'right_inner_finger_base_m': [0.1, 0.17, 0.4],
            'grasp_center_base_m': [0.1, 0.2, 0.4],
            'gripper_position': 0.0,
            'robot_last_command_id': 0,
            'gripper_last_command_id': 0,
            'geometry_source': 'unity_articulation_runtime_transforms',
        }
        parameters = {
            'tool0_position_tolerance_m': 0.01,
            'tool0_orientation_tolerance_deg': 2.0,
            'tool0_calibration_min_samples': 4,
            'tool0_calibration_min_joint_span_rad': 0.04,
            'tool0_calibration_coverage_joints': joint_names[3:],
        }

        def new_session():
            return Tool0CalibrationSession(
                position_tolerance_m=parameters['tool0_position_tolerance_m'],
                orientation_tolerance_deg=parameters['tool0_orientation_tolerance_deg'],
                minimum_samples=parameters['tool0_calibration_min_samples'],
                minimum_joint_span_rad=parameters['tool0_calibration_min_joint_span_rad'],
                coverage_joint_names=parameters['tool0_calibration_coverage_joints'],
            )

        services = []
        released = []
        node = SimpleNamespace(
            _tool0_calibration_session=new_session(),
            _tool0_runtime_calibration_id='',
            _tool0_runtime_session_id='',
            _new_tool0_calibration_session=new_session,
            _feedback_tool0_calibration=lambda *_args: None,
            _check_cancel=lambda *_args: None,
            _robot_call=lambda service, request: (
                services.append((service, request)) or payload
            ),
            _query_tool0_fk=lambda _observation: (
                (0.1, 0.2, 0.3), (0.0, 0.0, 0.0, 1.0)
            ),
            _release_operation=lambda: released.append(True),
            get_logger=lambda: _FakeLogger(),
        )
        forbidden = lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError('tool0 inspection attempted motion')
        )
        node._execute_trajectory = forbidden
        node._set_gripper = forbidden
        goal = _FakeTool0Goal()

        result = RobotGraspOrchestrator.inspect_tool0_calibration(node, goal)

        self.assertTrue(result.success)
        self.assertEqual(result.motion_commands_sent, 0)
        self.assertEqual(result.sample_count, 1)
        self.assertTrue(result.sample_accepted)
        self.assertTrue(result.fk_match)
        self.assertFalse(result.coverage_ok)
        self.assertFalse(result.tool0_calibration_ok)
        self.assertEqual(services, [('calibration/sample_tool0', {'schema_version': 1})])
        self.assertTrue(goal.succeeded)
        self.assertFalse(goal.aborted)
        self.assertEqual(released, [True])


class VlgNoMotionPreflightTests(unittest.TestCase):
    def test_execution_contract_preflight_bypasses_legacy_scene_chain_early(self):
        """The 120 s sticky monitor supersedes the 45 s lease for execution.

        Keep the legacy replay pipeline for historical Plan-only plans, but put
        every legacy call in the opposite branch from an execution contract.
        This structural check prevents a later edit from silently reintroducing
        an expired observation lease ahead of the execution-grade preflight.
        """

        source = textwrap.dedent(
            inspect.getsource(RobotGraspOrchestrator.preflight_prepared_grasp)
        )
        function = ast.parse(source).body[0]
        legacy_calls = {
            '_validate_scene_observation_lease',
            '_capture_scene_occupancy',
            'derive_predicted_target_exclusion',
            '_replay_vlg_environment',
        }

        def called_names(statements):
            wrapper = ast.Module(body=list(statements), type_ignores=[])
            names = set()
            for node in ast.walk(wrapper):
                if not isinstance(node, ast.Call):
                    continue
                if isinstance(node.func, ast.Attribute):
                    names.add(node.func.attr)
                elif isinstance(node.func, ast.Name):
                    names.add(node.func.id)
            return names

        split = None
        contract_branch = None
        for node in ast.walk(function):
            if not isinstance(node, ast.If):
                continue
            condition = ast.unparse(node.test).replace(' ', '')
            if 'execution_contractisnotNone' in condition:
                split, contract_branch = node, node.body
                break

        self.assertIsNotNone(
            split,
            'preflight must branch early between execution-contract and legacy plans',
        )
        self.assertIn(
            '_preflight_vlg_execution_contract',
            called_names(contract_branch),
            'execution-contract plans must enter their dedicated preflight',
        )
        self.assertTrue(
            legacy_calls.isdisjoint(called_names(contract_branch)),
            'execution-contract preflight must not call the old 15 s scene pipeline',
        )
        self.assertTrue(
            any(isinstance(node, ast.Return) for node in ast.walk(
                ast.Module(body=list(contract_branch), type_ignores=[])
            )),
            'execution-contract branch must return before the legacy pipeline',
        )
        helper_source = textwrap.dedent(
            inspect.getsource(
                RobotGraspOrchestrator._preflight_vlg_execution_contract
            )
        )
        helper = ast.parse(helper_source).body[0]
        helper_calls = called_names(helper.body)
        self.assertTrue(
            legacy_calls.isdisjoint(helper_calls),
            'execution-contract helper must not call the legacy scene pipeline',
        )
        self.assertIn(
            '_check_vlg_execution_monitor', helper_calls,
            'execution-contract helper must use sticky monitor checkpoints',
        )

    def test_preflight_uses_read_only_calls_and_keeps_all_execution_gates_closed(self):
        filtered = FilteredCloudAck(
            stamp_ns=101,
            frame_id='rgbd_optical_fixture',
            point_count=2,
            serialized_data_bytes=24,
            data_sha256='d' * 64,
            content_sha256='1' * 64,
            cloud_sha256='f' * 64,
        )
        original = EnvironmentReceipt(
            sha256='a' * 64,
            environment_id='e' * 64,
            source_cloud_sha256='c' * 64,
            source_stamp_ns=101,
            filtered_cloud=filtered,
            octomap_sha256='b' * 64,
            octomap_serialized_tree_bytes=456,
        )
        replay_filtered = FilteredCloudAck(
            stamp_ns=202,
            frame_id=filtered.frame_id,
            point_count=filtered.point_count,
            serialized_data_bytes=filtered.serialized_data_bytes,
            data_sha256=filtered.data_sha256,
            content_sha256=filtered.content_sha256,
            cloud_sha256='2' * 64,
        )
        replay = EnvironmentReceipt(
            sha256='3' * 64,
            environment_id=original.environment_id,
            source_cloud_sha256=original.source_cloud_sha256,
            source_stamp_ns=202,
            filtered_cloud=replay_filtered,
            octomap_sha256=original.octomap_sha256,
            octomap_serialized_tree_bytes=original.octomap_serialized_tree_bytes,
        )
        observation = SimpleNamespace(
            environment_id=original.environment_id,
            cloud_sha256=original.source_cloud_sha256,
        )
        scene_lease, _scene_begin_response = _scene_lease_fixture()
        scene_occupancy, scene_occupancy_response = _scene_occupancy_fixture(
            scene_lease
        )
        exclusion = _target_exclusion_fixture(observation)
        planning_observation = exclusion.as_planning_observation(observation)
        planning_snapshot = OctomapSnapshot('7' * 64, 654, True)
        planning_filtered = FilteredCloudAck(
            stamp_ns=303,
            frame_id='base_link',
            point_count=planning_observation.occupied_voxel_count,
            serialized_data_bytes=924,
            data_sha256='3' * 64,
            content_sha256='2' * 64,
            cloud_sha256='1' * 64,
        )
        planning_receipt = EnvironmentReceipt(
            sha256='0' * 64,
            environment_id=planning_observation.environment_id,
            source_cloud_sha256=planning_observation.cloud_sha256,
            source_stamp_ns=303,
            filtered_cloud=planning_filtered,
            octomap_sha256=planning_snapshot.sha256,
            octomap_serialized_tree_bytes=planning_snapshot.serialized_tree_bytes,
        )
        sweep = SimpleNamespace(
            sha256='a' * 64,
            sample_count=14,
            maximum_joint_step_rad=0.05,
        )
        prepared = SimpleNamespace(
            backend='vlg',
            created_monotonic=time.monotonic(),
            consumed=False,
            environment_id=original.environment_id,
            environment_cloud_sha256=original.source_cloud_sha256,
            environment_filtered_cloud_sha256=filtered.cloud_sha256,
            environment_filtered_content_sha256=filtered.content_sha256,
            environment_receipt_sha256=original.sha256,
            environment_receipt_verified=True,
            environment_octomap_sha256=original.octomap_sha256,
            environment_receipt=original,
            environment_observation=observation,
            scene_lease_id=scene_lease.lease_id,
            scene_lease_receipt_sha256=scene_lease.receipt_sha256,
            scene_fingerprint_sha256=scene_lease.scene_fingerprint_sha256,
            scene_tracked_collision_geometry_count=(
                scene_lease.tracked_collision_geometry_count
            ),
            scene_change_tracking_scope=scene_lease.change_tracking_scope,
            scene_occupancy_scope=scene_lease.occupancy_scope,
            scene_observation_lease_verified=True,
            full_scene_change_tracking_ok=True,
            full_scene_occupancy_coverage_ok=False,
            scene_observation_lease=scene_lease,
            scene_occupancy_snapshot_id=scene_occupancy.snapshot_id,
            scene_occupancy_receipt_sha256=scene_occupancy.receipt_sha256,
            scene_occupancy_data_sha256=scene_occupancy.data_sha256,
            scene_occupancy_profile_id=scene_occupancy.profile_id,
            scene_occupancy_occupied_voxel_count=(
                scene_occupancy.occupied_voxel_count
            ),
            scene_occupancy_total_voxel_count=scene_occupancy.total_voxel_count,
            scene_occupancy_snapshot_verified=True,
            scene_occupancy_declared_volume_complete=True,
            scene_occupancy_snapshot=scene_occupancy,
            predicted_target_exclusion_id=exclusion.exclusion_id,
            predicted_target_exclusion_profile_id=exclusion.profile_id,
            predicted_target_surface_sha256=exclusion.target_surface_sha256,
            predicted_target_exclusion_receipt_sha256=exclusion.receipt_sha256,
            predicted_target_excluded_data_sha256=exclusion.excluded_data_sha256,
            predicted_target_retained_data_sha256=exclusion.retained_data_sha256,
            predicted_target_excluded_voxel_count=exclusion.excluded_voxel_count,
            predicted_target_retained_voxel_count=exclusion.retained_voxel_count,
            predicted_target_exclusion_verified=True,
            predicted_target_exclusion=exclusion,
            planning_occupancy_receipt_sha256=planning_receipt.sha256,
            planning_occupancy_octomap_sha256=planning_snapshot.sha256,
            planning_occupancy_observation=planning_observation,
            planning_occupancy_receipt=planning_receipt,
            planning_occupancy_snapshot=planning_snapshot,
            frozen_trajectory_sweep_sha256=sweep.sha256,
            frozen_trajectory_sweep_sample_count=sweep.sample_count,
            frozen_trajectory_sweep=sweep,
            frame_id='rgbd-0001',
            scene_revision=7,
            start_joint_names=['joint'],
            start_joint_positions=[0.0],
            tool_axis_calibration_id='robotiq_2f_140_tool0_axes_v1',
        )
        services = []

        def robot_call(service, payload):
            services.append((service, payload))
            if service == 'perception/validate_scene_lease':
                return _valid_scene_lease_response(scene_lease)
            if service == 'perception/capture_scene_occupancy':
                return scene_occupancy_response
            if service == 'perception/validate_frame':
                return {
                    'schema_version': 1,
                    'frame_id': 'rgbd-0001',
                    'valid': True,
                    'reason': 'valid',
                    'current_scene_revision': 7,
                    'frame_age_sec': 1.0,
                }
            return {}

        released = []
        node = SimpleNamespace(
            _plans_lock=threading.Lock(),
            _plans={'vlg-plan': prepared},
            _feedback_preflight=lambda *_args: None,
            _check_cancel=lambda *_args: None,
            _robot_call=robot_call,
            _validate_scene_observation_lease=lambda lease: (
                RobotGraspOrchestrator._validate_scene_observation_lease(node, lease)
            ),
            _capture_scene_occupancy=lambda lease: (
                RobotGraspOrchestrator._capture_scene_occupancy(node, lease)
            ),
            _validate_robot_status=lambda _status: None,
            _validate_joint_state=lambda _state: (['joint'], [0.0]),
            _validate_vlg_tool_contract=lambda _status: prepared.tool_axis_calibration_id,
            _runtime_tool0_calibration_is_live=lambda: False,
            _replay_vlg_environment=lambda _prepared: (
                OctomapSnapshot('b' * 64, 456, True),
                replay,
            ),
            _replay_planning_occupancy_and_sweep=lambda _goal, _prepared: (
                planning_snapshot,
                planning_receipt,
                sweep,
            ),
            _release_operation=lambda: released.append(True),
            get_parameter=lambda name: SimpleNamespace(
                value={'plan_ttl_sec': 120.0, 'joint_start_tolerance_rad': 0.01}[name]
            ),
            get_logger=lambda: _FakeLogger(),
        )
        goal = _FakePreflightGoal('vlg-plan')
        with patch(
            'robot_grasp_orchestrator.orchestrator_node.derive_predicted_target_exclusion',
            return_value=exclusion,
        ):
            result = RobotGraspOrchestrator.preflight_prepared_grasp(node, goal)

        self.assertTrue(result.success)
        self.assertTrue(result.environment_replay_verified)
        self.assertTrue(result.scene_occupancy_snapshot_verified)
        self.assertTrue(result.scene_occupancy_replay_verified)
        self.assertTrue(result.predicted_target_exclusion_verified)
        self.assertTrue(result.planning_occupancy_replay_verified)
        self.assertTrue(result.frozen_trajectory_sweep_verified)
        self.assertFalse(result.full_object_exclusion_coverage_ok)
        self.assertFalse(result.execution_scene_coverage_ok)
        self.assertFalse(result.scene_collision_sync_ok)
        self.assertFalse(result.tool0_calibration_ok)
        self.assertFalse(result.execution_ready)
        self.assertEqual(
            [service for service, _payload in services],
            [
                'perception/validate_scene_lease',
                'perception/capture_scene_occupancy',
                'perception/validate_frame',
                'robot/get_status',
                'robot/get_joint_state',
                'gripper/get_status',
            ],
        )
        self.assertTrue(goal.succeeded)
        self.assertFalse(goal.aborted)
        self.assertEqual(released, [True])

    def test_preflight_rejects_a_changed_occupancy_before_robot_checks(self):
        scene_lease, _scene_begin_response = _scene_lease_fixture()
        occupancy, _occupancy_response = _scene_occupancy_fixture(scene_lease)
        changed_occupancy = replace(
            occupancy,
            data_sha256='9' * 64,
        )
        prepared = SimpleNamespace(
            plan_id='vlg-plan',
            backend='vlg',
            created_monotonic=time.monotonic(),
            consumed=False,
            environment_id='e' * 64,
            environment_receipt_sha256='a' * 64,
            environment_filtered_content_sha256='1' * 64,
            environment_octomap_sha256='b' * 64,
            scene_lease_id=scene_lease.lease_id,
            scene_lease_receipt_sha256=scene_lease.receipt_sha256,
            scene_fingerprint_sha256=scene_lease.scene_fingerprint_sha256,
            scene_tracked_collision_geometry_count=(
                scene_lease.tracked_collision_geometry_count
            ),
            scene_change_tracking_scope=scene_lease.change_tracking_scope,
            scene_occupancy_scope=scene_lease.occupancy_scope,
            scene_observation_lease_verified=True,
            full_scene_change_tracking_ok=True,
            full_scene_occupancy_coverage_ok=False,
            scene_observation_lease=scene_lease,
            scene_occupancy_snapshot_id=occupancy.snapshot_id,
            scene_occupancy_receipt_sha256=occupancy.receipt_sha256,
            scene_occupancy_data_sha256=occupancy.data_sha256,
            scene_occupancy_profile_id=occupancy.profile_id,
            scene_occupancy_occupied_voxel_count=(
                occupancy.occupied_voxel_count
            ),
            scene_occupancy_total_voxel_count=occupancy.total_voxel_count,
            scene_occupancy_snapshot_verified=True,
            scene_occupancy_declared_volume_complete=True,
            scene_occupancy_snapshot=occupancy,
            predicted_target_exclusion_id='9' * 64,
            predicted_target_exclusion_receipt_sha256='6' * 64,
            predicted_target_excluded_voxel_count=9,
            predicted_target_retained_voxel_count=77,
            planning_occupancy_receipt_sha256='0' * 64,
            planning_occupancy_octomap_sha256='7' * 64,
            frozen_trajectory_sweep_sha256='a' * 64,
            frozen_trajectory_sweep_sample_count=14,
        )
        released = []

        def forbidden_robot_call(*_args, **_kwargs):
            raise AssertionError(
                'occupancy mismatch reached a later Unity/robot check'
            )

        node = SimpleNamespace(
            _plans_lock=threading.Lock(),
            _plans={'vlg-plan': prepared},
            _feedback_preflight=lambda *_args: None,
            _check_cancel=lambda *_args: None,
            _validate_scene_observation_lease=lambda _lease: SimpleNamespace(
                valid=True,
                reason='valid',
                age_sec=0.1,
                remaining_ttl_sec=44.9,
                scene_unchanged=True,
            ),
            _capture_scene_occupancy=lambda _lease: changed_occupancy,
            _robot_call=forbidden_robot_call,
            _release_operation=lambda: released.append(True),
            get_parameter=lambda name: SimpleNamespace(
                value={'plan_ttl_sec': 120.0}[name]
            ),
            get_logger=lambda: _FakeLogger(),
        )
        goal = _FakePreflightGoal('vlg-plan')
        node._cleanup_failed_preflight = lambda plan: RobotGraspOrchestrator._cleanup_failed_preflight(node, plan)
        result = RobotGraspOrchestrator.preflight_prepared_grasp(node, goal)

        self.assertFalse(result.success)
        self.assertEqual(result.failed_stage, 'REPLAY_SCENE_OCCUPANCY')
        self.assertIn('occupancy changed', result.message)
        self.assertTrue(prepared.consumed)
        self.assertEqual(prepared.preflight_authorized_contract_sha256, '')
        self.assertFalse(result.scene_occupancy_replay_verified)
        self.assertTrue(goal.aborted)
        self.assertEqual(released, [True])


class VlgExecutionGateTests(unittest.TestCase):
    def test_execution_runtime_requires_exact_unity_editor_contract(self):
        info = {
            'protocol_version': '1.0',
            'robot_type': 'UR3_Unity',
            'command_unit': 'rad',
            'runtime_environment': 'unity_editor_simulation',
            'frozen_grasp_association_service': 'execution/associate_frozen_grasp',
            'frozen_grasp_association_geometry_source': (
                'unity_physics_generic_frozen_grasp_association'
            ),
            'frozen_grasp_association_policy': (
                'unique_dynamic_rigidbody_in_frozen_parallel_jaw_corridor_v1'
            ),
            'execution_scene_monitor_begin_service': 'execution/begin_scene_monitor',
            'execution_scene_monitor_check_service': 'execution/check_scene_monitor',
            'execution_scene_monitor_end_service': 'execution/end_scene_monitor',
            'execution_scene_monitor_ttl_sec': MONITOR_TTL_SEC,
            'execution_scene_monitor_max_internal_audit_gap_sec': 0.25,
            'execution_scene_monitor_continuous_sticky': True,
            'execution_scene_motion_interlock_available': True,
            'execution_scene_monitor_trigger': (
                'unity_main_thread_update_every_rendered_frame_sticky'
            ),
            'execution_scene_monitor_tracking_scope': (
                'camera_base_and_all_enabled_non_robot_nontrigger_colliders_'
                'with_server_bound_target_partition'
            ),
            'execution_scene_monitor_attached_motion_policy': (
                'server_bound_target_motion_during_contact_closure_or_lift'
            ),
            'execution_target_excluded_occupancy_policy': (
                'excludes_server_associated_frozen_target_subtree_no_identity_export'
            ),
            'frozen_grasp_association_available': True,
            'execution_scene_monitor_available': True,
        }
        RobotGraspOrchestrator._validate_vlg_unity_execution_runtime(info)
        for field, replacement in (
            ('robot_type', 'UR3_Hardware'),
            ('runtime_environment', 'hardware'),
            ('protocol_version', '0.9'),
            ('execution_scene_monitor_available', False),
        ):
            with self.subTest(field=field):
                changed = dict(info)
                changed[field] = replacement
                with self.assertRaises(RuntimeError):
                    RobotGraspOrchestrator._validate_vlg_unity_execution_runtime(changed)

    def test_vlg_execute_is_rejected_before_io_when_release_switch_is_off(self):
        prepared = SimpleNamespace(
            backend='vlg',
            execution_ready=True,
            execution_block_reason=VLG_EXECUTION_BLOCK_REASON,
        )
        goal = _FakeExecuteGoal('vlg-plan')
        released = []

        def forbidden_io(*_args, **_kwargs):
            raise AssertionError('VLG execution gate performed external I/O')

        node = SimpleNamespace(
            _plans_lock=threading.Lock(),
            _plans={'vlg-plan': prepared},
            _robot_call=forbidden_io,
            _validate_prepared_plan=forbidden_io,
            _set_gripper=forbidden_io,
            _execute_trajectory=forbidden_io,
            _feedback_execute=lambda *_args: None,
            _check_cancel=lambda *_args: None,
            _release_operation=lambda: released.append(True),
            get_parameter=lambda name: SimpleNamespace(
                value={'vlg_unity_execution_enabled': False}[name]
            ),
            get_logger=lambda: _FakeLogger(),
        )
        node._execute_vlg_prepared_grasp = lambda goal_handle, plan, result: (
            RobotGraspOrchestrator._execute_vlg_prepared_grasp(
                node, goal_handle, plan, result
            )
        )
        node._validate_vlg_execution_plan = lambda plan, request: (
            RobotGraspOrchestrator._validate_vlg_execution_plan(
                node, plan, request
            )
        )
        result = RobotGraspOrchestrator.execute_prepared_grasp(node, goal)
        self.assertFalse(result.success)
        self.assertEqual(result.failed_stage, 'AUTHORIZE_VLG_UNITY')
        self.assertEqual(result.final_command_id, 0)
        self.assertIn('disabled', result.message.lower())
        self.assertTrue(goal.aborted)
        self.assertEqual(released, [True])

    @staticmethod
    def _controlled_execution_fixture(
        fail_monitor_call=0,
        *,
        stop_confirmed=True,
        fail_monitor_end=False,
    ):
        calls = []
        contract = SimpleNamespace(sha256='a' * 64, monitor_id='b' * 32)
        guard = object()
        prepared = SimpleNamespace(
            backend='vlg',
            consumed=False,
            object_handle='obj-0123456789ab',
            evaluation_trial_id='',
            pregrasp_trajectory='pregrasp-trajectory',
            descend_trajectory='descend-trajectory',
            lift_trajectory='lift-trajectory',
        )
        monitor_count = {'value': 0}

        def monitor(_contract, _guard, phase):
            monitor_count['value'] += 1
            calls.append(('monitor', phase, monitor_count['value']))
            if fail_monitor_call and monitor_count['value'] == fail_monitor_call:
                raise RuntimeError('sticky scene monitor rejected geometry change')

        def robot_call(service, payload):
            calls.append((service, payload))
            if service == 'evaluation/begin_trial':
                return {'accepted': True, 'trial_id': 'trial-fixture'}
            if service == 'evaluation/score_trial':
                return {
                    'valid': True,
                    'object_attached': True,
                    'attached_object_handle': prepared.object_handle,
                    'object_lift_m': 0.08,
                }
            if service == 'gripper/get_status':
                return {
                    'attached': True,
                    'attached_object_handle': prepared.object_handle,
                }
            raise AssertionError(f'unexpected service {service}')

        def set_gripper(position, attach_target, expected_object_handle='', *, goal_handle=None):
            calls.append(('gripper', position, attach_target, expected_object_handle))
            if attach_target:
                return {
                    'ready': True, 'moving': False, 'last_command_id': 10,
                    'gripper_model': 'WSG-50-110-flat-pad', 'runtime_session_id': 'a'*32,
                    'jaw_state_schema': 1, 'jaw_measurement_sequence': 90,
                    'jaw_joint_names': ['wsg_finger_joint', 'wsg_left_finger_joint'],
                    'jaw_positions_m': [.024, .024], 'message': 'held',
                    'contact_execution_supported': True,
                    'attached': True,
                    'attached_object_handle': prepared.object_handle,
                }
            return {'attached': False}

        command_ids = iter((11, 22, 33))

        def execute_trajectory(_goal, trajectory, stage):
            calls.append(('trajectory', stage, trajectory))
            return SimpleNamespace(final_command_id=next(command_ids))

        stopped = []

        def stop_and_confirm(stage):
            stopped.append(stage)
            calls.append(('stop', stage, stop_confirmed))
            return stop_confirmed

        def validate_and_consume(_prepared, _request):
            # The production authorization path burns the exact frozen plan
            # immediately before its single Unity monitor arming request.
            _prepared.consumed = True
            return contract, guard

        def end_monitor(*_args, **kwargs):
            calls.append(('monitor_end', kwargs.get('require_valid')))
            if fail_monitor_end:
                raise RuntimeError('monitor end transport failed')

        node = SimpleNamespace(
            _plans_lock=threading.Lock(),
            _plans={'vlg-plan': prepared},
            _feedback_execute=lambda *_args: None,
            _validate_vlg_execution_plan=validate_and_consume,
            _check_vlg_execution_monitor=monitor,
            _end_vlg_execution_monitor=end_monitor,
            _check_cancel=lambda *_args: None,
            _robot_call=robot_call,
            _set_gripper=set_gripper,
            _classify_close_result=RobotGraspOrchestrator._classify_close_result,
            _execute_trajectory=execute_trajectory,
            _wait_robot_endpoint=lambda trajectory: calls.append(
                ('endpoint', trajectory)
            ),
            _best_effort_stop_and_invalidate=stop_and_confirm,
            _release_operation=lambda: calls.append(('released',)),
            get_parameter=lambda name: SimpleNamespace(
                value={
                    'hold_after_lift_sec': 0.0,
                    'min_verified_lift_m': 0.05,
                }[name]
            ),
            get_logger=lambda: _FakeLogger(),
        )
        node._execute_vlg_prepared_grasp = lambda goal_handle, plan, result: (
            RobotGraspOrchestrator._execute_vlg_prepared_grasp(
                node, goal_handle, plan, result
            )
        )
        return node, prepared, calls, stopped

    def test_controlled_vlg_executes_frozen_segments_and_scores_last(self):
        node, prepared, calls, stopped = self._controlled_execution_fixture()
        goal = _FakeExecuteGoal('vlg-plan')
        result = RobotGraspOrchestrator.execute_prepared_grasp(node, goal)

        self.assertTrue(result.success)
        self.assertTrue(goal.succeeded)
        self.assertTrue(prepared.consumed)
        self.assertEqual(result.completed_motion_segments, 3)
        self.assertEqual(result.final_command_id, 33)
        self.assertEqual(stopped, [])
        trajectories = [item[1] for item in calls if item[0] == 'trajectory']
        self.assertEqual(trajectories, ['pregrasp', 'descend', 'lift'])
        begin_index = next(i for i, item in enumerate(calls) if item[0] == 'evaluation/begin_trial')
        first_motion_index = next(i for i, item in enumerate(calls) if item[0] == 'gripper')
        score_index = next(i for i, item in enumerate(calls) if item[0] == 'evaluation/score_trial')
        end_index = next(i for i, item in enumerate(calls) if item[0] == 'monitor_end')
        self.assertLess(begin_index, first_motion_index)
        self.assertLess(end_index, score_index)

    def test_scene_change_after_first_segment_stops_and_never_falls_back(self):
        # check 1/2 surround open, 3 precedes pregrasp and 4 follows it.
        node, prepared, calls, stopped = self._controlled_execution_fixture(
            fail_monitor_call=4
        )
        goal = _FakeExecuteGoal('vlg-plan')
        result = RobotGraspOrchestrator.execute_prepared_grasp(node, goal)

        self.assertFalse(result.success)
        self.assertTrue(goal.aborted)
        self.assertTrue(prepared.consumed)
        self.assertEqual(result.completed_motion_segments, 1)
        self.assertEqual(stopped, ['CHECK_AFTER_PREGRASP'])
        self.assertEqual(
            [item[1] for item in calls if item[0] == 'trajectory'],
            ['pregrasp'],
        )
        self.assertFalse(any(item[0] == 'evaluation/score_trial' for item in calls))

    def test_confirmed_stop_precedes_failed_monitor_end(self):
        node, _prepared, calls, stopped = self._controlled_execution_fixture(
            fail_monitor_call=4,
            stop_confirmed=True,
        )
        result = RobotGraspOrchestrator.execute_prepared_grasp(
            node, _FakeExecuteGoal('vlg-plan')
        )

        self.assertFalse(result.success)
        self.assertEqual(stopped, ['CHECK_AFTER_PREGRASP'])
        stop_index = next(i for i, call in enumerate(calls) if call[0] == 'stop')
        end_index = next(
            i for i, call in enumerate(calls) if call[0] == 'monitor_end'
        )
        self.assertLess(stop_index, end_index)

    def test_unconfirmed_stop_keeps_monitor_armed_until_ttl(self):
        node, prepared, calls, stopped = self._controlled_execution_fixture(
            fail_monitor_call=4,
            stop_confirmed=False,
        )
        result = RobotGraspOrchestrator.execute_prepared_grasp(
            node, _FakeExecuteGoal('vlg-plan')
        )

        self.assertFalse(result.success)
        self.assertTrue(prepared.consumed)
        self.assertEqual(stopped, ['CHECK_AFTER_PREGRASP'])
        self.assertFalse(
            any(call[0] == 'monitor_end' for call in calls),
            'an unconfirmed stop must leave the sticky interlock armed until TTL',
        )
        self.assertIn('MONITOR_CLEANUP_DEFERRED', result.message)

    def test_failed_monitor_cleanup_is_reported_in_action_result(self):
        node, _prepared, calls, stopped = self._controlled_execution_fixture(
            fail_monitor_call=4,
            stop_confirmed=True,
            fail_monitor_end=True,
        )
        result = RobotGraspOrchestrator.execute_prepared_grasp(
            node, _FakeExecuteGoal('vlg-plan')
        )

        self.assertFalse(result.success)
        self.assertEqual(stopped, ['CHECK_AFTER_PREGRASP'])
        self.assertTrue(any(call[0] == 'monitor_end' for call in calls))
        self.assertIn('MONITOR_CLEANUP_FAILED', result.message)

    def test_stop_confirmation_requires_arm_and_gripper_stationary(self):
        calls = []

        def robot_call(service, _payload, timeout=0.0):
            calls.append((service, timeout))
            if service == 'robot/stop':
                return {'accepted': True}
            if service == 'robot/get_status':
                return {'ready': True, 'error': False, 'moving': False}
            if service == 'gripper/get_status':
                return {'ready': True, 'moving': False}
            raise AssertionError(service)

        node = SimpleNamespace(
            _robot_call=robot_call,
            _invalidate_commanded_state=lambda reason: calls.append(
                ('invalidate', reason)
            ),
            get_logger=lambda: _FakeLogger(),
        )
        with patch(
            'robot_grasp_orchestrator.orchestrator_node.time.monotonic',
            side_effect=(0.0, 0.0),
        ):
            confirmed = RobotGraspOrchestrator._best_effort_stop_and_invalidate(
                node, 'fixture'
            )
        self.assertTrue(confirmed)
        self.assertTrue(any(call[0] == 'gripper/get_status' for call in calls))
        self.assertTrue(any(call[0] == 'invalidate' for call in calls))

    def test_moving_gripper_keeps_stop_unconfirmed(self):
        def robot_call(service, _payload, timeout=0.0):
            if service == 'robot/stop':
                return {'accepted': True}
            if service == 'robot/get_status':
                return {'ready': True, 'error': False, 'moving': False}
            if service == 'gripper/get_status':
                return {'ready': True, 'moving': True}
            raise AssertionError(service)

        node = SimpleNamespace(
            _robot_call=robot_call,
            _invalidate_commanded_state=lambda _reason: None,
            get_logger=lambda: _FakeLogger(),
        )
        with patch(
            'robot_grasp_orchestrator.orchestrator_node.time.monotonic',
            side_effect=(0.0, 0.0, 3.0),
        ), patch(
            'robot_grasp_orchestrator.orchestrator_node.time.sleep'
        ):
            confirmed = RobotGraspOrchestrator._best_effort_stop_and_invalidate(
                node, 'fixture'
            )
        self.assertFalse(confirmed)


class VlgEnvironmentCleanupTests(unittest.TestCase):
    def test_confirmed_cleanup_clears_dirty_flag(self):
        calls = []
        node = SimpleNamespace(
            _vlg_environment_active=True,
            _clear_vlg_environment=lambda: calls.append('clear'),
        )
        RobotGraspOrchestrator._ensure_no_stale_vlg_environment(node)
        self.assertEqual(calls, ['clear'])
        self.assertFalse(node._vlg_environment_active)

    def test_failed_cleanup_keeps_dirty_flag_for_fail_closed_retry(self):
        def fail_clear():
            raise TimeoutError('OctoMap clear unavailable')

        node = SimpleNamespace(
            _vlg_environment_active=True,
            _clear_vlg_environment=fail_clear,
        )
        with self.assertRaisesRegex(TimeoutError, 'clear unavailable'):
            RobotGraspOrchestrator._ensure_no_stale_vlg_environment(node)
        self.assertTrue(node._vlg_environment_active)


class PreparedPlanCacheTests(unittest.TestCase):
    def test_storing_plan_releases_expired_and_consumed_replay_material(self):
        now = time.monotonic()
        fresh = SimpleNamespace(
            plan_id='fresh', created_monotonic=now - 1.0, consumed=False
        )
        expired = SimpleNamespace(
            plan_id='expired', created_monotonic=now - 121.0, consumed=False
        )
        consumed = SimpleNamespace(
            plan_id='consumed', created_monotonic=now - 1.0, consumed=True
        )
        new = SimpleNamespace(
            plan_id='new', created_monotonic=now, consumed=False
        )
        node = SimpleNamespace(
            _plans_lock=threading.Lock(),
            _plans={
                fresh.plan_id: fresh,
                expired.plan_id: expired,
                consumed.plan_id: consumed,
            },
            get_parameter=lambda _name: SimpleNamespace(value=120.0),
        )
        RobotGraspOrchestrator._store_prepared_plan(node, new)
        self.assertEqual(set(node._plans), {'fresh', 'new'})


if __name__ == '__main__':
    unittest.main()
