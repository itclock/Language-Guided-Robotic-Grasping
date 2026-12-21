import base64
import copy
import hashlib
import unittest

from robot_grasp_orchestrator.vlg_client import (
    DEFAULT_PORT,
    MAX_IMAGE_HEIGHT,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_WIDTH,
    MAX_PACKET_SIZE,
    MAX_PROMPT_CHARACTERS,
    MAX_PROMPT_UTF8_BYTES,
    MAX_RGB_BYTES,
    MAX_TOP_K,
    DEFAULT_PROFILE_SHA256,
    SUPPORTED_SERVICES,
    VlgProtocolError,
    VlgRemoteError,
    VlgTcpClient,
    _validate_remote_error,
    loads_json_object,
    validate_frame_exchange,
    validate_info_infer_association,
    validate_infer_exchange,
    validate_unity_handoff,
)


def _synthetic_jpeg(width=640, height=480):
    # The contract reader only needs the standard SOI/SOF0/EOI structure to
    # independently verify the declared dimensions; image decoding stays in 5009.
    return (
        b'\xff\xd8\xff\xc0\x00\x11\x08'
        + int(height).to_bytes(2, 'big')
        + int(width).to_bytes(2, 'big')
        + b'\x03\x01\x11\x00\x02\x11\x00\x03\x11\x00\xff\xd9'
    )


def _packed_mask(width, height, set_bits):
    pixels = int(width) * int(height)
    if not 0 <= int(set_bits) <= pixels:
        raise ValueError('set_bits is outside the image')
    packed = bytearray((pixels + 7) // 8)
    for index in range(int(set_bits)):
        packed[index // 8] |= 1 << (7 - index % 8)
    return bytes(packed)


def make_handoff(frame_id='rgbd-0001', scene_revision=7):
    rgb = _synthetic_jpeg()
    depth = b'\x00\x00' * (640 * 480)
    frame = {
        'frame_id': frame_id,
        'scene_revision': scene_revision,
        'captured_at_unity_sec': 123.5,
        'camera': {
            'width': 640,
            'height': 480,
            'pixel_origin': 'top_left',
            'rgb_depth_registered': True,
            'optical_frame_id': 'unity_capture_camera_optical',
            'projection_model': 'pinhole',
            'coordinate_convention': 'ros_camera_optical',
            'intrinsics': {'fx': 430.0, 'fy': 431.0, 'cx': 319.5, 'cy': 239.5},
            'distortion': {'model': 'none', 'coefficients': []},
        },
        'rgb': {
            'encoding': 'jpeg',
            'color_space': 'srgb',
            'data_base64': base64.b64encode(rgb).decode('ascii'),
            'sha256': hashlib.sha256(rgb).hexdigest(),
        },
        'depth': {
            'encoding': 'uint16_le',
            'data_base64': base64.b64encode(depth).decode('ascii'),
            'sha256': hashlib.sha256(depth).hexdigest(),
            'depth_scale': 1000.0,
            'invalid_value': 0,
            'quantity': 'optical_z',
        },
    }
    return {
        'schema_version': 1,
        'frame': frame,
        'extrinsics': {
            'base_frame_id': 'base_link',
            'base_from_optical_matrix_row_major': [
                1.0, 0.0, 0.0, 0.1,
                0.0, 1.0, 0.0, -0.2,
                0.0, 0.0, 1.0, 0.3,
                0.0, 0.0, 0.0, 1.0,
            ],
        },
    }


def make_infer_result(handoff, prompt='the colorful cube'):
    frame = handoff['frame']
    packed_mask = _packed_mask(640, 480, 2000)
    return {
        'schema_version': 1,
        'status': 'ok',
        'frame_id': frame['frame_id'],
        'scene_revision': frame['scene_revision'],
        'camera_optical_frame_id': frame['camera']['optical_frame_id'],
        'coordinate_convention': 'ros_camera_optical',
        'image_size': {'width': 640, 'height': 480},
        'pose_convention': {
            'matrix_name': 'R_camera_optical_from_grasp',
            'storage': 'row_major',
            'vector_convention': 'column_vectors',
            'columns': ['approach', 'closing', 'binormal'],
            'handedness': 'right',
            'linear_unit': 'm',
            'translation_reference': 'grasp_center',
            'approach_direction': 'from_pregrasp_toward_object',
        },
        'grounding': {'bbox_xyxy_px': [10.0, 20.0, 100.0, 120.0], 'mask_pixel_count': 2000},
        'target_mask': {
            'encoding': 'bitpack_msb_row_major',
            'width': 640,
            'height': 480,
            'data_base64': base64.b64encode(packed_mask).decode('ascii'),
            'sha256': hashlib.sha256(packed_mask).hexdigest(),
        },
        'candidates': [{
            'candidate_id': frame['frame_id'] + ':g0001',
            'rank': 1,
            'model_score': 0.8,
            'grasp_center_xyz_m': [0.1, 0.2, 0.7],
            'rotation_matrix_row_major': [1.0, 0.0, 0.0,
                                          0.0, 1.0, 0.0,
                                          0.0, 0.0, 1.0],
            'gripper_width_m': 0.05,
            'gripper_height_m': 0.02,
            'gripper_depth_m': 0.03,
            'object_id': -1,
        }],
        'counts': {
            'raw_candidate_count': 4,
            'target_mask_candidate_count': 3,
            'collision_free_candidate_count': 2,
            'returned_candidate_count': 1,
        },
        'processing': {
            'nms_applied': True,
            'collision_precheck_applied': True,
            'collision_cloud_scope': 'full_registered_depth',
        },
        'timings_ms': {
            'decode': 1.0,
            'grounding': 2.0,
            'pointcloud': 3.0,
            'grasp': 4.0,
            'filtering': 5.0,
            'total': 15.0,
        },
        'model': {
            'pipeline_name': 'RefTR+FGC-GraspNet',
            'service_version': '1.1.0',
            'visual_checkpoint_sha256': '1' * 64,
            'grasp_checkpoint_sha256': '2' * 64,
            'profile_sha256': DEFAULT_PROFILE_SHA256,
        },
        'request': {
            'profile_id': 'default-v1',
            'request_seed': 42,
            'requested_top_k': 5,
            'rgb_sha256': frame['rgb']['sha256'],
            'depth_sha256': frame['depth']['sha256'],
            'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
        },
    }


def make_info_result():
    return {
        'schema_version': 1,
        'contract_id': 'vlg-service-v1',
        'protocol_version': 1,
        'service_version': '1.1.0',
        'ready': True,
        'default_port': DEFAULT_PORT,
        'device': {'resolved': 'cuda:0', 'gpu_name': 'test gpu'},
        'supported_services': list(SUPPORTED_SERVICES),
        'encodings': {
            'rgb': ['jpeg'],
            'depth': ['uint16_le'],
            'target_mask': ['bitpack_msb_row_major'],
        },
        'limits': {
            'max_packet_bytes': MAX_PACKET_SIZE,
            'max_image_width': MAX_IMAGE_WIDTH,
            'max_image_height': MAX_IMAGE_HEIGHT,
            'max_image_pixels': MAX_IMAGE_PIXELS,
            'max_rgb_encoded_bytes': MAX_RGB_BYTES,
            'max_prompt_characters': MAX_PROMPT_CHARACTERS,
            'max_prompt_utf8_bytes': MAX_PROMPT_UTF8_BYTES,
            'max_top_k': MAX_TOP_K,
        },
        'active_profile': {'profile_id': 'default-v1', 'sha256': DEFAULT_PROFILE_SHA256},
        'model': {
            'pipeline_name': 'VL-Grasp RefTR-R50 + FGC-GraspNet',
            'visual_checkpoint_sha256': '1' * 64,
            'grasp_checkpoint_sha256': '2' * 64,
        },
    }


class VlgUnityHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.handoff = make_handoff()

    def test_valid_handoff_preserves_frame_for_verbatim_forwarding(self):
        parsed = validate_unity_handoff(self.handoff)
        self.assertIs(parsed.frame, self.handoff['frame'])
        self.assertEqual(parsed.frame_contract.frame_id, 'rgbd-0001')
        self.assertEqual(parsed.frame_contract.scene_revision, 7)

    def test_ground_truth_or_handle_fields_are_not_accepted(self):
        for forbidden_key, forbidden_value in (
            ('object_handle', 'obj-secret'),
            ('object_name', 'Cube'),
            ('mask', [1, 0, 1]),
            ('object_transform', [1.0] * 16),
        ):
            payload = copy.deepcopy(self.handoff)
            payload['frame'][forbidden_key] = forbidden_value
            with self.subTest(forbidden_key=forbidden_key):
                with self.assertRaisesRegex(VlgProtocolError, 'fields are invalid'):
                    validate_unity_handoff(payload)

    def test_camera_display_name_is_not_accepted(self):
        payload = copy.deepcopy(self.handoff)
        payload['frame']['camera']['camera_name'] = 'Main Camera'
        with self.assertRaisesRegex(VlgProtocolError, 'fields are invalid'):
            validate_unity_handoff(payload)

    def test_corrupt_depth_hash_is_rejected_before_vlg(self):
        payload = copy.deepcopy(self.handoff)
        payload['frame']['depth']['sha256'] = '0' * 64
        with self.assertRaisesRegex(VlgProtocolError, 'SHA-256 mismatch'):
            validate_unity_handoff(payload)

    def test_changed_frame_is_a_normal_invalid_result(self):
        request = {'schema_version': 1, 'frame_id': 'rgbd-0001', 'scene_revision': 7}
        parsed = validate_frame_exchange(request, {
            'schema_version': 1,
            'frame_id': 'rgbd-0001',
            'valid': False,
            'reason': 'scene_changed',
            'current_scene_revision': 8,
            'frame_age_sec': 1.5,
        })
        self.assertFalse(parsed.valid)
        self.assertEqual(parsed.reason, 'scene_changed')

    def test_cross_frame_validation_response_is_rejected(self):
        request = {'schema_version': 1, 'frame_id': 'rgbd-0001', 'scene_revision': 7}
        with self.assertRaisesRegex(VlgProtocolError, 'another frame'):
            validate_frame_exchange(request, {
                'schema_version': 1,
                'frame_id': 'rgbd-OTHER',
                'valid': True,
                'reason': 'valid',
                'current_scene_revision': 7,
                'frame_age_sec': 0.1,
            })


class VlgInferenceExchangeTests(unittest.TestCase):
    def test_result_is_bound_to_frame_prompt_profile_seed_and_hashes(self):
        handoff = make_handoff()
        result = make_infer_result(handoff)
        validated = validate_infer_exchange(
            handoff['frame'], 'the colorful cube', 'default-v1', 42, 5, False, result
        )
        self.assertEqual(validated['candidates'][0]['rank'], 1)

    def test_cross_frame_result_is_rejected(self):
        handoff = make_handoff()
        result = make_infer_result(handoff)
        result['frame_id'] = 'rgbd-OTHER'
        with self.assertRaisesRegex(VlgProtocolError, 'frame_id mismatch'):
            validate_infer_exchange(
                handoff['frame'], 'the colorful cube', 'default-v1', 42, 5, False, result
            )

    def test_prompt_or_depth_echo_mismatch_is_rejected(self):
        handoff = make_handoff()
        result = make_infer_result(handoff)
        result['request']['depth_sha256'] = 'f' * 64
        with self.assertRaisesRegex(VlgProtocolError, 'depth_sha256'):
            validate_infer_exchange(
                handoff['frame'], 'the colorful cube', 'default-v1', 42, 5, False, result
            )

    def test_result_with_another_profile_hash_is_rejected(self):
        handoff = make_handoff()
        result = make_infer_result(handoff)
        result['model']['profile_sha256'] = 'f' * 64
        with self.assertRaisesRegex(VlgProtocolError, 'profile SHA-256'):
            validate_infer_exchange(
                handoff['frame'], 'the colorful cube', 'default-v1', 42, 5, False, result
            )

    def test_online_object_id_must_remain_the_non_identifying_sentinel(self):
        handoff = make_handoff()
        result = make_infer_result(handoff)
        result['candidates'][0]['object_id'] = 7
        with self.assertRaisesRegex(VlgProtocolError, 'object_id'):
            validate_infer_exchange(
                handoff['frame'], 'the colorful cube', 'default-v1', 42, 5, False, result
            )

    def test_corrupt_predicted_mask_hash_is_rejected(self):
        handoff = make_handoff()
        result = make_infer_result(handoff)
        result['target_mask']['sha256'] = 'f' * 64
        with self.assertRaisesRegex(VlgProtocolError, 'SHA-256 mismatch'):
            validate_infer_exchange(
                handoff['frame'], 'the colorful cube', 'default-v1', 42, 5, False, result
            )

    def test_predicted_mask_bit_count_is_bound_to_grounding(self):
        handoff = make_handoff()
        result = make_infer_result(handoff)
        result['grounding']['mask_pixel_count'] = 1999
        with self.assertRaisesRegex(VlgProtocolError, 'bit count'):
            validate_infer_exchange(
                handoff['frame'], 'the colorful cube', 'default-v1', 42, 5, False, result
            )

    def test_predicted_mask_packed_length_is_exact(self):
        handoff = make_handoff()
        result = make_infer_result(handoff)
        packed = base64.b64decode(result['target_mask']['data_base64'])[:-1]
        result['target_mask']['data_base64'] = base64.b64encode(packed).decode('ascii')
        result['target_mask']['sha256'] = hashlib.sha256(packed).hexdigest()
        with self.assertRaisesRegex(VlgProtocolError, 'packed byte length'):
            validate_infer_exchange(
                handoff['frame'], 'the colorful cube', 'default-v1', 42, 5, False, result
            )

    def test_duplicate_json_keys_and_nonfinite_numbers_are_rejected(self):
        with self.assertRaisesRegex(VlgProtocolError, 'duplicate key'):
            loads_json_object('{"frame_id":"a","frame_id":"b"}')
        with self.assertRaisesRegex(VlgProtocolError, 'non-standard number'):
            loads_json_object('{"value":NaN}')


class _InfoClient(VlgTcpClient):
    def __init__(self, payload):
        super().__init__('127.0.0.1')
        self.payload = payload

    def request(self, service, payload, timeout=30.0):
        self.last_request = (service, payload, timeout)
        return self.payload


class VlgInfoContractTests(unittest.TestCase):
    def test_info_locks_protocol_limits_and_default_profile_hash(self):
        client = _InfoClient(make_info_result())
        result = client.get_info(timeout=1.5)
        self.assertTrue(result['ready'])
        self.assertEqual(
            client.last_request,
            ('vlg/get_info', {'schema_version': 1}, 1.5),
        )

    def test_info_rejects_another_profile_with_a_well_formed_hash(self):
        payload = make_info_result()
        payload['active_profile']['sha256'] = 'f' * 64
        with self.assertRaisesRegex(VlgProtocolError, 'frozen default'):
            _InfoClient(payload).get_info()

    def test_info_and_infer_checkpoint_identity_must_match(self):
        handoff = make_handoff()
        info = make_info_result()
        infer = make_infer_result(handoff)
        infer['model']['pipeline_name'] = info['model']['pipeline_name']
        infer['model']['visual_checkpoint_sha256'] = info['model']['visual_checkpoint_sha256']
        infer['model']['grasp_checkpoint_sha256'] = info['model']['grasp_checkpoint_sha256']
        validate_info_infer_association(info, infer)

        infer['model']['grasp_checkpoint_sha256'] = 'e' * 64
        with self.assertRaisesRegex(VlgProtocolError, 'grasp_checkpoint_sha256'):
            validate_info_infer_association(info, infer)


class VlgRemoteErrorContractTests(unittest.TestCase):
    def test_runtime_tokenization_and_inference_stages_are_accepted(self):
        for code, stage, retryable in (
            ('INVALID_ARGUMENT', 'tokenization', False),
            ('INFERENCE_FAILED', 'inference', True),
        ):
            with self.subTest(stage=stage):
                parsed = _validate_remote_error({
                    'schema_version': 1,
                    'error': {
                        'code': code,
                        'message': 'safe protocol message',
                        'stage': stage,
                        'retryable': retryable,
                        'details': {},
                    },
                })
                self.assertIsInstance(parsed, VlgRemoteError)
                self.assertEqual(parsed.stage, stage)

    def test_unknown_remote_error_stage_is_rejected(self):
        with self.assertRaisesRegex(VlgProtocolError, 'unknown error code or stage'):
            _validate_remote_error({
                'schema_version': 1,
                'error': {
                    'code': 'INFERENCE_FAILED',
                    'message': 'safe protocol message',
                    'stage': 'model-secret-stage',
                    'retryable': False,
                    'details': {},
                },
            })


if __name__ == '__main__':
    unittest.main()
