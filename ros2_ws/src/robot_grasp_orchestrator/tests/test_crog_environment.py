"""Only the existing model mask is adapted; transport/selection stays separate."""
import ast
import base64
import copy
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
import types
import unittest

from PIL import Image

PACKAGE = Path(__file__).resolve().parents[1] / 'robot_grasp_orchestrator'
if sys.platform == 'win32':
    spec = importlib.util.spec_from_file_location('tested_crog_environment', PACKAGE / 'crog_environment.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    predicted_target_mask = module.predicted_target_mask
else:
    from robot_grasp_orchestrator.crog_environment import predicted_target_mask


def inference(pixels=bytes((0, 255, 0, 255, 255, 0, 0, 0, 255))):
    output = io.BytesIO()
    Image.frombytes('L', (9, 1), pixels).save(output, format='PNG')
    return dict(image_width=9, image_height=1, pixel_origin='top_left', candidate_source='model',
        mask_png_base64=base64.b64encode(output.getvalue()).decode('ascii'),
        candidates=[dict(rank=1, center_u=3.2, center_v=.1, width_px=4.)])


class MaskTests(unittest.TestCase):
    def test_lossless_bit_order_and_tail_without_candidate_mutation(self):
        original = inference()
        before = copy.deepcopy(original)
        mask = predicted_target_mask(original, 9, 1)
        raw = base64.b64decode(mask['data_base64'])
        self.assertEqual(raw, bytes((0b01011000, 0b10000000)))
        self.assertEqual(mask['sha256'], hashlib.sha256(raw).hexdigest())
        self.assertEqual(original, before)

    def test_dimension_origin_or_non_model_mismatch_is_rejected(self):
        for changes in ({'image_width': 8}, {'image_height': 2}, {'pixel_origin': 'bottom_left'},
                        {'candidate_source': 'manual'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                predicted_target_mask(dict(inference(), **changes), 9, 1)

    def test_nonbinary_values_are_not_thresholded_into_a_new_mask(self):
        with self.assertRaisesRegex(ValueError, 'non-binary'):
            predicted_target_mask(inference(bytes((0, 128, 0, 255, 255, 0, 0, 0, 255))), 9, 1)

    def test_missing_corrupt_or_wrong_size_png_is_rejected(self):
        for encoded in ('', 'not base64', base64.b64encode(b'not a png').decode()):
            with self.subTest(encoded=encoded), self.assertRaises(ValueError):
                predicted_target_mask(dict(inference(), mask_png_base64=encoded), 9, 1)
        value = inference()
        value.update(image_width=8)
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            predicted_target_mask(value, 8, 1)


class PublishTests(unittest.TestCase):
    def method(self):
        path = PACKAGE / 'orchestrator_node.py'
        owner = next(n for n in ast.parse(path.read_text(encoding='utf-8-sig')).body
                     if isinstance(n, ast.ClassDef) and n.name == 'RobotGraspOrchestrator')
        method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == '_publish_crog_environment')
        namespace = dict(crog_predicted_target_mask=predicted_target_mask, PlanningContractError=RuntimeError)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
        return namespace['_publish_crog_environment']

    def test_uses_current_handoff_model_mask_and_real_common_transaction(self):
        handoff = types.SimpleNamespace(frame=dict(camera=dict(width=9, height=1)))
        observed = types.SimpleNamespace(environment_id='current', cloud_sha256='c'*64)
        snapshot = types.SimpleNamespace(sha256='d'*64)
        receipt = types.SimpleNamespace(environment_id='current', source_cloud_sha256='c'*64, octomap_sha256='d'*64)
        node = types.SimpleNamespace(_vlg_environment_active=False,
            _vlg_octomap_snapshot=None, _vlg_environment_receipt=None)
        calls = []
        def publish(frame, prediction):
            self.assertTrue(node._vlg_environment_active)
            calls.append((frame, prediction))
            node._vlg_octomap_snapshot, node._vlg_environment_receipt = snapshot, receipt
            return observed
        node._publish_vlg_environment = publish
        self.assertEqual(self.method()(node, handoff, inference()), (observed, snapshot, receipt))
        self.assertIs(calls[0][0], handoff)
        self.assertEqual(calls[0][1]['target_mask'], predicted_target_mask(inference(), 9, 1))

    def test_partial_update_stays_dirty_and_cannot_use_a_previous_map(self):
        node = types.SimpleNamespace(_vlg_environment_active=False, _vlg_octomap_snapshot=None,
            _vlg_environment_receipt=None)
        def broken(*args):
            raise RuntimeError('missing exact-stamp self-filter receipt')
        node._publish_vlg_environment = broken
        with self.assertRaisesRegex(RuntimeError, 'self-filter'):
            self.method()(node, types.SimpleNamespace(frame=dict(camera=dict(width=9, height=1))), inference())
        self.assertTrue(node._vlg_environment_active)

    def test_old_receipt_is_not_accepted_as_the_current_map(self):
        node = types.SimpleNamespace(_vlg_environment_active=False,
            _vlg_octomap_snapshot=types.SimpleNamespace(sha256='d'*64),
            _vlg_environment_receipt=types.SimpleNamespace(environment_id='old'))
        node._publish_vlg_environment = lambda *args: types.SimpleNamespace(environment_id='current')
        with self.assertRaisesRegex(RuntimeError, 'bound map'):
            self.method()(node, types.SimpleNamespace(frame=dict(camera=dict(width=9, height=1))), inference())


if __name__ == '__main__':
    unittest.main()
