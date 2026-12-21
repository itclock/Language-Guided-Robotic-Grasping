import unittest

from robot_grasp_orchestrator.planning_scene_snapshot import octomap_snapshot


class OctomapSnapshotTests(unittest.TestCase):
    @staticmethod
    def _snapshot(**changes):
        values = {
            'frame_id': 'base_link',
            'origin_position_xyz': (0.0, 0.0, 0.0),
            'origin_orientation_xyzw': (0.0, 0.0, 0.0, 1.0),
            'tree_id': 'OcTree',
            'binary': True,
            'resolution': 0.1,
            'data': [-1, 0, 1, 127, -128],
        }
        values.update(changes)
        return octomap_snapshot(**values)

    def test_same_geometry_has_same_digest(self):
        first = self._snapshot()
        second = self._snapshot(data=[255, 0, 1, 127, 128])
        self.assertEqual(first.sha256, second.sha256)
        self.assertEqual(first.serialized_tree_bytes, 5)
        self.assertTrue(first.nonempty)

    def test_every_geometry_component_is_bound(self):
        baseline = self._snapshot().sha256
        variants = (
            self._snapshot(frame_id='map'),
            self._snapshot(origin_position_xyz=(0.01, 0.0, 0.0)),
            self._snapshot(origin_orientation_xyzw=(0.0, 0.0, 1.0, 0.0)),
            self._snapshot(tree_id='ColorOcTree'),
            self._snapshot(binary=False),
            self._snapshot(resolution=0.05),
            self._snapshot(data=[-1, 0, 1, 127, -127]),
        )
        for variant in variants:
            with self.subTest(variant=variant):
                self.assertNotEqual(baseline, variant.sha256)

    def test_empty_tree_is_reported(self):
        snapshot = self._snapshot(data=[], resolution=0.0)
        self.assertFalse(snapshot.nonempty)
        self.assertEqual(snapshot.serialized_tree_bytes, 0)

    def test_non_finite_origin_or_invalid_resolution_is_rejected(self):
        with self.assertRaises(ValueError):
            self._snapshot(origin_position_xyz=(float('nan'), 0.0, 0.0))
        with self.assertRaises(ValueError):
            self._snapshot(resolution=0.0)


if __name__ == '__main__':
    unittest.main()
