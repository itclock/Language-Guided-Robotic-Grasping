# Showcase copy: local network defaults replaced by loopback.
import pathlib
import unittest
import xml.etree.ElementTree as ET


SRC_ROOT = pathlib.Path(__file__).resolve().parents[2]
DESCRIPTION_ROOT = SRC_ROOT / 'robot_openloop_description'
MOVEIT_ROOT = SRC_ROOT / 'robot_openloop_moveit_config'
BRINGUP_ROOT = SRC_ROOT / 'robot_bringup'


def _local_name(tag):
    return tag.rsplit('}', 1)[-1]


class RobotModelAlignmentTests(unittest.TestCase):
    def test_active_description_uses_wsg_with_direct_tool0_mount(self):
        root = ET.parse(
            DESCRIPTION_ROOT / 'urdf' / 'ur3_gripper.urdf.xacro'
        ).getroot()
        includes = [
            node.attrib['filename']
            for node in root.iter()
            if _local_name(node.tag) == 'include'
        ]
        self.assertTrue(any('wsg_gripper.xacro' in item for item in includes))
        self.assertFalse(any('robotiq' in item for item in includes))

        invocation = next(
            node for node in root.iter()
            if _local_name(node.tag) == 'wsg_50_110'
        )
        self.assertEqual(invocation.attrib['parent'], '$(arg prefix)tool0')
        hand = ET.parse(DESCRIPTION_ROOT / 'urdf' / 'wsg_gripper.xacro').getroot()
        mount = next(node for node in hand.iter() if _local_name(node.tag) == 'joint'
                     and node.attrib.get('name') == '${prefix}wsg_tool_mount_joint')
        origin = mount.find('origin')
        self.assertEqual(origin.attrib['xyz'], '0 0 0')
        self.assertEqual(origin.attrib['rpy'], '0 0 0')

    def test_wsg_srdf_references_only_declared_links_and_independent_jaws(self):
        description = ET.parse(
            DESCRIPTION_ROOT / 'urdf' / 'wsg_gripper.xacro'
        ).getroot()
        declared_links = {'tool0'}
        for node in description.iter():
            local_name = _local_name(node.tag)
            if local_name == 'link':
                declared_links.add(node.attrib['name'].replace('${prefix}', ''))

        semantic = ET.parse(
            MOVEIT_ROOT / 'srdf' / 'ur3_gripper.srdf.xacro'
        ).getroot()
        semantic_text = ET.tostring(semantic, encoding='unicode')
        self.assertNotIn('robotiq', semantic_text)

        gripper_group = next(
            node for node in semantic.findall('group')
            if node.attrib.get('name') == 'gripper'
        )
        self.assertEqual(
            [node.attrib['name'] for node in gripper_group.findall('joint')],
            ['wsg_finger_joint', 'wsg_left_finger_joint'],
        )

        for node in semantic.findall('disable_collisions'):
            for attribute in ('link1', 'link2'):
                link = node.attrib[attribute]
                if link.startswith('wsg_'):
                    self.assertIn(link, declared_links)
        moving = [node for node in description.iter() if _local_name(node.tag) == 'joint'
                  and node.attrib.get('type') == 'prismatic']
        self.assertEqual(len(moving), 2)
        self.assertTrue(all(node.find('mimic') is None for node in moving))

    def test_rigid_gripper_mount_collision_pair_is_disabled(self):
        semantic = ET.parse(
            MOVEIT_ROOT / 'srdf' / 'ur3_gripper.srdf.xacro'
        ).getroot()
        disabled_pairs = {
            frozenset((node.attrib['link1'], node.attrib['link2'])):
                node.attrib.get('reason')
            for node in semantic.findall('disable_collisions')
        }

        # wrist_3 -> tool0 -> gripper base is a rigid mounting stack. Its
        # collision meshes overlap by construction and must not invalidate
        # every planning start state.
        for pair in [('wsg_mount', 'wrist_3_link'), ('wsg_mount', 'wsg_body'),
                     ('wsg_body', 'wsg_left_finger'), ('wsg_body', 'wsg_right_finger')]:
            self.assertEqual(disabled_pairs.get(frozenset(pair)), 'Adjacent')

    def test_vlg_octomap_self_filter_is_explicit_and_bounded(self):
        sensors = (
            MOVEIT_ROOT / 'config' / 'sensors_3d.yaml'
        ).read_text(encoding='utf-8')

        self.assertIn(
            'point_cloud_topic: /robotplatform/vlg_environment_cloud',
            sensors,
        )
        self.assertIn('padding_offset: 0.03', sensors)
        self.assertIn('padding_scale: 1.0', sensors)
        self.assertIn('max_update_rate: 2.0', sensors)
        self.assertIn(
            'filtered_cloud_topic: /robotplatform/vlg_environment_cloud_filtered',
            sensors,
        )
        self.assertNotIn('object_handle', sensors)
        self.assertNotIn('target_name', sensors)

        launch = (
            BRINGUP_ROOT / 'launch' / 'open_loop.launch.py'
        ).read_text(encoding='utf-8')
        self.assertIn(
            "'robot_description_planning.shape_transform_cache_lookup_wait_time': 0.25",
            launch,
        )

    def test_moveit_limit_and_orchestrator_width_match_wsg(self):
        joint_limits = (
            MOVEIT_ROOT / 'config' / 'joint_limits.yaml'
        ).read_text(encoding='utf-8')
        for name in ('wsg_finger_joint', 'wsg_left_finger_joint'):
            self.assertIn('  '+name+':', joint_limits)
        self.assertIn('    max_velocity: 0.02', joint_limits)
        self.assertNotIn('  finger_joint:', joint_limits)

        orchestrator = (
            SRC_ROOT / 'robot_grasp_orchestrator' / 'config' / 'orchestrator.yaml'
        ).read_text(encoding='utf-8')
        self.assertIn('    max_grasp_width_m: 0.115', orchestrator)
        self.assertIn('    vlg_environment_max_points_per_cloud: 24000', orchestrator)
        self.assertIn('    vlg_environment_inter_batch_delay_sec: 0.55', orchestrator)

    def test_model_endpoint_launch_overrides_match_vm_tool(self):
        launch = (BRINGUP_ROOT / 'launch' / 'open_loop.launch.py').read_text(
            encoding='utf-8'
        )
        starter = (SRC_ROOT.parent / 'tools' / 'start_ros.sh').read_text(
            encoding='utf-8'
        )
        for backend, port in (('crog', '5007'), ('vlg', '5009')):
            self.assertIn(
                f"DeclareLaunchArgument('{backend}_host', default_value='127.0.0.1')",
                launch,
            )
            self.assertIn(
                f"DeclareLaunchArgument('{backend}_port', default_value='{port}')",
                launch,
            )
            self.assertIn(f"{{'{backend}_host': {backend}_host}}", launch)
            self.assertIn(f"{{'{backend}_port': {backend}_port}}", launch)
            self.assertIn(f'{backend}_host:="$' + backend.upper() + '_HOST"', starter)
            self.assertIn(f'{backend}_port:="$' + backend.upper() + '_PORT"', starter)


if __name__ == '__main__':
    unittest.main()
