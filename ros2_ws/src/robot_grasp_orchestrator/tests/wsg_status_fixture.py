"""Synthetic unit-test status, never a live contact/calibration certificate."""
def status(**changes):
    result=dict(ready=True,moving=False,position=0.,gripper_model='WSG-50-110-flat-pad',max_opening_m=.115,
        tool_frame_id='tool0',tool_coordinate_convention='ros_flu',
        grasp_center_reference='midpoint_between_visible_inner_pad_faces_at_measured_travel',
        grasp_center_is_opening_dependent=True,grasp_center_from_tool0_flu_m=[0.,0.,.144382999382],
        approach_axis_tool0_flu=[0.,0.,1.],closing_axis_tool0_flu_undirected=[1.,0.,0.],
        binormal_axis_tool0_flu_undirected=[0.,1.,0.],tool_axis_calibration_id='wsg_50_110_tool0_axes_v1',
        tool_axis_calibration_status='editor_evidence_required_for_execution',
        jaw_state_schema=1,runtime_session_id='unit-test-session',jaw_measurement_sequence=1,
        jaw_joint_names=['wsg_finger_joint','wsg_left_finger_joint'],jaw_positions_m=[.055,.055],
        contact_execution_supported=True,contact_policy='finite_visible_pad_same_body_20_steps',
        maximum_pad_penetration_m=.0008,closure_speed_m_sec=.0009,contact_command_timeout_sec=64.)
    result.update(changes)
    return result
