// 感知、投影、夹爪和场景服务共用的数据传输对象（DTO）。
// 字段命名直接对应 TCP JSON，必须保持 snake_case；数组中的三维向量均按文档
// 指定的 ROS FLU/base_link 约定排列，不能拿 Unity Vector3 的 x/y/z 直接填入。
using System;

namespace VLA.RobotPlatform.DTO
{
    [Serializable]
    public class CaptureRgbRequestData
    {
        // 请求值会在 Provider 中限制到合理范围；当前正式调用固定为 640×480/90。
        public int width = 640;
        public int height = 480;
        public int jpeg_quality = 90;
    }

    [Serializable]
    public class CaptureRgbResponseData
    {
        // frame_id 把“这张 JPEG”和“随后用于投影的相机快照”绑定在一起。
        public string frame_id;
        public string encoding;
        public string pixel_origin;
        public int width;
        public int height;
        public int jpeg_quality;
        public string image_base64;
        public string camera_name;
        public float vertical_fov_deg;
        public float near_clip_m;
        public float far_clip_m;
        public float captured_at_unity_sec;
    }

    [Serializable]
    public class ProjectGraspRequestData
    {
        // 像素原点位于左上；angle_rad 是图像平面内抓取轴方向。
        public string frame_id;
        public float center_u;
        public float center_v;
        public float width_px;
        public float angle_rad;
    }

    [Serializable]
    public class ProjectGraspResponseData
    {
        // object_handle 是本次 Play 会话内的匿名随机句柄，只用于跨阶段确认同一物体。
        // 它不包含 GameObject 名称、Tag、类别或实验 Ground Truth。
        public bool valid;
        public string frame_id;
        public string object_handle;
        public bool graspable;
        public string geometry_source;
        // 0.3 兼容字段：0.4 正式运行不再返回场景对象名称，始终为空字符串。
        public string hit_object;
        public float[] raw_hit_base_m;
        public float[] contact_point_base_m;
        public float[] surface_normal_base;
        public float[] grasp_axis_base;
        public float width_m;
        public string message;
    }

    [Serializable]
    public class GripperPositionRequestData
    {
        // 归一化开度：0=完全张开，1=按 closedAngleDeg 完全闭合。
        public float position;
        public long command_id;
        public bool attach_target = true;
        // 该句柄只能来自本次模型候选的 project_grasp 响应，不是人工指定的目标名称。
        // 夹爪先独立选择实际接触物，再将结果与此句柄做一致性断言。
        public string expected_object_handle;
    }

    [Serializable]
    public class GripperStatusData
    {
        public bool ready;
        public bool moving;
        public float position;
        public long last_command_id;
        public bool attached;
        public string attached_object_handle;
        // 0.3 兼容字段：为防止场景名称进入决策链，0.4 中始终为空字符串。
        public string attached_object;
        // tool0 原点到两内指中点的向量；使用 tool0 局部 ROS FLU 坐标，
        // ROS 编排器用它把“工具位姿”换算到真实指间接触中心。
        public float[] grasp_center_from_tool0_flu_m;
        // Static model metadata is deliberately non-semantic: it describes only the
        // installed gripper and its tool-frame geometry, never a scene object.
        public string gripper_model;
        public float max_opening_m;
        public string tool_frame_id;
        public string tool_coordinate_convention;
        public string grasp_center_reference;
        public bool grasp_center_is_opening_dependent;
        public float[] approach_axis_tool0_flu;
        // A parallel-jaw closing line has no preferred sign. Consumers may use either
        // sign only if closing and binormal are flipped together.
        public float[] closing_axis_tool0_flu_undirected;
        public float[] binormal_axis_tool0_flu_undirected;
        public string tool_axis_calibration_id;
        public string tool_axis_calibration_status;
        // Additive gripper capability metadata. Frozen for one Unity Play session.
        public string contact_policy;
        public float maximum_pad_penetration_m;
        public float closure_limit_deg;
        public float closure_speed_deg_sec;
        public float contact_command_timeout_sec;
        public float closure_angle_deg;
        // Actual independent WSG prismatic readouts, not commanded positions.
        public string runtime_session_id;
        public int jaw_state_schema;
        public long jaw_measurement_sequence;
        public string[] jaw_joint_names;
        public float[] jaw_positions_m;
        public float closure_speed_m_sec;
        public bool contact_execution_supported;
        public string message;
    }

    // Runtime-only robot geometry used to compare Unity articulation kinematics
    // with MoveIt's FK implementation.  This payload contains no scene object,
    // target, collider, mask, prompt, or evaluation Ground Truth.
    [Serializable]
    public class Tool0CalibrationSampleRequestData
    {
        public int schema_version = 1;
    }

    [Serializable]
    public class Tool0CalibrationSampleData
    {
        public int schema_version = 1;
        public string runtime_session_id;
        public string sample_id;
        public float captured_at_unity_sec;
        public bool stable;
        public string base_frame_id = "base_link";
        public string tool_frame_id = "tool0";
        public string[] joint_names;
        public float[] joint_positions_rad;
        public float[] tool_position_base_m;
        // Rotation from tool0 ROS-FLU coordinates into base_link ROS-FLU,
        // row-major and intended to multiply a column vector.
        public float[] tool_rotation_base_row_major;
        public float[] left_inner_finger_base_m;
        public float[] right_inner_finger_base_m;
        public float[] grasp_center_base_m;
        public float gripper_position;
        public long robot_last_command_id;
        public long gripper_last_command_id;
        public string geometry_source = "unity_articulation_runtime_transforms";
    }

}
