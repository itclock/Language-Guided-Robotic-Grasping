// RGB-D、帧校验与场景观察租约的冻结 v1 DTO。
// 这些字段只描述传感器数据和坐标系；不得加入对象名称、句柄、Mask 或物体位姿。
using System;

namespace VLA.RobotPlatform.DTO
{
    [Serializable]
    public class CaptureRgbdRequestData
    {
        public int schema_version = 1;
        public int width = 640;
        public int height = 480;
        public int jpeg_quality = 90;
    }

    [Serializable]
    public class CaptureRgbdResponseData
    {
        public int schema_version = 1;
        public RgbdFrameData frame;
        public RgbdExtrinsicsData extrinsics;
    }

    [Serializable]
    public class RgbdFrameData
    {
        public string frame_id;
        public long scene_revision;
        public float captured_at_unity_sec;
        public RgbdCameraData camera;
        public RgbdRgbData rgb;
        public RgbdDepthData depth;
    }

    [Serializable]
    public class RgbdCameraData
    {
        // 在线响应不包含任何场景对象名称；optical_frame_id 是固定坐标系标识。
        public int width;
        public int height;
        public string pixel_origin = "top_left";
        public bool rgb_depth_registered = true;
        public string optical_frame_id = "unity_capture_camera_optical";
        public string projection_model = "pinhole";
        public string coordinate_convention = "ros_camera_optical";
        public RgbdIntrinsicsData intrinsics;
        public RgbdDistortionData distortion;
    }

    [Serializable]
    public class RgbdIntrinsicsData
    {
        public float fx;
        public float fy;
        public float cx;
        public float cy;
    }

    [Serializable]
    public class RgbdDistortionData
    {
        public string model = "none";
        public float[] coefficients = new float[0];
    }

    [Serializable]
    public class RgbdRgbData
    {
        public string encoding = "jpeg";
        public string color_space = "srgb";
        public string data_base64;
        public string sha256;
    }

    [Serializable]
    public class RgbdDepthData
    {
        public string encoding = "uint16_le";
        public string data_base64;
        public string sha256;
        public float depth_scale = 1000f;
        public int invalid_value = 0;
        public string quantity = "optical_z";
    }

    [Serializable]
    public class RgbdExtrinsicsData
    {
        public string base_frame_id = "base_link";
        public float[] base_from_optical_matrix_row_major;
    }

    [Serializable]
    public class ValidateRgbdFrameRequestData
    {
        public int schema_version = 1;
        public string frame_id;
        public long scene_revision;
    }

    [Serializable]
    public class ValidateRgbdFrameResponseData
    {
        public int schema_version = 1;
        public string frame_id;
        public bool valid;
        public string reason;
        public long current_scene_revision;
        public float frame_age_sec;
    }

    // A lease binds one already-captured RGB-D frame to Unity's complete
    // non-robot collider change tracker.  It does not claim that a single
    // camera observed occluded/free-space geometry.
    [Serializable]
    public class BeginSceneLeaseRequestData
    {
        public int schema_version = 1;
        public string frame_id;
        public long scene_revision;
        public string rgb_sha256;
        public string depth_sha256;
        public float requested_ttl_sec = 45f;
    }

    [Serializable]
    public class SceneLeaseData
    {
        public int schema_version = 1;
        public string lease_id;
        public string frame_id;
        public long scene_revision;
        public string rgb_sha256;
        public string depth_sha256;
        public float issued_at_unity_sec;
        public float ttl_sec;
        public string scene_fingerprint_sha256;
        public string lease_receipt_sha256;
        public int tracked_collision_geometry_count;
        public string change_tracking_scope;
        public string occupancy_scope;
        public bool scene_change_tracking_ok;
        public bool full_scene_occupancy_coverage_ok;
        public bool execution_scene_coverage_ok;
    }

    [Serializable]
    public class ValidateSceneLeaseRequestData
    {
        public int schema_version = 1;
        public string lease_id;
        public string frame_id;
        public long scene_revision;
        public string lease_receipt_sha256;
        public string scene_fingerprint_sha256;
        public int tracked_collision_geometry_count;
    }

    [Serializable]
    public class ValidateSceneLeaseResponseData
    {
        public int schema_version = 1;
        public string lease_id;
        public string frame_id;
        public bool valid;
        public string reason;
        public long current_scene_revision;
        public float lease_age_sec;
        public float remaining_ttl_sec;
        public string scene_fingerprint_sha256;
        public string lease_receipt_sha256;
        public int tracked_collision_geometry_count;
        public bool scene_unchanged;
        public bool camera_unchanged;
        public bool base_unchanged;
        public bool collision_geometry_unchanged;
        public string change_tracking_scope;
        public string occupancy_scope;
        public bool scene_change_tracking_ok;
        public bool full_scene_occupancy_coverage_ok;
        public bool execution_scene_coverage_ok;
    }
}
