// Wire DTOs for the Unity-only VLG execution-scene contract.
//
// The public payload intentionally contains no GameObject name, hierarchy path,
// Collider/instance ID, semantic label, Mask, or object Transform.  The only
// cross-stage object identity is a random, Play-session-scoped object_handle.
using System;

namespace VLA.RobotPlatform.DTO
{
    [Serializable]
    public class AssociateFrozenGraspRequestData
    {
        public int schema_version = 1;
        public string runtime_session_id;
        public string lease_id;
        public string frame_id;
        public long scene_revision;
        public string lease_receipt_sha256;
        public string scene_fingerprint_sha256;
        public int tracked_collision_geometry_count;
        public string occupancy_snapshot_id;
        public string occupancy_receipt_sha256;
        public string occupancy_sha256;
        public string occupancy_profile_id;
        public string candidate_id;
        public float[] grasp_center_base_m;
        public float[] approach_base;
        public float[] closing_base;
        public float gripper_width_m;
    }

    [Serializable]
    public class FrozenGraspAssociationData
    {
        public int schema_version = 1;
        public string association_id;
        public string object_handle;
        public string association_receipt_sha256;
        public string runtime_session_id;
        public string lease_id;
        public string frame_id;
        public long scene_revision;
        public string lease_receipt_sha256;
        public string scene_fingerprint_sha256;
        public int tracked_collision_geometry_count;
        public string occupancy_snapshot_id;
        public string occupancy_receipt_sha256;
        public string occupancy_sha256;
        public string occupancy_profile_id;
        public string candidate_id;
        public string candidate_contract_sha256;
        // Quantized values make the receipt byte-identical in C# and Python.
        public int[] grasp_center_base_um;
        public int[] approach_q1e6;
        public int[] closing_q1e6;
        public int gripper_width_um;
        public string geometry_source;
        public string association_policy;
        public bool ambiguous;
    }

    [Serializable]
    public class BeginExecutionSceneMonitorRequestData
    {
        public int schema_version = 1;
        public string runtime_session_id;
        public string association_id;
        public string object_handle;
        public string association_receipt_sha256;
        // Wire default only; ExecutionSceneProvider remains the validating
        // authority for the bounded monitor lifetime.
        public float requested_ttl_sec = 120f;
    }

    [Serializable]
    public class ExecutionSceneMonitorData
    {
        public int schema_version = 1;
        public string monitor_id;
        public string monitor_receipt_sha256;
        public long sequence;
        public bool active;
        public string runtime_session_id;
        public string association_id;
        public string object_handle;
        public string association_receipt_sha256;
        public string lease_id;
        public string frame_id;
        public long scene_revision;
        public string scene_fingerprint_sha256;
        public string comparison_approach_baseline_fingerprint_sha256;
        public string comparison_target_exempt_baseline_fingerprint_sha256;
        public int tracked_collision_geometry_count;
        public string candidate_id;
        public float issued_at_unity_sec;
        public float ttl_sec;
        public bool internal_audit_continuous;
        public float maximum_internal_audit_gap_sec;
        public bool motion_interlock_active;
        public string tracking_scope;
        public string attached_motion_policy;
        public SceneOccupancyData target_excluded_occupancy;
    }

    [Serializable]
    public class CheckExecutionSceneMonitorRequestData
    {
        public int schema_version = 1;
        public string runtime_session_id;
        public string monitor_id;
        public string monitor_receipt_sha256;
        public long expected_sequence;
        public string previous_check_receipt_sha256;
        public string phase;
        public bool arm_motion;
    }

    [Serializable]
    public class ExecutionSceneMonitorCheckData
    {
        public int schema_version = 1;
        public string monitor_id;
        public string monitor_receipt_sha256;
        public string runtime_session_id;
        public string association_id;
        public long sequence;
        public string check_receipt_sha256;
        public bool valid;
        public bool active;
        public string reason;
        public string phase;
        public bool arm_motion_requested;
        public long bound_scene_revision;
        public long current_scene_revision;
        public string comparison_baseline_fingerprint_sha256;
        public string comparison_current_fingerprint_sha256;
        public string baseline_target_excluded_occupancy_sha256;
        public string current_target_excluded_occupancy_sha256;
        public bool camera_unchanged;
        public bool base_unchanged;
        public bool environment_geometry_unchanged;
        public bool target_geometry_unchanged;
        public bool fixed_grid_environment_occupancy_unchanged;
        public bool attached_target_present;
        public bool attached_target_matches_association;
        public bool attached_target_motion_exempted;
        public bool internal_audit_continuous;
        public float maximum_internal_audit_gap_sec_observed;
        public int maximum_internal_audit_gap_us_observed;
        public bool motion_interlock_armed;
        public float remaining_ttl_sec;
        public string tracking_scope;
        public string attached_motion_policy;
    }

    [Serializable]
    public class EndExecutionSceneMonitorRequestData
    {
        public int schema_version = 1;
        public string runtime_session_id;
        public string monitor_id;
        public string monitor_receipt_sha256;
        public long final_sequence;
        public string previous_check_receipt_sha256;
        public string phase;
    }

    [Serializable]
    public class ExecutionSceneMonitorEndData
    {
        public int schema_version = 1;
        public string monitor_id;
        public string monitor_receipt_sha256;
        public string runtime_session_id;
        public string association_id;
        public long sequence;
        public string final_receipt_sha256;
        public bool ended;
        public bool already_ended;
        public bool valid;
        public string reason;
        public string phase;
        public long current_scene_revision;
        public string comparison_baseline_fingerprint_sha256;
        public string comparison_current_fingerprint_sha256;
        public string baseline_target_excluded_occupancy_sha256;
        public string current_target_excluded_occupancy_sha256;
        public bool camera_unchanged;
        public bool base_unchanged;
        public bool environment_geometry_unchanged;
        public bool target_geometry_unchanged;
        public bool fixed_grid_environment_occupancy_unchanged;
        public bool attached_target_present;
        public bool attached_target_matches_association;
        public bool attached_target_motion_exempted;
        public bool internal_audit_continuous;
        public float maximum_internal_audit_gap_sec_observed;
        public int maximum_internal_audit_gap_us_observed;
        public bool motion_interlock_armed;
    }
}
