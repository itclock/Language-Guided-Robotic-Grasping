// Anonymous collision-only occupancy messages.  These DTOs deliberately omit
// GameObject names, collider IDs, handles, semantic labels and object poses.
using System;

namespace VLA.RobotPlatform.DTO
{
    [Serializable]
    public class CaptureSceneOccupancyRequestData
    {
        public int schema_version = 1;
        public string lease_id;
        public string frame_id;
        public long scene_revision;
        public string lease_receipt_sha256;
        public string scene_fingerprint_sha256;
        public int tracked_collision_geometry_count;
        public string profile_id;
    }

    [Serializable]
    public class SceneOccupancyData
    {
        public int schema_version = 1;
        public string occupancy_snapshot_id;
        public string lease_id;
        public string frame_id;
        public long scene_revision;
        public string lease_receipt_sha256;
        public string scene_fingerprint_sha256;
        public int tracked_collision_geometry_count;
        public string profile_id;
        public string coordinate_frame;
        public string encoding;
        public float resolution_m;
        public float[] minimum_xyz_m;
        public float[] maximum_xyz_m;
        public int[] size_xyz;
        public int total_voxel_count;
        public int occupied_voxel_count;
        public string occupancy_data_base64;
        public string occupancy_sha256;
        public string occupancy_receipt_sha256;
        public string source;
        public string coverage_scope;
        public string target_policy;
        public bool conservative_rasterization;
        public bool all_tracked_colliders_rasterized;
        // v1.0 execution snapshots exclude exactly one server-associated target
        // subtree.  These counts describe the partition without exposing IDs.
        public int excluded_collision_geometry_count;
        public int rasterized_collision_geometry_count;
        public string association_id;
        public string association_receipt_sha256;
        public bool declared_volume_complete;
        public bool full_scene_occupancy_coverage_ok;
        public bool execution_scene_coverage_ok;
    }
}
