// Builds an anonymous, conservative occupancy bitset from Unity collision
// geometry. This is a safety observation, not a target detector: it includes
// every tracked non-robot collider and performs no name, Tag, Layer, prompt,
// handle, class or target-Mask filtering.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using UnityEngine;
using VLA.RobotPlatform.DTO;

namespace VLA.RobotPlatform.Providers
{
    public class SceneOccupancyProvider : MonoBehaviour
    {
        public const string ServiceName = "perception/capture_scene_occupancy";
        // v2 extends the grid below base_link far enough to contain this
        // scene's complete table and floor colliders.  v1 stopped at -0.2 m,
        // so it could not honestly claim complete non-target coverage for a
        // robot mounted 0.77 m above the world floor.
        public const string ProfileId = "base_workspace_20mm_v2";
        public const string CoordinateFrame = "base_link";
        public const string DataEncoding = "bitpack_msb_x_fastest_y_then_z";
        public const string Source =
            "unity_physics_collider_conservative_voxelization";
        public const string CoverageScope =
            "fixed_base_grid_all_enabled_non_robot_nontrigger_colliders";
        public const string TargetPolicy =
            "includes_all_non_robot_colliders_no_target_identity_or_exclusion";
        public const string ExecutionTargetPolicy =
            "excludes_server_associated_frozen_target_subtree_no_identity_export";
        public const float ResolutionM = 0.02f;
        public const int SizeX = 100;
        public const int SizeY = 100;
        public const int SizeZ = 115;
        public const int TotalVoxelCount = SizeX * SizeY * SizeZ;
        public const int PackedByteCount = (TotalVoxelCount + 7) / 8;

        private static readonly Vector3 MinimumM = new Vector3(-1f, -1f, -0.8f);
        private static readonly Vector3 MaximumM = new Vector3(1f, 1f, 1.5f);

        [SerializeField] private RgbdCaptureProvider rgbdProvider;

        private void Awake()
        {
            ResolveReferences();
        }

        public bool EnsureReady()
        {
            ResolveReferences();
            return rgbdProvider != null && rgbdProvider.EnsureReady();
        }

        public SceneOccupancyData Capture(CaptureSceneOccupancyRequestData request)
        {
            if (!EnsureReady())
                throw new InvalidOperationException("Scene occupancy provider is unavailable.");
            ValidateRequest(request);

            // Validate before and after rasterization. The service runs entirely
            // on Unity's main thread, so no Update or FixedUpdate can modify the
            // scene between these checks and the actual bitset construction.
            SceneOccupancyLeaseBinding binding =
                rgbdProvider.RequireValidOccupancyLease(request);
            Transform baseLink = rgbdProvider.OccupancyBaseLink;
            RequireRigidBaseScale(baseLink);
            Physics.SyncTransforms();
            List<Collider> colliders = rgbdProvider.CurrentTrackedCollisionGeometry();
            if (colliders.Count != binding.TrackedCollisionGeometryCount)
                throw new InvalidOperationException(
                    "Tracked collision geometry changed before occupancy capture.");

            byte[] packed = new byte[PackedByteCount];
            int occupied = RasterizeColliders(baseLink, colliders, packed);
            if (occupied <= 0)
                throw new InvalidOperationException(
                    "Declared scene occupancy volume contains no collision geometry.");

            Physics.SyncTransforms();
            SceneOccupancyLeaseBinding after =
                rgbdProvider.RequireValidOccupancyLease(request);
            if (after.TrackedCollisionGeometryCount != colliders.Count)
                throw new InvalidOperationException(
                    "Tracked collision geometry changed during occupancy capture.");

            string dataSha = Sha256Hex(packed);
            string snapshotId = SnapshotId(binding.LeaseId, dataSha);
            string receipt = ReceiptSha256(snapshotId, binding, occupied, dataSha);
            return new SceneOccupancyData
            {
                occupancy_snapshot_id = snapshotId,
                lease_id = binding.LeaseId,
                frame_id = binding.FrameId,
                scene_revision = binding.SceneRevision,
                lease_receipt_sha256 = binding.LeaseReceiptSha256,
                scene_fingerprint_sha256 = binding.SceneFingerprintSha256,
                tracked_collision_geometry_count =
                    binding.TrackedCollisionGeometryCount,
                profile_id = ProfileId,
                coordinate_frame = CoordinateFrame,
                encoding = DataEncoding,
                resolution_m = ResolutionM,
                minimum_xyz_m = new[] { MinimumM.x, MinimumM.y, MinimumM.z },
                maximum_xyz_m = new[] { MaximumM.x, MaximumM.y, MaximumM.z },
                size_xyz = new[] { SizeX, SizeY, SizeZ },
                total_voxel_count = TotalVoxelCount,
                occupied_voxel_count = occupied,
                occupancy_data_base64 = Convert.ToBase64String(packed),
                occupancy_sha256 = dataSha,
                occupancy_receipt_sha256 = receipt,
                source = Source,
                coverage_scope = CoverageScope,
                target_policy = TargetPolicy,
                conservative_rasterization = true,
                all_tracked_colliders_rasterized = true,
                excluded_collision_geometry_count = 0,
                rasterized_collision_geometry_count = colliders.Count,
                association_id = "",
                association_receipt_sha256 = "",
                declared_volume_complete = true,
                // The fixed grid is complete inside its declared volume, but it
                // includes the target and has not been atomically installed in
                // MoveIt. These broader gates must remain false in v1.10.
                full_scene_occupancy_coverage_ok = false,
                execution_scene_coverage_ok = false,
            };
        }

        // Rebuild and compare the original all-collider snapshot instead of
        // trusting fields echoed by a client.  Association can therefore only
        // start from an occupancy response actually derivable from the live,
        // still-valid lease.
        internal SceneOccupancyData RequireMatchingOriginalSnapshot(
            CaptureSceneOccupancyRequestData request,
            string expectedSnapshotId,
            string expectedReceiptSha256,
            string expectedDataSha256)
        {
            SceneOccupancyData value = Capture(request);
            if (value.occupancy_snapshot_id != expectedSnapshotId ||
                value.occupancy_receipt_sha256 != expectedReceiptSha256 ||
                value.occupancy_sha256 != expectedDataSha256)
                throw new InvalidOperationException(
                    "Occupancy binding does not match the current lease snapshot.");
            return value;
        }

        // Produce the grid that MoveIt may install for the frozen candidate.
        // The excluded subtree is selected only by the server-side association
        // record; no client-provided name, Collider ID, or Transform is used.
        internal SceneOccupancyData CaptureTargetExcluded(
            CaptureSceneOccupancyRequestData request,
            GameObject associatedTarget,
            string monitorId,
            string associationId,
            string associationReceiptSha256,
            string objectHandle)
        {
            if (!EnsureReady())
                throw new InvalidOperationException("Scene occupancy provider is unavailable.");
            ValidateRequest(request);
            if (associatedTarget == null)
                throw new InvalidOperationException("Associated target is unavailable.");

            SceneOccupancyLeaseBinding binding =
                rgbdProvider.RequireValidOccupancyLease(request);
            Transform baseLink = rgbdProvider.OccupancyBaseLink;
            RequireRigidBaseScale(baseLink);
            Physics.SyncTransforms();
            List<Collider> all = rgbdProvider.CurrentTrackedCollisionGeometry();
            if (all.Count != binding.TrackedCollisionGeometryCount)
                throw new InvalidOperationException(
                    "Tracked collision geometry changed before target exclusion.");

            int excludedCount;
            List<Collider> environment = ExcludingTarget(
                all, associatedTarget.transform, out excludedCount);
            if (excludedCount <= 0)
                throw new InvalidOperationException(
                    "Associated target has no tracked collision geometry to exclude.");
            RequireAllBoundsInsideDeclaredVolume(baseLink, environment);

            byte[] packed = new byte[PackedByteCount];
            int occupied = RasterizeColliders(baseLink, environment, packed);
            if (occupied <= 0)
                throw new InvalidOperationException(
                    "Target-excluded scene occupancy contains no environment geometry.");

            Physics.SyncTransforms();
            SceneOccupancyLeaseBinding after =
                rgbdProvider.RequireValidOccupancyLease(request);
            if (after.TrackedCollisionGeometryCount != all.Count)
                throw new InvalidOperationException(
                    "Tracked collision geometry changed during target exclusion.");

            string dataSha = Sha256Hex(packed);
            string snapshotId = ExecutionSnapshotId(monitorId, dataSha);
            string receipt = ExecutionReceiptSha256(
                snapshotId,
                monitorId,
                associationId,
                associationReceiptSha256,
                objectHandle,
                binding,
                excludedCount,
                environment.Count,
                occupied,
                dataSha);
            return new SceneOccupancyData
            {
                occupancy_snapshot_id = snapshotId,
                lease_id = binding.LeaseId,
                frame_id = binding.FrameId,
                scene_revision = binding.SceneRevision,
                lease_receipt_sha256 = binding.LeaseReceiptSha256,
                scene_fingerprint_sha256 = binding.SceneFingerprintSha256,
                tracked_collision_geometry_count = binding.TrackedCollisionGeometryCount,
                profile_id = ProfileId,
                coordinate_frame = CoordinateFrame,
                encoding = DataEncoding,
                resolution_m = ResolutionM,
                minimum_xyz_m = new[] { MinimumM.x, MinimumM.y, MinimumM.z },
                maximum_xyz_m = new[] { MaximumM.x, MaximumM.y, MaximumM.z },
                size_xyz = new[] { SizeX, SizeY, SizeZ },
                total_voxel_count = TotalVoxelCount,
                occupied_voxel_count = occupied,
                occupancy_data_base64 = Convert.ToBase64String(packed),
                occupancy_sha256 = dataSha,
                occupancy_receipt_sha256 = receipt,
                source = Source,
                coverage_scope = CoverageScope,
                target_policy = ExecutionTargetPolicy,
                conservative_rasterization = true,
                all_tracked_colliders_rasterized = false,
                excluded_collision_geometry_count = excludedCount,
                rasterized_collision_geometry_count = environment.Count,
                association_id = associationId,
                association_receipt_sha256 = associationReceiptSha256,
                declared_volume_complete = true,
                full_scene_occupancy_coverage_ok = true,
                execution_scene_coverage_ok = true,
            };
        }

        // This expensive re-rasterization is used only after the lightweight
        // geometry tracker has already detected a change.  Normal monitor polls
        // keep the baseline digest because deterministic unchanged geometry
        // necessarily produces the same fixed-grid bitset.
        internal string CurrentTargetExcludedOccupancySha256(
            GameObject associatedTarget)
        {
            if (!EnsureReady() || associatedTarget == null) return "";
            Transform baseLink = rgbdProvider.OccupancyBaseLink;
            RequireRigidBaseScale(baseLink);
            Physics.SyncTransforms();
            int excludedCount;
            List<Collider> environment = ExcludingTarget(
                rgbdProvider.CurrentTrackedCollisionGeometry(),
                associatedTarget.transform,
                out excludedCount);
            byte[] packed = new byte[PackedByteCount];
            RasterizeColliders(baseLink, environment, packed);
            return Sha256Hex(packed);
        }

        private void ResolveReferences()
        {
            if (rgbdProvider == null)
                rgbdProvider = GetComponent<RgbdCaptureProvider>();
            if (rgbdProvider == null)
                rgbdProvider = FindObjectOfType<RgbdCaptureProvider>();
        }

        private static void ValidateRequest(CaptureSceneOccupancyRequestData request)
        {
            if (request == null || request.schema_version != 1)
                throw new ArgumentException("Scene occupancy schema_version must be 1.");
            if (request.profile_id != ProfileId)
                throw new ArgumentException("Unknown scene occupancy profile.");
            // Remaining lease fields are validated by RgbdCaptureProvider so
            // occupancy and scene-change tracking cannot drift independently.
        }

        private static void RequireRigidBaseScale(Transform baseLink)
        {
            Vector3 scale = baseLink.lossyScale;
            if (Vector3.Distance(scale, Vector3.one) > 0.0001f)
                throw new InvalidOperationException(
                    "Scene occupancy requires unit base_link scale.");
        }

        private static int RasterizeColliders(
            Transform baseLink,
            List<Collider> colliders,
            byte[] packed)
        {
            int occupied = 0;
            // If a collider intersects a cell, its closest point to the cell
            // center cannot be farther than the cell half diagonal. This marks
            // every intersected cell and may conservatively mark nearby cells.
            float halfDiagonal = 0.5f * Mathf.Sqrt(3f) * ResolutionM + 0.00001f;
            foreach (Collider collider in colliders)
            {
                Bounds bounds = collider.bounds;
                Vector3 localMin;
                Vector3 localMax;
                BoundsInBase(baseLink, bounds, out localMin, out localMax);

                int minimumX = MinimumCandidateIndex(localMin.x, MinimumM.x, SizeX);
                int minimumY = MinimumCandidateIndex(localMin.y, MinimumM.y, SizeY);
                int minimumZ = MinimumCandidateIndex(localMin.z, MinimumM.z, SizeZ);
                int maximumX = MaximumCandidateIndex(localMax.x, MinimumM.x, SizeX);
                int maximumY = MaximumCandidateIndex(localMax.y, MinimumM.y, SizeY);
                int maximumZ = MaximumCandidateIndex(localMax.z, MinimumM.z, SizeZ);
                if (minimumX > maximumX || minimumY > maximumY || minimumZ > maximumZ)
                    continue;

                for (int z = minimumZ; z <= maximumZ; z++)
                {
                    for (int y = minimumY; y <= maximumY; y++)
                    {
                        for (int x = minimumX; x <= maximumX; x++)
                        {
                            Vector3 centerBase = new Vector3(
                                MinimumM.x + (x + 0.5f) * ResolutionM,
                                MinimumM.y + (y + 0.5f) * ResolutionM,
                                MinimumM.z + (z + 0.5f) * ResolutionM);
                            Vector3 centerWorld = BaseRosToWorldPoint(baseLink, centerBase);
                            Vector3 closestWorld = collider.ClosestPoint(centerWorld);
                            if (Vector3.Distance(centerWorld, closestWorld) <= halfDiagonal &&
                                SetOccupied(packed, x, y, z))
                                occupied++;
                        }
                    }
                }
            }
            return occupied;
        }

        private static List<Collider> ExcludingTarget(
            List<Collider> colliders,
            Transform targetRoot,
            out int excludedCount)
        {
            List<Collider> result = new List<Collider>(colliders.Count);
            excludedCount = 0;
            foreach (Collider collider in colliders)
            {
                if (collider != null &&
                    (collider.transform == targetRoot ||
                     collider.transform.IsChildOf(targetRoot)))
                {
                    excludedCount++;
                    continue;
                }
                result.Add(collider);
            }
            return result;
        }

        private static void RequireAllBoundsInsideDeclaredVolume(
            Transform baseLink,
            List<Collider> colliders)
        {
            const float tolerance = 0.001f;
            foreach (Collider collider in colliders)
            {
                Vector3 localMinimum;
                Vector3 localMaximum;
                BoundsInBase(baseLink, collider.bounds, out localMinimum, out localMaximum);
                if (localMinimum.x < MinimumM.x - tolerance ||
                    localMinimum.y < MinimumM.y - tolerance ||
                    localMinimum.z < MinimumM.z - tolerance ||
                    localMaximum.x > MaximumM.x + tolerance ||
                    localMaximum.y > MaximumM.y + tolerance ||
                    localMaximum.z > MaximumM.z + tolerance)
                    throw new InvalidOperationException(
                        "Execution collision geometry extends outside the declared fixed grid.");
            }
        }

        private static int MinimumCandidateIndex(float value, float gridMinimum, int size)
        {
            int index = Mathf.FloorToInt((value - gridMinimum) / ResolutionM) - 1;
            return Mathf.Clamp(index, 0, size - 1);
        }

        private static int MaximumCandidateIndex(float value, float gridMinimum, int size)
        {
            int index = Mathf.CeilToInt((value - gridMinimum) / ResolutionM) + 1;
            return Mathf.Clamp(index, 0, size - 1);
        }

        private static void BoundsInBase(
            Transform baseLink,
            Bounds bounds,
            out Vector3 minimum,
            out Vector3 maximum)
        {
            minimum = new Vector3(float.PositiveInfinity, float.PositiveInfinity,
                float.PositiveInfinity);
            maximum = new Vector3(float.NegativeInfinity, float.NegativeInfinity,
                float.NegativeInfinity);
            Vector3 center = bounds.center;
            Vector3 extents = bounds.extents;
            for (int x = -1; x <= 1; x += 2)
            {
                for (int y = -1; y <= 1; y += 2)
                {
                    for (int z = -1; z <= 1; z += 2)
                    {
                        Vector3 world = center + Vector3.Scale(
                            extents, new Vector3(x, y, z));
                        Vector3 baseRos = WorldToBaseRosPoint(baseLink, world);
                        minimum = Vector3.Min(minimum, baseRos);
                        maximum = Vector3.Max(maximum, baseRos);
                    }
                }
            }
        }

        private static Vector3 WorldToBaseRosPoint(Transform baseLink, Vector3 world)
        {
            Vector3 unityLocal = baseLink.InverseTransformPoint(world);
            // Unity RUF -> ROS FLU: forward(+Z)->+X, right(+X)->-Y,
            // up(+Y)->+Z. Keep this conversion at one boundary.
            return new Vector3(unityLocal.z, -unityLocal.x, unityLocal.y);
        }

        private static Vector3 BaseRosToWorldPoint(Transform baseLink, Vector3 baseRos)
        {
            Vector3 unityLocal = new Vector3(-baseRos.y, baseRos.z, baseRos.x);
            return baseLink.TransformPoint(unityLocal);
        }

        private static bool SetOccupied(byte[] packed, int x, int y, int z)
        {
            int linear = x + SizeX * (y + SizeY * z);
            int byteIndex = linear >> 3;
            byte mask = (byte)(1 << (7 - (linear & 7)));
            bool changed = (packed[byteIndex] & mask) == 0;
            packed[byteIndex] |= mask;
            return changed;
        }

        private static string SnapshotId(string leaseId, string dataSha)
        {
            string canonical = string.Join("\n", new[]
            {
                "scene-occupancy-id-v1", leaseId, dataSha, ProfileId,
            });
            return "occ-" + Sha256Hex(
                System.Text.Encoding.UTF8.GetBytes(canonical)).Substring(0, 24);
        }

        private static string ExecutionSnapshotId(string monitorId, string dataSha)
        {
            string canonical = string.Join("\n", new[]
            {
                "execution-target-excluded-occupancy-id-v1",
                monitorId,
                dataSha,
                ProfileId,
            });
            return "exec-occ-" + Sha256Hex(
                Encoding.UTF8.GetBytes(canonical)).Substring(0, 24);
        }

        private static string ExecutionReceiptSha256(
            string snapshotId,
            string monitorId,
            string associationId,
            string associationReceiptSha256,
            string objectHandle,
            SceneOccupancyLeaseBinding binding,
            int excludedCount,
            int rasterizedCount,
            int occupied,
            string dataSha)
        {
            // Integer/string-only canonical form. Keep synchronized with the
            // ROS execution_scene_contract module.
            string canonical = string.Join("\n", new[]
            {
                "execution-target-excluded-occupancy-v1",
                snapshotId,
                monitorId,
                associationId,
                associationReceiptSha256,
                objectHandle,
                binding.LeaseId,
                binding.FrameId,
                binding.SceneRevision.ToString(CultureInfo.InvariantCulture),
                binding.LeaseReceiptSha256,
                binding.SceneFingerprintSha256,
                binding.TrackedCollisionGeometryCount.ToString(
                    CultureInfo.InvariantCulture),
                ProfileId,
                CoordinateFrame,
                DataEncoding,
                SizeX.ToString(CultureInfo.InvariantCulture),
                SizeY.ToString(CultureInfo.InvariantCulture),
                SizeZ.ToString(CultureInfo.InvariantCulture),
                TotalVoxelCount.ToString(CultureInfo.InvariantCulture),
                excludedCount.ToString(CultureInfo.InvariantCulture),
                rasterizedCount.ToString(CultureInfo.InvariantCulture),
                occupied.ToString(CultureInfo.InvariantCulture),
                dataSha,
                Source,
                CoverageScope,
                ExecutionTargetPolicy,
                "1", "0", "1", "1", "1",
            });
            return Sha256Hex(Encoding.UTF8.GetBytes(canonical));
        }

        private static string ReceiptSha256(
            string snapshotId,
            SceneOccupancyLeaseBinding binding,
            int occupied,
            string dataSha)
        {
            // Integer/string-only canonical form; keep synchronized with
            // robot_grasp_orchestrator.scene_occupancy.receipt_sha256.
            string canonical = string.Join("\n", new[]
            {
                "scene-occupancy-snapshot-v1",
                snapshotId,
                binding.LeaseId,
                binding.LeaseReceiptSha256,
                binding.SceneFingerprintSha256,
                binding.TrackedCollisionGeometryCount.ToString(
                    CultureInfo.InvariantCulture),
                ProfileId,
                CoordinateFrame,
                DataEncoding,
                SizeX.ToString(CultureInfo.InvariantCulture),
                SizeY.ToString(CultureInfo.InvariantCulture),
                SizeZ.ToString(CultureInfo.InvariantCulture),
                TotalVoxelCount.ToString(CultureInfo.InvariantCulture),
                occupied.ToString(CultureInfo.InvariantCulture),
                dataSha,
                Source,
                CoverageScope,
                TargetPolicy,
                "1", "1", "1", "0", "0",
            });
            return Sha256Hex(System.Text.Encoding.UTF8.GetBytes(canonical));
        }

        private static string Sha256Hex(byte[] value)
        {
            using (SHA256 sha = SHA256.Create())
            {
                byte[] digest = sha.ComputeHash(value);
                StringBuilder text = new StringBuilder(digest.Length * 2);
                foreach (byte item in digest) text.Append(item.ToString("x2"));
                return text.ToString();
            }
        }
    }
}
