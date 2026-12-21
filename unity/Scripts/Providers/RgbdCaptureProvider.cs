// 两个模型入口共用的 RGB-D 环境观测 Provider。CROG 仍只把 RGB 交给模型；
// 同帧注册到 PerceptionCaptureProvider 供原有二维射线投影，不重拍另一张 RGB。
//
// 深度由每个像素的 Physics.Raycast 首命中生成，不按对象名称、匿名句柄、Mask、
// Tag 或类别过滤。输出仅含注册的传感器数据和同帧 T_base_from_optical。
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using UnityEngine;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;

namespace VLA.RobotPlatform.Providers
{
    // Internal hand-off to SceneOccupancyProvider.  It contains only the
    // already-published opaque lease identity, never collider identities or
    // scene-object metadata.
    internal sealed class SceneOccupancyLeaseBinding
    {
        public string LeaseId;
        public string FrameId;
        public long SceneRevision;
        public string LeaseReceiptSha256;
        public string SceneFingerprintSha256;
        public int TrackedCollisionGeometryCount;
    }

    public class RgbdCaptureProvider : MonoBehaviour
    {
        public const int ProtocolSchemaVersion = 1;
        public const int CaptureWidth = 640;
        public const int CaptureHeight = 480;
        public const int JpegQuality = 90;
        public const float DepthScale = 1000f;
        public const string DepthSource = "ideal_unity_physics_raycast";
        public const float SceneLeaseTtlSec = 45f;
        public const string SceneChangeTrackingScope =
            "camera_base_and_all_enabled_non_robot_nontrigger_colliders";
        public const string SceneOccupancyScope =
            "single_registered_rgbd_first_hit_visible_surface";

        [Header("Scene References")]
        [SerializeField] private Camera captureCamera;
        [SerializeField] private Transform baseLink;

        [Header("Auto Discovery")]
        [SerializeField] private string baseLinkPath = "ur3_with_gripper/world/base_link";

        [Header("Frame Validity")]
        [SerializeField] private float maxFrameAgeSec = 300f;
        [SerializeField, Range(1, 64)] private int frameCacheCapacity = 16;
        [SerializeField] private float cameraPositionToleranceM = 0.0005f;
        [SerializeField] private float cameraRotationToleranceDeg = 0.1f;
        [SerializeField] private float geometryPositionToleranceM = 0.001f;
        [SerializeField] private float geometryRotationToleranceDeg = 0.5f;
        [SerializeField] private float geometrySizeToleranceM = 0.001f;

        [Header("Scene Observation Lease")]
        [SerializeField, Range(1, 64)] private int sceneLeaseCacheCapacity = 32;

        [Header("Ideal Collider Depth")]
        [SerializeField] private float maximumDepthM = 10f;

        private readonly Dictionary<string, RgbdFrameSnapshot> frames =
            new Dictionary<string, RgbdFrameSnapshot>();
        private readonly Queue<string> frameOrder = new Queue<string>();
        private readonly Dictionary<string, SceneLeaseSnapshot> sceneLeases =
            new Dictionary<string, SceneLeaseSnapshot>();
        private readonly Queue<string> sceneLeaseOrder = new Queue<string>();
        private SceneStateSnapshot lastObservedState;
        private long sceneRevision;
        private long frameSequence;
        private Transform robotRoot;

        private sealed class RgbdFrameSnapshot
        {
            public string Id;
            public long SceneRevision;
            public float CapturedAt;
            public string RgbSha256;
            public string DepthSha256;
            public SceneStateSnapshot State;
        }

        private sealed class SceneLeaseSnapshot
        {
            public string Id;
            public RgbdFrameSnapshot Frame;
            public float IssuedAt;
            public string SceneFingerprintSha256;
            public string ReceiptSha256;
        }

        private sealed class SceneStateSnapshot
        {
            public CameraState Camera;
            public PoseState Base;
            public Dictionary<int, ColliderState> Geometry;
        }

        private sealed class CameraState
        {
            public Vector3 Position;
            public Quaternion Rotation;
            public float VerticalFovDeg;
            public float NearClipM;
            public float FarClipM;
            public bool Orthographic;
            public Vector2 LensShift;
        }

        private sealed class PoseState
        {
            public Vector3 Position;
            public Quaternion Rotation;
            public Vector3 Scale;
        }

        private sealed class ColliderState
        {
            public Vector3 Position;
            public Quaternion Rotation;
            public Vector3 Scale;
            public Vector3 BoundsCenter;
            public Vector3 BoundsSize;
            public int ShapeIdentity;
        }

        private void Awake()
        {
            ResolveReferences();
        }

        public bool EnsureReady()
        {
            ResolveReferences();
            return captureCamera != null && baseLink != null;
        }

        public CaptureRgbdResponseData CaptureRgbd(CaptureRgbdRequestData request)
        {
            if (!EnsureReady())
                throw new InvalidOperationException("RGB-D camera or base_link is unavailable.");
            ValidateCaptureRequest(request);
            ValidateCameraModel();

            // 同步 Transform 到 Physics 后，在一次主线程服务调用内完成 RGB 和深度。
            // Camera.Render 与逐像素 Raycast 之间不会经过 Unity 的下一帧或 FixedUpdate。
            Physics.SyncTransforms();
            SceneStateSnapshot before = ObserveCurrentState();
            RgbdIntrinsics intrinsics = RgbdGeometry.ComputePinholeIntrinsics(
                CaptureWidth,
                CaptureHeight,
                captureCamera.fieldOfView);

            byte[] jpeg = CaptureJpeg();
            byte[] depth = CaptureDepth(intrinsics);
            string rgbSha256 = Sha256Hex(jpeg);
            string depthSha256 = Sha256Hex(depth);

            Physics.SyncTransforms();
            SceneStateSnapshot after = CaptureSceneState();
            if (!StatesEqual(before, after))
            {
                ObserveState(after);
                throw new InvalidOperationException(
                    "Scene changed while the RGB-D frame was being captured; retry the request.");
            }

            float capturedAt = Time.realtimeSinceStartup;
            string frameId = (++frameSequence).ToString() + "-" +
                Guid.NewGuid().ToString("N");
            RgbdFrameSnapshot snapshot = new RgbdFrameSnapshot
            {
                Id = frameId,
                SceneRevision = sceneRevision,
                CapturedAt = capturedAt,
                RgbSha256 = rgbSha256,
                DepthSha256 = depthSha256,
                State = after,
            };
            RememberFrame(snapshot);
            var projection = GetComponent<PerceptionCaptureProvider>();
            if (projection != null)
                projection.RegisterRgbdProjectionFrame(frameId, CaptureWidth, CaptureHeight,
                    capturedAt, captureCamera, baseLink);

            return new CaptureRgbdResponseData
            {
                schema_version = ProtocolSchemaVersion,
                frame = new RgbdFrameData
                {
                    frame_id = frameId,
                    scene_revision = sceneRevision,
                    captured_at_unity_sec = capturedAt,
                    camera = new RgbdCameraData
                    {
                        width = CaptureWidth,
                        height = CaptureHeight,
                        intrinsics = new RgbdIntrinsicsData
                        {
                            fx = intrinsics.Fx,
                            fy = intrinsics.Fy,
                            cx = intrinsics.Cx,
                            cy = intrinsics.Cy,
                        },
                        distortion = new RgbdDistortionData(),
                    },
                    rgb = new RgbdRgbData
                    {
                        data_base64 = Convert.ToBase64String(jpeg),
                        sha256 = rgbSha256,
                    },
                    depth = new RgbdDepthData
                    {
                        data_base64 = Convert.ToBase64String(depth),
                        sha256 = depthSha256,
                    },
                },
                extrinsics = new RgbdExtrinsicsData
                {
                    base_from_optical_matrix_row_major =
                        RgbdGeometry.BuildBaseFromOptical(baseLink, captureCamera.transform),
                },
            };
        }

        public ValidateRgbdFrameResponseData ValidateFrame(
            ValidateRgbdFrameRequestData request)
        {
            if (!EnsureReady())
                throw new InvalidOperationException("RGB-D camera or base_link is unavailable.");
            if (request == null)
                throw new ArgumentException("Request is null.");
            if (request.schema_version != ProtocolSchemaVersion)
                throw new ArgumentException("schema_version must be 1.");
            if (string.IsNullOrEmpty(request.frame_id) || request.frame_id.Length > 128)
                throw new ArgumentException("frame_id must contain 1..128 characters.");
            if (request.scene_revision < 0)
                throw new ArgumentException("scene_revision must be non-negative.");

            Physics.SyncTransforms();
            SceneStateSnapshot current = ObserveCurrentState();
            RgbdFrameSnapshot frame;
            if (!frames.TryGetValue(request.frame_id, out frame))
                return ValidationResult(request.frame_id, false, "unknown_frame", 0f);

            float age = Mathf.Max(0f, Time.realtimeSinceStartup - frame.CapturedAt);
            if (age > maxFrameAgeSec)
                return ValidationResult(request.frame_id, false, "expired", age);

            bool cameraChanged = !CameraStatesEqual(frame.State.Camera, current.Camera);
            if (cameraChanged)
                return ValidationResult(request.frame_id, false, "camera_changed", age);

            bool sceneChanged =
                !PoseStatesEqual(frame.State.Base, current.Base) ||
                !GeometryStatesEqual(frame.State.Geometry, current.Geometry) ||
                request.scene_revision != frame.SceneRevision ||
                sceneRevision != frame.SceneRevision;
            if (sceneChanged)
                return ValidationResult(request.frame_id, false, "scene_changed", age);

            return ValidationResult(request.frame_id, true, "valid", age);
        }

        public SceneLeaseData BeginSceneLease(BeginSceneLeaseRequestData request)
        {
            if (!EnsureReady())
                throw new InvalidOperationException("RGB-D camera or base_link is unavailable.");
            if (request == null || request.schema_version != ProtocolSchemaVersion)
                throw new ArgumentException("scene lease schema_version must be 1.");
            ValidateBoundFrameFields(
                request.frame_id,
                request.scene_revision,
                request.rgb_sha256,
                request.depth_sha256);
            if (Mathf.Abs(request.requested_ttl_sec - SceneLeaseTtlSec) > 0.0001f)
                throw new ArgumentException("scene lease TTL must be exactly 45 seconds.");

            Physics.SyncTransforms();
            SceneStateSnapshot current = ObserveCurrentState();
            RgbdFrameSnapshot frame;
            if (!frames.TryGetValue(request.frame_id, out frame))
                throw new InvalidOperationException("Cannot lease an unknown RGB-D frame.");
            float frameAge = Mathf.Max(0f, Time.realtimeSinceStartup - frame.CapturedAt);
            if (frameAge > maxFrameAgeSec)
                throw new InvalidOperationException("Cannot lease an expired RGB-D frame.");
            if (request.scene_revision != frame.SceneRevision ||
                request.rgb_sha256 != frame.RgbSha256 ||
                request.depth_sha256 != frame.DepthSha256)
                throw new InvalidOperationException("Scene lease frame binding does not match capture.");
            if (!CameraStatesEqual(frame.State.Camera, current.Camera))
                throw new InvalidOperationException("Cannot lease a frame after camera change.");
            if (!PoseStatesEqual(frame.State.Base, current.Base))
                throw new InvalidOperationException("Cannot lease a frame after base change.");
            if (!GeometryStatesEqual(frame.State.Geometry, current.Geometry) ||
                sceneRevision != frame.SceneRevision)
                throw new InvalidOperationException("Cannot lease a frame after scene change.");

            string leaseId = Guid.NewGuid().ToString("N");
            string fingerprint = SceneFingerprintSha256(frame.State);
            string receipt = SceneLeaseReceiptSha256(
                leaseId, frame, fingerprint, frame.State.Geometry.Count);
            SceneLeaseSnapshot lease = new SceneLeaseSnapshot
            {
                Id = leaseId,
                Frame = frame,
                IssuedAt = Time.realtimeSinceStartup,
                SceneFingerprintSha256 = fingerprint,
                ReceiptSha256 = receipt,
            };
            RememberSceneLease(lease);
            return SceneLeaseResponse(lease);
        }

        public ValidateSceneLeaseResponseData ValidateSceneLease(
            ValidateSceneLeaseRequestData request)
        {
            if (!EnsureReady())
                throw new InvalidOperationException("RGB-D camera or base_link is unavailable.");
            if (request == null || request.schema_version != ProtocolSchemaVersion)
                throw new ArgumentException("scene lease schema_version must be 1.");
            if (!IsLowerHex(request.lease_id, 32))
                throw new ArgumentException("lease_id must be lowercase UUID hex.");
            if (string.IsNullOrEmpty(request.frame_id) || request.frame_id.Length > 128)
                throw new ArgumentException("frame_id must contain 1..128 characters.");
            if (request.scene_revision < 0)
                throw new ArgumentException("scene_revision must be non-negative.");
            if (!IsLowerHex(request.lease_receipt_sha256, 64) ||
                !IsLowerHex(request.scene_fingerprint_sha256, 64))
                throw new ArgumentException("scene lease digests must be lowercase SHA-256 hex.");
            if (request.tracked_collision_geometry_count < 0)
                throw new ArgumentException("tracked collision geometry count must be non-negative.");

            Physics.SyncTransforms();
            SceneStateSnapshot current = ObserveCurrentState();
            SceneLeaseSnapshot lease;
            if (!sceneLeases.TryGetValue(request.lease_id, out lease))
            {
                return UnknownSceneLeaseValidation(request, "unknown_lease");
            }

            float age = Mathf.Max(0f, Time.realtimeSinceStartup - lease.IssuedAt);
            bool requestMatches =
                request.frame_id == lease.Frame.Id &&
                request.scene_revision == lease.Frame.SceneRevision &&
                request.lease_receipt_sha256 == lease.ReceiptSha256 &&
                request.scene_fingerprint_sha256 == lease.SceneFingerprintSha256 &&
                request.tracked_collision_geometry_count == lease.Frame.State.Geometry.Count;
            if (!requestMatches)
                return SceneLeaseValidationResponse(
                    lease, false, "request_mismatch", age, false, false, false, false);
            if (age > SceneLeaseTtlSec)
                return SceneLeaseValidationResponse(
                    lease, false, "expired", age, false, false, false, false);
            if (!frames.ContainsKey(lease.Frame.Id))
                return SceneLeaseValidationResponse(
                    lease, false, "frame_evicted", age, false, false, false, false);

            bool cameraUnchanged = CameraStatesEqual(lease.Frame.State.Camera, current.Camera);
            bool baseUnchanged = PoseStatesEqual(lease.Frame.State.Base, current.Base);
            bool geometryUnchanged = GeometryStatesEqual(
                lease.Frame.State.Geometry, current.Geometry);
            bool revisionUnchanged = sceneRevision == lease.Frame.SceneRevision;
            bool sceneUnchanged = cameraUnchanged && baseUnchanged &&
                geometryUnchanged && revisionUnchanged;
            string reason = "valid";
            if (!cameraUnchanged) reason = "camera_changed";
            else if (!baseUnchanged) reason = "base_changed";
            else if (!geometryUnchanged) reason = "collision_geometry_changed";
            else if (!revisionUnchanged) reason = "scene_revision_changed";
            return SceneLeaseValidationResponse(
                lease,
                sceneUnchanged,
                reason,
                age,
                sceneUnchanged,
                cameraUnchanged,
                baseUnchanged,
                geometryUnchanged);
        }

        internal Transform OccupancyBaseLink
        {
            get
            {
                if (!EnsureReady())
                    throw new InvalidOperationException("base_link is unavailable.");
                return baseLink;
            }
        }

        // Execution monitoring must exclude exactly the same robot subtree as
        // RGB-D lease tracking and occupancy generation.  Expose the resolved
        // root only to sibling providers; it is never serialized on the wire.
        internal Transform OccupancyRobotRoot
        {
            get
            {
                if (!EnsureReady())
                    throw new InvalidOperationException("RGB-D robot root is unavailable.");
                return robotRoot;
            }
        }

        internal Camera SceneTrackingCamera
        {
            get
            {
                if (!EnsureReady())
                    throw new InvalidOperationException("RGB-D camera is unavailable.");
                return captureCamera;
            }
        }

        internal long ObserveExecutionSceneRevision()
        {
            if (!EnsureReady())
                throw new InvalidOperationException("RGB-D scene tracking is unavailable.");
            Physics.SyncTransforms();
            ObserveCurrentState();
            return sceneRevision;
        }

        internal List<Collider> CurrentTrackedCollisionGeometry()
        {
            if (!EnsureReady())
                throw new InvalidOperationException("RGB-D scene tracking is unavailable.");
            List<Collider> result = new List<Collider>();
            foreach (Collider collider in FindObjectsOfType<Collider>())
            {
                if (IsTrackedCollisionGeometry(collider)) result.Add(collider);
            }
            // Stable instance order is used only inside Unity to make repeated
            // rasterization deterministic. No instance ID leaves the process.
            result.Sort((first, second) =>
                first.GetInstanceID().CompareTo(second.GetInstanceID()));
            return result;
        }

        internal SceneOccupancyLeaseBinding RequireValidOccupancyLease(
            CaptureSceneOccupancyRequestData request)
        {
            if (request == null)
                throw new ArgumentException("Scene occupancy request is null.");
            ValidateSceneLeaseResponseData validation = ValidateSceneLease(
                new ValidateSceneLeaseRequestData
                {
                    schema_version = request.schema_version,
                    lease_id = request.lease_id,
                    frame_id = request.frame_id,
                    scene_revision = request.scene_revision,
                    lease_receipt_sha256 = request.lease_receipt_sha256,
                    scene_fingerprint_sha256 = request.scene_fingerprint_sha256,
                    tracked_collision_geometry_count =
                        request.tracked_collision_geometry_count,
                });
            if (!validation.valid)
                throw new InvalidOperationException(
                    "Scene occupancy requires a valid original lease: " +
                    validation.reason + ".");

            return new SceneOccupancyLeaseBinding
            {
                LeaseId = request.lease_id,
                FrameId = request.frame_id,
                SceneRevision = request.scene_revision,
                LeaseReceiptSha256 = request.lease_receipt_sha256,
                SceneFingerprintSha256 = request.scene_fingerprint_sha256,
                TrackedCollisionGeometryCount =
                    request.tracked_collision_geometry_count,
            };
        }

        private void ResolveReferences()
        {
            if (captureCamera == null) captureCamera = Camera.main;
            if (baseLink == null)
            {
                GameObject baseObject = GameObject.Find(baseLinkPath);
                if (baseObject != null) baseLink = baseObject.transform;
            }
            if (baseLink != null)
            {
                robotRoot = baseLink;
                while (robotRoot.parent != null) robotRoot = robotRoot.parent;
            }
        }

        private void ValidateCaptureRequest(CaptureRgbdRequestData request)
        {
            if (request == null) throw new ArgumentException("Request is null.");
            if (request.schema_version != ProtocolSchemaVersion)
                throw new ArgumentException("schema_version must be 1.");
            if (request.width != CaptureWidth || request.height != CaptureHeight)
                throw new ArgumentException("RGB-D v1 capture is fixed at 640x480.");
            if (request.jpeg_quality != JpegQuality)
                throw new ArgumentException("RGB-D v1 JPEG quality is fixed at 90.");
        }

        private void ValidateCameraModel()
        {
            if (captureCamera.orthographic)
                throw new InvalidOperationException("RGB-D v1 requires a perspective camera.");
            if (captureCamera.lensShift.sqrMagnitude > 1e-10f)
                throw new InvalidOperationException("RGB-D v1 requires zero camera lens shift.");
            if (captureCamera.nearClipPlane <= 0f || captureCamera.farClipPlane <= captureCamera.nearClipPlane)
                throw new InvalidOperationException("Camera clipping planes are invalid.");
            if (maximumDepthM <= captureCamera.nearClipPlane)
                throw new InvalidOperationException("maximumDepthM must exceed the camera near clip plane.");
        }

        private byte[] CaptureJpeg()
        {
            RenderTexture previousTarget = captureCamera.targetTexture;
            RenderTexture previousActive = RenderTexture.active;
            int previousCullingMask = captureCamera.cullingMask;
            RenderTexture target = RenderTexture.GetTemporary(
                CaptureWidth,
                CaptureHeight,
                24,
                RenderTextureFormat.ARGB32,
                RenderTextureReadWrite.sRGB);
            Texture2D texture = null;
            try
            {
                // RGB 与深度都覆盖全部 Layer；Layer/对象名称不能成为隐式目标过滤器。
                captureCamera.cullingMask = ~0;
                captureCamera.targetTexture = target;
                RenderTexture.active = target;
                captureCamera.Render();
                // HDRP 渲染过程可能临时切换 active RT；读回前重新绑定目标。
                RenderTexture.active = target;
                texture = new Texture2D(CaptureWidth, CaptureHeight, TextureFormat.RGB24, false);
                texture.ReadPixels(new Rect(0, 0, CaptureWidth, CaptureHeight), 0, 0, false);
                texture.Apply(false, false);
                return texture.EncodeToJPG(JpegQuality);
            }
            finally
            {
                captureCamera.cullingMask = previousCullingMask;
                captureCamera.targetTexture = previousTarget;
                RenderTexture.active = previousActive;
                RenderTexture.ReleaseTemporary(target);
                if (texture != null)
                {
                    if (Application.isPlaying) Destroy(texture);
                    else DestroyImmediate(texture);
                }
            }
        }

        private byte[] CaptureDepth(RgbdIntrinsics intrinsics)
        {
            byte[] result = new byte[CaptureWidth * CaptureHeight * 2];
            Vector3 cameraPosition = captureCamera.transform.position;
            Quaternion cameraRotation = captureCamera.transform.rotation;
            float nearZ = captureCamera.nearClipPlane;
            float farZ = Mathf.Min(
                maximumDepthM,
                Mathf.Min(captureCamera.farClipPlane, ushort.MaxValue / DepthScale));
            int offset = 0;

            for (int v = 0; v < CaptureHeight; v++)
            {
                for (int u = 0; u < CaptureWidth; u++)
                {
                    Vector3 localDirection = RgbdGeometry.CameraLocalRayDirection(
                        u,
                        v,
                        intrinsics);
                    Vector3 worldDirection = cameraRotation * localDirection;
                    float startDistance = nearZ / localDirection.z;
                    float rayDistance = (farZ - nearZ) / localDirection.z;
                    Ray ray = new Ray(
                        cameraPosition + worldDirection * startDistance,
                        worldDirection);
                    RaycastHit hit;
                    ushort millimetres = 0;
                    if (Physics.Raycast(
                        ray,
                        out hit,
                        rayDistance,
                        ~0,
                        QueryTriggerInteraction.Ignore))
                    {
                        float opticalZ = nearZ + hit.distance * localDirection.z;
                        int raw = Mathf.RoundToInt(opticalZ * DepthScale);
                        if (raw > 0 && raw <= ushort.MaxValue)
                            millimetres = (ushort)raw;
                    }

                    // 明确按 little-endian 写入，不依赖运行平台端序。
                    result[offset++] = (byte)(millimetres & 0xff);
                    result[offset++] = (byte)(millimetres >> 8);
                }
            }
            return result;
        }

        private SceneStateSnapshot ObserveCurrentState()
        {
            SceneStateSnapshot current = CaptureSceneState();
            ObserveState(current);
            return current;
        }

        private void ObserveState(SceneStateSnapshot current)
        {
            if (lastObservedState != null && !StatesEqual(lastObservedState, current))
                sceneRevision++;
            lastObservedState = current;
        }

        private SceneStateSnapshot CaptureSceneState()
        {
            Dictionary<int, ColliderState> geometry =
                new Dictionary<int, ColliderState>();
            Collider[] colliders = FindObjectsOfType<Collider>();
            foreach (Collider collider in colliders)
            {
                if (!IsTrackedCollisionGeometry(collider)) continue;
                Bounds bounds = collider.bounds;
                int shapeIdentity = collider.GetType().GetHashCode();
                MeshCollider mesh = collider as MeshCollider;
                if (mesh != null && mesh.sharedMesh != null)
                    shapeIdentity = unchecked(shapeIdentity * 397 ^ mesh.sharedMesh.GetInstanceID());
                geometry[collider.GetInstanceID()] = new ColliderState
                {
                    Position = collider.transform.position,
                    Rotation = collider.transform.rotation,
                    Scale = collider.transform.lossyScale,
                    BoundsCenter = bounds.center,
                    BoundsSize = bounds.size,
                    ShapeIdentity = shapeIdentity,
                };
            }

            return new SceneStateSnapshot
            {
                Camera = new CameraState
                {
                    Position = captureCamera.transform.position,
                    Rotation = captureCamera.transform.rotation,
                    VerticalFovDeg = captureCamera.fieldOfView,
                    NearClipM = captureCamera.nearClipPlane,
                    FarClipM = captureCamera.farClipPlane,
                    Orthographic = captureCamera.orthographic,
                    LensShift = captureCamera.lensShift,
                },
                Base = new PoseState
                {
                    Position = baseLink.position,
                    Rotation = baseLink.rotation,
                    Scale = baseLink.lossyScale,
                },
                Geometry = geometry,
            };
        }

        private bool IsTrackedCollisionGeometry(Collider collider)
        {
            if (collider == null || !collider.enabled || collider.isTrigger ||
                !collider.gameObject.activeInHierarchy)
                return false;
            // Robot articulation changes are checked independently by ROS.
            // Occupancy and change tracking must use this exact same filter.
            return robotRoot == null || !collider.transform.IsChildOf(robotRoot);
        }

        private bool StatesEqual(SceneStateSnapshot first, SceneStateSnapshot second)
        {
            return CameraStatesEqual(first.Camera, second.Camera) &&
                PoseStatesEqual(first.Base, second.Base) &&
                GeometryStatesEqual(first.Geometry, second.Geometry);
        }

        private bool CameraStatesEqual(CameraState first, CameraState second)
        {
            return Vector3.Distance(first.Position, second.Position) <= cameraPositionToleranceM &&
                Quaternion.Angle(first.Rotation, second.Rotation) <= cameraRotationToleranceDeg &&
                Mathf.Abs(first.VerticalFovDeg - second.VerticalFovDeg) <= 0.0001f &&
                Mathf.Abs(first.NearClipM - second.NearClipM) <= 0.0001f &&
                Mathf.Abs(first.FarClipM - second.FarClipM) <= 0.001f &&
                first.Orthographic == second.Orthographic &&
                Vector2.Distance(first.LensShift, second.LensShift) <= 0.000001f;
        }

        private bool PoseStatesEqual(PoseState first, PoseState second)
        {
            return Vector3.Distance(first.Position, second.Position) <= cameraPositionToleranceM &&
                Quaternion.Angle(first.Rotation, second.Rotation) <= cameraRotationToleranceDeg &&
                Vector3.Distance(first.Scale, second.Scale) <= geometrySizeToleranceM;
        }

        private bool GeometryStatesEqual(
            Dictionary<int, ColliderState> first,
            Dictionary<int, ColliderState> second)
        {
            if (first.Count != second.Count) return false;
            foreach (KeyValuePair<int, ColliderState> pair in first)
            {
                ColliderState other;
                if (!second.TryGetValue(pair.Key, out other)) return false;
                ColliderState value = pair.Value;
                if (value.ShapeIdentity != other.ShapeIdentity ||
                    Vector3.Distance(value.Position, other.Position) > geometryPositionToleranceM ||
                    Quaternion.Angle(value.Rotation, other.Rotation) > geometryRotationToleranceDeg ||
                    Vector3.Distance(value.Scale, other.Scale) > geometrySizeToleranceM ||
                    Vector3.Distance(value.BoundsCenter, other.BoundsCenter) > geometryPositionToleranceM ||
                    Vector3.Distance(value.BoundsSize, other.BoundsSize) > geometrySizeToleranceM)
                    return false;
            }
            return true;
        }

        private static void ValidateBoundFrameFields(
            string frameId,
            long revision,
            string rgbSha256,
            string depthSha256)
        {
            if (string.IsNullOrEmpty(frameId) || frameId.Length > 128)
                throw new ArgumentException("frame_id must contain 1..128 characters.");
            if (revision < 0)
                throw new ArgumentException("scene_revision must be non-negative.");
            if (!IsLowerHex(rgbSha256, 64) || !IsLowerHex(depthSha256, 64))
                throw new ArgumentException("frame digests must be lowercase SHA-256 hex.");
        }

        private static bool IsLowerHex(string value, int length)
        {
            if (string.IsNullOrEmpty(value) || value.Length != length) return false;
            foreach (char character in value)
            {
                if (!((character >= '0' && character <= '9') ||
                    (character >= 'a' && character <= 'f')))
                    return false;
            }
            return true;
        }

        private static void AppendFloat(StringBuilder builder, float value)
        {
            builder.Append(value.ToString("R", CultureInfo.InvariantCulture)).Append('|');
        }

        private static void AppendVector(StringBuilder builder, Vector3 value)
        {
            AppendFloat(builder, value.x);
            AppendFloat(builder, value.y);
            AppendFloat(builder, value.z);
        }

        private static void AppendQuaternion(StringBuilder builder, Quaternion value)
        {
            AppendFloat(builder, value.x);
            AppendFloat(builder, value.y);
            AppendFloat(builder, value.z);
            AppendFloat(builder, value.w);
        }

        private static string SceneFingerprintSha256(SceneStateSnapshot state)
        {
            // Instance IDs participate only in this opaque digest. No collider
            // identifier, name, layer, Tag, transform, or bounds leaves Unity.
            StringBuilder canonical = new StringBuilder(1024);
            canonical.Append("scene-collision-state-v1|");
            AppendVector(canonical, state.Camera.Position);
            AppendQuaternion(canonical, state.Camera.Rotation);
            AppendFloat(canonical, state.Camera.VerticalFovDeg);
            AppendFloat(canonical, state.Camera.NearClipM);
            AppendFloat(canonical, state.Camera.FarClipM);
            canonical.Append(state.Camera.Orthographic ? "1|" : "0|");
            AppendFloat(canonical, state.Camera.LensShift.x);
            AppendFloat(canonical, state.Camera.LensShift.y);
            AppendVector(canonical, state.Base.Position);
            AppendQuaternion(canonical, state.Base.Rotation);
            AppendVector(canonical, state.Base.Scale);

            List<int> keys = new List<int>(state.Geometry.Keys);
            keys.Sort();
            foreach (int key in keys)
            {
                ColliderState collider = state.Geometry[key];
                canonical.Append(key.ToString(CultureInfo.InvariantCulture)).Append('|');
                canonical.Append(collider.ShapeIdentity.ToString(
                    CultureInfo.InvariantCulture)).Append('|');
                AppendVector(canonical, collider.Position);
                AppendQuaternion(canonical, collider.Rotation);
                AppendVector(canonical, collider.Scale);
                AppendVector(canonical, collider.BoundsCenter);
                AppendVector(canonical, collider.BoundsSize);
            }
            return Sha256Hex(Encoding.UTF8.GetBytes(canonical.ToString()));
        }

        private static string SceneLeaseReceiptSha256(
            string leaseId,
            RgbdFrameSnapshot frame,
            string fingerprint,
            int geometryCount)
        {
            // Keep this integer/string-only canonical form synchronized with
            // robot_grasp_orchestrator.scene_lease. Floats are intentionally
            // excluded to avoid C#/Python representation differences.
            string canonical = string.Join("\n", new[]
            {
                "scene-observation-lease-v1",
                leaseId,
                frame.Id,
                frame.SceneRevision.ToString(CultureInfo.InvariantCulture),
                frame.RgbSha256,
                frame.DepthSha256,
                fingerprint,
                geometryCount.ToString(CultureInfo.InvariantCulture),
                SceneChangeTrackingScope,
                SceneOccupancyScope,
                "1",
                "0",
                "0",
            });
            return Sha256Hex(Encoding.UTF8.GetBytes(canonical));
        }

        private static SceneLeaseData SceneLeaseResponse(SceneLeaseSnapshot lease)
        {
            return new SceneLeaseData
            {
                lease_id = lease.Id,
                frame_id = lease.Frame.Id,
                scene_revision = lease.Frame.SceneRevision,
                rgb_sha256 = lease.Frame.RgbSha256,
                depth_sha256 = lease.Frame.DepthSha256,
                issued_at_unity_sec = lease.IssuedAt,
                ttl_sec = SceneLeaseTtlSec,
                scene_fingerprint_sha256 = lease.SceneFingerprintSha256,
                lease_receipt_sha256 = lease.ReceiptSha256,
                tracked_collision_geometry_count = lease.Frame.State.Geometry.Count,
                change_tracking_scope = SceneChangeTrackingScope,
                occupancy_scope = SceneOccupancyScope,
                scene_change_tracking_ok = true,
                full_scene_occupancy_coverage_ok = false,
                execution_scene_coverage_ok = false,
            };
        }

        private ValidateSceneLeaseResponseData SceneLeaseValidationResponse(
            SceneLeaseSnapshot lease,
            bool valid,
            string reason,
            float age,
            bool sceneUnchanged,
            bool cameraUnchanged,
            bool baseUnchanged,
            bool geometryUnchanged)
        {
            return new ValidateSceneLeaseResponseData
            {
                lease_id = lease.Id,
                frame_id = lease.Frame.Id,
                valid = valid,
                reason = reason,
                current_scene_revision = sceneRevision,
                lease_age_sec = Mathf.Max(0f, age),
                remaining_ttl_sec = Mathf.Max(0f, SceneLeaseTtlSec - age),
                scene_fingerprint_sha256 = lease.SceneFingerprintSha256,
                lease_receipt_sha256 = lease.ReceiptSha256,
                tracked_collision_geometry_count = lease.Frame.State.Geometry.Count,
                scene_unchanged = sceneUnchanged,
                camera_unchanged = cameraUnchanged,
                base_unchanged = baseUnchanged,
                collision_geometry_unchanged = geometryUnchanged,
                change_tracking_scope = SceneChangeTrackingScope,
                occupancy_scope = SceneOccupancyScope,
                scene_change_tracking_ok = true,
                full_scene_occupancy_coverage_ok = false,
                execution_scene_coverage_ok = false,
            };
        }

        private ValidateSceneLeaseResponseData UnknownSceneLeaseValidation(
            ValidateSceneLeaseRequestData request,
            string reason)
        {
            return new ValidateSceneLeaseResponseData
            {
                lease_id = request.lease_id,
                frame_id = request.frame_id,
                valid = false,
                reason = reason,
                current_scene_revision = sceneRevision,
                lease_age_sec = 0f,
                remaining_ttl_sec = 0f,
                scene_fingerprint_sha256 = request.scene_fingerprint_sha256,
                lease_receipt_sha256 = request.lease_receipt_sha256,
                tracked_collision_geometry_count = request.tracked_collision_geometry_count,
                scene_unchanged = false,
                camera_unchanged = false,
                base_unchanged = false,
                collision_geometry_unchanged = false,
                change_tracking_scope = SceneChangeTrackingScope,
                occupancy_scope = SceneOccupancyScope,
                scene_change_tracking_ok = true,
                full_scene_occupancy_coverage_ok = false,
                execution_scene_coverage_ok = false,
            };
        }

        private void RememberSceneLease(SceneLeaseSnapshot lease)
        {
            sceneLeases[lease.Id] = lease;
            sceneLeaseOrder.Enqueue(lease.Id);
            int capacity = Mathf.Clamp(sceneLeaseCacheCapacity, 1, 64);
            while (sceneLeaseOrder.Count > capacity)
            {
                string oldest = sceneLeaseOrder.Dequeue();
                sceneLeases.Remove(oldest);
            }
        }

        private void RememberFrame(RgbdFrameSnapshot frame)
        {
            frames[frame.Id] = frame;
            frameOrder.Enqueue(frame.Id);
            int capacity = Mathf.Clamp(frameCacheCapacity, 1, 64);
            while (frameOrder.Count > capacity)
            {
                string oldest = frameOrder.Dequeue();
                frames.Remove(oldest);
            }
        }

        private ValidateRgbdFrameResponseData ValidationResult(
            string frameId,
            bool valid,
            string reason,
            float age)
        {
            return new ValidateRgbdFrameResponseData
            {
                schema_version = ProtocolSchemaVersion,
                frame_id = frameId,
                valid = valid,
                reason = reason,
                current_scene_revision = sceneRevision,
                frame_age_sec = Mathf.Max(0f, age),
            };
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
