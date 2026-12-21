// Unity 感知桥的核心：同一组件完成 RGB 捕获和二维像素到三维表面的投影。
//
// 最重要的不变量是“同帧”：CaptureRgb 会缓存捕获瞬间的相机内外参和所有动态
// 刚体位姿；ProjectGrasp 只能使用同一 frame_id，并在相机或实际命中刚体移动后拒绝。
// 这样 CROG 看到的像素和 Unity 用来发射射线的几何处于同一时刻。
//
// 本组件绝不接收或保存“期望目标对象”。射线首先命中谁就如实返回谁，并只返回
// 会话级匿名句柄。GameObject 名称、Tag、人工标签和 Ground Truth 不进入在线决策链。
using System;
using System.Collections.Generic;
using UnityEngine;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;

namespace VLA.RobotPlatform.Providers
{
    public class PerceptionCaptureProvider : MonoBehaviour
    {
        [Header("Scene References")]
        [SerializeField] private Camera captureCamera;
        [SerializeField] private Transform baseLink;

        [Header("Auto Discovery")]
        [SerializeField] private string baseLinkPath = "ur3_with_gripper/world/base_link";

        [Header("Capture")]
        [SerializeField] private int defaultWidth = 640;
        [SerializeField] private int defaultHeight = 480;
        [SerializeField] private int defaultJpegQuality = 90;
        [Tooltip("先按输出尺寸的倍数渲染，再缩小到协议尺寸。2 倍可减少锯齿，1 倍用于性能诊断。")]
        [SerializeField, Range(1, 4)] private int captureSupersample = 2;
        [SerializeField] private float maxFrameAgeSec = 300f;

        [Header("Projection")]
        [SerializeField] private LayerMask raycastMask = ~0;
        [SerializeField] private float maxRayDistance = 10f;
        [SerializeField] private float cameraPositionToleranceM = 0.0005f;
        [SerializeField] private float cameraRotationToleranceDeg = 0.1f;
        [SerializeField] private float bodyPositionToleranceM = 0.001f;
        [SerializeField] private float bodyRotationToleranceDeg = 0.5f;

        private FrameSnapshot lastFrame;
        private long frameSequence;

        private class FrameSnapshot
        {
            // 不缓存 RenderTexture，只缓存重建射线和验证动态场景所需的轻量信息。
            public string Id;
            public int Width;
            public int Height;
            public float CapturedAt;
            public Vector3 CameraPosition;
            public Quaternion CameraRotation;
            public float VerticalFovDeg;
            public float Aspect;
            public Dictionary<int, BodyPoseSnapshot> Bodies;
        }

        private class BodyPoseSnapshot
        {
            public Vector3 Position;
            public Quaternion Rotation;
            public bool WasKinematic;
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

        private void ResolveReferences()
        {
            if (captureCamera == null) captureCamera = Camera.main;
            if (baseLink == null)
            {
                GameObject baseObject = GameObject.Find(baseLinkPath);
                if (baseObject != null) baseLink = baseObject.transform;
            }
        }

        public CaptureRgbResponseData CaptureRgb(CaptureRgbRequestData request)
        {
            if (!EnsureReady())
                throw new InvalidOperationException("Camera or base_link is unavailable.");

            int width = ClampDimension(request != null ? request.width : defaultWidth, defaultWidth);
            int height = ClampDimension(request != null ? request.height : defaultHeight, defaultHeight);
            int quality = Mathf.Clamp(request != null ? request.jpeg_quality : defaultJpegQuality, 1, 100);
            int supersample = Mathf.Clamp(captureSupersample, 1, 4);
            int renderWidth = width * supersample;
            int renderHeight = height * supersample;
            // 临时接管 Camera 的 targetTexture。finally 中必须恢复编辑器/场景原值，
            // 否则一次远程截图会永久改变 Game View 的渲染目标。
            RenderTexture previousTarget = captureCamera.targetTexture;
            RenderTexture previousActive = RenderTexture.active;
            // HDRP 先按 2 倍线性尺寸渲染，再用双线性过滤缩小。协议仍返回原始
            // width/height，因此 CROG 输入、像素坐标和 project_grasp 的针孔模型不变。
            RenderTexture highResolutionTexture = RenderTexture.GetTemporary(
                renderWidth,
                renderHeight,
                24,
                RenderTextureFormat.ARGB32,
                RenderTextureReadWrite.sRGB);
            highResolutionTexture.filterMode = FilterMode.Bilinear;
            highResolutionTexture.wrapMode = TextureWrapMode.Clamp;
            RenderTexture outputTexture = null;
            Texture2D texture = null;
            byte[] jpeg;
            try
            {
                captureCamera.targetTexture = highResolutionTexture;
                RenderTexture.active = highResolutionTexture;
                captureCamera.Render();

                RenderTexture readbackTexture = highResolutionTexture;
                if (supersample > 1)
                {
                    outputTexture = RenderTexture.GetTemporary(
                        width,
                        height,
                        0,
                        RenderTextureFormat.ARGB32,
                        RenderTextureReadWrite.sRGB);
                    outputTexture.filterMode = FilterMode.Bilinear;
                    outputTexture.wrapMode = TextureWrapMode.Clamp;
                    Graphics.Blit(highResolutionTexture, outputTexture);
                    readbackTexture = outputTexture;
                }

                RenderTexture.active = readbackTexture;
                texture = new Texture2D(width, height, TextureFormat.RGB24, false);
                // ReadPixels 得到的纹理随后按协议声明为 top_left 原点；投影时
                // RayForTopLeftPixel 会显式做 y 轴翻转。
                texture.ReadPixels(new Rect(0, 0, width, height), 0, 0, false);
                texture.Apply(false, false);
                jpeg = texture.EncodeToJPG(quality);
            }
            finally
            {
                captureCamera.targetTexture = previousTarget;
                RenderTexture.active = previousActive;
                if (outputTexture != null) RenderTexture.ReleaseTemporary(outputTexture);
                RenderTexture.ReleaseTemporary(highResolutionTexture);
                if (texture != null) Destroy(texture);
            }

            frameSequence++;
            string frameId = frameSequence.ToString() + "-" + Guid.NewGuid().ToString("N");
            // 在 JPEG 生成后立即保存与它配套的几何快照。只保留最后一帧，
            // 因此旧 frame_id 会明确失败，不会“尽量猜一个最近相机姿态”。
            lastFrame = new FrameSnapshot
            {
                Id = frameId,
                Width = width,
                Height = height,
                CapturedAt = Time.realtimeSinceStartup,
                CameraPosition = captureCamera.transform.position,
                CameraRotation = captureCamera.transform.rotation,
                VerticalFovDeg = captureCamera.fieldOfView,
                Aspect = width / (float)height,
                Bodies = SnapshotRigidbodies(),
            };
            return new CaptureRgbResponseData
            {
                frame_id = frameId,
                encoding = "jpeg",
                pixel_origin = "top_left",
                width = width,
                height = height,
                jpeg_quality = quality,
                image_base64 = Convert.ToBase64String(jpeg),
                camera_name = captureCamera.name,
                vertical_fov_deg = lastFrame.VerticalFovDeg,
                near_clip_m = captureCamera.nearClipPlane,
                far_clip_m = captureCamera.farClipPlane,
                captured_at_unity_sec = lastFrame.CapturedAt,
            };
        }

        // Reuse an already captured RGB-D frame for the unchanged 2-D ray
        // projection service. No second RGB render, target hint or object
        // selection is made here; the ordinary hit-body checks remain below.
        internal void RegisterRgbdProjectionFrame(string frameId, int width, int height,
            float capturedAt, Camera sourceCamera, Transform sourceBase)
        {
            if (!EnsureReady() || sourceCamera != captureCamera || sourceBase != baseLink)
                throw new InvalidOperationException("RGB-D/projection camera or base binding differs.");
            if (string.IsNullOrEmpty(frameId) || width <= 0 || height <= 0 ||
                !IsFinite(capturedAt))
                throw new ArgumentException("Registered RGB-D projection frame is invalid.");
            lastFrame = new FrameSnapshot
            {
                Id = frameId,
                Width = width,
                Height = height,
                CapturedAt = capturedAt,
                CameraPosition = sourceCamera.transform.position,
                CameraRotation = sourceCamera.transform.rotation,
                VerticalFovDeg = sourceCamera.fieldOfView,
                Aspect = width / (float)height,
                Bodies = SnapshotRigidbodies(),
            };
        }

        public ProjectGraspResponseData ProjectGrasp(ProjectGraspRequestData request)
        {
            // 先完成一致性和数值检查，再做任何 Physics.Raycast。每个失败都返回
            // 具体原因，ROS 编排器据此保持 plan-only/不运动。
            if (!EnsureReady()) return InvalidProjection(request, "Perception provider is not ready.");
            if (request == null) return InvalidProjection(null, "Request is null.");
            if (lastFrame == null || request.frame_id != lastFrame.Id)
                return InvalidProjection(request, "frame_id is unknown or no longer current.");
            if (Time.realtimeSinceStartup - lastFrame.CapturedAt > maxFrameAgeSec)
                return InvalidProjection(request, "Captured frame has expired.");
            if (Vector3.Distance(captureCamera.transform.position, lastFrame.CameraPosition) > cameraPositionToleranceM ||
                Quaternion.Angle(captureCamera.transform.rotation, lastFrame.CameraRotation) > cameraRotationToleranceDeg)
                return InvalidProjection(request, "Camera moved after capture.");
            if (!IsFinite(request.center_u) || !IsFinite(request.center_v) ||
                !IsFinite(request.width_px) || !IsFinite(request.angle_rad))
                return InvalidProjection(request, "Projection values must be finite.");
            if (request.center_u < 0f || request.center_u >= lastFrame.Width ||
                request.center_v < 0f || request.center_v >= lastFrame.Height)
                return InvalidProjection(request, "Grasp center is outside the captured image.");
            if (request.width_px <= 0f || request.width_px > Mathf.Max(lastFrame.Width, lastFrame.Height))
                return InvalidProjection(request, "Grasp width is outside the supported range.");

            // 严格使用中心射线的第一命中。这里不能跳过 Table/机械臂去寻找某个预设
            // 目标，否则 Unity 就会变成使用场景真值纠正模型结果的隐藏筛选器。
            Ray centerRay = RayForTopLeftPixel(request.center_u, request.center_v);
            RaycastHit hit;
            if (!Physics.Raycast(centerRay, out hit, maxRayDistance, raycastMask, QueryTriggerInteraction.Ignore))
                return InvalidProjection(request, "Grasp center ray did not hit scene geometry.");

            Rigidbody hitBody = hit.collider.attachedRigidbody;
            if (hitBody == null) hitBody = hit.collider.GetComponentInParent<Rigidbody>();
            GameObject hitObject = SceneObjectHandleRegistry.ResolvePhysicalObject(hit.collider);
            if (hitObject == null)
                return InvalidProjection(request, "Raycast hit has no resolvable physical object.");

            // 只有候选实际命中某刚体后才检查该刚体是否自捕获以来移动。快照包含全部
            // 动态刚体，但在此之前没有任何一个被当作“正确目标”。
            BodyPoseSnapshot capturedBody = null;
            if (hitBody != null)
            {
                int bodyId = hitBody.gameObject.GetInstanceID();
                if (lastFrame.Bodies == null || !lastFrame.Bodies.TryGetValue(bodyId, out capturedBody))
                    return InvalidProjection(request, "Hit body did not exist in the captured frame.");
                if (Vector3.Distance(hitBody.transform.position, capturedBody.Position) > bodyPositionToleranceM ||
                    Quaternion.Angle(hitBody.transform.rotation, capturedBody.Rotation) > bodyRotationToleranceDeg)
                    return InvalidProjection(request, "Hit body moved after capture.");
            }

            Vector3 rawHit = hit.point;
            Vector3 contactPoint = rawHit;
            Vector3 surfaceNormal = hit.normal.normalized;
            if (surfaceNormal.sqrMagnitude < 0.5f)
                return InvalidProjection(request, "Raycast returned an invalid surface normal.");
            float halfWidth = request.width_px * 0.5f;
            float dx = Mathf.Cos(request.angle_rad) * halfWidth;
            float dy = Mathf.Sin(request.angle_rad) * halfWidth;
            Ray minusRay = RayForTopLeftPixel(request.center_u - dx, request.center_v - dy);
            Ray plusRay = RayForTopLeftPixel(request.center_u + dx, request.center_v + dy);
            // 用中心命中点的局部切平面恢复图像抓取轴。它不读取 Collider 包围盒、
            // 物体顶面高度或固定 Vector3.up，因此同样适用于倾斜和非方块表面。
            Plane tangentPlane = new Plane(surfaceNormal, contactPoint);
            float minusDistance;
            float plusDistance;
            if (!tangentPlane.Raycast(minusRay, out minusDistance) ||
                !tangentPlane.Raycast(plusRay, out plusDistance) ||
                minusDistance <= 0f || plusDistance <= 0f)
                return InvalidProjection(request, "Could not project grasp axis onto the local tangent plane.");

            Vector3 minusPoint = minusRay.GetPoint(minusDistance);
            Vector3 plusPoint = plusRay.GetPoint(plusDistance);
            Vector3 axisWorld = plusPoint - minusPoint;
            float widthM = axisWorld.magnitude;
            if (widthM < 0.001f) return InvalidProjection(request, "Projected grasp width is too small.");
            axisWorld.Normalize();

            return new ProjectGraspResponseData
            {
                valid = true,
                frame_id = request.frame_id,
                object_handle = SceneObjectHandleRegistry.GetOrCreate(hitObject),
                graspable = hitBody != null && capturedBody != null && !capturedBody.WasKinematic,
                geometry_source = "unity_physics_raycast",
                hit_object = "",
                raw_hit_base_m = ToRosFluPoint(rawHit),
                contact_point_base_m = ToRosFluPoint(contactPoint),
                surface_normal_base = ToRosFluDirection(surfaceNormal),
                grasp_axis_base = ToRosFluDirection(axisWorld),
                width_m = widthM,
                message = "valid",
            };
        }

        private Ray RayForTopLeftPixel(float u, float v)
        {
            // 不调用 Camera.ViewportPointToRay：Game View 可能是 16:9，而捕获 JPEG
            // 固定为 4:3。这里用捕获帧保存的宽高比、FOV 和姿态直接重建针孔射线。
            float viewportX = (u + 0.5f) / lastFrame.Width;
            float viewportY = 1f - ((v + 0.5f) / lastFrame.Height);
            float tanHalfVerticalFov = Mathf.Tan(
                0.5f * lastFrame.VerticalFovDeg * Mathf.Deg2Rad);
            float cameraX = (2f * viewportX - 1f) * lastFrame.Aspect * tanHalfVerticalFov;
            float cameraY = (2f * viewportY - 1f) * tanHalfVerticalFov;
            Vector3 cameraDirection = new Vector3(cameraX, cameraY, 1f).normalized;
            Vector3 worldDirection = lastFrame.CameraRotation * cameraDirection;
            return new Ray(lastFrame.CameraPosition, worldDirection);
        }

        private Dictionary<int, BodyPoseSnapshot> SnapshotRigidbodies()
        {
            Dictionary<int, BodyPoseSnapshot> result = new Dictionary<int, BodyPoseSnapshot>();
            Rigidbody[] bodies = FindObjectsOfType<Rigidbody>();
            foreach (Rigidbody body in bodies)
            {
                if (body == null) continue;
                result[body.gameObject.GetInstanceID()] = new BodyPoseSnapshot
                {
                    Position = body.transform.position,
                    Rotation = body.transform.rotation,
                    WasKinematic = body.isKinematic,
                };
            }
            return result;
        }

        private float[] ToRosFluPoint(Vector3 worldPoint)
        {
            // 点先变到 baseLink 的 Unity RUF 局部坐标，再换轴：
            // x_ros=z_unity, y_ros=-x_unity, z_ros=y_unity。
            Vector3 ruf = baseLink.InverseTransformPoint(worldPoint);
            return new[] { ruf.z, -ruf.x, ruf.y };
        }

        private float[] ToRosFluDirection(Vector3 worldDirection)
        {
            // 方向不含平移，所以使用 InverseTransformDirection，而不是 Point。
            Vector3 ruf = baseLink.InverseTransformDirection(worldDirection);
            Vector3 flu = new Vector3(ruf.z, -ruf.x, ruf.y);
            return new[] { flu.x, flu.y, flu.z };
        }

        private static int ClampDimension(int requested, int fallback)
        {
            int value = requested > 0 ? requested : fallback;
            return Mathf.Clamp(value, 64, 1920);
        }

        private static bool IsFinite(float value)
        {
            return !float.IsNaN(value) && !float.IsInfinity(value);
        }

        private static ProjectGraspResponseData InvalidProjection(ProjectGraspRequestData request, string message)
        {
            return new ProjectGraspResponseData
            {
                valid = false,
                frame_id = request != null ? request.frame_id : "",
                message = message,
            };
        }
    }
}
