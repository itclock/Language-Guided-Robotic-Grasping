// RGB-D 协议所用的纯几何函数。这里集中定义像素中心、相机 optical 轴和
// ROS base_link FLU 的换轴关系，避免 Provider、标定工具和 ROS 文档各写一份。
using System;
using UnityEngine;

namespace VLA.RobotPlatform.Core
{
    public struct RgbdIntrinsics
    {
        public float Fx;
        public float Fy;
        public float Cx;
        public float Cy;

        public RgbdIntrinsics(float fx, float fy, float cx, float cy)
        {
            Fx = fx;
            Fy = fy;
            Cx = cx;
            Cy = cy;
        }
    }

    public static class RgbdGeometry
    {
        /// <summary>
        /// 由 Unity 垂直视场角生成无畸变、方形像素的针孔内参。
        /// cx/cy 使用像素中心约定，所以偶数尺寸图像的主点落在 .5 上。
        /// </summary>
        public static RgbdIntrinsics ComputePinholeIntrinsics(
            int width,
            int height,
            float verticalFovDeg)
        {
            if (width <= 0 || height <= 0)
                throw new ArgumentOutOfRangeException("width", "Image dimensions must be positive.");
            if (float.IsNaN(verticalFovDeg) || float.IsInfinity(verticalFovDeg) ||
                verticalFovDeg <= 0f || verticalFovDeg >= 180f)
                throw new ArgumentOutOfRangeException("verticalFovDeg", "Vertical FOV must be finite and within (0, 180).");

            float focal = 0.5f * height /
                Mathf.Tan(0.5f * verticalFovDeg * Mathf.Deg2Rad);
            return new RgbdIntrinsics(
                focal,
                focal,
                0.5f * (width - 1),
                0.5f * (height - 1));
        }

        /// <summary>
        /// top-left 像素坐标 -> Unity Camera 局部射线。
        /// ROS optical 的 +Y 向下，所以 Unity 局部 Y 取反。
        /// </summary>
        public static Vector3 CameraLocalRayDirection(
            float u,
            float v,
            RgbdIntrinsics intrinsics)
        {
            if (intrinsics.Fx <= 0f || intrinsics.Fy <= 0f)
                throw new ArgumentOutOfRangeException("intrinsics", "Focal lengths must be positive.");
            float opticalX = (u - intrinsics.Cx) / intrinsics.Fx;
            float opticalY = (v - intrinsics.Cy) / intrinsics.Fy;
            return new Vector3(opticalX, -opticalY, 1f).normalized;
        }

        /// <summary>
        /// 生成作用于列向量的 T_base_from_optical，按行展开。
        /// optical: +X right, +Y down, +Z forward；base: ROS FLU。
        /// </summary>
        public static float[] BuildBaseFromOptical(
            Transform baseLink,
            Transform cameraTransform)
        {
            if (baseLink == null) throw new ArgumentNullException("baseLink");
            if (cameraTransform == null) throw new ArgumentNullException("cameraTransform");

            Vector3 opticalX = ToRosFluDirection(baseLink, cameraTransform.right);
            Vector3 opticalY = ToRosFluDirection(baseLink, -cameraTransform.up);
            Vector3 opticalZ = ToRosFluDirection(baseLink, cameraTransform.forward);
            Vector3 translation = ToRosFluPoint(baseLink, cameraTransform.position);

            return new[]
            {
                opticalX.x, opticalY.x, opticalZ.x, translation.x,
                opticalX.y, opticalY.y, opticalZ.y, translation.y,
                opticalX.z, opticalY.z, opticalZ.z, translation.z,
                0f, 0f, 0f, 1f,
            };
        }

        public static Vector3 ToRosFluPoint(Transform baseLink, Vector3 worldPoint)
        {
            Vector3 ruf = baseLink.InverseTransformPoint(worldPoint);
            return new Vector3(ruf.z, -ruf.x, ruf.y);
        }

        public static Vector3 ToRosFluDirection(Transform baseLink, Vector3 worldDirection)
        {
            Vector3 ruf = baseLink.InverseTransformDirection(worldDirection);
            return new Vector3(ruf.z, -ruf.x, ruf.y);
        }
    }
}
