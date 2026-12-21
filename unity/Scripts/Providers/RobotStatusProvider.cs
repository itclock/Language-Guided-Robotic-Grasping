// 把关节 Provider/Controller 的底层信息汇总为 robot/get_status。
// 尤其注意 moving 是根据“相邻两次实际位置差”计算，而不是相信 Unity 2020
// 可能停留在旧值的 jointVelocity，也不是简单判断目标值是否刚更新。
using System;
using UnityEngine;
using VLA.RobotPlatform.Controllers;
using VLA.RobotPlatform.DTO;

namespace VLA.RobotPlatform.Providers
{
    public class RobotStatusProvider : MonoBehaviour
    {
        [SerializeField] private RobotJointProvider jointProvider;
        [SerializeField] private RobotJointController jointController;
        [SerializeField] private float movingVelocityThreshold = 0.01f;
        [SerializeField] private float minimumMotionSampleInterval = 0.05f;
        [SerializeField] private float settleDurationSec = 0.25f;

        private string errorCode = "";
        private string errorMessage = "";
        private float[] previousPositions;
        private float previousSampleTime = -1f;
        private float lastMotionDetectedAt = -1f;
        private bool lastMoving;

        private void Awake()
        {
            if (jointProvider == null) jointProvider = GetComponent<RobotJointProvider>();
            if (jointController == null) jointController = GetComponent<RobotJointController>();
        }

        public RobotStatusData GetStatus()
        {
            RobotStatusData status = new RobotStatusData();
            try
            {
                status.ready = jointProvider != null && jointProvider.EnsureReady();
                if (status.ready)
                {
                    JointStateData state = jointProvider.GetJointState();
                    float now = Time.realtimeSinceStartup;
                    // 第一次采样没有位置差可用，必须保守地返回 moving=true；否则
                    // Play 刚启动时会把仍在重力下收敛的 articulation 误报为静止。
                    if (previousPositions == null || previousPositions.Length != state.position_rad.Length)
                    {
                        previousPositions = (float[])state.position_rad.Clone();
                        previousSampleTime = now;
                        lastMotionDetectedAt = now;
                        lastMoving = true;
                    }
                    else
                    {
                        float elapsed = now - previousSampleTime;
                        if (elapsed >= Mathf.Max(0.001f, minimumMotionSampleInterval))
                        {
                            bool motionDetected = false;
                            for (int i = 0; i < state.position_rad.Length; i++)
                            {
                                float measuredVelocity =
                                    Mathf.Abs(state.position_rad[i] - previousPositions[i]) / elapsed;
                                if (measuredVelocity > movingVelocityThreshold) motionDetected = true;
                                previousPositions[i] = state.position_rad[i];
                            }
                            previousSampleTime = now;
                            if (motionDetected) lastMotionDetectedAt = now;
                            lastMoving = motionDetected ||
                                now - lastMotionDetectedAt < Mathf.Max(0f, settleDurationSec);
                        }
                    }
                    // Unity 2020 可能在关节停止后仍保留旧 jointVelocity，因此这里
                    // 以实际位置差作为 moving 的可靠来源。
                    status.moving = lastMoving;
                }
                status.last_command_id = jointController != null ? jointController.LastCommandId : 0;
            }
            catch (Exception ex)
            {
                status.ready = false;
                errorCode = "STATUS_READ_FAILED";
                errorMessage = ex.Message;
            }

            status.error = !string.IsNullOrEmpty(errorCode);
            status.error_code = errorCode;
            status.error_message = errorMessage;
            return status;
        }

        public void SetError(string code, string message)
        {
            errorCode = code ?? "";
            errorMessage = message ?? "";
        }

        public void ClearError()
        {
            errorCode = "";
            errorMessage = "";
        }
    }
}
