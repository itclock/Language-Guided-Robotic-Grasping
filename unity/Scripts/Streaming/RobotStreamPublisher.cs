// Unity -> ROS 的周期状态推送器。
// 关节状态默认 50 Hz，供轨迹执行器判断真实收敛；总体状态默认 5 Hz，供监控。
// 它们是异步 stream，不会占用或伪装成某个 service response。
using System;
using UnityEngine;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Streaming
{
    public class RobotStreamPublisher : MonoBehaviour
    {
        [SerializeField] private UnityRobotServer robotServer;
        [SerializeField] private RobotJointProvider jointProvider;
        [SerializeField] private RobotStatusProvider statusProvider;

        [Range(1f, 200f)] [SerializeField] private float jointStateRateHz = 50f;
        [Range(0.5f, 50f)] [SerializeField] private float statusRateHz = 5f;
        [SerializeField] private bool publishJointState = true;
        [SerializeField] private bool publishStatus = true;

        private double nextJointStateTime;
        private double nextStatusTime;
        private long jointSequence;
        private long statusSequence;

        private void Awake()
        {
            if (robotServer == null) robotServer = GetComponent<UnityRobotServer>();
            if (jointProvider == null) jointProvider = FindObjectOfType<RobotJointProvider>();
            if (statusProvider == null) statusProvider = FindObjectOfType<RobotStatusProvider>();
        }

        private void Update()
        {
            // 没有 ROS 客户端时不做序列化，也不累计“待补发”的历史状态。
            if (robotServer == null || !robotServer.IsClientConnected) return;
            double now = Time.realtimeSinceStartup;

            if (publishJointState && jointProvider != null && now >= nextJointStateTime)
            {
                try
                {
                    JointStateData data = jointProvider.GetJointState();
                    robotServer.SendStream("robot/joint_state", ++jointSequence, now, JsonUtility.ToJson(data));
                }
                catch (Exception ex)
                {
                    Debug.LogWarning("[RobotStreamPublisher] joint_state failed: " + ex.Message);
                }
                // 用下一次绝对时间限频；帧率短暂下降时不在一帧内补发多帧旧数据。
                nextJointStateTime = now + 1.0 / Math.Max(1.0, jointStateRateHz);
            }

            if (publishStatus && statusProvider != null && now >= nextStatusTime)
            {
                try
                {
                    RobotStatusData data = statusProvider.GetStatus();
                    robotServer.SendStream("robot/status", ++statusSequence, now, JsonUtility.ToJson(data));
                }
                catch (Exception ex)
                {
                    Debug.LogWarning("[RobotStreamPublisher] status failed: " + ex.Message);
                }
                nextStatusTime = now + 1.0 / Math.Max(0.5, statusRateHz);
            }
        }
    }
}
