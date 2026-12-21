// Unity Ground Truth 的隔离式实验评分器。
//
// 本组件可以读取仿真器真实 Transform，但不会把初始位置交给机器人控制链。
// BeginTrial 仅冻结评分基线并返回随机 trial_id；ScoreTrial 在全部动作结束后计算
// 抬升量并销毁该记录。它不参与候选选择、投影、IK、规划或运动安全判定。
using System;
using System.Collections.Generic;
using UnityEngine;
using VLA.RobotPlatform.Controllers;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;

namespace VLA.RobotPlatform.Providers
{
    public class GroundTruthEvaluationProvider : MonoBehaviour
    {
        [SerializeField] private Transform baseLink;
        [SerializeField] private string baseLinkPath = "ur3_with_gripper/world/base_link";

        private readonly Dictionary<string, TrialRecord> trials =
            new Dictionary<string, TrialRecord>(StringComparer.Ordinal);

        private class TrialRecord
        {
            public string ObjectHandle;
            public GameObject Value;
            public float InitialRosZ;
            public float StartedAt;
        }

        private void Awake() { ResolveReferences(); }

        private void ResolveReferences()
        {
            if (baseLink != null) return;
            GameObject value = GameObject.Find(baseLinkPath);
            if (value != null) baseLink = value.transform;
        }

        public BeginEvaluationTrialResponseData BeginTrial(string objectHandle)
        {
            ResolveReferences();
            GameObject value;
            if (baseLink == null || !SceneObjectHandleRegistry.TryResolve(objectHandle, out value))
            {
                return new BeginEvaluationTrialResponseData
                {
                    accepted = false,
                    trial_id = "",
                    message = "Cannot start evaluation for an unknown object handle.",
                };
            }

            string trialId = "trial-" + Guid.NewGuid().ToString("N");
            trials[trialId] = new TrialRecord
            {
                ObjectHandle = objectHandle,
                Value = value,
                InitialRosZ = ToRosZ(ObjectCenterWorld(value)),
                StartedAt = Time.realtimeSinceStartup,
            };
            // 注意：响应故意不包含 InitialRosZ 或对象名称。
            return new BeginEvaluationTrialResponseData
            {
                accepted = true,
                trial_id = trialId,
                message = "evaluation baseline sealed",
            };
        }

        public ScoreEvaluationTrialResponseData ScoreTrial(
            string trialId,
            RobotGripperController gripper)
        {
            ResolveReferences();
            TrialRecord record;
            if (baseLink == null || string.IsNullOrEmpty(trialId) ||
                !trials.TryGetValue(trialId, out record))
            {
                return Invalid(trialId, "Unknown, consumed, or expired evaluation trial.");
            }

            // 一次性消费：评分结果不得被控制循环反复轮询。
            trials.Remove(trialId);
            if (record.Value == null)
                return Invalid(trialId, "Evaluated object no longer exists.");

            bool attached = gripper != null && gripper.IsAttachedTo(record.Value);
            string attachedHandle = attached ? record.ObjectHandle : "";
            Vector3 attachedCenter;
            Vector3 finalCenter = attached && gripper.TryGetAttachedCenterWorld(
                record.Value, out attachedCenter)
                ? attachedCenter
                : ObjectCenterWorld(record.Value);
            float lift = ToRosZ(finalCenter) - record.InitialRosZ;
            return new ScoreEvaluationTrialResponseData
            {
                valid = true,
                trial_id = trialId,
                object_attached = attached,
                attached_object_handle = attachedHandle,
                object_lift_m = lift,
                elapsed_sec = Mathf.Max(0f, Time.realtimeSinceStartup - record.StartedAt),
                message = "post-trial score",
            };
        }

        private static Vector3 ObjectCenterWorld(GameObject value)
        {
            Collider[] colliders = value.GetComponentsInChildren<Collider>();
            foreach (Collider collider in colliders)
            {
                if (collider != null && collider.enabled && !collider.isTrigger)
                    return collider.bounds.center;
            }
            return value.transform.position;
        }

        private float ToRosZ(Vector3 worldPoint)
        {
            // ROS base_link 的 z 对应 Unity baseLink 局部坐标的 y。
            return baseLink.InverseTransformPoint(worldPoint).y;
        }

        private static ScoreEvaluationTrialResponseData Invalid(string trialId, string message)
        {
            return new ScoreEvaluationTrialResponseData
            {
                valid = false,
                trial_id = trialId ?? "",
                attached_object_handle = "",
                message = message,
            };
        }
    }
}
