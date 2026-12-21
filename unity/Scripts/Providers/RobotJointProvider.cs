// 六轴 UR3 的“只读状态适配器”。它把 Unity 场景对象名映射为 ROS/URDF 关节名，
// 读取 ArticulationBody 的实际位置和速度，并在输出前统一应用关节零位约定。
// 控制器、状态服务和 stream 都复用它，避免三处各自维护不同的关节顺序。
using System;
using UnityEngine;
using UnityEngine.Serialization;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;

namespace VLA.RobotPlatform.Providers
{
    public class RobotJointProvider : MonoBehaviour
    {
        [Header("Joint Discovery")]
        [SerializeField] private bool autoFindJoints = true;

        [FormerlySerializedAs("jointNames")]
        [SerializeField] private string[] unityObjectNames = new string[6]
        {
            "shoulder_link", "upper_arm_link", "forearm_link",
            "wrist_1_link", "wrist_2_link", "wrist_3_link"
        };

        [Header("ROS / URDF Joint Names")]
        [SerializeField] private string[] rosJointNames = new string[6]
        {
            "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
            "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"
        };

        [SerializeField] private ArticulationBody[] joints = new ArticulationBody[6];
        [Header("Debug")]
        [SerializeField] private bool logJointDiscovery = true;

        public int JointCount { get { return joints != null ? joints.Length : 0; } }
        public ArticulationBody[] Joints { get { return joints; } }
        public string[] RosJointNames { get { return rosJointNames; } }

        private void Awake()
        {
            if (autoFindJoints) FindJoints();
        }

        public bool FindJoints()
        {
            // 按配置顺序逐一寻找，而不是依赖 GetComponentsInChildren 的遍历顺序；
            // 最终数组索引因此稳定对应 ROS 六关节顺序。
            if (unityObjectNames == null || unityObjectNames.Length == 0)
            {
                Debug.LogError("[RobotJointProvider] Unity Object Names is empty.");
                return false;
            }
            if (rosJointNames == null || rosJointNames.Length != unityObjectNames.Length)
            {
                Debug.LogError("[RobotJointProvider] ROS Joint Names count must match Unity Object Names count.");
                return false;
            }
            if (joints == null || joints.Length != unityObjectNames.Length)
                joints = new ArticulationBody[unityObjectNames.Length];

            ArticulationBody[] allBodies = GetComponentsInChildren<ArticulationBody>(true);
            bool allFound = true;

            for (int i = 0; i < unityObjectNames.Length; i++)
            {
                joints[i] = null;
                for (int j = 0; j < allBodies.Length; j++)
                {
                    if (allBodies[j].name == unityObjectNames[i])
                    {
                        joints[i] = allBodies[j];
                        break;
                    }
                }

                if (joints[i] == null)
                {
                    allFound = false;
                    Debug.LogError("[RobotJointProvider] Joint not found: " + unityObjectNames[i]);
                }
                else if (logJointDiscovery)
                {
                    Debug.Log("[RobotJointProvider] " + unityObjectNames[i] + " -> " + rosJointNames[i]);
                }
            }
            return allFound;
        }

        public bool EnsureReady()
        {
            if (AreJointsValid()) return true;
            return autoFindJoints && FindJoints();
        }

        public JointStateData GetJointState()
        {
            // jointPosition/jointVelocity 的单位是弧度和弧度每秒；只有 drive.target
            // 使用度。这里输出的始终是真实物理状态，不是刚刚下发的目标值。
            if (!EnsureReady()) throw new InvalidOperationException("Robot joints are not ready.");

            int count = joints.Length;
            JointStateData data = new JointStateData
            {
                joint_names = new string[count],
                position_rad = new float[count],
                velocity_rad_s = new float[count]
            };

            for (int i = 0; i < count; i++)
            {
                ArticulationReducedSpace p = joints[i].jointPosition;
                ArticulationReducedSpace v = joints[i].jointVelocity;
                data.joint_names[i] = rosJointNames[i];
                float unityPositionRad = p.dofCount > 0 ? p[0] : 0f;
                // shoulder_lift 的 π/2 差异只在这个统一转换层处理。
                data.position_rad[i] = RobotJointConvention.UnityToRosPositionRad(
                    rosJointNames[i], unityPositionRad);
                data.velocity_rad_s[i] = v.dofCount > 0 ? v[0] : 0f;
            }
            return data;
        }

        public int FindRosJointIndex(string rosJointName)
        {
            if (string.IsNullOrEmpty(rosJointName) || rosJointNames == null) return -1;
            for (int i = 0; i < rosJointNames.Length; i++)
                if (rosJointNames[i] == rosJointName) return i;
            return -1;
        }

        private bool AreJointsValid()
        {
            if (joints == null || unityObjectNames == null || rosJointNames == null ||
                joints.Length == 0 || joints.Length != unityObjectNames.Length ||
                joints.Length != rosJointNames.Length) return false;

            for (int i = 0; i < joints.Length; i++) if (joints[i] == null) return false;
            return true;
        }
    }
}
