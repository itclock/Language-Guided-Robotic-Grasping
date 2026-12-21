// UR3 六关节写入控制器。
//
// ROS 给出弧度目标；这里先应用 RobotJointConvention，再换算为 Unity
// ArticulationDrive 使用的度。控制器还处理两个 Unity 物理细节：首次读取到的
// jointPosition 与 xDrive.target 存在稳定零偏，以及重力负载下的静态残差。
using System;
using UnityEngine;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Controllers
{
    // 通过标定 ArticulationBody 的稳定目标偏差，使 ROS 轨迹最终能按实际关节
    // 状态收敛，而不是只保证“drive.target 已写入”。
    [RequireComponent(typeof(RobotJointProvider))]
    public class RobotJointController : MonoBehaviour
    {
        [SerializeField] private RobotJointProvider jointProvider;
        [SerializeField] private bool applyDriveParametersOnStart = true;
        [SerializeField] private float stiffness = 10000f;
        // 旧 Unity 2020 场景中的 URDF JointControl 在运行时使用 damping=1000。
        // Unity 2022 的 ArticulationDrive.forceLimit 表示“力”而非旧版本的“每步冲量”；
        // fixedDeltaTime=0.02 s 时，旧值 1000 对应的首轮等价迁移值为 1000/0.02=50000。
        // 这是可追溯的迁移基线，最终值仍须以定点目标误差与稳定性实测为准。
        [SerializeField] private float damping = 1000f;
        [SerializeField] private float forceLimit = 50000f;
        [SerializeField] private bool logCommands = false;

        [Header("Joint Position Calibration")]
        [Tooltip("Compensate the stable offset between ArticulationBody.jointPosition and xDrive.target.")]
        [SerializeField] private bool compensateJointPositionOffsets = true;
        [SerializeField] private bool logOffsetCalibration = true;

        [Header("Settled Target Regulation")]
        [Tooltip("Correct static ArticulationDrive load error only after streamed commands stop.")]
        [SerializeField] private bool regulateSettledTargets = true;
        [SerializeField] private float regulationDelaySec = 0.2f;
        [SerializeField] private float regulationDeadbandRad = 0.002f;
        [SerializeField] private float regulationIntegralGain = 0.02f;
        [SerializeField] private float maxRegulationStepRad = 0.005f;
        [SerializeField] private float maxRegulationCorrectionRad = 0.25f;

        private long lastCommandId;
        private float[] jointPositionOffsetsRad;
        private bool offsetsCalibrated;
        private float[] desiredTargetsRad;
        private float[] targetCorrectionsRad;
        private float lastTargetUpdateTime = -1f;
        private bool targetsActive;
        public long LastCommandId { get { return lastCommandId; } }
        public bool OffsetsCalibrated { get { return offsetsCalibrated; } }

        private void Awake()
        {
            if (jointProvider == null) jointProvider = GetComponent<RobotJointProvider>();
        }

        private void Start()
        {
            if (applyDriveParametersOnStart) ApplyDriveParameters();
        }

        private readonly WsgControlScheduling.RegulationCadence regulationCadence = new WsgControlScheduling.RegulationCadence();
        private bool cadenceFaulted;
        private bool cadenceStopInProgress;
        private string cadenceFailure = "";
        public int RegulationPhysicsTicks { get { return regulationCadence.PhysicsTicks; } }
        public int RegulationControlTicks { get { return regulationCadence.ControlTicks; } }
        public bool ControlCadenceFaulted { get { return cadenceFaulted; } }
        public string ControlCadenceFailure { get { return cadenceFailure; } }

        private void FixedUpdate()
        {
            if (cadenceFaulted) return;
            try
            {
                if (regulationCadence.Due(Time.fixedDeltaTime)) RegulateSettledTargets();
            }
            catch (InvalidOperationException ex)
            {
                cadenceFaulted = true;
                cadenceFailure = ex.Message;
                // Latch normal commands first; StopAndHold has its own private
                // bypass and is never blocked by this configuration failure.
                try { StopAndHold(lastCommandId); }
                catch (Exception stopFailure) { cadenceFailure += "; stop=" + stopFailure.Message; }
                Debug.LogError("[RobotJointController] CONTROL_CADENCE_INVALID: " + cadenceFailure);
            }
        }

        public void ApplyDriveParameters()
        {
            EnsureProvider();
            ArticulationBody[] joints = jointProvider.Joints;
            for (int i = 0; i < joints.Length; i++)
            {
                ArticulationDrive drive = joints[i].xDrive;
                drive.stiffness = stiffness;
                drive.damping = damping;
                drive.forceLimit = forceLimit;
                joints[i].xDrive = drive;
            }
            Debug.Log("[RobotJointController] Drive parameters applied.");
        }

        public void SetJointTargetRad(int index, float targetRad)
        {
            if (cadenceFaulted && !cadenceStopInProgress)
                throw new InvalidOperationException("CONTROL_CADENCE_INVALID: " + cadenceFailure);
            // 单关节入口最终也走统一校准/约定；不能直接把 rad 写进 drive.target，
            // 因为 Unity drive.target 的单位是度。
            EnsureProvider();
            if (index < 0 || index >= jointProvider.Joints.Length)
                throw new ArgumentOutOfRangeException("index");

            EnsureJointPositionOffsetsCalibrated();
            EnsureTargetRegulationArrays();

            ArticulationDrive drive = jointProvider.Joints[index].xDrive;
            float offsetRad = compensateJointPositionOffsets
                ? jointPositionOffsetsRad[index]
                : 0f;
            float unityTargetRad = RobotJointConvention.RosToUnityPositionRad(
                jointProvider.RosJointNames[index], targetRad);
            drive.target = (unityTargetRad - offsetRad + targetCorrectionsRad[index]) * Mathf.Rad2Deg;
            jointProvider.Joints[index].xDrive = drive;
            // 整棵 articulation 由根 body 统一休眠/唤醒。Unity 2022 中只对当前
            // 子关节调用 WakeUp 可能不会让 Featherstone 根重新进入求解。
            WakeArticulationRoot(jointProvider.Joints[index]);
            desiredTargetsRad[index] = unityTargetRad;
            lastTargetUpdateTime = Time.realtimeSinceStartup;
            targetsActive = true;

            if (logCommands)
                Debug.Log("[RobotJointController] " + jointProvider.RosJointNames[index] + " -> " + targetRad + " rad");
        }

        public void SetJointTargetsRad(float[] targets, long commandId = 0)
        {
            // 正式轨迹执行器以 50 Hz 调用此入口。commandId 在整条轨迹期间保持，
            // 便于 robot/get_status 关联最后一条高层命令。
            EnsureProvider();
            if (targets == null || targets.Length != jointProvider.JointCount)
                throw new ArgumentException("Joint target count mismatch.");

            for (int i = 0; i < targets.Length; i++) SetJointTargetRad(i, targets[i]);
            lastCommandId = commandId;
        }

        public void ApplyJointCommand(JointCommandData command)
        {
            // 兼容具名关节命令：名称先映射为稳定索引，未知关节直接报错，避免
            // 因数组顺序不同而静默驱动错误轴。
            EnsureProvider();
            if (command == null || command.positions_rad == null)
                throw new ArgumentException("Invalid joint command.");

            if (command.joint_names == null || command.joint_names.Length == 0)
            {
                SetJointTargetsRad(command.positions_rad, command.command_id);
                return;
            }

            if (command.joint_names.Length != command.positions_rad.Length)
                throw new ArgumentException("joint_names and positions_rad length mismatch.");

            for (int i = 0; i < command.joint_names.Length; i++)
            {
                int index = jointProvider.FindRosJointIndex(command.joint_names[i]);
                if (index < 0) throw new ArgumentException("Unknown ROS joint name: " + command.joint_names[i]);
                SetJointTargetRad(index, command.positions_rad[i]);
            }
            lastCommandId = command.command_id;
        }

        public void Home(long commandId = 0)
        {
            // Home 的 0 是 ROS neutral；shoulder_lift 的 Unity 目标会由约定层加 π/2。
            EnsureProvider();
            float[] homeRosPositions = new float[jointProvider.JointCount];
            for (int i = 0; i < homeRosPositions.Length; i++)
            {
                homeRosPositions[i] = RobotJointConvention.UnityToRosPositionRad(
                    jointProvider.RosJointNames[i], 0f);
            }
            SetJointTargetsRad(homeRosPositions, commandId);
        }

        // 软停止：保持当前实际位置。不是安全级 E-Stop。
        public void StopAndHold(long commandId = 0)
        {
            bool previousStopBypass = cadenceStopInProgress;
            cadenceStopInProgress = true;
            try
            {
                // 急停不是关闭物理组件，而是把每个目标设为当前实际位置，立即停止
                // 继续追踪旧轨迹；同时清除积分修正，防止停止后继续缓慢爬行。
                EnsureProvider();
                JointStateData state = jointProvider.GetJointState();
                ResetTargetCorrections();
                SetJointTargetsRad(state.position_rad, commandId);
                Debug.Log("[RobotJointController] Soft stop / hold current position.");
            }
            finally { cadenceStopInProgress = previousStopBypass; }
        }

        public void CalibrateJointPositionOffsetsFromCurrentState()
        {
            // offset = 实际 jointPosition - 当前 drive.target。第一次运动前 ROS
            // preflight 已确保机器人静止，所以这一时刻可以作为稳定标定点。
            EnsureProvider();
            int count = jointProvider.JointCount;
            jointPositionOffsetsRad = new float[count];

            for (int i = 0; i < count; i++)
            {
                ArticulationBody joint = jointProvider.Joints[i];
                ArticulationReducedSpace position = joint.jointPosition;
                float measuredRad = position.dofCount > 0 ? position[0] : 0f;
                float driveTargetRad = joint.xDrive.target * Mathf.Deg2Rad;
                jointPositionOffsetsRad[i] = measuredRad - driveTargetRad;

                if (logOffsetCalibration)
                {
                    Debug.Log(
                        "[RobotJointController] Calibrated " +
                        jointProvider.RosJointNames[i] + " offset = " +
                        jointPositionOffsetsRad[i].ToString("F6") + " rad");
                }
            }

            offsetsCalibrated = true;
        }

        private void RegulateSettledTargets()
        {
            // 高频轨迹采样期间不调节，等待 regulationDelaySec 后才对静态残差做
            // 很小的积分修正；每步和总修正均有限幅，防止反馈异常造成跳变。
            if (!regulateSettledTargets || !targetsActive || jointProvider == null ||
                Time.realtimeSinceStartup - lastTargetUpdateTime < Mathf.Max(0f, regulationDelaySec))
                return;
            if (!jointProvider.EnsureReady()) return;

            EnsureJointPositionOffsetsCalibrated();
            EnsureTargetRegulationArrays();
            ArticulationBody[] joints = jointProvider.Joints;
            for (int i = 0; i < joints.Length; i++)
            {
                ArticulationReducedSpace position = joints[i].jointPosition;
                if (position.dofCount == 0) continue;
                float errorRad = desiredTargetsRad[i] - position[0];
                if (!IsFinite(errorRad) || Mathf.Abs(errorRad) <= regulationDeadbandRad) continue;

                float step = Mathf.Clamp(
                    errorRad * Mathf.Max(0f, regulationIntegralGain),
                    -Mathf.Abs(maxRegulationStepRad),
                    Mathf.Abs(maxRegulationStepRad));
                targetCorrectionsRad[i] = Mathf.Clamp(
                    targetCorrectionsRad[i] + step,
                    -Mathf.Abs(maxRegulationCorrectionRad),
                    Mathf.Abs(maxRegulationCorrectionRad));

                float offsetRad = compensateJointPositionOffsets
                    ? jointPositionOffsetsRad[i]
                    : 0f;
                ArticulationDrive drive = joints[i].xDrive;
                drive.target = (
                    desiredTargetsRad[i] - offsetRad + targetCorrectionsRad[i]
                ) * Mathf.Rad2Deg;
                joints[i].xDrive = drive;
                WakeArticulationRoot(joints[i]);
            }
        }

        private void EnsureTargetRegulationArrays()
        {
            int count = jointProvider.JointCount;
            if (desiredTargetsRad == null || desiredTargetsRad.Length != count)
                desiredTargetsRad = new float[count];
            if (targetCorrectionsRad == null || targetCorrectionsRad.Length != count)
                targetCorrectionsRad = new float[count];
        }

        private void ResetTargetCorrections()
        {
            EnsureTargetRegulationArrays();
            Array.Clear(targetCorrectionsRad, 0, targetCorrectionsRad.Length);
        }

        private void EnsureJointPositionOffsetsCalibrated()
        {
            if (!compensateJointPositionOffsets)
            {
                if (jointPositionOffsetsRad == null ||
                    jointPositionOffsetsRad.Length != jointProvider.JointCount)
                {
                    jointPositionOffsetsRad = new float[jointProvider.JointCount];
                }
                offsetsCalibrated = true;
                return;
            }

            if (!offsetsCalibrated || jointPositionOffsetsRad == null ||
                jointPositionOffsetsRad.Length != jointProvider.JointCount)
            {
                // 故意把第一条命令到来前的静止状态作为标定点；ROS preflight
                // 在允许运动前已经确认 Unity ready 且 moving=false。
                CalibrateJointPositionOffsetsFromCurrentState();
            }
        }

        private void EnsureProvider()
        {
            if (jointProvider == null) jointProvider = GetComponent<RobotJointProvider>();
            if (jointProvider == null || !jointProvider.EnsureReady())
                throw new InvalidOperationException("RobotJointProvider is not ready.");
        }

        private static void WakeArticulationRoot(ArticulationBody joint)
        {
            if (joint == null) return;
            ArticulationBody[] ancestors =
                joint.GetComponentsInParent<ArticulationBody>(true);
            for (int i = 0; i < ancestors.Length; i++)
            {
                if (!ancestors[i].isRoot) continue;
                ancestors[i].WakeUp();
                return;
            }
            joint.WakeUp();
        }

        private static bool IsFinite(float value)
        {
            return !float.IsNaN(value) && !float.IsInfinity(value);
        }
    }
}
