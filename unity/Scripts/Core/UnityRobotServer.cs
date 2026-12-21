// Unity RobotPlatform 的总装入口。
//
// 线程边界是理解本文件的关键：TcpRobotServer 的接收/发送发生在后台线程，
// 后台线程只把完整字节包放入线程安全队列；本组件在 Update 中取出请求并调用
// Service。所有 Camera、Physics、GameObject、ArticulationBody 操作因此都留在
// Unity 主线程，避免 UnityEngine API 的跨线程崩溃。
using System;
using UnityEngine;
using VLA.RobotPlatform.Controllers;
using VLA.RobotPlatform.Protocol;
using VLA.RobotPlatform.Providers;
using VLA.RobotPlatform.Services;
using VLA.RobotPlatform.Transport.Tcp;

namespace VLA.RobotPlatform.Core
{
    public class UnityRobotServer : MonoBehaviour
    {
        [Header("TCP Server")]
        [SerializeField] private int port = 5005;
        [SerializeField] private int maxPacketSize = 4 * 1024 * 1024;

        [Header("Main Thread")]
        [SerializeField] private int maxMessagesPerFrame = 100;

        [Header("Robot Module")]
        [SerializeField] private bool autoDiscoverRobotModules = true;
        [SerializeField] private RobotJointProvider robotJointProvider;
        [SerializeField] private RobotJointController robotJointController;
        [SerializeField] private RobotStatusProvider robotStatusProvider;

        [Header("Grasp Integration")]
        [SerializeField] private PerceptionCaptureProvider perceptionCaptureProvider;
        [SerializeField] private RgbdCaptureProvider rgbdCaptureProvider;
        [SerializeField] private SceneOccupancyProvider sceneOccupancyProvider;
        [SerializeField] private ExecutionSceneProvider executionSceneProvider;
        [SerializeField] private RobotGripperController robotGripperController;
        [SerializeField] private Tool0CalibrationProvider tool0CalibrationProvider;

        [Header("Post-Trial Evaluation (Ground Truth Isolated)")]
        [SerializeField] private GroundTruthEvaluationProvider groundTruthEvaluationProvider;

        [Header("Debug")]
        [SerializeField] private bool logNetworkEvents = true;
        [SerializeField] private bool logRequests = true;

        private TcpRobotServer tcpServer;
        private ServiceRegistry serviceRegistry;
        private MessageRouter messageRouter;
        private readonly RequestLogBudget requestLogBudget = new RequestLogBudget();

        public bool IsClientConnected
        {
            get { return tcpServer != null && tcpServer.IsClientConnected; }
        }

        private void Awake()
        {
            // Awake 先解析场景引用并搭好纯 C# 框架；真正监听端口放在 Start，
            // 让同一 GameObject 上其他组件也有机会完成 Awake。
            ResolveRobotReferences();
            BuildFramework();
        }

        private void Start() { StartServer(); }
        private void Update() { ProcessNetworkEvents(); ProcessRequests(); }
        private void OnDestroy() { StopServer(); }
        private void OnApplicationQuit() { StopServer(); }

        private void ResolveRobotReferences()
        {
            // v0.7+ calibration sampling is a read-only robot-state capability.
            // Older scenes may have autoDiscoverRobotModules disabled and no
            // serialized slot for this newly added component, so attach just this
            // provider before honoring the legacy discovery switch.
            if (tool0CalibrationProvider == null)
                tool0CalibrationProvider = GetComponent<Tool0CalibrationProvider>();
            if (tool0CalibrationProvider == null)
                tool0CalibrationProvider = gameObject.AddComponent<Tool0CalibrationProvider>();
            if (executionSceneProvider == null)
                executionSceneProvider = GetComponent<ExecutionSceneProvider>();
            if (executionSceneProvider == null)
                executionSceneProvider = gameObject.AddComponent<ExecutionSceneProvider>();
            // 自动发现只是一种场景挂载便利：Inspector 中显式指定的引用优先。
            // 感知/夹爪组件不存在时挂到 RobotCommunication 对象，避免每个场景
            // 都重复手工创建，但机器人关节 Provider/Controller 不会凭空伪造。
            if (!autoDiscoverRobotModules) return;
            if (robotJointProvider == null) robotJointProvider = FindObjectOfType<RobotJointProvider>();
            if (robotJointController == null) robotJointController = FindObjectOfType<RobotJointController>();
            if (robotStatusProvider == null) robotStatusProvider = FindObjectOfType<RobotStatusProvider>();
            if (perceptionCaptureProvider == null)
                perceptionCaptureProvider = GetComponent<PerceptionCaptureProvider>();
            if (perceptionCaptureProvider == null)
                perceptionCaptureProvider = gameObject.AddComponent<PerceptionCaptureProvider>();
            if (rgbdCaptureProvider == null)
                rgbdCaptureProvider = GetComponent<RgbdCaptureProvider>();
            if (rgbdCaptureProvider == null)
                rgbdCaptureProvider = gameObject.AddComponent<RgbdCaptureProvider>();
            if (sceneOccupancyProvider == null)
                sceneOccupancyProvider = GetComponent<SceneOccupancyProvider>();
            if (sceneOccupancyProvider == null)
                sceneOccupancyProvider = gameObject.AddComponent<SceneOccupancyProvider>();
            if (robotGripperController == null)
                robotGripperController = GetComponent<RobotGripperController>();
            if (robotGripperController == null)
                robotGripperController = gameObject.AddComponent<RobotGripperController>();
            if (groundTruthEvaluationProvider == null)
                groundTruthEvaluationProvider = GetComponent<GroundTruthEvaluationProvider>();
            if (groundTruthEvaluationProvider == null)
                groundTruthEvaluationProvider = gameObject.AddComponent<GroundTruthEvaluationProvider>();
        }

        private void BuildFramework()
        {
            tcpServer = new TcpRobotServer();
            serviceRegistry = new ServiceRegistry();
            messageRouter = new MessageRouter(serviceRegistry);
            RegisterServices();
        }

        private void RegisterServices()
        {
            // 服务按实际模块是否存在注册。缺模块时不注册对应 service，让调用方
            // 收到“unknown service”，而不是注册一个永远返回假成功的空实现。
            serviceRegistry.Register(new PingService());
            Debug.Log("[RobotServer] Registered: system/ping");

            if (robotJointProvider != null)
            {
                serviceRegistry.Register(new RobotStateService(robotJointProvider));
                serviceRegistry.Register(new RobotInfoService(
                    robotJointProvider,
                    rgbdCaptureProvider,
                    sceneOccupancyProvider,
                    robotGripperController,
                    tool0CalibrationProvider,
                    executionSceneProvider));
                Debug.Log("[RobotServer] Registered: robot/get_joint_state");
                Debug.Log("[RobotServer] Registered: robot/get_info");
            }

            if (robotJointController != null)
            {
                serviceRegistry.Register(new RobotSetJointCommandService(
                    robotJointController, executionSceneProvider));
                serviceRegistry.Register(new RobotSetJointTargetsService(
                    robotJointController, executionSceneProvider));
                serviceRegistry.Register(new RobotHomeService(
                    robotJointController, executionSceneProvider));
                serviceRegistry.Register(new RobotStopService(robotJointController, robotGripperController));
                Debug.Log("[RobotServer] Registered: robot/set_joint_command");
                Debug.Log("[RobotServer] Registered: robot/set_joint_targets");
                Debug.Log("[RobotServer] Registered: robot/home");
                Debug.Log("[RobotServer] Registered: robot/stop");
            }

            if (robotStatusProvider != null)
            {
                serviceRegistry.Register(new RobotStatusService(robotStatusProvider));
                Debug.Log("[RobotServer] Registered: robot/get_status");
            }

            if (perceptionCaptureProvider != null)
            {
                serviceRegistry.Register(new PerceptionCaptureService(perceptionCaptureProvider));
                serviceRegistry.Register(new PerceptionProjectGraspService(perceptionCaptureProvider));
                Debug.Log("[RobotServer] Registered: perception/capture_rgb");
                Debug.Log("[RobotServer] Registered: perception/project_grasp");
            }

            if (rgbdCaptureProvider != null)
            {
                serviceRegistry.Register(new PerceptionCaptureRgbdService(rgbdCaptureProvider));
                serviceRegistry.Register(new PerceptionValidateFrameService(rgbdCaptureProvider));
                serviceRegistry.Register(new PerceptionBeginSceneLeaseService(rgbdCaptureProvider));
                serviceRegistry.Register(new PerceptionValidateSceneLeaseService(rgbdCaptureProvider));
                Debug.Log("[RobotServer] Registered: perception/capture_rgbd");
                Debug.Log("[RobotServer] Registered: perception/validate_frame");
                Debug.Log("[RobotServer] Registered: perception/begin_scene_lease");
                Debug.Log("[RobotServer] Registered: perception/validate_scene_lease");
            }

            if (sceneOccupancyProvider != null)
            {
                serviceRegistry.Register(new PerceptionCaptureSceneOccupancyService(
                    sceneOccupancyProvider));
                Debug.Log("[RobotServer] Registered: perception/capture_scene_occupancy");
            }

            if (executionSceneProvider != null)
            {
                serviceRegistry.Register(new AssociateFrozenGraspService(
                    executionSceneProvider));
                serviceRegistry.Register(new BeginExecutionSceneMonitorService(
                    executionSceneProvider));
                serviceRegistry.Register(new CheckExecutionSceneMonitorService(
                    executionSceneProvider));
                serviceRegistry.Register(new EndExecutionSceneMonitorService(
                    executionSceneProvider));
                Debug.Log("[RobotServer] Registered: execution/associate_frozen_grasp");
                Debug.Log("[RobotServer] Registered: execution/begin_scene_monitor");
                Debug.Log("[RobotServer] Registered: execution/check_scene_monitor");
                Debug.Log("[RobotServer] Registered: execution/end_scene_monitor");
            }

            if (robotGripperController != null)
            {
                serviceRegistry.Register(new GripperSetPositionService(
                    robotGripperController, executionSceneProvider));
                serviceRegistry.Register(new GripperStatusService(robotGripperController));
                Debug.Log("[RobotServer] Registered: gripper/set_position");
                Debug.Log("[RobotServer] Registered: gripper/get_status");
            }

            if (tool0CalibrationProvider != null)
            {
                serviceRegistry.Register(new Tool0CalibrationSampleService(tool0CalibrationProvider));
                Debug.Log("[RobotServer] Registered: calibration/sample_tool0");
            }

            if (groundTruthEvaluationProvider != null)
            {
                // evaluation/* 只负责封存基线和动作结束后的评分；不参与规划。
                serviceRegistry.Register(new BeginEvaluationTrialService(groundTruthEvaluationProvider));
                serviceRegistry.Register(new ScoreEvaluationTrialService(
                    groundTruthEvaluationProvider, robotGripperController));
                Debug.Log("[RobotServer] Registered: evaluation/begin_trial");
                Debug.Log("[RobotServer] Registered: evaluation/score_trial");
            }
        }

        public void SendStream(string topic, long sequence, double timestamp, string payloadJson)
        {
            // stream 不对应请求，只有客户端在线时才发送；离线状态不缓存旧状态，
            // 防止重连后先收到一批已经过期的关节数据。
            if (tcpServer == null || !tcpServer.IsClientConnected) return;

            StreamMessage message = new StreamMessage
            {
                topic = topic,
                sequence = sequence,
                timestamp = timestamp,
                payload_json = string.IsNullOrEmpty(payloadJson) ? "{}" : payloadJson
            };

            tcpServer.SendPayload(MessageSerializer.SerializeStream(message));
        }

        private void StartServer()
        {
            try { tcpServer.Start(port, maxPacketSize); }
            catch (Exception ex) { Debug.LogError("[RobotServer] Failed to start TCP server: " + ex.Message); }
        }

        private void StopServer()
        {
            if (tcpServer != null) tcpServer.Stop();
        }

        private void ProcessNetworkEvents()
        {
            // Domain reload / Play teardown 期间 Unity 仍可能再调用一次 Update，
            // 此时序列化字段已恢复而 Awake 尚未重建底层服务器。
            TcpRobotServer server = tcpServer;
            if (!logNetworkEvents || server == null) return;
            string message;
            while (server.TryDequeueEvent(out message)) Debug.Log("[TCP] " + message);
        }

        private void ProcessRequests()
        {
            // 与事件队列使用同一 teardown 防护；正常运行路径仍处理完全相同的队列。
            TcpRobotServer server = tcpServer;
            if (server == null) return;
            // 每帧设置上限，避免客户端瞬间堆积请求导致 Unity 一帧处理过久、
            // 物理仿真卡顿。剩余请求保留在队列中，下帧继续处理。
            int processed = 0;
            byte[] payload;
            while (processed < maxMessagesPerFrame && server.TryDequeueReceived(out payload))
            {
                processed++;
                ProcessSingleRequest(payload);
            }
        }

        private void ProcessSingleRequest(byte[] payload)
        {
            // 从反序列化到业务处理的任何异常都会变成协议失败响应；网络连接本身
            // 保持可用，下一条合法请求仍可继续执行。
            RequestMessage request = null;
            ResponseMessage response;
            try
            {
                request = MessageSerializer.DeserializeRequest(payload);
                if (logRequests)
                {
                    int coalesced;
                    if (requestLogBudget.ShouldLog(request.service,
                            Time.realtimeSinceStartupAsDouble, out coalesced))
                        Debug.LogFormat(LogType.Log, LogOption.NoStacktrace, this,
                            "[RobotServer] Request: {0} #{1}; high_frequency_coalesced={2}",
                            request.service, request.request_id, coalesced);
                }
                response = messageRouter.Route(request);
                // Failed requests remain visible even if normal request logging
                // is disabled or a high-frequency success was coalesced.
                if (!response.success)
                    Debug.LogWarning("[RobotServer] Request failed: " + response.service +
                        " #" + response.request_id + "; " + response.error);
            }
            catch (Exception ex)
            {
                Debug.LogWarning("[RobotServer] Invalid request: " + ex.Message);
                response = ResponseMessage.Fail(request, ex.Message);
            }
            tcpServer.SendPayload(MessageSerializer.SerializeResponse(response));
        }
    }

    // Only logging is budgeted, never request dispatch, replies, or audits.
    // Keep this small policy independent of Unity so its behavior can be tested
    // without a physics scene. Low-rate control/monitor requests are not hidden.
    internal sealed class RequestLogBudget
    {
        private double nextHighFrequencyLogAt = double.NegativeInfinity;
        private int coalesced;

        internal bool ShouldLog(string service, double now, out int suppressed)
        {
            suppressed = 0;
            switch (service)
            {
                case "robot/set_joint_command":
                case "robot/get_joint_state":
                case "robot/get_status":
                case "gripper/get_status":
                    if (now < nextHighFrequencyLogAt)
                    {
                        coalesced++;
                        return false;
                    }
                    nextHighFrequencyLogAt = now + 1.0;
                    suppressed = coalesced;
                    coalesced = 0;
                    return true;
                default:
                    return true;
            }
        }
    }
}
