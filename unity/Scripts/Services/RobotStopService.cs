// robot/stop 服务：让控制器保持当前实际关节位置，阻止旧目标继续生效。
// 调用 stop 后 ROS 还会使 CommandedState 失效，要求下一次重新同步。
using System;
using UnityEngine;
using VLA.RobotPlatform.Controllers;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Protocol;

namespace VLA.RobotPlatform.Services
{
    public class RobotStopService : IUnityService
    {
        private readonly RobotJointController controller;
        private readonly RobotGripperController gripper;
        public string ServiceName { get { return "robot/stop"; } }
        public RobotStopService(RobotJointController c) : this(c, null) { }
        public RobotStopService(RobotJointController c, RobotGripperController g)
        {
            controller = c;
            gripper = g;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (controller == null) return ResponseMessage.Fail(request, "RobotJointController is null.");
            try
            {
                JointCommandData command = string.IsNullOrEmpty(request.payload_json)
                    ? null : JsonUtility.FromJson<JointCommandData>(request.payload_json);
                controller.StopAndHold(command != null ? command.command_id : 0);
                if (gripper != null) gripper.StopAndHold();
                return ResponseMessage.Ok(request, "{\"accepted\":true,\"mode\":\"soft_stop_hold\"}");
            }
            catch (Exception ex) { return ResponseMessage.Fail(request, ex.Message); }
        }
    }
}
