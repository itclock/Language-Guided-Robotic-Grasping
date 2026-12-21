// Thin TCP adapters for the Unity-only execution-scene contract.  All scene
// inspection and Physics calls stay in ExecutionSceneProvider on the main thread.
using System;
using UnityEngine;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Protocol;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Services
{
    public class AssociateFrozenGraspService : IUnityService
    {
        private readonly ExecutionSceneProvider provider;
        public string ServiceName
        {
            get { return ExecutionSceneProvider.AssociationServiceName; }
        }

        public AssociateFrozenGraspService(ExecutionSceneProvider value)
        {
            provider = value;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null)
                return ResponseMessage.Fail(request, "ExecutionSceneProvider is null.");
            try
            {
                AssociateFrozenGraspRequestData data =
                    JsonUtility.FromJson<AssociateFrozenGraspRequestData>(
                        request.payload_json);
                return ResponseMessage.Ok(
                    request,
                    JsonUtility.ToJson(provider.AssociateFrozenGrasp(data)));
            }
            catch (Exception exception)
            {
                return ResponseMessage.Fail(request, exception.Message);
            }
        }
    }

    public class BeginExecutionSceneMonitorService : IUnityService
    {
        private readonly ExecutionSceneProvider provider;
        public string ServiceName
        {
            get { return ExecutionSceneProvider.BeginMonitorServiceName; }
        }

        public BeginExecutionSceneMonitorService(ExecutionSceneProvider value)
        {
            provider = value;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null)
                return ResponseMessage.Fail(request, "ExecutionSceneProvider is null.");
            try
            {
                BeginExecutionSceneMonitorRequestData data =
                    JsonUtility.FromJson<BeginExecutionSceneMonitorRequestData>(
                        request.payload_json);
                return ResponseMessage.Ok(
                    request,
                    JsonUtility.ToJson(provider.BeginMonitor(data)));
            }
            catch (Exception exception)
            {
                return ResponseMessage.Fail(request, exception.Message);
            }
        }
    }

    public class CheckExecutionSceneMonitorService : IUnityService
    {
        private readonly ExecutionSceneProvider provider;
        public string ServiceName
        {
            get { return ExecutionSceneProvider.CheckMonitorServiceName; }
        }

        public CheckExecutionSceneMonitorService(ExecutionSceneProvider value)
        {
            provider = value;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null)
                return ResponseMessage.Fail(request, "ExecutionSceneProvider is null.");
            try
            {
                CheckExecutionSceneMonitorRequestData data =
                    JsonUtility.FromJson<CheckExecutionSceneMonitorRequestData>(
                        request.payload_json);
                return ResponseMessage.Ok(
                    request,
                    JsonUtility.ToJson(provider.CheckMonitor(data)));
            }
            catch (Exception exception)
            {
                return ResponseMessage.Fail(request, exception.Message);
            }
        }
    }

    public class EndExecutionSceneMonitorService : IUnityService
    {
        private readonly ExecutionSceneProvider provider;
        public string ServiceName
        {
            get { return ExecutionSceneProvider.EndMonitorServiceName; }
        }

        public EndExecutionSceneMonitorService(ExecutionSceneProvider value)
        {
            provider = value;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null)
                return ResponseMessage.Fail(request, "ExecutionSceneProvider is null.");
            try
            {
                EndExecutionSceneMonitorRequestData data =
                    JsonUtility.FromJson<EndExecutionSceneMonitorRequestData>(
                        request.payload_json);
                return ResponseMessage.Ok(
                    request,
                    JsonUtility.ToJson(provider.EndMonitor(data)));
            }
            catch (Exception exception)
            {
                return ResponseMessage.Fail(request, exception.Message);
            }
        }
    }
}
